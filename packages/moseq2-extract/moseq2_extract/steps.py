"""Extraction's steps on the files they are given: the file layer.

Each function here is one step on explicit files, and knows nothing of
projects: ``extract`` takes a recording, an output folder and a resolved options
object (``moseq2_extract.options``), and ``generate_config`` writes the config
file it is given. Neither reads or writes a project's ``config.yaml`` or
``moseq2-project.yaml``, and neither asks a person anything. From a script, pass
the paths and an options object, such as
``extract("session_1/depth.avi", "proc", ExtractOptions(num_frames=900))``.

The project layer, ``moseq2_extract.project``, runs these steps in a project:
it decides which recordings to extract and with what settings, where each one's
outputs go (its session's folder in ``aggregate_results/``), the uuid
``moseq2-project.yaml`` gives the session, the probe it cached for the
recording and the project's output crop, starts the run's record with the
project, and calls the function here with all of them. ``moseq2 standalone
extract`` calls ``extract`` here once per recording named, and ``moseq2
standalone generate-config`` calls ``generate_config``.

Each step reports what it is doing through ``moseq2_common.report``: its
``reporter`` argument, or the reporter of the step that called it, or by default
lines and progress bars on standard error.

The extraction itself is ``moseq2_extract.depth.run.extract``. Its outputs carry
the record of the run that wrote them (``moseq2_common.records``): the
``/provenance`` attribute of the session's ``results.h5``. Called without a
record, ``extract`` starts its own, with no project. Without an output folder,
it writes into ``proc/`` beside the recording.

Before any work, ``extract`` stops on a recording that does not exist, is empty
or cannot be read (``moseq2_common.records.check_inputs``).

Such a run of several extractions (``moseq2_extract.project.extract``,
``moseq2 standalone extract``) says each recording as it begins on it
(``EXTRACTING``, "Extracting 3 of 20: amphetamine_example_2"), which
``extract`` leaves to it; ``extraction_summary`` is its last line, and
``failure_lines`` what it says when one recording fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from os.path import abspath, exists
from pathlib import Path
from uuid import uuid4

import h5py

from moseq2_common.errors import ExpectedError
from moseq2_common.records import Record, check_inputs, start_record
from moseq2_common.report import Reporter, current, reporting
from moseq2_common.yaml import write_config
from moseq2_extract.options import CableOptions, ExtractOptions, ProjectOptions
from moseq2_extract.recordings import outputs_in, standalone_outputs
from moseq2_extract.setup import computing_blocks, defaults, stages
from moseq2_extract.util import convert_raw_to_avi_function

__all__ = ["EXTRACTING", "EXTRACTING_ONE", "PROJECT_AGAIN", "RECORDING_ADVICE", "SKIPPED", "STANDALONE_AGAIN",
           "ExtractResult", "extract", "extraction_summary", "failure_lines", "generate_config"]


@dataclass(frozen=True)
class ExtractResult:
    #: The extraction's ``results.h5``; None when the recording was skipped as already extracted.
    h5_file: Path | None


#: What a run of several extractions says as it begins on each, ``{name}`` the recording as the run names it; what
#: a cluster job, which extracts one, says; and what ``extract`` says of a recording it skips as extracted already
#: (Claude's drafts, for John).
EXTRACTING = "Extracting {k} of {n}: {name}"
EXTRACTING_ONE = "Extracting {name}"
SKIPPED = "Skipping {recording}: it is extracted already."

#: What to do about a recording that is missing, empty or unreadable.
RECORDING_ADVICE = ("Check that it is the recording you meant and that it was copied completely, or copy it again "
                    "from where it was recorded.")


def _output_folder(input_file, output_dir):
    """Where ``input_file``'s outputs go: ``output_dir`` when given (a relative one below the recording's
    folder), else ``proc/`` beside it."""
    if output_dir is not None:
        return Path(abspath(input_file)).parent / output_dir
    return standalone_outputs(input_file).folder


def extract(input_file: str, output_dir: str | None, opts: ExtractOptions, *, uuid: str | None = None,
            record: Record | None = None, reporter: Reporter | None = None, probe=None, stage1=None,
            pixel_size_mm: float | None = None, crop_size_px: int | None = None) -> ExtractResult:
    """Extract ``input_file``.

    Its outputs go into ``output_dir`` when given (a relative one is relative to the recording's folder), else
    into ``proc/`` beside it. ``uuid`` is the session's uuid when it has one already
    (``moseq2_extract.project.extract`` passes the one ``moseq2-project.yaml`` lists); None draws a new one.
    ``record`` is the run's record, started by the caller (the project layer starts it with the project and
    the settings files); without one, the step starts its own. ``probe`` and ``stage1`` are the recording's startup
    probe and Stage 1 when a project kept them from measuring it (``moseq2_extract.depth.run.measure``), None to
    measure them; ``pixel_size_mm`` and
    ``crop_size_px`` are the project's output crop, None for the recording's own. With ``opts.skip_completed``,
    a recording whose ``results.h5`` exists is left as it is, before anything about it is checked. A ``.dat``
    recording is compressed into an ``.avi`` beside it afterwards when ``opts.compress`` is on. What it does is
    reported to ``reporter`` (``moseq2_common.report``; the caller's, or the default, when None), and it stops
    at its next checkpoint when the reporter says the person asked it to (``StepStopped``): before the next frame
    of the first pass, before the trajectory, before the next slab of the second pass or before the contact sheet
    (``moseq2_extract.depth.run``, "Progress and Stop"), leaving the recording's previous outputs as they were.
    """
    with reporting(reporter):
        return _extract(input_file, output_dir, opts, uuid, record, probe, stage1, pixel_size_mm, crop_size_px)


def _extract(input_file, output_dir, opts, uuid, record, probe, stage1, pixel_size_mm, crop_size_px):
    from moseq2_extract.depth import run

    folder = _output_folder(input_file, output_dir)
    # a recording already extracted is skipped before anything about it is checked
    if opts.skip_completed and outputs_in(folder).h5.is_file():
        current().status(SKIPPED.format(recording=input_file))
        return ExtractResult(h5_file=None)
    check_inputs("Extract", {input_file: RECORDING_ADVICE})
    if record is None:
        record = start_record("extract", opts, [])
    h5 = run.extract(input_file, folder, opts, record=record, uuid=str(uuid) if uuid else str(uuid4()),
                     probe=probe, stage1=stage1, pixel_size_mm=pixel_size_mm, crop_size_px=crop_size_px)
    if str(input_file).endswith(".dat") and opts.compress:
        with h5py.File(h5, "r") as f:
            fps = float(f["metadata/fps"][()])
        convert_raw_to_avi_function(str(input_file), chunk_size=opts.compress_chunk_size, fps=fps, delete=False,
                                    threads=opts.compress_threads)
    return ExtractResult(h5_file=Path(h5))


def generate_config(output_file: str, *, overwrite: bool) -> Path:
    """Write the config file ``output_file``: every setting at its default, by section.

    The top level holds ``tethered`` at its default and an empty ``exclude``. An
    existing file is replaced only when ``overwrite`` is True; otherwise it is
    kept as it is. The sections are ``moseq2_extract.setup``'s.
    """
    if exists(output_file) and not overwrite:
        return Path(output_file)
    project = defaults((ProjectOptions,))
    data = {"tethered": CableOptions.tethered}
    for section, classes in stages().items():
        data[section] = defaults(classes)
    data["computing"] = computing_blocks()
    data["exclude"] = project["exclude"]
    write_config(data, output_file)
    return Path(output_file)


# ------------------------------------------------------------------------------- a run of several


#: How a project's run ends when some recordings failed: what to do next.
PROJECT_AGAIN = ("Fix the problem each error names, then run the extraction again with `moseq2 extract` (or the "
                 "notebook's Extract step): the recordings extracted already are left as they are.")
#: How ``moseq2 standalone extract`` ends when some recordings failed.
STANDALONE_AGAIN = ("Fix the problem each error names, then extract the recordings that failed again with "
                    "`moseq2 standalone extract`.")


def extraction_summary(n_recordings, n_skipped, failures, *, again=PROJECT_AGAIN):
    """Summarize a batch of extractions: how many were extracted, how many were already up to date, ``again``,
    what to do next, then each failure with its error, the list last.

    Args:
    n_recordings (int): number of recordings the batch went through, the ones skipped included.
    n_skipped (int): number skipped because they were already extracted; counted as neither extracted nor failed.
    failures (list): (path, exception) for each recording that could not be extracted.
    again (str): the line a summary with failures ends with.

    Returns:
    (str): the summary.
    """
    n_tried = n_recordings - n_skipped
    if n_recordings and not n_tried:
        are = "is" if n_skipped == 1 else "are"
        return (f"Nothing to extract: {'the' if n_skipped == 1 else 'all'} {n_skipped} "
                f"recording{'' if n_skipped == 1 else 's'} {are} already extracted and up to date.")
    n_extracted = n_tried - len(failures)
    head = f"Extracted {n_extracted} of {n_tried} recordings"
    skipped = f"{n_skipped} already extracted and skipped"
    if not failures:
        return head + (f" ({skipped})." if n_skipped else ".")
    head += f"; {len(failures)} failed"
    lines = [head + (f" ({skipped})." if n_skipped else "."), again, "Failed:"]
    for path, error in failures:
        lines.append(f"  {path}")
        message = f"{type(error).__name__}: {error}"
        lines.extend(f"    {line}" for line in message.splitlines())
    return "\n".join(lines)


def failure_lines(name, error, recording, *, command_line=False):
    """What a batch of extractions says the moment one recording fails: an expected error (``ExpectedError``) as
    what it found and what to do, any other as unexpected.

    Args:
    name (str): the recording as the run names it (its session key in a project, its path as given otherwise).
    error (Exception): what it failed with.
    recording (str): the recording's path, for a failure that looks like a bug.
    command_line (bool): say the fix in the command line's words (``ExpectedError.command_line_fix``, its
        ``fix`` when it has none), as a command does; the notebook's words (``fix``) otherwise.

    Returns:
    (list): ``{name}: {message}`` and ``To fix it: {fix}`` for an expected error, ``Unexpected error: {error}``
    and ``could not extract {recording}`` for any other.
    """
    if isinstance(error, ExpectedError):
        fix = (error.command_line_fix or error.fix) if command_line else error.fix
        return [f"{name}: {error}", *([f"To fix it: {fix}"] if fix else [])]
    return [f"Unexpected error: {error}", f"could not extract {recording}"]
