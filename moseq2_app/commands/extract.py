"""``moseq2 extract``, ``moseq2 standalone extract`` and the video utilities.

``moseq2 extract [RECORDING ...]`` runs the Extract step in the project in the
working folder (``moseq2_extract.project.extract``): every recording that needs
it, or the recordings named whatever their plan. Settings typed as flags are
saved to the project before the run, as the notebook's Extract step saves its
own; an arena setting typed with no recording named does not reach a recording
that keeps its own value for it, and one line names those recordings
(``not_reached_lines``). On a SLURM cluster it submits the jobs and says how to
follow them (W17); run again, it says where each job stands and submits only
what is neither done nor in progress; ``--wait`` follows the jobs until they end
(``moseq2_extract.project.follow``) and ``--stop`` cancels them
(``moseq2_extract.project.stop``). ``moseq2 standalone extract RECORDING ...`` extracts the recordings named
(on the command line, or listed one per line in ``--files-from``) with one set
of settings (``--config-file``'s, then the flags), each into ``proc/`` beside
it, reading and writing no project file (``moseq2_extract.steps.extract``).
``moseq2 run-job`` is what a cluster job runs: an extraction, a PCA step or a
fit (``job_step``), the step its settings file's ``job:`` block names.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import click

from moseq2_app.cli import BUG_LINE, EXIT_BUG, EXIT_EXPECTED, common_options, decided, project_here, run_step, \
    settings_flags, typed_settings
from moseq2_common import capture
from moseq2_common.errors import ExpectedError, in_sentence, with_list
from moseq2_common.options import described_argument, read_settings
from moseq2_common.project import session_key
from moseq2_common.yaml import read_yaml
from moseq2_extract.options import EXTRACT_STAGE, ConvertOptions, CopySliceOptions, ExtractComputing, \
    ExtractOptions, RecordingsOptions

ORDER = 30

#: The extraction settings ``moseq2 extract`` takes, in its help's order: the arena, the extraction, the
#: recordings, then where it runs.
_ARENA = ("use_plane_bground", "noise_tolerance", "erode_iterations", "bg_roi_erode", "dilate_iterations",
          "bg_sort_roi_by_position_max_rois", "bg_sort_roi_by_position", "bg_roi_fill_holes",
          "bg_roi_gradient_kernel", "bg_roi_gradient_threshold", "bg_roi_gradient_filter", "bg_roi_depth_range",
          "manual_set_depth_range", "camera_type", "bg_roi_weights", "bg_roi_index", "bg_roi_shape",
          "bg_roi_dilate")
_EXTRACTION = ("mapping", "delete", "chunk_size", "compress_chunk_size", "compress", "frame_trim",
               "model_smoothing_clips", "angle_hampel_sig", "angle_hampel_span", "centroid_hampel_sig",
               "centroid_hampel_span", "pixel_format", "movie_dtype", "frame_dtype", "write_movie", "chunk_overlap",
               "temporal_filter_size", "spatial_filter_size", "tail_filter_shape", "tail_filter_size",
               "tail_filter_iters", "cable_filter_size", "cable_filter_shape", "cable_filter_iters",
               "tracking_model_init", "tracking_model_segment", "tracking_model_ll_clip", "use_tracking_model",
               "use_cc", "widen_radius", "graduate_walls", "flip_classifier_smoothing", "flip_classifier",
               "compute_raw_scalars", "detected_true_depth", "max_height", "min_height", "num_frames", "crop_size")
_RECORDINGS = ("extensions", "max_depth")
_COMPUTING = ("cluster_type", "cores", "partition", "memory", "wall_time", "prefix")
#: The video utilities' settings, in their help's order.
_AVI_ORDER = ("mapping", "threads", "delete", "fps", "chunk_size")
#: The one-run switches ``moseq2 standalone extract`` adds.
_SWITCHES = ("progress_bar", "threads", "compress_threads")
#: ``moseq2 standalone extract``'s extraction settings: ``_EXTRACTION`` with ``--skip-completed``, which
#: ``moseq2 extract`` does without because its plan decides which recordings are left as they are.
_STANDALONE_EXTRACTION = (*_EXTRACTION[:3], "skip_completed", *_EXTRACTION[3:])

#: What ``moseq2 extract`` says when Ctrl-C stops it (W9).
STOPPED_LINE = ("Stopped. Recordings that hadn't finished keep what they had before; run `moseq2 extract` to "
                "finish them.")


#: What ``moseq2 extract --wait`` says when Ctrl-C stops it following the jobs (W17).
STOPPED_FOLLOWING = "Stopped following; the jobs keep running. Run `moseq2 extract` to see where they stand."

#: What ``moseq2 extract --stop`` says when no job is queued or running.
NOTHING_TO_STOP = "No cluster jobs of this project are queued or running."

#: The classes whose settings ``moseq2 extract`` takes.
_CLASSES = (ExtractOptions, RecordingsOptions, ExtractComputing)


def submitted_line(ids, *, follow: bool = True) -> str:
    """What ``moseq2 extract`` says after submitting the jobs ``ids`` (W17); with ``follow`` False, only that it
    submitted them (``--wait`` follows them next)."""
    one = len(ids) == 1
    head = f"Submitted 1 job ({ids[0]})." if one else f"Submitted {len(ids)} jobs ({ids[0]} to {ids[-1]})."
    if not follow:
        return head
    them, stand = ("it", "it stands") if one else ("them", "they stand")
    return (f"{head} Run `moseq2 extract` again to see where {stand}, `moseq2 extract --wait` to follow {them}, "
            f"or `moseq2 extract --stop` to cancel {them}.")


def cancelled_line(ids) -> str:
    """What ``moseq2 extract --stop`` says after cancelling the jobs ``ids`` (W15)."""
    ids = list(ids)
    return with_list(f"Cancelled {len(ids)} cluster job{'' if len(ids) == 1 else 's'} "
                     f"({in_sentence(ids, below='listed below')}).", ids)


def _by_number(ids):
    return sorted(ids, key=lambda job_id: (len(job_id), job_id))


def _job_ids(run) -> list[str]:
    """The ids of the jobs ``run`` submitted, from each recording's submission record."""
    from moseq2_extract.project import SUBMITTED_FILE

    return _by_number(str(read_yaml(str(Path(job_file).parent / SUBMITTED_FILE))["job_id"])
                      for job_file in run.jobs.values())


def _words(value) -> str:
    """A setting's value as it is typed after its flag."""
    if isinstance(value, (list, tuple)):
        return " ".join(_words(v) for v in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _typed(param: click.Parameter, value) -> str:
    """The flag ``param`` with ``value``, as typed."""
    flag = max((opt for opt in param.opts if opt.startswith("--")), key=len)
    return flag if getattr(param, "is_flag", False) else f"{flag} {_words(value)}"


def not_reached_lines(ctx: click.Context, project, settings) -> list[str]:
    """One line for each arena setting in ``settings`` (typed with no recording named, so saved to config.yaml)
    that included recordings keep their own value for, naming them with their values and how to give them the
    typed one."""
    from moseq2_extract.project import included_recordings
    from moseq2_extract.session_config import ARENA_TOOL_SETTINGS, own_values, read_entries

    names = [name for name in settings if name in ARENA_TOOL_SETTINGS]
    if not names:
        return []
    keys = [key for key, _ in included_recordings(project)]
    params = {param.name: param for param in ctx.command.params}
    lines = []
    for name, held in own_values(read_entries(project), keys, names).items():
        typed = _typed(params[name], settings[name])
        if len(held) == 1:
            (key, value), = held.items()
            lines.append(f"{typed} doesn't reach {key}, which keeps its own value ({_words(value)}). To give it this "
                         f"one too, run `moseq2 extract {typed} {key}`.")
        else:
            listed = [f"{key} ({_words(value)})" for key, value in held.items()]
            which = in_sentence(listed, below="the {n} recordings listed below")
            lines.append(with_list(f"{typed} doesn't reach {which}, which keep their own value. To give one this "
                                   f"value too, run `moseq2 extract {typed} RECORDING`.", listed))
    return lines


def _end(failed: dict) -> None:
    """Exit as a run with ``failed`` recordings ends: 3 when any failed with a bug (each traceback shown,
    then the bug line), 1 when every failure was an expected one; nothing when none failed."""
    if not failed:
        return
    bugs = {key: error for key, error in failed.items() if not isinstance(error, ExpectedError)}
    terminal = capture.terminal()
    for key, error in bugs.items():
        click.echo(f"\n{key}:", file=terminal)
        traceback.print_exception(type(error), error, error.__traceback__, file=terminal)
    if bugs:
        click.echo(BUG_LINE, file=terminal)
        raise click.exceptions.Exit(EXIT_BUG)
    raise click.exceptions.Exit(EXIT_EXPECTED)


@click.command("extract", short_help="Extract the recordings that need it: new ones, and ones whose settings changed.")
@click.argument("recordings", nargs=-1, type=click.Path(exists=True), metavar="[RECORDING]...")
@settings_flags(*_CLASSES, names=(*_ARENA, *_EXTRACTION, *_RECORDINGS, *_COMPUTING))
@click.option("--wait", is_flag=True, default=False,
              help="On a cluster, follow the jobs until every one has ended, saying as each starts and ends.")
@click.option("--stop", "stop_jobs", is_flag=True, default=False,
              help="Cancel the project's cluster jobs that are queued or running (the named recordings' only, "
                   "when any are named), instead of extracting.")
@common_options
@click.pass_context
def extract(ctx, recordings, wait, stop_jobs, quiet, debug, **_):
    """Extract the project's recordings: the mouse in every frame, centered and facing the same way.

    Run it in the project folder. Every included recording that is new, or whose settings or arena changed
    since it was extracted, is extracted; one named as RECORDING is extracted whatever its state. Settings
    typed as options are saved to the project first: arena settings typed with recordings named go to those
    recordings, everything else to the project's settings.

    On a cluster each recording is a job, and the command returns once the jobs are submitted. Run it again to
    see where they stand: a recording whose job is queued or running is left to it, and one whose job failed
    is submitted again.
    """
    from moseq2_extract import project as extraction

    settings = typed_settings(ctx, _CLASSES)

    def work(reporter):
        project = project_here("extract")
        if stop_jobs:
            keys = [session_key(project, recording) for recording in recordings] or None
            ids = extraction.stop(project, keys)
            reporter.status(cancelled_line(ids) if ids else NOTHING_TO_STOP)
            return extraction.ExtractRun(extracted=[], failed={}, up_to_date=[], jobs={})
        if not recordings:
            for line in not_reached_lines(ctx, project, settings):
                reporter.status(line)
        try:
            run = extraction.extract(project, recordings=list(recordings) or None, settings=settings,
                                     reporter=reporter)
        except KeyboardInterrupt:
            click.echo(STOPPED_LINE, file=capture.terminal())
            raise click.exceptions.Exit(EXIT_EXPECTED) from None
        if run.jobs:
            reporter.status(submitted_line(_job_ids(run), follow=not wait))
        if not wait:
            return run
        keys = sorted(set(run.jobs) | {key for key, job in extraction.cluster_runs(project).items() if job.live})
        if not keys:
            return run
        try:
            return extraction.follow(project, keys, reporter=reporter)
        except KeyboardInterrupt:
            click.echo(STOPPED_FOLLOWING, file=capture.terminal())
            raise click.exceptions.Exit(EXIT_EXPECTED) from None

    run = run_step(work, quiet=quiet, debug=debug)
    _end(run.failed)


W22_FIX = ("leave out --output-dir to write each recording's outputs into proc/ beside it, or extract one recording "
           "per command.")


def files_from(list_file: str | Path) -> list[str]:
    """The paths ``list_file`` names, one per line; a line starting with ``#`` (a comment) and a blank line are
    ignored, a ``#`` anywhere else is part of the path, and a relative path is relative to the list's folder. A
    path that does not exist stops it (``ExpectedError``, W23)."""
    list_file = Path(list_file)
    paths = []
    for number, line in enumerate(list_file.read_text().splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        path = Path(text) if Path(text).is_absolute() else list_file.parent / text
        if not path.exists():
            raise ExpectedError(f"{list_file} names {text} on line {number}, which does not exist.",
                                fix="correct or delete that line.")
        paths.append(str(path))
    return paths


@click.command("extract", short_help="Extract the recordings named, each into proc/ beside it.")
@click.argument("recordings", nargs=-1, type=click.Path(exists=True), metavar="[RECORDING]...")
@click.option("--files-from", "list_file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="A text file listing recordings to extract, one path per line; lines starting with # and blank "
                   "lines are ignored, and a relative path is relative to the file's folder.")
@click.option("--config-file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="A settings file in config.yaml's shape; its extract section and camera_type are the settings, "
                   "under any typed as options.")
@click.option("--output-dir", type=click.Path(), default=None,
              help="The folder for the outputs of the one recording named, relative to the recording's folder.")
@settings_flags(ExtractOptions, names=(*_SWITCHES, *_ARENA, *_STANDALONE_EXTRACTION))
@common_options
@click.pass_context
def standalone_extract(ctx, recordings, list_file, config_file, output_dir, quiet, debug, **_):
    """Extract each recording named, with one set of settings, into proc/ beside it.

    The settings are --config-file's, then the options typed. No project file is read or written.
    """
    from moseq2_extract import steps
    from moseq2_extract.helpers.extract import STANDALONE_AGAIN, extraction_summary, failure_lines

    typed = typed_settings(ctx, (ExtractOptions,))
    named = list(recordings)

    def work(reporter):
        if list_file:
            named.extend(files_from(list_file))
        if not named:
            raise click.UsageError("Name at least one recording, or a list of them with --files-from.", ctx=ctx)
        if output_dir is not None and len(named) > 1:
            raise ExpectedError(f"`--output-dir` names one recording's output folder, and {len(named)} recordings "
                                "were given.", fix=W22_FIX)
        config = read_settings(config_file, ExtractOptions, stage_classes=EXTRACT_STAGE) if config_file else {}
        opts = ExtractOptions.resolve(config=config, explicit=typed)
        failed = {}
        for recording in named:
            try:
                steps.extract(recording, output_dir, opts, reporter=reporter)
            except Exception as error:  # noqa: BLE001 -- recorded, and the rest are extracted
                for line in failure_lines(recording, error, recording):
                    reporter.status(line)
                failed[recording] = error
        reporter.status(extraction_summary(len(named), 0, list(failed.items()), again=STANDALONE_AGAIN))
        return failed

    _end(run_step(work, quiet=quiet, debug=debug))


def job_step(job_file) -> str:
    """The step a job settings file runs: its ``job:`` block's ``step`` (``extract``, ``train-pca``,
    ``scores-and-changepoints`` or ``fit-model``), ``extract`` when it names none."""
    try:
        data = read_yaml(str(job_file))
    except Exception:  # noqa: BLE001 -- the step reading it says what is wrong with the file
        return "extract"
    job = data.get("job") if isinstance(data, dict) else None
    return str(job.get("step") or "extract") if isinstance(job, dict) else "extract"


@click.command("run-job")
@click.argument("job_file", type=click.Path(exists=True, dir_okay=False))
@common_options
def run_job(job_file, quiet, debug):
    """Run the step a job's settings file names, as the job does: extract its recording, train PCA, compute the
    scores and changepoints, or fit the model and compute the syllables' results."""
    more = {}
    if job_step(job_file) == "fit-model":
        from moseq2_model import project as step
        from moseq2_viz.names import after_fit

        more = {"after": after_fit}
    elif job_step(job_file) in ("train-pca", "scores-and-changepoints"):
        from moseq2_pca import project as step
    else:
        from moseq2_extract import project as step

    run_step(lambda reporter: step.run_job(job_file, reporter=reporter, **more), quiet=quiet, debug=debug)


@click.command("convert-raw-to-avi", short_help="Compress a raw .dat recording into an .avi about 8 times smaller.")
@described_argument(
    "input-file", type=click.Path(exists=True, resolve_path=False),
    missing="the raw depth recording to compress, a depth.dat file, which in a project sits in its session's "
            "folder. Give its path, for example `moseq2 standalone convert-raw-to-avi session_1/depth.dat` from the "
            "project folder.")
@settings_flags(ConvertOptions, names=_AVI_ORDER)
@click.option("-o", "--output-file", type=click.Path(), default=None,
              help="The .avi to write (default: the recording's name with .avi, beside it).")
@common_options
@click.pass_context
def convert_raw_to_avi(ctx, input_file, output_file, quiet, debug, **_):
    """Compress a raw depth recording (.dat) into an .avi about 8 times smaller, checked frame by frame."""
    from moseq2_extract.helpers.wrappers import convert_raw_to_avi_wrapper

    opts = ConvertOptions.resolve(explicit=typed_settings(ctx, (ConvertOptions,)))
    run_step(lambda reporter: convert_raw_to_avi_wrapper(input_file, output_file, opts.chunk_size, opts.fps,
                                                         opts.delete, opts.threads, opts.mapping),
             quiet=quiet, debug=debug)


@click.command("copy-slice", short_help="Copy a range of frames of a recording into a new video file.")
@described_argument(
    "input-file", type=click.Path(exists=True, resolve_path=False),
    missing="the depth recording to copy a segment of: a .dat, .avi, .mkv or .tar.gz file, which in a project sits "
            "in its session's folder. Give its path, for example `moseq2 standalone copy-slice session_1/depth.avi` "
            "from the project folder.")
@settings_flags(CopySliceOptions, names=(*_AVI_ORDER, "copy_slice", "overwrite"))
@click.option("-o", "--output-file", type=click.Path(), default=None,
              help="The file to write (default: the recording's name with .avi, beside it).")
@common_options
@click.pass_context
def copy_slice(ctx, input_file, output_file, quiet, debug, **_):
    """Copy a range of frames of a depth recording into a new video file.

    When the file to write already exists, it is replaced with --overwrite; without it, the command asks on a
    terminal and stops otherwise.
    """
    from moseq2_extract.helpers.wrappers import copy_slice_wrapper

    opts = CopySliceOptions.resolve(explicit=typed_settings(ctx, (CopySliceOptions,)))

    def work(reporter):
        return decided(lambda replace_existing=True if opts.overwrite else None: copy_slice_wrapper(
            input_file, output_file, opts.copy_slice, opts.chunk_size, opts.fps, opts.delete, opts.threads,
            opts.mapping, replace_existing=replace_existing), command="standalone copy-slice", flag="--overwrite")

    run_step(work, quiet=quiet, debug=debug)


STEPS = (extract,)
STANDALONE = (standalone_extract, convert_raw_to_avi, copy_slice)
HIDDEN = (run_job,)
