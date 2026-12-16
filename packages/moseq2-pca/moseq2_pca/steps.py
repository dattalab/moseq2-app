"""The PCA steps on the files they are given: the file layer.

``train_pca``, ``apply_pca`` and ``compute_changepoints`` each take the
extractions to read as a list of ``.h5`` files, in the order to read them, the
files they read and write, the step's options object and the cores it may use
(``computing``, a ``moseq2_common.computing.ComputingOptions``; the step's default
class when None), and read no project file. Each runs on the computer that calls
it, its dask workers there too: in a project, a step set to run on a SLURM cluster
is submitted as one job that calls it on the job's node (``moseq2_pca.project``).
From a script, pass them directly, such as
``train_pca(["proc/results_00.h5"], "_pca/pca.h5", TrainPCAOptions(), computing=TrainPCAComputing(cores=4))``.
The order matters: the changepoints draw one random projection per extraction in
turn. In a project, ``moseq2_pca.project`` resolves the extractions (those
``moseq2-project.yaml`` lists, less ``exclude``, in the order they were
recorded), the settings and the run's record, and calls these; the ``moseq2``
commands and the notebook's PCA steps call it. ``moseq2 standalone train-pca``
and ``scores-and-changepoints`` call these on the files named.

Each step hands its work function (the ``*_wrapper`` in
``moseq2_pca.helpers.wrappers``) the extractions and the options as a dict, with
the dask cluster's settings (``moseq2_pca.options.dask_settings``) and the files
it reads: ``components_file`` (the trained components) and, for changepoints,
``scores_file`` (the PC scores they follow, among the record's inputs). Dask spills into the
output's folder unless ``dask_cache_path`` says otherwise. Each step runs inside
``moseq2_common.report.reporting(reporter)``: what it is doing and its progress
go to that reporter (the default reporter, on standard error, when None).

Each ``.h5`` a step writes holds the record of the run (``moseq2_common.records``)
as its ``/provenance`` attribute: the options, every extraction and file read,
the extractions it was given (the ``extractions`` note), and the arrays written.
Train PCA's figures (``<output>_components``, ``<output>_scree``) and the
changepoints' (``<output>_dist``) are written beside it as ``.png`` and ``.pdf``,
each with the same record beside it (``<figure>.yaml``). A step given a record
(``record=``, started by its caller) fills it in; without one, it starts its
own. The ``.h5``, its figures and their records are written under temporary
names and all renamed into place when the step completes
(``moseq2_common.records.atomic_outputs``), so a step stopped partway leaves the
previous output as it was.

When ``train_pca`` or ``apply_pca`` would write over an output that already
exists and its ``overwrite_pca_*`` option is off, the step decides nothing and
prints nothing: it raises ``moseq2_common.project.OverwriteNeeded`` before any
other check (``keep_existing``). Called again with ``replace_existing=True`` it
replaces the output; with ``replace_existing=False`` it keeps it and returns a
result naming no file.

Before any work, a step stops when it is given no extractions, on an extraction
or a components file that does not exist, is empty or cannot be read
(``moseq2_common.records.check_inputs``), and on an extraction whose frames and
timestamps disagree in number (``moseq2_pca.util.check_frame_counts``)
(``check_extractions``).

Every step reads each extraction's frames as extraction saved them, as float32,
with no filter and no height range. The components carry the setting they were
trained with (``TRAINED_SETTINGS``: whether they were trained on each frame's
Fourier transform), as their ``.h5``'s ``/settings`` attribute, and ``apply_pca``
takes each frame's transform when they were. Components an earlier version
trained on frames it cleaned first are refused, saying to train again
(``moseq2_pca.helpers.data.read_trained_settings``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from os.path import abspath
from pathlib import Path

import h5py

from moseq2_common.bookkeeping import SESSION_ADVICE
from moseq2_common.computing import ComputingOptions
from moseq2_common.project import OverwriteNeeded
from moseq2_common.records import (InputError, Record, atomic_outputs, check_inputs, record_text, start_record,
                                   write_h5_record)
from moseq2_common.report import Reporter, reporting
from moseq2_pca.helpers.data import TRAINED_SETTINGS
from moseq2_pca.helpers.wrappers import apply_pca_wrapper, compute_changepoints_wrapper, train_pca_wrapper
from moseq2_pca.options import (ApplyPCAOptions, ChangepointsOptions, ScoresComputing, TrainPCAComputing,
                                TrainPCAOptions, dask_settings)
from moseq2_pca.util import check_frame_counts, find_extractions

__all__ = ["CHANGEPOINTS_FIGURES", "COMPONENTS_ADVICE", "TRAINED_SETTINGS", "TRAIN_FIGURES", "ApplyPCAResult",
           "ChangepointsResult", "TrainPCAResult", "apply_pca", "check_extractions", "compute_changepoints",
           "extraction_inputs", "keep_existing", "train_pca"]

#: The figures train-pca writes beside the components, by the suffix added to their stem; each has its record
#: beside it as ``<stem><suffix>.yaml``.
TRAIN_FIGURES = ("_components", "_scree")
#: The figure the changepoints are written with, likewise.
CHANGEPOINTS_FIGURES = ("_dist",)


@dataclass(frozen=True)
class TrainPCAResult:
    #: The components file; None when training wrote none (an existing file was kept, or training stopped).
    components_file: Path | None


@dataclass(frozen=True)
class ApplyPCAResult:
    #: The scores file; None when an existing one was kept (overwrite declined).
    scores_file: Path | None


@dataclass(frozen=True)
class ChangepointsResult:
    #: The changepoints file; None when the computation wrote none.
    changepoints_file: Path | None


#: What to do about the components a step reads, when they are unusable (a session's: ``SESSION_ADVICE``).
COMPONENTS_ADVICE = "Pass the components file train-pca wrote as `components_file`."


def keep_existing(output: Path, overwrite: bool, replace_existing: bool | None, *, step: str, option: str) -> bool:
    """Whether a step keeps ``output`` rather than replace it.

    False (go on) when there is no file there, when ``overwrite`` (the step's ``option``) is set, or when
    ``replace_existing`` is True; True (keep it) when ``replace_existing`` is False. When the file exists and
    neither decides, raises ``OverwriteNeeded`` for ``step``.
    """
    if overwrite or not Path(output).exists():
        return False
    if replace_existing is None:
        raise OverwriteNeeded(output, step=step, option=option)
    return not replace_existing


def extraction_inputs(extractions: Sequence[str]) -> list[dict]:
    """The ``extractions`` as a record's inputs: each ``.h5`` with its session uuid."""
    h5s, dicts, _ = find_extractions(list(extractions))
    return [{"path": h5, "uuid": info["uuid"]} for h5, info in zip(h5s, dicts)]


def check_extractions(step: str, extractions: Sequence[str], *files: tuple[str, str]) -> None:
    """Stop ``step`` before its work when it was given no extractions, when one of ``extractions`` or one of
    ``files`` (each with what to do about it) is unusable, or when an extraction's frames and timestamps
    disagree in number."""
    if not extractions:
        raise InputError(
            f"{step.replace('-', '_')} was given no extractions to read. Pass the extraction .h5 files to read, "
            "in the order to read them."
        )
    check_inputs(step, {**{h5: SESSION_ADVICE for h5 in extractions}, **dict(files)})
    check_frame_counts(list(extractions))


def _settings(opts, computing, output: Path) -> dict:
    """What a wrapper runs with: ``opts``, the dask cluster ``computing`` gives, and Dask spilling into ``output``'s
    folder when no ``dask_cache_path`` is set."""
    settings = {**opts.as_dict(), **dask_settings(computing)}
    settings['dask_cache_path'] = settings.get('dask_cache_path') or str(output.parent)
    return settings


def _start(step, opts, extractions, *files):
    """The record of ``step`` run with no record given: its inputs ``files`` (those not None) and the
    ``extractions``, noting the extractions given."""
    record = start_record(step, opts, [*[f for f in files if f], *extraction_inputs(extractions)])
    record.note("extractions", [str(h5) for h5 in extractions])
    return record


def _figure_suffixes(figures: Sequence[str]) -> list[str]:
    """What each of ``figures`` adds to the output's stem: its ``.png``, ``.pdf`` and record (``.yaml``)."""
    return [f"{figure}{suffix}" for figure in figures for suffix in (".png", ".pdf", ".yaml")]


def _write(record, written: Path, figures: Sequence[str], work):
    """Run ``work(folder, name)``, which writes ``<folder>/<name>.h5`` and ``<folder>/<name><figure>.png`` and
    ``.pdf`` for each of ``figures`` beside ``written``, under temporary names; store ``record`` in the ``.h5``
    and beside each figure, and rename them all to ``written``'s name when complete (``atomic_outputs``).
    ``work`` returns whether it wrote the ``.h5``; when it did not, nothing is renamed. Returns ``written``, or
    None."""
    stem = written.with_suffix("")
    suffixes = _figure_suffixes(figures)
    written.parent.mkdir(parents=True, exist_ok=True)
    with atomic_outputs(stem, (".h5", *suffixes)) as temporary:
        complete = work(str(temporary.parent), temporary.name)
        partial = Path(f"{temporary}.h5")
        if not complete or not partial.is_file():
            for suffix in (".h5", *suffixes):
                Path(f"{temporary}{suffix}").unlink(missing_ok=True)
            return None
        drawn = [suffix for suffix in suffixes
                 if not suffix.endswith(".yaml") and Path(f"{temporary}{suffix}").is_file()]
        with h5py.File(partial, "a") as f:
            arrays = {}
            f.visititems(lambda name, node: arrays.setdefault(name, node)
                         if isinstance(node, h5py.Dataset) and not name.startswith("metadata") else None)
            finished = record.finish({**arrays, "files": [str(written), *[f"{stem}{suffix}" for suffix in drawn]]})
            write_h5_record(f, finished)
        for figure in figures:
            if Path(f"{temporary}{figure}.png").is_file():
                Path(f"{temporary}{figure}.yaml").write_text(record_text(finished))
    return written


def _computing(computing, default):
    return computing if computing is not None else default()


def train_pca(extractions: Sequence[str], output_file: str, opts: TrainPCAOptions, *,
              computing: ComputingOptions | None = None, record: Record | None = None,
              replace_existing: bool | None = None, reporter: Reporter | None = None) -> TrainPCAResult:
    """Train PCA on ``extractions``; write the components to ``output_file`` (an ``.h5``) and the figures beside it.

    ``computing`` gives the cores it may use (None: ``TrainPCAComputing()``, every core). When ``output_file``
    exists and ``opts.overwrite_pca_train`` is off, ``replace_existing`` decides (None: raise ``OverwriteNeeded``).
    ``record`` is the run's record, started by the caller; without one, the step starts its own.
    """
    with reporting(reporter):
        written = Path(abspath(output_file))
        if keep_existing(written, opts.overwrite_pca_train, replace_existing, step="train_pca",
                         option="overwrite_pca_train"):
            return TrainPCAResult(components_file=None)
        check_extractions("train-pca", extractions)
        if record is None:
            record = _start("train-pca", opts, extractions)
        h5s = [str(h5) for h5 in extractions]
        settings = {**_settings(opts, _computing(computing, TrainPCAComputing), written), 'overwrite_pca_train': True}
        components = _write(record, written, TRAIN_FIGURES, lambda folder, name: bool(
            train_pca_wrapper(h5s, settings, folder, name).get('pca_file')))
        return TrainPCAResult(components_file=components)


def apply_pca(extractions: Sequence[str], components_file: str, output_file: str, opts: ApplyPCAOptions, *,
              computing: ComputingOptions | None = None, record: Record | None = None,
              replace_existing: bool | None = None, components_advice: str = COMPONENTS_ADVICE,
              reporter: Reporter | None = None) -> ApplyPCAResult:
    """Compute the PC scores of ``extractions`` with the components in ``components_file``, from each frame as
    extraction saved it (or its Fourier transform, when the components were trained on that); write them to
    ``output_file``.

    ``computing`` gives the cores it may use (None: ``ScoresComputing()``, every core). ``components_advice`` is
    what the message for unusable components says to do. When the output exists and ``opts.overwrite_pca_apply`` is off,
    ``replace_existing`` decides (None: raise ``OverwriteNeeded``). ``record`` is the run's record, started by
    the caller; without one, the step starts its own.
    """
    with reporting(reporter):
        written = Path(abspath(output_file))
        if keep_existing(written, opts.overwrite_pca_apply, replace_existing, step="apply_pca",
                         option="overwrite_pca_apply"):
            return ApplyPCAResult(scores_file=None)
        check_extractions("apply-pca", extractions, (components_file, components_advice))
        if record is None:
            record = _start("apply-pca", opts, extractions, components_file)
        h5s = [str(h5) for h5 in extractions]
        settings = {**_settings(opts, _computing(computing, ScoresComputing), written),
                    'pca_file': str(components_file), 'overwrite_pca_apply': True}
        scores = _write(record, written, (), lambda folder, name: apply_pca_wrapper(h5s, settings, folder, name)[1])
        return ApplyPCAResult(scores_file=scores)


def compute_changepoints(extractions: Sequence[str], components_file: str, output_file: str,
                         opts: ChangepointsOptions, *, scores_file: str | None = None,
                         computing: ComputingOptions | None = None, record: Record | None = None,
                         components_advice: str = COMPONENTS_ADVICE,
                         reporter: Reporter | None = None) -> ChangepointsResult:
    """Compute the model-free changepoints of ``extractions``, from random projections of their frames; write them
    to ``output_file`` and their figure beside it. The components in ``components_file`` and the scores in
    ``scores_file``, which they follow, are among the record's inputs.

    ``computing`` gives the cores it may use (None: ``ScoresComputing()``, every core). ``components_advice`` is
    what the message for unusable components says to do. ``record`` is the run's record, started by the caller;
    without one, the step starts its own.
    """
    with reporting(reporter):
        written = Path(abspath(output_file))
        check_extractions("compute-changepoints", extractions, (components_file, components_advice))
        if record is None:
            record = _start("compute-changepoints", opts, extractions, components_file, scores_file)
        h5s = [str(h5) for h5 in extractions]
        settings = {**_settings(opts, _computing(computing, ScoresComputing), written),
                    'pca_file': str(components_file), 'pca_file_scores': str(scores_file) if scores_file else None}

        def work(folder, name):
            compute_changepoints_wrapper(h5s, settings, folder, name)
            return True

        changepoints = _write(record, written, CHANGEPOINTS_FIGURES, work)
        return ChangepointsResult(changepoints_file=changepoints)
