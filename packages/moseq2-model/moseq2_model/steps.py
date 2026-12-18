"""The model steps on files named: the file layer.

Each function here runs one step on the files it is given, with one options
object, and reads no ``config.yaml`` or ``moseq2-project.yaml``:
``moseq2 standalone fit-model``, ``apply-model`` and ``count-frames`` call
them, and so does the project layer
(``moseq2_model.project``) with the project's files and settings. From a
script::

    fit_model("_pca/pca_scores.h5", "models/model.p", FitOptions(), target_frames=12)

- ``fit_model`` fits the AR-HMM to the PC scores in a scores file (each
  recording's ``scores/<uuid>``), the recordings ``sessions`` names, in that
  order, or every one, in the order they were recorded (``recording_order``,
  from the acquisition metadata the scores file holds for each), as a project's
  fit takes them, and recordings that tie there by their scores; so the same
  scores and seed give the same model whatever uuids extraction gave the
  recordings. Each is in its group (``groups``).
  Kappa starts at the number of frames and, after every round, is multiplied by
  ``target_frames`` over the labels' median syllable length, so the syllables
  move toward that length; a ``kappa`` set in the options holds it there
  instead. It writes the model file and its record.
- ``apply_model`` labels the recordings of a scores file with a model fitted
  before, one recording at a time on the bar ``APPLY_BAR``, writing the labels
  with what Analysis reads of the model.
- ``count_frames`` counts the frames a fit would be fitted to.

What each step does is reported through ``moseq2_common.report``: a progress bar
of the fit's rounds and, every 25 rounds, how long syllables last. Each output
carries the record of its run (``moseq2_common.records``): a ``.p`` model's in a
``.yaml`` beside it (``model.p``: ``model.yaml``), an ``.h5``'s inside it; it
notes the kappa every round ran with and the median syllable length it gave
(``kappa_history``, ``median_history``), which the model file holds too. A model
file and its record are written under temporary names and renamed into place
together once the fit is done, so a fit that stops leaves the model from before
as it was. As it runs, a fit keeps a save of its state beside the model file
(``moseq2_model.train.saves``, ``model.p``: ``model.fit-save.p``); the same fit
run again (the same settings on the same scores) continues from it, and a
finished fit removes it once the model file is written.

Before any work, a step stops on a scores or model file that does not exist, is
empty or cannot be read (``moseq2_common.records.check_inputs``).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from moseq2_common.bookkeeping import DEFAULT_GROUP, recording_order
from moseq2_common.errors import ExpectedError, in_sentence
from moseq2_common.h5 import h5_to_dict
from moseq2_common.records import Record, atomic_outputs, check_inputs, start_record, write_record
from moseq2_common.report import Reporter, checkpoint, current, progress, reporting
from moseq2_common.syllables import RENUMBERED, SHARE, covering
from moseq2_model import stages
from moseq2_model.helpers.wrappers import fit_scores, label_scores, prepare_output_file
from moseq2_model.options import ApplyOptions, FitOptions
from moseq2_model.train.saves import save_path
from moseq2_model.util import count_frames as _count_frames
from moseq2_model.util import load_model, load_pcs, save_dict

__all__ = ["APPLY_BAR", "MODEL_ADVICE", "SCORES_ADVICE", "ApplyResult", "FitResult", "apply_model", "count_frames",
           "fit_model", "used_syllables"]

#: The bar ``apply_model`` counts the recordings it has labelled on.
APPLY_BAR = "Labelling recordings"


#: What to do about each kind of file a model step reads, when it is unusable.
SCORES_ADVICE = ("Compute the PC scores again (`moseq2 scores-and-changepoints`, or the notebook's Scores and "
                 "changepoints step), or give the scores file it wrote.")
MODEL_ADVICE = ("Fit the model again (`moseq2 fit-model`, or the notebook's Fit model step), or give the path of a "
                "model file that exists.")


@dataclass(frozen=True)
class FitResult:
    model_file: Path
    #: The kappa each round ran with.
    kappa_history: list
    #: The labels' median syllable length, in frames, after each round.
    median_history: list
    #: How many of the model's syllables make up 99% of the times syllables occur (``used_syllables``), and
    #: their median length in frames.
    syllables: int
    median_frames: float


@dataclass(frozen=True)
class ApplyResult:
    applied_file: Path


#: What to do about included recordings the scores file has no scores for: both ways on (Claude's draft, for John).
MISSING_SCORES_FIX = ("compute the scores again for every included recording (`moseq2 scores-and-changepoints`, or "
                      "the notebook's Scores and changepoints step), then fit again. To leave a recording out instead, "
                      "untick it in Setup's recording list (or `moseq2 setup --exclude`), then fit again.")


def _selected(data_dict, sessions, scores_file):
    """The scores of ``sessions`` (uuids), in that order; every recording's when None."""
    if sessions is None:
        return data_dict
    missing = [uuid for uuid in sessions if uuid not in data_dict]
    if missing:
        raise ExpectedError(
            f"{scores_file} has no scores for "
            f"{in_sentence(missing, below='the {n} recordings listed below, by their uuids')}, which the fit includes.",
            fix=MISSING_SCORES_FIX, items=missing)
    return OrderedDict((uuid, data_dict[uuid]) for uuid in sessions)


def _text(value):
    """A metadata value as metadata.json held it: text as ``str``, a number as a Python number."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _digest(scores) -> str:
    """A recording's scores, as a name for ordering it that its uuid can't change."""
    return hashlib.sha256(np.ascontiguousarray(scores).tobytes()).hexdigest()


def _in_recording_order(scores_file, data_dict) -> OrderedDict:
    """``data_dict``'s recordings in the order they were recorded (``recording_order``): by the acquisition
    metadata the scores file holds for each (``metadata/<uuid>``: its ``StartTime``, then its ``SessionName``),
    then by their scores (``_digest``), never by the uuids extraction drew at random. A scores file holding no
    metadata is ordered by the scores alone."""
    metadata: dict = {}
    if str(scores_file).endswith(".h5"):
        with contextlib.suppress(OSError), h5py.File(scores_file, "r") as f:
            for uuid in data_dict:
                if isinstance(f.get(f"metadata/{uuid}"), h5py.Group):
                    found = h5_to_dict(f, f"metadata/{uuid}")
                    metadata[uuid] = {name: _text(value) for name, value in found.items()}
    keys = {uuid: recording_order(metadata.get(uuid), _digest(scores)) for uuid, scores in data_dict.items()}
    return OrderedDict(sorted(data_dict.items(), key=lambda item: keys[item[0]]))


def _write(output_file, contents, record: Record) -> Path:
    """Write ``contents`` to ``output_file`` with ``record``, both under temporary names renamed into place."""
    output = Path(os.path.abspath(output_file))
    with atomic_outputs(output.with_suffix(""), (output.suffix, ".yaml")) as temporary:
        partial = Path(f"{temporary}{output.suffix}")
        save_dict(str(partial), contents)
        write_record(partial, record.finish({"files": [str(output)]}))
    return output


def used_syllables(labels, share: float = SHARE) -> int:
    """How many syllables, counted from 0, make up ``share`` of the times syllables occur in ``labels`` (in the
    model's numbering, the one that occurs most 0; labels below 0 are no syllable). With the default share this is
    the set every view shows (``moseq2_common.syllables.shown_syllables``), so Fit model and every later view name
    the same syllables."""
    return covering(labels, share)


#: What a standalone fit with separate transitions and one group says (file layer; Claude's draft).
ONE_GROUP = ("`separate_trans` is on, which fits each group its own transitions, and every recording to fit is in "
             "group {group}.")
ONE_GROUP_FIX = ("turn separate_trans off (`separate_trans: false` in the model section of the settings file), or "
                 "fit in a project, where `moseq2 assign-groups` gives the recordings their groups.")


def fit_model(scores_file: str | os.PathLike, output_file: str | os.PathLike, opts: FitOptions, *,
              target_frames: float | None, sessions: Sequence[str] | None = None,
              groups: Mapping[str, str] | None = None, record: Record | None = None,
              reporter: Reporter | None = None, fps: float = 30.0) -> FitResult:
    """Fit the AR-HMM to the PC scores in ``scores_file``; write the model to ``output_file`` (module docstring).

    ``sessions`` are the uuids of the recordings to fit, in that order; every recording in the file when None,
    in the order they were recorded (``_in_recording_order``). ``groups`` is each one's group (``default`` for one
    it does not name). ``target_frames`` is the median syllable
    length to aim for, in frames; it may be None only when ``opts.kappa`` holds kappa fixed. ``fps`` is the
    recordings' frame rate, for the seconds the status lines give. ``record`` is the run's record when the caller
    started it (the project layer, with the project's inputs); else one is started here.
    """
    with reporting(reporter):
        check_inputs("fit-model", {scores_file: SCORES_ADVICE})
        if target_frames is None and opts.kappa is None:
            raise ExpectedError("fit_model needs a syllable length to aim for, and neither target_frames nor a "
                                "kappa was given.",
                                fix="pass target_frames=, the median syllable length to aim for in frames, or set "
                                    "kappa in the options to hold it fixed.")
        prepare_output_file(output_file)
        current().status(stages.LOADING_SCORES)
        data_dict, _ = load_pcs(str(scores_file), var_name=opts.var_name, npcs=opts.npcs)
        data_dict = _selected(data_dict, sessions, scores_file) if sessions is not None else \
            _in_recording_order(scores_file, data_dict)
        groups = {uuid: str((groups or {}).get(uuid, DEFAULT_GROUP)) for uuid in data_dict}
        if opts.separate_trans and len(set(groups.values())) < 2:
            raise ExpectedError(ONE_GROUP.format(group=next(iter(groups.values()), DEFAULT_GROUP)), fix=ONE_GROUP_FIX)
        if record is None:
            record = start_record("fit-model", opts, [scores_file])
        save = save_path(output_file)
        contents = fit_scores(data_dict, groups, opts.as_dict(), target_frames=target_frames, fps=fps,
                              save_file=save)
        contents["pc_score_path"] = os.path.abspath(scores_file)
        record.note("target_frames", target_frames)
        record.note("fps", fps)
        record.note("kappa_history", contents["kappa_history"])
        record.note("median_history", contents["median_history"])
        model_file = _write(output_file, contents, record)
        save.unlink(missing_ok=True)
        return FitResult(model_file=model_file, kappa_history=contents["kappa_history"],
                         median_history=contents["median_history"], syllables=used_syllables(contents["labels"]),
                         median_frames=contents["median_history"][-1] if contents["median_history"] else float("nan"))


def _usable_model(model_file, model_data) -> None:
    """Stop when ``model_data``, read from ``model_file``, cannot label recordings (Claude's drafts)."""
    if not isinstance(model_data, Mapping):
        raise ExpectedError(f"{model_file} isn't a MoSeq2 model.", fix=MODEL_ADVICE)
    if model_data.get("whitening_parameters") is None:
        raise ExpectedError(
            f"{model_file} was fitted by an older MoSeq2, which didn't save what labelling new recordings needs "
            "(the model has no `whitening_parameters`).",
            fix="fit it again with this version (`moseq2 fit-model`, or `moseq2 standalone fit-model`).")
    if model_data.get("model") is None:
        raise ExpectedError(
            f"{model_file} holds no model to label recordings with: it was fitted with save_model off.",
            fix="fit it again with save_model on (the default).")


def apply_model(model_file: str | os.PathLike, scores_file: str | os.PathLike, output_file: str | os.PathLike,
                opts: ApplyOptions, *, sessions: Sequence[str] | None = None, groups: Mapping[str, str] | None = None,
                record: Record | None = None, reporter: Reporter | None = None) -> ApplyResult:
    """Label the recordings in ``scores_file`` with the model in ``model_file``; write the labels to ``output_file``.

    The output holds what Analysis reads of a model: ``labels``, ``keys`` (uuids), ``metadata`` (``uuids`` and
    ``groups``), and the model's ``model_parameters``, ``run_parameters``, ``model`` and
    ``whitening_parameters``, with the scores and model files it came from. ``sessions`` and ``groups`` are as
    ``fit_model``'s. The recordings are labelled one at a time, counted on the bar ``APPLY_BAR``; a stop the
    reporter asks for ends it between recordings, and nothing is written.
    """
    with reporting(reporter):
        check_inputs("apply-model", {model_file: MODEL_ADVICE, scores_file: SCORES_ADVICE})
        prepare_output_file(output_file)
        current().status(stages.LOADING_MODEL)
        model_data = load_model(str(model_file))
        _usable_model(model_file, model_data)
        data_dict, _ = load_pcs(str(scores_file), var_name=opts.var_name,
                                npcs=model_data["run_parameters"]["npcs"])
        data_dict = _selected(data_dict, sessions, scores_file)
        groups = {uuid: str((groups or {}).get(uuid, DEFAULT_GROUP)) for uuid in data_dict}
        if record is None:
            record = start_record("apply-model", opts, [model_file, scores_file])
        labels = OrderedDict()
        current().status(stages.COMPILING_LABELS)
        with progress(APPLY_BAR, len(data_dict), unit="recordings") as bar:
            for uuid, scores in data_dict.items():
                checkpoint()
                labels.update(label_scores(model_data, OrderedDict([(uuid, scores)]), {uuid: groups[uuid]}))
                bar.advance(1)
        contents = {
            "labels": list(labels.values()),
            "keys": list(labels),
            "metadata": {"uuids": list(labels), "groups": groups},
            "pc_score_path": os.path.abspath(scores_file),
            "pre_trained_model_path": os.path.abspath(model_file),
            **{key: model_data[key] for key in ("model_parameters", "run_parameters", "model",
                                                "whitening_parameters")},
            RENUMBERED: model_data.get(RENUMBERED),
        }
        return ApplyResult(applied_file=_write(output_file, contents, record))


def count_frames(scores_file: str | os.PathLike, var_name: str = "scores") -> int:
    """The number of frames in ``scores_file`` that have scores (every component a number): the frames a fit of
    every recording in it is fitted to."""
    check_inputs("count-frames", {scores_file: SCORES_ADVICE})
    data_dict, _ = load_pcs(str(scores_file), var_name=var_name, npcs=None)
    return _count_frames(data_dict)
