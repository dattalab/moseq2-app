"""A fit's save: its full state, written beside the model as it runs, so a fit that ends partway continues.

A fit ended by a kernel restart, running out of memory, a session's or a cluster job's time limit, or Stop
continues from its last save when it is run again with the same settings on the same scores
(``train_model``'s ``save``). The save holds everything the next round depends on: the jax-moseq model
(parameters, states, hyperparameters, and the random number generator's key, which jax-moseq keeps in the model as
``seed``), the round reached, the kappa the next round runs with, each round's kappa and median syllable length so
far, and what the fit ran with (its settings, and a digest of the scores it fits). A fit continued from a save
therefore ends with the model a fit run straight through gives.

The save is one pickle at ``save_path(model_file)``, replaced as a whole on each save (written under a temporary
name, then renamed), so a fit killed while saving leaves the previous save. The fit saves after the first round that
ends at least ``SAVE_EVERY`` seconds after its last save, after its last round, and when it stops (Stop, Ctrl-C, or
the scheduler's or system's signal to end); a finished fit's model file is written and then its save removed
(``moseq2_model.steps.fit_model``).
"""

from __future__ import annotations

import hashlib
import os
import pickle
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from moseq2_common import report
from moseq2_model.stages import CONTINUING

#: The seconds between a fit's saves, at least. A save of a fit the size of the walkthrough project's (20 recordings
#: of 36,000 frames, 100 states, robust) is 6 MB and takes about 0.07 s, against about 30 s a round there, so it saves
#: about every round for 0.2% of the time; a small fit, whose rounds take a fraction of a second, saves every 30 s.
SAVE_EVERY = 30.0

#: The save's format; a save of another format is not continued from.
FORMAT = 1

#: What a fit says when its save is of a fit with other settings, naming them (Claude's draft).
OTHER_SETTINGS = ("The fit saved at round {round} of {total} ran with other settings ({names}), so this fit starts "
                  "from round 0.")
#: What a fit says when its save is of a fit on other scores (Claude's draft).
OTHER_SCORES = ("The fit saved at round {round} of {total} ran on other PC scores (the recordings included, their "
                "groups or their scores have changed since), so this fit starts from round 0.")
#: What a fit says when its save can't be read (Claude's draft).
UNREADABLE = "The fit's save in {path} can't be read ({error}), so this fit starts from round 0."


def save_path(model_file: str | os.PathLike) -> Path:
    """Where the fit writing ``model_file`` keeps its save: beside it, ``model.p``'s as ``model.fit-save.p``."""
    model_file = Path(model_file)
    return model_file.with_name(f"{model_file.stem}.fit-save.p")


def scores_digest(data_dict: Mapping[str, np.ndarray], groups: Mapping[str, str] | None = None) -> str:
    """A digest of the scores a fit fits: each recording's uuid, group and scores, in the order they are fitted."""
    digest = hashlib.sha256()
    for key, scores in data_dict.items():
        array = np.ascontiguousarray(scores)
        digest.update(f"{key}\0{(groups or {}).get(key, '')}\0{array.dtype}\0{array.shape}\0".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _plain(value):
    """A setting as a comparable value: numpy values as Python ones, sequences as lists."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


@dataclass(frozen=True)
class Resumed:
    """Where a fit continues from: the rounds done, and each one's kappa and median syllable length."""

    rounds: int
    kappa_history: list
    median_history: list


class FitSave:
    """The save of one fit at ``path``: it ran with ``settings`` (a mapping of plain values) on the scores
    ``scores`` digests (``scores_digest``), for ``total`` rounds, saving at least ``every`` seconds apart
    (``SAVE_EVERY`` when None)."""

    def __init__(self, path: str | os.PathLike, settings: Mapping, scores: str, total: int, *,
                 every: float | None = None):
        self.path = Path(path)
        self.settings = _plain(dict(settings))
        self.scores = scores
        self.total = int(total)
        self.every = float(SAVE_EVERY if every is None else every)
        self._last = time.monotonic()
        self._saved_round = -1

    # ---- continuing
    def resume(self, model) -> Resumed | None:
        """Put ``model`` in the state the save holds and say so (``CONTINUING``), when the save is of this fit;
        else None, saying why when there is a save of another fit (``OTHER_SETTINGS``, ``OTHER_SCORES``,
        ``UNREADABLE``)."""
        if not self.path.is_file():
            return None
        try:
            with open(self.path, "rb") as handle:
                saved = pickle.load(handle)
            if not isinstance(saved, Mapping) or saved.get("format") != FORMAT:
                raise ValueError("it isn't a save this version of MoSeq2 writes")
        except Exception as error:  # noqa: BLE001 -- any save that can't be read is started over, and said so
            report.current().warning(UNREADABLE.format(path=self.path, error=error))
            return None
        rounds, total = int(saved["round"]), int(saved["total"])
        if saved["scores"] != self.scores:
            report.current().status(OTHER_SCORES.format(round=rounds, total=total))
            return None
        names = sorted(name for name in {*saved["settings"], *self.settings}
                       if saved["settings"].get(name) != self.settings.get(name))
        if names or total != self.total:
            names = names or ["num_iter"]
            report.current().status(OTHER_SETTINGS.format(round=rounds, total=total, names=", ".join(names)))
            return None
        model.restore_fit_state(saved["model"])
        model.set_kappa(saved["kappa"])
        self._saved_round = rounds
        self._last = time.monotonic()
        report.current().status(CONTINUING.format(round=rounds, total=total))
        return Resumed(rounds, list(saved["kappa_history"]), list(saved["median_history"]))

    # ---- saving
    def due(self, rounds: int) -> bool:
        """Whether the fit saves after round ``rounds``: its last round, or the first to end ``every`` seconds after
        the last save."""
        return rounds == self.total or time.monotonic() - self._last >= self.every

    def save(self, rounds: int, state: Mapping, kappa: float, kappa_history: Sequence,
             median_history: Sequence) -> None:
        """Replace the save with the fit's state after round ``rounds``: the jax-moseq model ``state`` (``JaxARHMM.model_dict``,
        whose arrays are written as numpy arrays), the ``kappa`` the next round runs with, and each round's kappa and median
        so far. Nothing is written when that round is already saved."""
        if rounds <= self._saved_round:
            return
        import jax

        state = jax.device_get(state)
        contents = {"format": FORMAT, "round": int(rounds), "total": self.total, "settings": self.settings,
                    "scores": self.scores, "kappa": float(kappa), "kappa_history": list(kappa_history[:rounds]),
                    "median_history": list(median_history[:rounds]), "model": state}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.partial")
        try:
            with open(temporary, "wb") as handle:
                pickle.dump(contents, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._saved_round = rounds
        self._last = time.monotonic()

    def remove(self) -> None:
        """Remove the save, once the fit's model is written."""
        self.path.unlink(missing_ok=True)
