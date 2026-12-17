"""A changepoints file read back: when the animal switched movement, and how long it held each one.

Scores and changepoints (``moseq2_pca.steps.compute_changepoints``) writes, for
each recording, the moments the animal switched from one movement to the next:
``cps/<uuid>``, in seconds from the recording's first frame, with the
recording's frame rate as that dataset's ``fps`` attribute, and one frame rate
for the file as ``metadata/fps``. ``read_changepoints`` reads them
back; the time between consecutive changepoints (``Changepoints.durations``) is
how long the animal held a movement, and its median (``Changepoints.median``) is
the length the Scores and changepoints step shows, and the syllable length Fit
model aims for by default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import h5py
import numpy as np

__all__ = ["Changepoints", "read_changepoints"]


@dataclass(frozen=True)
class Changepoints:
    """A changepoints file's contents."""

    #: Each recording's changepoints, in seconds, by uuid.
    times: dict = field(default_factory=dict)
    #: Each recording's frame rate, by uuid, where the file records one.
    rates: dict = field(default_factory=dict)
    #: The frame rate the file records for all of them (``metadata/fps``), or None.
    shared_rate: float | None = None

    def rate_of(self, uuid: str) -> float | None:
        """The frame rate of recording ``uuid``: its own, else the file's; None when the file records neither."""
        return self.rates.get(uuid) or self.shared_rate

    def durations(self) -> np.ndarray:
        """How long the animal held each movement, in seconds: the time between consecutive changepoints of every
        recording, one recording after another."""
        if not self.times:
            return np.array([])
        return np.concatenate([np.diff(times) for times in self.times.values()])

    def median(self) -> float | None:
        """The median time between changepoints, in seconds; None when there are no two changepoints."""
        durations = self.durations()
        return float(np.median(durations)) if durations.size else None

    def frame_rate(self) -> float | None:
        """The recordings' frame rate: the median of their own, else the file's; None when it records none."""
        rates = [rate for rate in self.rates.values() if rate]
        if rates:
            return float(np.median(rates))
        return self.shared_rate


def read_changepoints(path: str | os.PathLike) -> Changepoints:
    """The changepoints file at ``path``. ``OSError`` for a file that cannot be read, ``KeyError`` for one that
    holds no changepoints."""
    with h5py.File(path, "r") as f:
        found = f["cps"]
        times = {uuid: found[uuid][()].reshape(-1).astype(float) for uuid in found}
        rates = {uuid: float(found[uuid].attrs.get("fps", 0)) or None for uuid in found}
        shared = float(f["metadata/fps"][()]) if "metadata/fps" in f else None
    return Changepoints(times=times, rates={uuid: rate for uuid, rate in rates.items() if rate},
                        shared_rate=shared or None)
