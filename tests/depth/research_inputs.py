"""The background samples the research extraction read, so the parity tests give both sides the same input.

The research reader sampled a ``.dat`` at evenly spaced frame indices, as ``Recording.sample`` does, but a
video by seeking: to evenly spaced times over its first 99%, keeping the first keyframe at or after each,
which is how ``Recording.sample`` still samples a video that does not count its frames. ``Recording.sample``
reads a video that counts its frames at the evenly spaced indices instead, so the same frames sample the
same in any container; the parity tests compare the arithmetic downstream of the samples, so they hand our
code the frames the research code read.
"""

from __future__ import annotations

import numpy as np


def research_samples(recording, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """``(indices, frames)``: the background samples the research reader took from ``recording``."""
    if recording.kind in ("dat", "tar"):
        return recording.sample(n)
    indices, frames = recording._seek_samples(n)
    assert len(frames) >= 10, f"the research reader read {recording.path} in order, which this helper does not"
    return np.asarray(indices, dtype=np.int64), np.stack(frames)
