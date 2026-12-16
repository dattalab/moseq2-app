"""The unit every velocity is shown in.

Extraction's ``velocity_2d_mm`` and ``velocity_3d_mm`` are how far the
mouse's centroid moved since the previous frame, in millimetres: a
distance per frame, not per second. Nothing between extraction and the
analysis rescales them, so a label beside one of these numbers
has to say mm/frame. The one place the pipeline shows a speed per second
is the fingerprint, which multiplies by 30 and says so in its heading.

moseq2-app#215 is a histogram of these values read as mm/s: a mode near
1 and a tail to 20, which is about 30 mm/s at the mode.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import moseq2_app
import moseq2_extract
import moseq2_viz
from moseq2_extract.depth.output import SCALAR_DESCRIPTIONS

#: Every package whose text a user reads.
PACKAGES = (moseq2_app, moseq2_extract, moseq2_viz)

#: A unit per second written after a velocity or speed.
PER_SECOND = re.compile(r"(?i)(velocity|speed)[^\n'\"]{0,40}\b[cm]m ?/ ?s(ec)?\b")

#: The files allowed to call a velocity mm/s, with what makes it true.
#: The fingerprint multiplies the frames' velocity by 30 before binning,
#: and tests/analysis/test_08_fingerprint.py checks its ranges are the
#: per-frame percentiles times 30.
PER_SECOND_ALLOWED = {"fingerprint_classifier.py"}

#: Lines elsewhere allowed to, with what makes each true: the fingerprint's
#: speed panel (``moseq2_viz.steps.FINGERPRINT_PANELS``) labels the numbers
#: ``fingerprint_data`` takes from ``create_fingerprint_dataframe``, which
#: are the frames' velocity times 30; Name syllables' page (``moseq2_viz.names.Page``)
#: shows ``speed_mm_s``, which ``moseq2_viz.syllable_results`` computes as
#: ``velocity_2d_mm`` times the recording's frame rate.
PER_SECOND_LINES = {
    ("steps.py", '("velocity_2d_mm", "Speed", "Speed (mm/s)"),'),
    ("names.py", "#: usage the share of bouts (0 to 1), the median bout duration in seconds, the mean speed (mm/s) "
                 "and height (mm)"),
}


def test_velocity_is_the_centroid_displacement_between_consecutive_frames(moseq_df):
    """The number itself: millimetres moved since the previous frame.

    Recomputed from the centroid positions, session by session, the stored
    ``velocity_2d_mm`` is the distance between one frame's centroid and the
    next one's. No division by the time between them.

    The exception is the first frame of each block extraction processes at
    once (``chunk_size``, 3000 frames by default, which the bundle was
    extracted with): ``compute_scalars`` sees one block at a time, so that
    frame has no previous one and its velocity is 0.
    """
    chunk_size = 3000
    checked = 0
    for uuid, session in moseq_df.groupby("uuid", sort=False):
        dx = np.diff(session["centroid_x_mm"].to_numpy())
        dy = np.diff(session["centroid_y_mm"].to_numpy())
        displacement = np.hypot(dx, dy)
        stored = session["velocity_2d_mm"].to_numpy()[1:]
        block_start = session["frame index"].to_numpy()[1:] % chunk_size == 0
        compared = np.isfinite(displacement) & np.isfinite(stored) & ~block_start
        assert compared.sum() > 100, f"session {uuid} has {compared.sum()} frames to compare"
        np.testing.assert_allclose(stored[compared], displacement[compared], rtol=1e-4, atol=1e-4,
                                   err_msg=f"session {uuid}")
        assert (stored[block_start & np.isfinite(stored)] == 0).all(), f"session {uuid}"
        checked += 1
    assert checked > 0


def test_extraction_describes_velocity_per_frame():
    """The descriptions extraction stores beside each scalar."""
    attributes = SCALAR_DESCRIPTIONS
    for key in ("velocity_2d_mm", "velocity_3d_mm"):
        assert "(mm / frame)" in attributes[key], attributes[key]
    for key in ("velocity_2d_px", "velocity_3d_px"):
        assert "(pixels / frame)" in attributes[key], attributes[key]


def test_no_velocity_label_says_per_second_unless_it_rescales():
    """Every label that says mm/s or cm/s for a velocity is one that multiplies by a frame rate."""
    found = []
    for package in PACKAGES:
        for path in sorted(Path(package.__file__).parent.rglob("*.py")):
            if path.name in PER_SECOND_ALLOWED:
                continue
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if PER_SECOND.search(line) and (path.name, line.strip()) not in PER_SECOND_LINES:
                    found.append(f"{path}:{number}: {line.strip()}")
    assert found == []
