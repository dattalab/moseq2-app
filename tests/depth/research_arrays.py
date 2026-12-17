"""The OpenCV version the parity tests' research arrays were made under, and whether this run has it.

Each research array file holds, as ``opencv_version``, the ``cv2.__version__`` of the interpreter that made it.
OpenCV's linear warp of float32 heights rounds differently from one version to the next (between 5.0 and 5.1, up
to 1e-3 in about an eighth of a rotated 80 by 80 crop's values), and every height put on the segmenter's grid and
every crop passes through it. So arrays made under one version are compared bit for bit only under that version:
under another, each comparison skips (``mismatch`` is the reason), and each parity module's test of the version
fails with the same words and what to do.
"""

from __future__ import annotations

import cv2

#: How to make the arrays again under the OpenCV of this run.
REMAKE = ("make the arrays again under this OpenCV, running {script} in the modernization project through "
          "scripts/2026-12-16_extraction_integration/endrun_checks/reference_here.py with this interpreter; add "
          "the version to them with scripts/2026-12-16_extraction_integration/v5-fix-extract-steps/"
          "stamp_opencv_references.py; and point the test module's REFERENCE at the new folder.")


def made_under(saved) -> str | None:
    """The OpenCV version ``saved`` (an ``np.load`` result, or a dict of its arrays) says it was made under; None
    when it says none."""
    names = saved.files if hasattr(saved, "files") else saved
    return str(saved["opencv_version"]) if "opencv_version" in names else None


def mismatch(saved, path) -> str | None:
    """Why the arrays ``saved`` (read from ``path``) can't be compared under this run's OpenCV; None when they were
    made under it."""
    made = made_under(saved)
    if made == cv2.__version__:
        return None
    return (f"The research arrays {path} were made under OpenCV {made or '(not recorded)'}, and this run has OpenCV "
            f"{cv2.__version__}, whose linear warp rounds float32 heights differently, so they can't be compared "
            "bit for bit.")
