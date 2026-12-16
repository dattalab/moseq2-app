"""The depth camera's lens, and a check that the depths are millimeters.

``resolve`` gives a recording's ``Intrinsics``. An Azure Kinect ``.mkv`` stores its factory
calibration, which is read for the depth camera and the depth mode recorded: the narrow field of
view unbinned crops the 1024 by 1024 sensor at (192, 180), the binned modes halve it, and the wide
field of view unbinned is the whole sensor. Any other recording takes the nominal lens of the camera
its frame size belongs to (``KNOWN_CAMERAS``). A frame size that belongs to no known camera, with no
calibration in the file, raises ``CameraCalibrationError``: without the focal length no size or
distance can be put in millimeters.

``check_depth_units`` raises ``DepthUnitsError`` when the median depth of the background samples is
outside ``DEPTH_RANGE_MM``, the range of a camera mounted over an arena: the recording is not in
millimeters, or is not depth.
"""

from __future__ import annotations

import json

import numpy as np

from moseq2_common.records import InputError

from moseq2_extract.depth.types import Intrinsics

__all__ = ["DEPTH_RANGE_MM", "KNOWN_CAMERAS", "CameraCalibrationError", "DepthUnitsError", "check_depth_units",
           "from_calibration", "resolve"]

#: Nominal focal length in pixels (fx = fy) of each known depth camera, by frame size ``(width, height)``,
#: with the camera's name as ``Intrinsics.source`` records it. The principal point is the image centre.
KNOWN_CAMERAS = {
    (512, 424): (365.5, "kinect_v2"),
    (640, 576): (504.5, "azure_nfov_unbinned"),
    (320, 288): (252.25, "azure_nfov_binned"),
    (1024, 1024): (504.5, "azure_wfov_unbinned"),
    (512, 512): (252.25, "azure_wfov_binned"),
    (640, 480): (575.0, "depth_640x480"),
}
#: A camera over an arena sees its floor between these depths, in mm.
DEPTH_RANGE_MM = (300.0, 2500.0)
#: Where the NFOV modes' 640 by 576 image sits on the Azure Kinect's 1024 by 1024 sensor.
_NFOV_OFFSET = (192.0, 180.0)
ISSUES = "https://github.com/dattalab/moseq2-app/issues"


class CameraCalibrationError(InputError):
    """A recording whose camera's lens cannot be known."""


class DepthUnitsError(InputError):
    """A recording whose depths are not millimeters from a camera over an arena."""


def from_calibration(calibration: bytes, width: int, height: int, depth_mode: str = "") -> Intrinsics | None:
    """The depth camera's intrinsics from an Azure Kinect calibration file, or None when it has none that fit
    a ``width`` by ``height`` image in ``depth_mode``."""
    try:
        cameras = json.loads(bytes(calibration).decode("utf-8"))["CalibrationInformation"]["Cameras"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None
    mode = (depth_mode or "").upper()
    for camera in cameras:
        if camera.get("Purpose") != "CALIBRATION_CameraPurposeDepth":
            continue
        try:
            sensor_w, sensor_h = float(camera["SensorWidth"]), float(camera["SensorHeight"])
            cx_n, cy_n, fx_n, fy_n = (float(v) for v in camera["Intrinsics"]["ModelParameters"][:4])
        except (KeyError, TypeError, ValueError):
            return None
        cx, cy, fx, fy = cx_n * sensor_w, cy_n * sensor_h, fx_n * sensor_w, fy_n * sensor_h
        ox, oy = _NFOV_OFFSET
        if "NFOV_UNBINNED" in mode or (width, height) == (640, 576) and sensor_w == 1024:
            return Intrinsics(width, height, fx, fy, cx - ox, cy - oy, "calibration:nfov_unbinned")
        if "NFOV_2X2BINNED" in mode or (width, height) == (320, 288) and sensor_w == 1024:
            return Intrinsics(width, height, fx / 2, fy / 2, (cx - ox) / 2, (cy - oy) / 2, "calibration:nfov_binned")
        if "WFOV_2X2BINNED" in mode or (width, height) == (512, 512) and sensor_w == 1024:
            return Intrinsics(width, height, fx / 2, fy / 2, cx / 2, cy / 2, "calibration:wfov_binned")
        if (width, height) == (int(sensor_w), int(sensor_h)):
            return Intrinsics(width, height, fx, fy, cx, cy, "calibration:full_sensor")
    return None


def resolve(recording) -> Intrinsics:
    """The lens of an open ``reader.Recording``; see the module docstring."""
    width, height = recording.width, recording.height
    if recording.calibration:
        found = from_calibration(recording.calibration, width, height, recording.depth_mode)
        if found is not None:
            return found
    if (width, height) in KNOWN_CAMERAS:
        focal, camera = KNOWN_CAMERAS[(width, height)]
        return Intrinsics(width, height, focal, focal, width / 2.0, height / 2.0, f"nominal:{camera}")
    known = ", ".join(f"{w}x{h}" for w, h in KNOWN_CAMERAS)
    raise CameraCalibrationError(
        f"The depth frames of {recording.path} are {width}x{height} pixels, which matches no camera MoSeq2 knows "
        f"the lens of ({known}), and the recording carries no calibration to read it from. Without the lens's "
        f"focal length, sizes and distances cannot be measured in millimeters.",
        fix=f"if the recording came from an Azure Kinect, record with the Azure Kinect recorder, which stores the "
            f"calibration in the .mkv. For another camera, open an issue at {ISSUES} naming the camera and its "
            f"depth resolution so its lens can be added.")


def check_depth_units(recording, samples: np.ndarray) -> float:
    """The median depth of ``samples``' pixels that hold one, in mm; raises ``DepthUnitsError`` outside
    ``DEPTH_RANGE_MM`` or when no pixel holds a depth. ``recording`` is the recording as the message names it."""
    stack = np.asarray(samples)
    held = stack[:, ::4, ::4]
    held = held[held > 0]
    low, high = DEPTH_RANGE_MM
    if held.size == 0:
        raise DepthUnitsError(
            f"None of the {len(stack)} frames read from across {recording} holds a depth: every pixel is 0.",
            fix="check that the file is the recording's depth video rather than an infrared or color one, and that "
                "the camera was recording depth.")
    median = float(np.median(held))
    if not low <= median <= high:
        raise DepthUnitsError(
            f"The median depth in {recording} is {median:,.0f}, and a camera mounted over an arena sees its floor "
            f"between {low:,.0f} and {high:,.0f} mm away. The depths are not in millimeters, or the file is not a "
            f"depth recording of an arena.",
            fix="check that the file is the recording's depth video rather than an infrared or color one, and that "
                "whatever converted it kept depth in millimeters; then extract it again.")
    return median
