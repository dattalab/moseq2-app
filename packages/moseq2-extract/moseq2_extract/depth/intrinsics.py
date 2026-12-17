"""The depth camera's lens, and a check that the depths are millimeters.

``resolve`` gives a recording's ``Intrinsics``. An Azure Kinect ``.mkv`` stores its factory
calibration, which is read for the depth camera and the depth mode recorded: the narrow field of
view unbinned crops the 1024 by 1024 sensor at (192, 180), the binned modes halve it, and the wide
field of view unbinned is the whole sensor. An ``.mkv`` whose calibration is missing, cannot be read
or holds no depth camera for its frames raises ``CameraCalibrationError``. Any other recording takes
the nominal lens of the one camera that records its frame size (``KNOWN_CAMERAS``: the Kinect v2 and
the Azure Kinect's modes). Every other frame size raises ``CameraCalibrationError``, among them
those several cameras record with different lenses (``SHARED_SIZES``), whose lens the frame size
cannot tell: without the focal length no size or distance can be put in millimeters.

``check_depth_units`` raises ``DepthUnitsError`` when the median depth of the background samples is
outside ``DEPTH_RANGE_MM``, the range of a camera mounted over an arena: the recording is not in
millimeters, or is not depth.
"""

from __future__ import annotations

import json

import numpy as np

from moseq2_common.records import InputError

from moseq2_extract.depth.types import Intrinsics

__all__ = ["DEPTH_RANGE_MM", "KNOWN_CAMERAS", "SHARED_SIZES", "CameraCalibrationError", "DepthUnitsError",
           "check_depth_units", "from_calibration", "resolve"]

#: Nominal focal length in pixels (fx = fy) of each frame size ``(width, height)`` that one depth camera alone
#: records, with the camera's name as ``Intrinsics.source`` records it. The principal point is the image centre.
KNOWN_CAMERAS = {
    (512, 424): (365.5, "kinect_v2"),
    (640, 576): (504.5, "azure_nfov_unbinned"),
    (320, 288): (252.25, "azure_nfov_binned"),
    (1024, 1024): (504.5, "azure_wfov_unbinned"),
    (512, 512): (252.25, "azure_wfov_binned"),
}
#: Frame sizes several depth cameras record with lenses that differ, so the size does not tell the lens: the
#: cameras, as the calibration error names them.
SHARED_SIZES = {
    (640, 480): "the Kinect v1, the Orbbec Astra and Intel RealSense cameras",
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
    if recording.kind == "mkv":
        found = (from_calibration(recording.calibration, width, height, recording.depth_mode)
                 if recording.calibration else None)
        if found is not None:
            return found
        what = ("holds no calibration" if not recording.calibration else
                f"holds a calibration that could not be read for its {width}x{height} depth frames"
                + (f" ({recording.depth_mode})" if recording.depth_mode else ""))
        raise CameraCalibrationError(
            f"The Azure Kinect recording {recording.path} {what}, so the depth camera's lens cannot be known. Without "
            "the lens's focal length, sizes and distances cannot be measured in millimeters.",
            fix="use the .mkv exactly as the Azure Kinect recorder wrote it, which stores the camera's calibration "
                "inside. If this file was converted or edited by another program, extract the original instead.")
    if (width, height) in KNOWN_CAMERAS:
        focal, camera = KNOWN_CAMERAS[(width, height)]
        return Intrinsics(width, height, focal, focal, width / 2.0, height / 2.0, f"nominal:{camera}")
    if (width, height) in SHARED_SIZES:
        raise CameraCalibrationError(
            f"The depth frames of {recording.path} are {width}x{height} pixels, a size that "
            f"{SHARED_SIZES[(width, height)]} all record with lenses that differ by about 1.5 times, and the "
            "recording carries no calibration to tell which. A lens assumed wrongly would measure every area up to "
            "2.2 times too large or too small.",
            fix=f"open an issue at {ISSUES} naming the camera that recorded it, so MoSeq2 can learn to read its "
                "lens.")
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
