"""The camera's lens comes from an Azure Kinect's calibration or the known cameras, and nothing else.

A recording of a camera nobody knows, with no calibration, stops at the top of extraction naming the
recording and its frame size, as do a 640x480 recording (a size several cameras with different lenses
record), an ``.mkv`` whose calibration is missing or unreadable, and a recording whose depths are not
millimeters.
"""

from __future__ import annotations

import numpy as np
import pytest

from depth_scenes import Scene, azure_calibration, write_dat, write_mkv
from moseq2_extract.depth import intrinsics
from moseq2_extract.depth.intrinsics import CameraCalibrationError, DepthUnitsError
from moseq2_extract.depth.reader import Recording, open_recording

CAL = azure_calibration(fx_n=0.4929, fy_n=0.4930, cx_n=0.5162, cy_n=0.5007)


def test_the_nfov_unbinned_calibration_crops_the_sensor():
    found = intrinsics.from_calibration(CAL, 640, 576, "NFOV_UNBINNED")
    assert found.fx == pytest.approx(0.4929 * 1024) and found.fy == pytest.approx(0.4930 * 1024)
    assert found.cx == pytest.approx(0.5162 * 1024 - 192) and found.cy == pytest.approx(0.5007 * 1024 - 180)
    assert found.source == "calibration:nfov_unbinned"


def test_the_binned_modes_halve_the_lens():
    nfov = intrinsics.from_calibration(CAL, 320, 288, "NFOV_2X2BINNED")
    assert nfov.fx == pytest.approx(0.4929 * 512) and nfov.cx == pytest.approx((0.5162 * 1024 - 192) / 2)
    wfov = intrinsics.from_calibration(CAL, 512, 512, "WFOV_2X2BINNED")
    assert wfov.fx == pytest.approx(0.4929 * 512) and wfov.cx == pytest.approx(0.5162 * 512)
    assert wfov.source == "calibration:wfov_binned"


def test_the_wide_unbinned_mode_is_the_whole_sensor():
    found = intrinsics.from_calibration(CAL, 1024, 1024, "WFOV_UNBINNED")
    assert found.fx == pytest.approx(0.4929 * 1024) and found.source == "calibration:full_sensor"


def test_a_calibration_with_no_depth_camera_or_unreadable_gives_nothing():
    assert intrinsics.from_calibration(b"{}", 640, 576) is None
    assert intrinsics.from_calibration(b"not json", 640, 576) is None


@pytest.mark.parametrize("size, focal", [((512, 424), 365.5), ((640, 576), 504.5), ((320, 288), 252.25),
                                         ((1024, 1024), 504.5), ((512, 512), 252.25)])
def test_a_known_camera_without_calibration_takes_its_nominal_lens(size, focal, tmp_path):
    recording = Recording(path=tmp_path / "depth.dat", kind="dat", width=size[0], height=size[1])
    found = intrinsics.resolve(recording)
    assert (found.fx, found.fy, found.cx, found.cy) == (focal, focal, size[0] / 2, size[1] / 2)
    assert found.source.startswith("nominal:")


def test_an_mkv_takes_its_lens_from_its_calibration(tmp_path):
    frames = np.full((3, 576, 640), 600, np.uint16)
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, calibration=CAL))
    found = intrinsics.resolve(recording)
    assert found.source == "calibration:nfov_unbinned" and found.fx == pytest.approx(0.4929 * 1024)


def test_an_unknown_camera_without_calibration_stops_with_its_size(tmp_path):
    recording = Recording(path=tmp_path / "odd.dat", kind="dat", width=600, height=400)
    with pytest.raises(CameraCalibrationError) as raised:
        intrinsics.resolve(recording)
    message = raised.value.message
    assert str(tmp_path / "odd.dat") in message and "600x400" in message and "512x424" in message
    assert "github.com/dattalab/moseq2-app/issues" in raised.value.fix


def test_a_size_several_cameras_record_stops_naming_them(tmp_path):
    recording = Recording(path=tmp_path / "depth.avi", kind="avi", width=640, height=480)
    with pytest.raises(CameraCalibrationError) as raised:
        intrinsics.resolve(recording)
    message = raised.value.message
    assert str(tmp_path / "depth.avi") in message and "640x480" in message
    assert intrinsics.SHARED_SIZES[(640, 480)] in message and "no calibration" in message
    assert "github.com/dattalab/moseq2-app/issues" in raised.value.fix


@pytest.mark.parametrize("calibration, said", [(None, "holds no calibration"),
                                               (b"not json", "holds a calibration that could not be read for its "
                                                             "640x576 depth frames (NFOV_UNBINNED)")],
                         ids=["none", "unreadable"])
def test_an_mkv_without_a_calibration_it_can_read_stops(tmp_path, calibration, said):
    """640x576 is a known camera's size, but an ``.mkv`` is read only by its own calibration."""
    frames = np.full((3, 576, 640), 600, np.uint16)
    path = write_mkv(tmp_path / "rec.mkv", frames, calibration=calibration)
    with pytest.raises(CameraCalibrationError) as raised:
        intrinsics.resolve(open_recording(path))
    assert f"The Azure Kinect recording {path} {said}" in raised.value.message
    assert raised.value.fix.startswith("use the .mkv exactly as the Azure Kinect recorder wrote it")


def test_millimeters_pass_the_depth_units_check():
    samples = Scene().samples(n=5)
    assert 600 < intrinsics.check_depth_units("rec", samples) < 700


@pytest.mark.parametrize("scale, shown", [(10, "is 6,"), (0.001, "is 1,")])
def test_depths_in_other_units_stop_with_the_median_found(scale, shown):
    samples = (Scene(noise_sd=0).samples(n=5).astype(np.float64) * scale)
    samples = np.clip(samples, 0 if scale > 1 else 1, 65535).astype(np.uint16)
    with pytest.raises(DepthUnitsError) as raised:
        intrinsics.check_depth_units("/data/rec/depth.avi", samples)
    assert "/data/rec/depth.avi" in raised.value.message and shown in raised.value.message
    assert "300 and 2,500 mm" in raised.value.message


def test_frames_with_no_depth_at_all_stop_too():
    with pytest.raises(DepthUnitsError, match="holds a depth"):
        intrinsics.check_depth_units("rec", np.zeros((4, 10, 10), np.uint16))


def test_a_real_dat_reads_as_a_kinect(tmp_path):
    recording = open_recording(write_dat(tmp_path / "depth.dat", Scene().samples(n=2)))
    assert intrinsics.resolve(recording).source == "nominal:kinect_v2"
