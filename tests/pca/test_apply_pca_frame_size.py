"""The scores stop when the sessions' frames are not the size the PCA was trained on.

Each trained component is one value per pixel of a frame, so a PCA trained on
80 x 80 extractions can only score 80 x 80 frames. Applied to frames of
another size (extractions an earlier version wrote at another crop size), the projection
fails deep in dask with a shape error that names no session. The check names
each session that does not match, with its file, UUID and frame size, and the
size the PCA expects.

The changepoints use only each session's own frames, never the components,
so they need no match.

Frames of one size can still be cut at different scales (a rat project's
4.5 mm pixel, a mouse project's 2.0 mm), and then the same pixel covers a
different part of the animal in each. Training, scoring and the changepoints
stop on sessions not all cut at one scale, naming each one's scale, UUID and
file; an extraction recording no scale (an earlier version's) counts as a
scale of its own.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import moseq2_pca.helpers.wrappers as wrappers
from moseq2_pca.helpers.data import write_trained_settings
from moseq2_pca.options import ApplyPCAOptions, ChangepointsOptions
from moseq2_pca.util import check_frame_shapes, check_pixel_sizes


class ReachedDask(Exception):
    """Raised in place of starting dask: the run got past every check."""


def make_sessions(root, shapes, pixel_sizes=None):
    """An extracted session per UUID, its frames of the shape given, and its scale in mm a pixel where
    ``pixel_sizes`` gives one, as an extraction records it."""
    paths = {}
    for uuid, shape in shapes.items():
        folder = root / uuid
        folder.mkdir(parents=True)
        h5 = folder / "results_00.h5"
        with h5py.File(h5, "w") as f:
            f["frames"] = np.zeros((5, *shape), dtype="uint8")
            f["timestamps"] = np.arange(5) * 33.3
        with h5py.File(folder / "results_00.h5", "a") as f:
            f["metadata/uuid"] = uuid
            if (pixel_sizes or {}).get(uuid) is not None:
                f.create_group("metadata/extraction/probe").attrs["pixel_size_mm"] = pixel_sizes[uuid]
        paths[uuid] = str(h5)
    return paths


def make_pca(folder, pixels):
    folder.mkdir(parents=True, exist_ok=True)
    pca_file = folder / "pca.h5"
    with h5py.File(pca_file, "w") as f:
        f["components"] = np.zeros((3, pixels), dtype="float32")
        f["mean"] = np.zeros(pixels, dtype="float32")
        write_trained_settings(f, {"use_fft": False})
    return str(pca_file)


def config(pca_file):
    """The scores' defaults, as the step passes them, with this PCA."""
    defaults = ApplyPCAOptions().as_dict()
    return {**defaults, "cluster_type": "local", "h5_path": "/frames", "pca_path": "/components",
            "pca_file": pca_file, "overwrite_pca_apply": True, "use_fft": False, "dask_cache_path": str(pca_file) + "_cache"}


@pytest.fixture
def no_dask(monkeypatch):
    def stop(*args, **kwargs):
        raise ReachedDask

    monkeypatch.setattr(wrappers, "initialize_dask", stop)
    monkeypatch.setattr(wrappers, "apply_pca_local", stop)


def test_sessions_of_another_size_stop_before_scoring(tmp_path, no_dask):
    """Every session is 64 x 64 and the PCA was trained on 80 x 80 frames."""
    paths = make_sessions(tmp_path / "input", {"uuid-a": (64, 64), "uuid-b": (64, 64)})
    pca_file = make_pca(tmp_path / "_pca", 80 * 80)
    with pytest.raises(ValueError) as e:
        wrappers.apply_pca_wrapper(str(tmp_path / "input"), config(pca_file),
                                   str(tmp_path / "_pca"), "pca_scores")
    message = str(e.value)
    for uuid, h5 in paths.items():
        assert uuid in message and h5 in message
    assert "64 x 64" in message
    assert "6400" in message and "80 x 80" in message
    assert pca_file in message
    assert "written by an earlier version" in message
    assert e.value.fix.startswith("extract every session again with this version (`moseq2 extract`, or the "
                                  "notebook's Extract step), then train PCA again")


def test_sessions_of_different_sizes_say_to_extract_again(tmp_path):
    """No setting of this version decides the frame size, so the fix names no setting: it says to extract the
    sessions again with this version."""
    paths = make_sessions(tmp_path / "input", {"uuid-a": (80, 80), "uuid-b": (64, 64)})
    with pytest.raises(ValueError) as e:
        check_frame_shapes(list(paths.values()), [{"uuid": uuid} for uuid in paths])
    assert "written by an earlier version" in str(e.value)
    assert e.value.fix == ("extract every session again with this version (`moseq2 extract`, or the notebook's "
                           "Extract step), then run PCA again.")
    assert "crop_size" not in str(e.value) and "crop_size" not in e.value.fix


def test_only_the_mismatching_sessions_are_listed(tmp_path, no_dask, monkeypatch):
    """With the across-sessions check out of the way, one odd session is the one named."""
    monkeypatch.setattr(wrappers, "check_frame_shapes", lambda *a, **k: None)
    paths = make_sessions(tmp_path / "input", {"uuid-ok": (80, 80), "uuid-odd": (90, 90)})
    pca_file = make_pca(tmp_path / "_pca", 80 * 80)
    with pytest.raises(ValueError) as e:
        wrappers.apply_pca_wrapper(str(tmp_path / "input"), config(pca_file),
                                   str(tmp_path / "_pca"), "pca_scores")
    message = str(e.value)
    assert "uuid-odd" in message and paths["uuid-odd"] in message and "90 x 90" in message
    assert "uuid-ok" not in message


def test_matching_sessions_go_on_to_scoring(tmp_path, no_dask):
    make_sessions(tmp_path / "input", {"uuid-a": (80, 80), "uuid-b": (80, 80)})
    pca_file = make_pca(tmp_path / "_pca", 80 * 80)
    with pytest.raises(ReachedDask):
        wrappers.apply_pca_wrapper(str(tmp_path / "input"), config(pca_file),
                                   str(tmp_path / "_pca"), "pca_scores")


def changepoints_config(pca_file, scores_file):
    """The changepoints' defaults, as the step passes them, with this PCA."""
    defaults = ChangepointsOptions().as_dict()
    return {**defaults, "cluster_type": "local", "h5_path": "/frames", "pca_path": "/components",
            "pca_file": pca_file, "pca_file_scores": scores_file,
            "dask_cache_path": str(pca_file) + "_cache"}


def test_changepoints_do_not_read_the_components(tmp_path, no_dask):
    """64 x 64 sessions and an 80 x 80 PCA: the changepoints come from random projections of the frames, never
    from the components, so the frame size is not checked against them."""
    make_sessions(tmp_path / "input", {"uuid-a": (64, 64), "uuid-b": (64, 64)})
    pca_file = make_pca(tmp_path / "_pca", 80 * 80)
    scores_file = tmp_path / "_pca" / "pca_scores.h5"
    with h5py.File(scores_file, "w"):
        pass
    cfg = changepoints_config(pca_file, str(scores_file))

    with pytest.raises(ReachedDask):
        wrappers.compute_changepoints_wrapper(str(tmp_path / "input"), cfg, str(tmp_path / "_pca"), "changepoints")


def test_sessions_cut_at_different_scales_stop_before_training(tmp_path):
    """Both sessions are 80 x 80, one cut at a mouse's 2 mm pixel and one at a rat's 4.5 mm."""
    paths = make_sessions(tmp_path / "input", {"uuid-mouse": (80, 80), "uuid-rat": (80, 80)},
                          {"uuid-mouse": 2.0, "uuid-rat": 4.5})

    with pytest.raises(ValueError) as e:
        wrappers.train_pca_wrapper(str(tmp_path / "input"), {"cluster_type": "local"}, str(tmp_path / "_pca"),
                                   "pca")

    assert e.value.message.startswith("The extracted sessions were not all cut at the same scale, so they cannot "
                                      "go into one PCA")
    assert list(e.value.items) == [f"2 mm    uuid-mouse  {paths['uuid-mouse']}",
                                   f"4.5 mm  uuid-rat  {paths['uuid-rat']}"]
    assert e.value.fix == ("extract every session again in this project (`moseq2 extract`, or the notebook's "
                           "Extract step), then run PCA again.")


@pytest.mark.parametrize("step", ["scores", "changepoints"])
def test_scoring_and_changepoints_stop_on_a_session_recording_no_scale(tmp_path, no_dask, step):
    """An extraction by an earlier version records no scale: it can't be told to match, so it counts as one of
    its own."""
    paths = make_sessions(tmp_path / "input", {"uuid-new": (80, 80), "uuid-old": (80, 80)}, {"uuid-new": 2.0})
    pca_file = make_pca(tmp_path / "_pca", 80 * 80)
    scores_file = tmp_path / "_pca" / "pca_scores.h5"
    with h5py.File(scores_file, "w"):
        pass

    with pytest.raises(ValueError) as e:
        if step == "scores":
            wrappers.apply_pca_wrapper(str(tmp_path / "input"), config(pca_file), str(tmp_path / "_pca"),
                                       "pca_scores")
        else:
            wrappers.compute_changepoints_wrapper(str(tmp_path / "input"),
                                                  changepoints_config(pca_file, str(scores_file)),
                                                  str(tmp_path / "_pca"), "changepoints")

    assert "not all cut at the same scale" in e.value.message
    assert list(e.value.items) == [f"2 mm          uuid-new  {paths['uuid-new']}",
                                   f"not recorded  uuid-old  {paths['uuid-old']}"]


def test_sessions_cut_at_one_scale_go_on(tmp_path):
    paths = make_sessions(tmp_path / "input", {"uuid-a": (80, 80), "uuid-b": (80, 80), "uuid-c": (80, 80)},
                          {"uuid-a": 4.5, "uuid-b": 4.5, "uuid-c": 4.5})
    check_pixel_sizes(list(paths.values()), [{"uuid": uuid} for uuid in paths])

    unrecorded = make_sessions(tmp_path / "older", {"uuid-d": (80, 80), "uuid-e": (80, 80)})
    check_pixel_sizes(list(unrecorded.values()), [{"uuid": uuid} for uuid in unrecorded])
