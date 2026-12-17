"""The networks ship checked against their SHA-256; the cable model downloads into the cache on first use.

A damaged install or a bad download stops with a message saying what to do, rather than running a
network that is not the one extraction was built on. Nothing here reaches the network: every
download is stubbed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from moseq2_extract.depth import model_contract, models
from moseq2_extract.depth.models import ModelDownloadError, ModelFileError

# The modernization project's copy of the cable model, standing in for the download server.
CABLE_SOURCE = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/scripts/"
                    "2026-12-16_cabled_cpu_opt/weights/R2_std_attn_mid_128_kd.onnx")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    folder = tmp_path / "cache"
    monkeypatch.setattr(models, "cache_dir", lambda: folder)
    return folder


@pytest.fixture
def fake_cable(monkeypatch, tmp_path):
    """A small file standing in for the cable model on the server."""
    served = tmp_path / "server" / "cable.onnx"
    served.parent.mkdir()
    served.write_bytes(b"pretend network " * 64)
    entry = replace(models.MODELS["cable_refiner"], sha256=hashlib.sha256(served.read_bytes()).hexdigest(),
                    size=served.stat().st_size)
    monkeypatch.setitem(models.MODELS, "cable_refiner", entry)
    return served


def _left_in(cache):
    """The files left in the cache, leaving out the placeholders an NFS client keeps for a file another
    process on the machine still had open when it was deleted."""
    return [p.name for p in cache.iterdir() if not p.name.startswith(".nfs")]


@pytest.mark.parametrize("key", [k for k, m in models.MODELS.items() if m.packaged])
def test_every_shipped_file_is_in_the_package_and_matches_its_sha(key):
    model = models.MODELS[key]
    path = models.model_path(key)
    assert path == models.WEIGHTS_DIR / model.filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == model.sha256 and path.stat().st_size == model.size


@pytest.mark.parametrize("key", ["segmenter", "flip"])
def test_each_shipped_network_loads_on_the_given_threads_and_meets_the_contract(key):
    session = models.session(key, threads=1)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert session.get_session_options().intra_op_num_threads == 1


def test_the_flip_calibration_matches_the_flip_network():
    calibration = models.flip_calibration()
    assert calibration["onnx_sha256"] == models.MODELS["flip"].sha256 and calibration["channels"] == "C5_arena"


def test_a_tampered_shipped_file_stops_with_a_reinstall(tmp_path, monkeypatch):
    shutil.copytree(models.WEIGHTS_DIR, tmp_path / "weights")
    flip = tmp_path / "weights" / models.MODELS["flip"].filename
    data = bytearray(flip.read_bytes())
    data[-1] ^= 1
    flip.write_bytes(bytes(data))
    monkeypatch.setattr(models, "WEIGHTS_DIR", tmp_path / "weights")
    with pytest.raises(ModelFileError) as raised:
        models.model_path("flip")
    assert str(flip) in raised.value.message and models.MODELS["flip"].sha256 in raised.value.message
    assert "python -m pip install --force-reinstall moseq2-extract" in raised.value.fix


def test_a_missing_shipped_file_names_the_install(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "WEIGHTS_DIR", tmp_path)
    with pytest.raises(ModelFileError, match="is missing from the installed moseq2-extract"):
        models.model_path("segmenter")


def test_the_cable_model_is_the_full_precision_distilled_network():
    model = models.MODELS["cable_refiner"]
    assert model.filename == "R2_std_attn_mid_128_kd.onnx" and not model.packaged
    assert model.size == 6_114_039
    assert model.sha256 == "71aee3d3412a44e539bf6c5dada0e946e9cebc90589a242dd6461e601b2be231"
    assert [m.key for m in models.MODELS.values() if m.filename.startswith("tethered_a1")] == []


@pytest.mark.skipif(not CABLE_SOURCE.is_file(), reason=f"the cable model is not at {CABLE_SOURCE}")
def test_the_cable_model_source_is_the_file_the_entry_names():
    model = models.MODELS["cable_refiner"]
    assert CABLE_SOURCE.stat().st_size == model.size
    assert hashlib.sha256(CABLE_SOURCE.read_bytes()).hexdigest() == model.sha256


def test_the_cable_model_downloads_once_into_the_cache(cache, fake_cable, monkeypatch):
    calls = []

    def download(url, destination):
        calls.append(url)
        shutil.copyfile(fake_cable, destination)

    monkeypatch.setattr(models, "_download", download)
    path = models.model_path("cable_refiner")
    assert path == cache / models.MODELS["cable_refiner"].filename and path.read_bytes() == fake_cable.read_bytes()
    assert calls == ["https://moseq-data.s3.amazonaws.com/extraction-models/R2_std_attn_mid_128_kd.onnx"]
    assert models.model_path("cable_refiner") == path and len(calls) == 1
    assert _left_in(cache) == [path.name]


def test_two_downloads_at_once_each_write_their_own_file_and_both_succeed(cache, fake_cable, monkeypatch):
    """The jobs of a cluster run that start together each download the model; neither moves the other's
    file away from under it."""
    import threading

    both_downloading = threading.Barrier(2, timeout=30)
    destinations = []

    def download(url, destination):
        destinations.append(Path(destination))
        both_downloading.wait()
        shutil.copyfile(fake_cable, destination)

    monkeypatch.setattr(models, "_download", download)
    got, failed = [], []

    def fetch():
        try:
            got.append(models.model_path("cable_refiner"))
        except Exception as error:  # noqa: BLE001 -- the test reports whatever either thread raised
            failed.append(error)

    threads = [threading.Thread(target=fetch) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    path = cache / models.MODELS["cable_refiner"].filename
    assert failed == [] and got == [path, path] and len(set(destinations)) == 2
    assert path.read_bytes() == fake_cable.read_bytes() and _left_in(cache) == [path.name]


def test_a_download_that_writes_nothing_says_it_did_not_finish(cache, fake_cable, monkeypatch):
    monkeypatch.setattr(models, "_download", lambda url, destination: None)
    with pytest.raises(ModelDownloadError, match="didn't finish"):
        models.model_path("cable_refiner")
    assert _left_in(cache) == []


def test_a_download_that_arrives_different_leaves_nothing_behind(cache, fake_cable, monkeypatch):
    monkeypatch.setattr(models, "_download", lambda url, destination: Path(destination).write_bytes(b"truncated"))
    with pytest.raises(ModelDownloadError) as raised:
        models.model_path("cable_refiner")
    assert raised.value.title == "Couldn't get the cable model" and "SHA-256" in raised.value.message
    assert _left_in(cache) == []


def test_a_failed_download_says_how_to_get_the_file_by_hand(cache, fake_cable, monkeypatch):
    def offline(url, destination):
        Path(destination).write_bytes(b"part")
        raise OSError("Network is unreachable")

    monkeypatch.setattr(models, "_download", offline)
    with pytest.raises(ModelDownloadError) as raised:
        models.model_path("cable_refiner")
    assert "Network is unreachable" in raised.value.message
    assert "extraction-models/R2_std_attn_mid_128_kd.onnx" in raised.value.fix
    assert str(cache) in raised.value.fix
    assert _left_in(cache) == []


def test_without_download_an_uncached_file_does_not_reach_the_network(cache, monkeypatch):
    monkeypatch.setattr(models, "_download", lambda *a: pytest.fail("reached the network"))
    with pytest.raises(ModelDownloadError, match="has not been downloaded"):
        models.model_path("cable_refiner", download=False)


@pytest.mark.skipif(not CABLE_SOURCE.is_file(), reason=f"the cable model is not at {CABLE_SOURCE}")
def test_the_real_cable_model_meets_the_contract_after_download(cache, monkeypatch):
    monkeypatch.setattr(models, "_download", lambda url, destination: shutil.copyfile(CABLE_SOURCE, destination))
    session = models.session("cable_refiner", threads=1)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert list(session.get_inputs()[0].shape[1:]) == [11, 128, 128]
    assert list(session.get_outputs()[0].shape[1:]) == [3, 128, 128]
    assert len(session.get_inputs()) == 1 and len(session.get_outputs()) == 1


def _io(*shape):
    return SimpleNamespace(shape=list(shape))


@pytest.mark.parametrize("kind, inputs, outputs", [
    ("segmenter", [_io("batch", 3, "h", "w")], [_io("batch", 1, "h", "w")]),
    ("flip", [_io("batch", 5, 48, 48)], [_io("batch")]),
    ("cable_refiner", [_io("batch", 11, 128, 128)], [_io("batch", 3, 128, 128)]),
])
def test_the_contract_accepts_each_trained_shape(kind, inputs, outputs):
    model_contract.check_session(kind, inputs, outputs)


@pytest.mark.parametrize("kind, inputs, outputs, says", [
    ("segmenter", [_io("batch", 4, "h", "w")], [_io("batch", 1, "h", "w")], "input has shape"),
    ("flip", [_io("batch", 5, 64, 64)], [_io("batch")], "input has shape"),
    ("flip", [_io("batch", 5, 48, 48)], [_io("batch", 2)], "output has shape"),
    ("cable_refiner", [_io("batch", 11, 128, 128)], [_io("batch", 2, 128, 128)], "output has shape"),
    ("segmenter", [_io("b", 3, "h", "w"), _io("b", 1)], [_io("b", 1, "h", "w")], "2 inputs"),
])
def test_the_contract_names_a_network_that_differs(kind, inputs, outputs, says):
    with pytest.raises(model_contract.ContractMismatch, match=says):
        model_contract.check_session(kind, inputs, outputs)


def test_a_calibration_for_another_flip_network_is_refused():
    calibration = json.loads((models.WEIGHTS_DIR / "stage3_hmm_calibration.json").read_text())
    model_contract.check_flip_calibration(calibration, models.MODELS["flip"].sha256)
    with pytest.raises(model_contract.ContractMismatch, match="installed has"):
        model_contract.check_flip_calibration(calibration, "0" * 64)
    with pytest.raises(model_contract.ContractMismatch, match="'out_size' is 64"):
        model_contract.check_flip_calibration({**calibration, "out_size": 64}, models.MODELS["flip"].sha256)


def test_library_threads_are_limited_and_restored():
    import cv2

    before = cv2.getNumThreads()
    with models.limit_library_threads():
        assert cv2.getNumThreads() == 1
    assert cv2.getNumThreads() == before


def test_the_cache_follows_the_platform(monkeypatch, tmp_path):
    monkeypatch.setattr(models.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert models.cache_dir() == tmp_path / "moseq2" / "extraction-models"
    monkeypatch.setattr(models.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert models.cache_dir() == tmp_path / "local" / "moseq2" / "extraction-models"
