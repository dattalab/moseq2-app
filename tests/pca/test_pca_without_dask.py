"""PCA reads the recordings one at a time and computes with numpy: no dask.

Training adds up the frames' covariance chunk by chunk and takes its exact
eigendecomposition, so its components and explained variance are exact PCA's,
whatever the chunk size. The scores are each chunk times the components, and the
changepoints project each chunk with the recording's random matrix, so both
equal the computation on the whole recording at once. Nothing in the six
packages imports dask, and none declares it.
"""

from __future__ import annotations

import re
import subprocess
import sys
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest

from moseq2_pca.pca import util as pca_util
from moseq2_pca.util import get_changepoints, get_rps

REPOSITORY = Path(__file__).resolve().parents[2]
PACKAGES = ("moseq2_common", "moseq2_extract", "moseq2_pca", "moseq2_model", "moseq2_viz", "moseq2_app")


def _extractions(folder: Path, lengths=(130, 75, 210), seed=0) -> list[str]:
    """Extractions of smooth random frames (a blob that moves and changes size), 20 x 20 pixels, 30 fps."""
    rng = np.random.default_rng(seed)
    files = []
    yy, xx = np.mgrid[:20, :20]
    for i, n in enumerate(lengths):
        centre = 10 + np.cumsum(rng.normal(0, 0.3, (n, 2)), axis=0).clip(-5, 5)
        size = 3 + np.abs(np.cumsum(rng.normal(0, 0.1, n))).clip(0, 3)
        frames = 80 * np.exp(-((yy - centre[:, :1, None]) ** 2 + (xx - centre[:, 1:, None]) ** 2)
                             / (2 * size[:, None, None] ** 2))
        frames = (frames + rng.normal(0, 2, frames.shape)).clip(0, 255).astype("uint8")
        path = folder / f"s{i}.h5"
        with h5py.File(path, "w") as f:
            f["frames"] = frames
            f["timestamps"] = np.arange(n) / 30 * 1000
            f["metadata/uuid"] = f"uuid-{i}"
        files.append(str(path))
    return files


def _all_rows(files, rows=None) -> np.ndarray:
    out = []
    for i, h5 in enumerate(files):
        with h5py.File(h5, "r") as f:
            x = f["frames"][()].astype("float32")
        if rows is not None and rows[i] is not None:
            x = x[rows[i]]
        out.append(x.reshape(len(x), -1))
    return np.concatenate(out)


def _exact(x: np.ndarray, rank: int):
    """PCA of the whole matrix at once, in float64: (components, explained variance, its ratio, mean)."""
    x = x.astype(np.float64)
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    variance = s ** 2 / (len(x) - 1)
    return vt[:rank], variance[:rank], variance[:rank] / variance.sum(), mean


@pytest.mark.parametrize("chunk_size", [7, 64, 10_000])
def test_training_is_exact_pca_whatever_the_chunk_size(tmp_path, chunk_size):
    files = _extractions(tmp_path)
    trained = pca_util.train_components(files, 8, chunk_size=chunk_size, cores=1)

    components, variance, ratio, mean = _exact(_all_rows(files), 8)
    np.testing.assert_allclose(trained["explained_variance"], variance, rtol=1e-5)
    np.testing.assert_allclose(trained["explained_variance_ratio"], ratio, rtol=1e-5)
    np.testing.assert_allclose(trained["mean"], mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(trained["singular_values"], np.sqrt(variance * (len(_all_rows(files)) - 1)),
                               rtol=1e-5)
    # the same directions; the sign of each is the one whose largest entry is positive
    np.testing.assert_allclose(np.abs(np.sum(trained["components"] * components, axis=1)), 1, atol=1e-5)
    largest = np.argmax(np.abs(trained["components"]), axis=1)
    assert (trained["components"][np.arange(8), largest] > 0).all()


def test_keeping_nearly_every_component_is_exact_pca_too(tmp_path):
    """With nearly as many components as pixels, the eigenvectors come from LAPACK instead of Lanczos."""
    files = _extractions(tmp_path)
    trained = pca_util.train_components(files, 399, chunk_size=100, cores=1)

    _, variance, ratio, _ = _exact(_all_rows(files), 399)
    np.testing.assert_allclose(trained["explained_variance"][:50], variance[:50], rtol=1e-5)
    np.testing.assert_allclose(trained["explained_variance_ratio"].sum(), ratio.sum(), rtol=1e-6)


def test_training_on_a_share_of_the_frames_is_exact_pca_of_those_frames(tmp_path):
    files = _extractions(tmp_path)
    np.random.seed(3)
    trained = pca_util.train_components(files, 5, train_on_subset=0.4, chunk_size=16, cores=1)
    np.random.seed(3)
    rows = [pca_util.training_rows(n, 0.4) for n in (130, 75, 210)]

    _, variance, ratio, mean = _exact(_all_rows(files, rows), 5)
    np.testing.assert_allclose(trained["explained_variance"], variance, rtol=1e-5)
    np.testing.assert_allclose(trained["explained_variance_ratio"], ratio, rtol=1e-5)
    np.testing.assert_allclose(trained["mean"], mean, rtol=1e-6, atol=1e-6)


def test_training_on_the_fourier_magnitudes_is_exact_pca_of_them(tmp_path):
    files = _extractions(tmp_path)
    trained = pca_util.train_components(files, 5, use_fft=True, chunk_size=50, cores=1)

    frames = _all_rows(files).reshape(-1, 20, 20)
    _, variance, _, mean = _exact(pca_util.fft_magnitude(frames).reshape(len(frames), -1), 5)
    np.testing.assert_allclose(trained["explained_variance"], variance, rtol=1e-4)
    np.testing.assert_allclose(trained["mean"], mean, rtol=1e-5, atol=1e-4)


def test_the_scores_are_each_frame_times_the_components(tmp_path):
    files = _extractions(tmp_path)
    components = np.random.default_rng(1).normal(size=(4, 400)).astype("float32")
    save = tmp_path / "scores"

    pca_util.compute_scores(components, files, files, False, str(save), chunk_size=33, cores=1)

    with h5py.File(f"{save}.h5", "r") as f:
        for i, h5 in enumerate(files):
            np.testing.assert_allclose(f[f"scores/uuid-{i}"][()], _all_rows([h5]) @ components.T, rtol=1e-5)


def test_the_changepoints_equal_those_of_the_whole_recording_given_the_same_random_matrix(tmp_path):
    files = _extractions(tmp_path, lengths=(300, 180))
    params = {"k": 6, "sigma": 3.5, "peak_height": 0.5, "peak_neighbors": 1}
    save = tmp_path / "changepoints"

    np.random.seed(5)
    pca_util.find_changepoints({**params, "rps": 40}, files, files, str(save), chunk_size=41, cores=1)

    np.random.seed(5)
    with h5py.File(f"{save}.h5", "r") as f:
        for i, h5 in enumerate(files):
            with h5py.File(h5, "r") as g:
                timestamps = g["timestamps"][()] / 1000
            # get_rps draws the recording's matrix as the chunked computation does, in turn
            cps, curve = get_changepoints(get_rps(_all_rows([h5]), rps=40), timestamps=timestamps, **params)
            np.testing.assert_allclose(f[f"cps_score/uuid-{i}"][()], curve, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(f[f"cps/uuid-{i}"][()], cps / 30, rtol=1e-6)


def test_the_reader_stops_when_the_caller_stops_early(tmp_path):
    from contextlib import closing

    files = _extractions(tmp_path)
    with closing(pca_util.read_chunks(files, chunk_size=10)) as chunks:
        first = next(chunks)
    assert first[0] == 0 and first[1] == 0 and len(first[2]) == 10
    assert not [t for t in threading.enumerate() if t.name == "moseq2-pca-reader"]


def test_every_module_imports_without_dask():
    """Every moseq2 module imports with dask and distributed made unimportable."""
    code = f"""
import importlib, pkgutil, sys
for name in ("dask", "distributed"):
    sys.modules[name] = None
failed = []
for package in {PACKAGES!r}:
    top = importlib.import_module(package)
    for info in pkgutil.walk_packages(top.__path__, package + "."):
        try:
            importlib.import_module(info.name)
        except ImportError as error:
            failed.append(f"{{info.name}}: {{error}}")
print("\\n".join(failed))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_no_package_declares_dask():
    for pyproject in [REPOSITORY / "pyproject.toml", *sorted((REPOSITORY / "packages").glob("*/pyproject.toml"))]:
        declared = re.findall(r'^\s*"(dask|distributed)\b', pyproject.read_text(), re.MULTILINE)
        assert declared == [], pyproject
