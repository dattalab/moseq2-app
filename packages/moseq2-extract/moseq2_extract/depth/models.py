"""The trained networks: where each file lives, its SHA-256, and the one way to load it.

``MODELS`` lists every file by key. The segmenter, the flip network and its calibration ship inside
the package (``weights/``). The cable refiner, 16 MB, is downloaded the first time the cabled track
needs it, from ``MODEL_URL``, into the user's cache directory (``cache_dir``), and kept there.

Every file is checked against its SHA-256 before it is used, so a damaged install or a half-finished
download stops with a message instead of running a network that isn't the one it should be. Each
download writes to a temporary name of its own and is moved into place once checked, so several
processes fetching the file at once (a project's cluster jobs, or the preview and Extract in one
notebook) each end with it.
``session`` loads a network into onnxruntime on the CPU, with the thread count the caller gives,
and checks its input and output against ``model_contract``; ``flip_calibration`` loads the flip
network's calibration and checks it the same way.

OpenCV and onnxruntime each start their own threads. ``limit_library_threads`` keeps OpenCV to one
while a recording runs, so onnxruntime has the cores the run was given.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from moseq2_common.errors import ExpectedError

from moseq2_extract.depth import model_contract

__all__ = ["MODELS", "MODEL_URL", "ModelDownloadError", "ModelFile", "ModelFileError", "cache_dir",
           "flip_calibration", "limit_library_threads", "model_fingerprints", "model_keys", "model_path", "session"]

#: Where a file not shipped in the package is downloaded from; ``{file}`` is its name.
MODEL_URL = "https://moseq-data.s3.amazonaws.com/extraction-models/{file}"
#: The files shipped in the package.
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
#: Where an issue about a model file is reported.
ISSUES = "https://github.com/dattalab/moseq2-app/issues"


@dataclass(frozen=True)
class ModelFile:
    """One file of trained weights or calibration."""

    key: str
    filename: str
    sha256: str
    size: int
    packaged: bool
    #: What the file is, as a message names it.
    what: str


MODELS = {model.key: model for model in (
    ModelFile("segmenter", "s2d_hybrid_121k_multiscale_3d.onnx",
              "b78cfc0c8651c3fd8ad69541f67186d18f4d35fa40d97161110786cdf0df00e8", 488466, True,
              "the segmenter"),
    ModelFile("flip", "stage3_flip_best.onnx",
              "a7ba19521e21b0463738e3be59ca0679bb2d95c9228092769b6e2577c19fcb68", 118151, True,
              "the head and tail network"),
    ModelFile("flip_calibration", "stage3_hmm_calibration.json",
              "248d96cf227b66cce66fb746419402c4a020a586c078b701d9eb3aa8c22e2e60", 2154, True,
              "the head and tail calibration"),
    ModelFile("cable_refiner", "tethered_a1_convnext_med_5f_local128.onnx",
              "b885f38b6b935a9a079d0457347da7c6f4bd0a8ad43cc615c73f8f335e848c48", 15969755, False,
              "the cable model"),
)}

def model_keys(tethered: bool) -> tuple[str, ...]:
    """The model files an extraction runs on (``MODELS``): the segmenter, the head and tail network and its
    calibration, and on the cabled track the cable model."""
    return ("segmenter", "flip", "flip_calibration", *(("cable_refiner",) if tethered else ()))


def model_fingerprints(tethered: bool) -> dict:
    """The SHA-256 of each model file an extraction runs on (``model_keys``), by key: the files ``model_path``
    checks before loading them."""
    return {key: MODELS[key].sha256 for key in model_keys(tethered)}


#: Which ``model_contract`` input each network key is checked against.
_KINDS = {"segmenter": "segmenter", "flip": "flip", "cable_refiner": "cable_refiner"}


class ModelFileError(ExpectedError):
    """A model file on disk is not the one this version of moseq2-extract was made with."""


class ModelDownloadError(ExpectedError):
    """A model file that is downloaded on first use could not be downloaded."""


def cache_dir() -> Path:
    """Where downloaded model files are kept: the user's cache directory, under ``moseq2/extraction-models``.

    ``%LOCALAPPDATA%`` on Windows, ``~/Library/Caches`` on macOS, and ``$XDG_CACHE_HOME`` (``~/.cache``
    when unset) elsewhere.
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "moseq2" / "extraction-models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@functools.lru_cache(maxsize=16)
def _checked(path: str, size: int, mtime_ns: int) -> str:
    """The file's SHA-256, worked out once for as long as the file is unchanged."""
    return _sha256(Path(path))


def _matches(model: ModelFile, path: Path) -> bool:
    stat = path.stat()
    return stat.st_size == model.size and _checked(str(path), stat.st_size, stat.st_mtime_ns) == model.sha256


def _reinstall_fix() -> str:
    return ("reinstall the package with `python -m pip install --force-reinstall moseq2-extract`, then run the "
            "extraction again.")


def model_path(key: str, *, download: bool = True) -> Path:
    """The checked path of model file ``key``, downloading it first when it is not shipped and not yet cached.

    Raises ``ModelFileError`` when a shipped file is missing or differs from its SHA-256, and
    ``ModelDownloadError`` when a download fails or arrives different. With ``download=False`` a file
    that is not cached raises ``ModelDownloadError`` without reaching the network.
    """
    model = MODELS[key]
    if model.packaged:
        path = WEIGHTS_DIR / model.filename
        if not path.is_file():
            raise ModelFileError(
                f"{model.what.capitalize()}, {model.filename}, is missing from the installed moseq2-extract "
                f"({WEIGHTS_DIR}).", fix=_reinstall_fix())
        if not _matches(model, path):
            raise ModelFileError(
                f"{model.what.capitalize()}, {path}, is not the file this version of moseq2-extract was made "
                f"with: its SHA-256 should be {model.sha256}.", fix=_reinstall_fix())
        return path

    path = cache_dir() / model.filename
    if path.is_file() and _matches(model, path):
        return path
    if not download:
        raise ModelDownloadError(f"{model.what.capitalize()}, {model.filename}, has not been downloaded to "
                                 f"{path.parent}.", title=f"Couldn't get {model.what}",
                                 fix=_download_fix(model))
    return _fetch(model, path)


def _download_fix(model: ModelFile) -> str:
    url = MODEL_URL.format(file=model.filename)
    return (f"check this computer's internet connection and run the extraction again. On a computer without "
            f"internet access, download {url} on one that has it and copy the file into {cache_dir()}.")


def _download(url: str, destination: Path) -> None:
    """Write the file at ``url`` to ``destination``."""
    with urllib.request.urlopen(url, timeout=60) as response, open(destination, "wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)


def _fetch(model: ModelFile, path: Path) -> Path:
    """Download ``model`` to a temporary name of this download's own beside ``path``, check it, and move it into
    place; when another download put the file in place meanwhile, keep that one. The temporary file is deleted
    however the download ends."""
    from moseq2_common.report import current

    url = MODEL_URL.format(file=model.filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    current().status(f"Downloading {model.what} ({model.size / 1e6:.0f} MB) to {path}")
    try:
        try:
            _download(url, partial)
            got = _sha256(partial)
        except Exception as error:  # noqa: BLE001 -- every failed download is the same problem to the person
            raise ModelDownloadError(
                f"{model.what.capitalize()} is downloaded the first time it is needed, and the download from {url} "
                f"didn't finish ({error}).", title=f"Couldn't get {model.what}", fix=_download_fix(model)) from error
        if got != model.sha256:
            raise ModelDownloadError(
                f"The file downloaded from {url} is not {model.what} this version of moseq2-extract was made with: "
                f"its SHA-256 is {got}, and {model.sha256} was expected.", title=f"Couldn't get {model.what}",
                fix=f"run the extraction again to download it afresh. If it fails the same way, report it at "
                    f"{ISSUES}.")
        if not (path.is_file() and _matches(model, path)):
            os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def session(key: str, threads: int, *, spinning: bool = False):
    """An onnxruntime session on the CPU for network ``key``, checked against ``model_contract``.

    ``threads`` is the run's cores for onnxruntime's own pool; it is always set, since onnxruntime
    left to choose sizes its pool by the whole machine. ``spinning`` keeps idle threads spinning
    between calls, which is faster when nothing else runs on those cores.
    """
    import onnxruntime as ort

    model = MODELS[key]
    path = model_path(key)
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "1" if spinning else "0")
    options.log_severity_level = 3
    loaded = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    try:
        model_contract.check_session(_KINDS[key], loaded.get_inputs(), loaded.get_outputs())
    except model_contract.ContractMismatch as mismatch:
        raise ModelFileError(f"{model.what.capitalize()}, {path}, is not the network extraction expects: "
                             f"{mismatch}.", fix=_reinstall_fix()) from None
    return loaded


def flip_calibration() -> dict:
    """The head and tail calibration, checked against ``model_contract`` and the flip network's SHA-256."""
    model = MODELS["flip_calibration"]
    path = model_path("flip_calibration")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    try:
        model_contract.check_flip_calibration(calibration, MODELS["flip"].sha256)
    except model_contract.ContractMismatch as mismatch:
        raise ModelFileError(f"{model.what.capitalize()}, {path}, does not match the head and tail network: "
                             f"{mismatch}.", fix=_reinstall_fix()) from None
    return calibration


@contextmanager
def limit_library_threads() -> Iterator[None]:
    """Run the body with OpenCV on one thread, and restore its thread count afterwards."""
    import cv2

    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)
