"""Nothing in the six packages imports torch: the networks run on onnxruntime.

In a fresh Python process, every module of the six packages is imported, then a
few frames of ``extract_projects.walking_recording`` are extracted with the
networks that run for real (``moseq2_extract.depth.run.extract``), and neither
step may bring ``torch``, or any module under it, into ``sys.modules``. The
untethered track always runs; the cabled track runs when the cable model is in
this computer's model cache (``moseq2_extract.depth.models.model_path`` without
a download), and is skipped, saying so, when it is not, since the test never
reaches the network.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from extract_projects import walking_recording

#: The frames each track extracts.
N_FRAMES = 30

#: Imports every module of the six packages, extracts the recording on the tracks asked for, and prints the torch
#: modules in ``sys.modules`` after the imports and after each extraction, with how many modules it imported.
CHILD = r'''
import importlib, json, pkgutil, sys
from pathlib import Path

def torch_modules():
    return sorted(name for name in sys.modules if name == "torch" or name.startswith("torch."))

imported = 0
for name in ("moseq2_common", "moseq2_extract", "moseq2_pca", "moseq2_model", "moseq2_viz", "moseq2_app"):
    package = importlib.import_module(name)
    imported += 1
    for found in pkgutil.walk_packages(package.__path__, prefix=f"{name}."):
        importlib.import_module(found.name)
        imported += 1
seen = {"modules": imported, "after imports": torch_modules()}

from moseq2_extract.depth import run
from moseq2_extract.options import ExtractOptions

recording, folder, n_frames, tracks = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4])
for tethered in tracks:
    track = "cabled" if tethered else "untethered"
    run.extract(recording, folder / track, ExtractOptions(tethered=tethered, num_frames=n_frames, threads=2),
                uuid="without-torch")
    seen[f"after the {track} track"] = torch_modules()
print(json.dumps(seen))
'''


def _cable_model_cached() -> bool:
    from moseq2_extract.depth.models import ModelDownloadError, model_path

    try:
        model_path("cable_refiner", download=False)
    except ModelDownloadError:
        return False
    return True


def _run_without_torch(tmp_path, tracks):
    recording = walking_recording(tmp_path / "session", "avi", N_FRAMES)
    done = subprocess.run([sys.executable, "-c", CHILD, str(recording), str(tmp_path / "out"), str(N_FRAMES),
                           json.dumps(tracks)], capture_output=True, text=True, timeout=540)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_packages_and_the_untethered_track_never_import_torch(tmp_path):
    seen = _run_without_torch(tmp_path, [False])

    assert seen.pop("modules") > 100
    assert seen == {"after imports": [], "after the untethered track": []}


def test_the_cabled_track_never_imports_torch(tmp_path):
    if not _cable_model_cached():
        pytest.skip("the cable model is not in this computer's model cache, and this test does not download it; "
                    "extract one recording on the cabled track once to fetch it")
    seen = _run_without_torch(tmp_path, [True])

    assert seen.pop("modules") > 100
    assert seen == {"after imports": [], "after the cabled track": []}
