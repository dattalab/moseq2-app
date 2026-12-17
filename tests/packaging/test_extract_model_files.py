"""The extraction's networks ship in moseq2-extract's wheel, and the cable model does not.

The wheel is built from the checkout with pdm-backend, the backend a release is built with, which the ``tests``
extra installs so this test always runs.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

EXTRACT = Path(__file__).resolve().parents[2] / "packages" / "moseq2-extract"


def test_the_wheel_ships_the_shipped_networks_and_not_the_downloaded_one(tmp_path):
    from moseq2_extract.depth.models import MODELS

    built = subprocess.run([sys.executable, "-c", f"from pdm.backend import build_wheel; "
                                                  f"print(build_wheel({str(tmp_path)!r}))"],
                           cwd=EXTRACT, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    wheel = zipfile.ZipFile(tmp_path / built.stdout.strip().splitlines()[-1])
    shipped = {info.filename: info.file_size for info in wheel.infolist()}
    for model in MODELS.values():
        name = f"moseq2_extract/depth/weights/{model.filename}"
        if model.packaged:
            assert shipped.get(name) == model.size, name
        else:
            assert name not in shipped
