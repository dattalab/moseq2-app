"""What moseq2-app's wheel ships beside its Python: the step GUIs' scripts and styles, and the Jupyter config that
enables the save hook.

The wheel is built from the checkout with pdm-backend, the backend a release is built with, which the ``tests``
extra installs so these tests always run.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> zipfile.ZipFile:
    """moseq2-app's wheel, built once from the checkout."""
    folder = tmp_path_factory.mktemp("wheel")
    built = subprocess.run([sys.executable, "-c", f"from pdm.backend import build_wheel; "
                                                  f"print(build_wheel({str(folder)!r}))"],
                           cwd=ROOT, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return zipfile.ZipFile(folder / built.stdout.strip().splitlines()[-1])


def test_the_wheel_ships_the_gui_files(wheel):
    shipped = set(wheel.namelist())
    static = sorted(p.name for p in (ROOT / "moseq2_app" / "notebook" / "static").iterdir())
    assert static
    for name in static:
        assert f"moseq2_app/notebook/static/{name}" in shipped


def test_the_wheel_enables_the_saved_notebook_extension_in_jupyter(wheel):
    """The config that enables ``moseq2_app.notebook._saving`` is one of the wheel's data files, which an install
    puts in the environment's ``etc/jupyter/jupyter_server_config.d``, where every Jupyter server started from the
    environment reads it."""
    config = [name for name in wheel.namelist() if name.endswith(".data/data/etc/jupyter/jupyter_server_config.d/"
                                                                  "moseq2_app.json")]
    assert len(config) == 1 and config[0].startswith("moseq2_app-"), wheel.namelist()
    assert b'"moseq2_app.notebook._saving": true' in wheel.read(config[0])
