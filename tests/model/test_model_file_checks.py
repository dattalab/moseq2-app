"""What fitting and labelling say about an output path they cannot write.

Before anything is loaded or fitted, ``moseq2_model.steps.fit_model`` and
``apply_model`` check that the output file's extension is one ``save_dict``
can write (``.p``, ``.pkl``, ``.z``, ``.mat``, ``.h5``) and that its folder is
writable (``moseq2_model.helpers.wrappers.prepare_output_file``). Both stop
with an error naming the path, what was found and what to do, and both hold
under ``python -O``, which strips ``assert`` statements.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from model_projects import write_scores

#: The extensions a model file may end in, listed last in the error, one per line (walkthrough note N11).
ACCEPTED = "one of the 5 extensions listed below. Run again with a path that ends in one of them, for example " \
    "model.p.\n  .p\n  .pkl\n  .z\n  .mat\n  .h5"


@pytest.fixture
def scores(tmp_path):
    return write_scores(tmp_path / "pca_scores.h5", ["a"])


def fit(scores, dest):
    from moseq2_model import steps
    from moseq2_model.options import FitOptions

    return steps.fit_model(scores, dest, FitOptions(), target_frames=10)


@pytest.mark.parametrize("name, found", [("model.txt", "'.txt'"), ("model", "no extension")])
def test_an_unknown_extension_names_the_path_and_the_accepted_ones(tmp_path, scores, name, found):
    dest = tmp_path / name
    with pytest.raises(ValueError) as raised:
        fit(scores, dest)
    message = str(raised.value)
    assert str(dest) in message
    assert found in message
    assert ACCEPTED in message
    assert "model.p" in message
    assert not dest.exists()


def test_the_extension_check_survives_python_O(tmp_path):
    dest = tmp_path / "model.txt"
    code = (
        "from moseq2_model.helpers.wrappers import prepare_output_file\n"
        f"prepare_output_file({str(dest)!r})\n"
    )
    result = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert result.returncode != 0
    assert "ValueError" in result.stderr and ACCEPTED in result.stderr


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root can write to a read-only folder")
@pytest.mark.skipif(os.name == "nt",
                    reason="on Windows the read-only attribute does not stop files being "
                           "created in a folder, so there is no unwritable folder to name")
def test_an_unwritable_folder_is_named(tmp_path, scores):
    folder = tmp_path / "locked"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        with pytest.raises(PermissionError) as raised:
            fit(scores, folder / "model.p")
    finally:
        folder.chmod(0o755)
    message = str(raised.value)
    assert str(folder) in message
    assert "permission" in message.lower()


def test_apply_model_checks_its_output_file_the_same_way(tmp_path, scores):
    from moseq2_model import steps
    from moseq2_model.options import ApplyOptions

    model = tmp_path / "model.p"
    model.write_bytes(b"a model, unread: the output is checked first")
    dest = tmp_path / "applied.txt"
    listed = r"\n  \.p\n  \.pkl\n  \.z\n  \.mat\n  \.h5$"
    with pytest.raises(ValueError, match=r"has '\.txt'.* the 5 extensions listed below\..*" + listed):
        steps.apply_model(model, scores, dest, ApplyOptions())
