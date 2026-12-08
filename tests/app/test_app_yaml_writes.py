"""moseq2-app's YAML goes through moseq2-common.

The project's ``config.yaml`` is saved with ``write_config``. A numpy value set
in the config made that save raise ``RepresenterError`` after the file had been
opened for writing, so the user's config was left empty. It saves the plain
value, and a value that truly cannot be saved leaves the file as it was.

Files written by 1.x's own round-trip ``YAML()`` instances, with their own
indentation, read back the same.
"""

from __future__ import annotations

import numpy as np
import pytest
from ruamel.yaml import YAML

from moseq2_common.yaml import UnwritableValueError, read_yaml, write_config, write_yaml

#: A long path with spaces, as on macOS or OneDrive. The shared layout folds a
#: long plain value across lines; it must read back unchanged.
SPACED = (
    "/Users/Jane Doe/MoSeq projects/2026 cohort/models/model_0/crowd_movies/"
    "syllable_sorted-id-00_(usage)_original-id-03.mp4"
)


def old_layout(path, data, mapping):
    """Write ``data`` as progress.py (mapping=2) and controller.py (mapping=3) did."""
    yml = YAML()
    yml.indent(mapping=mapping, offset=2)
    with open(path, "w") as f:
        yml.dump(data, f)


def test_write_config_writes_numpy_values_as_plain_values(tmp_path):
    path = tmp_path / "config.yaml"
    write_config({"fps": 30, "kappa": np.int64(212414), "weights": np.array([1.0, 0.1])}, path)
    saved = read_yaml(path)
    assert saved == {"fps": 30, "kappa": 212414, "weights": [1.0, 0.1]}
    assert type(saved["kappa"]) is int


def test_write_config_leaves_the_file_alone_when_a_value_cannot_be_saved(tmp_path):
    path = tmp_path / "config.yaml"
    write_yaml({"fps": 30}, path)
    before = path.read_bytes()
    with pytest.raises(UnwritableValueError) as err:
        write_config({"fps": 30, "bad": 1j}, path)
    assert path.read_bytes() == before
    assert str(path) in str(err.value) and "['bad']" in str(err.value)


@pytest.mark.parametrize("mapping", [2, 3], ids=["progress", "syll_info"])
def test_files_in_the_old_layout_read_the_same(tmp_path, mapping):
    data = {0: {"label": "saut é", "crowd_movie_path": SPACED}, "base_dir": SPACED}
    old_layout(tmp_path / "old.yaml", data, mapping)
    assert read_yaml(tmp_path / "old.yaml") == data
