"""The arena tool's settings.

The arena tool resolves a recording's settings with ``ExtractOptions``, as
extraction does.
"""

from __future__ import annotations

import shutil
from dataclasses import fields

import pytest

from moseq2_common.yaml import read_yaml, write_yaml


@pytest.fixture
def arena_project(tmp_path, raw_sessions):
    from moseq2_extract.project import generate_config

    root = tmp_path / "project"
    shutil.copytree(f"{raw_sessions}/saline_example_0", root / "saline_example_0")
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    return root


def _plain(value):
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def test_the_arena_tool_builds_extract_options(arena_project):
    """The settings the tool computes its arena and preview extraction with are the recording's
    ``ExtractOptions``, as extraction resolves them: a setting config.yaml leaves out, or holds
    as null, takes the class default."""
    import panel as pn

    from moseq2_app.roi.widget import ArenaMaskWidget
    from moseq2_extract.options import ExtractOptions
    from moseq2_extract.session_config import extract_settings, recording_options

    config_file = arena_project / "config.yaml"
    config = read_yaml(str(config_file))
    del config["extract"]["use_cc"]
    config["extract"]["centroid_hampel_span"] = None
    write_yaml(config, str(config_file))

    pn.extension()
    widget = ArenaMaskWidget(str(arena_project))
    widget.session_data.mouse_height = (10, 100)
    widget.set_session_config_vars()
    folder = widget.session_data.path

    settings = widget.recording_config(folder)
    expected = recording_options(extract_settings(str(config_file)), widget.session_config[folder]).as_dict()
    declared = [f.name for f in fields(ExtractOptions)]
    assert {k: _plain(settings.get(k, "<missing>")) for k in declared} == {k: _plain(expected[k]) for k in declared}
    assert (settings["use_cc"], settings["centroid_hampel_span"]) == (True, 0)
    assert settings["max_height"] == 100
