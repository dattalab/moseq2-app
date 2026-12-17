"""Generating the configuration every later step reads.

Setup writes a project's ``config.yaml`` with ``moseq2_extract.project.generate_config``:

    generate_config(str(project.config_file), overwrite=False)

It does not write a template. It writes every setting each stage's options
classes declare, at its declared default, into that stage's section
(``extract``, ``pca``, ``model``, ``analysis``), with ``tethered`` at the top,
so the contents of a user's config are a function of those declarations.

The full-config baseline below is therefore the alarm for that whole class of
problem. A change to any default turns it red on purpose.

There is no camera setting: extraction reads each recording's lens from the
recording itself. Setup never replaces an existing ``config.yaml``: it saves
its own settings into it. ``moseq2 standalone generate-config`` writes a fresh
file wherever it is told.
"""

from __future__ import annotations

import os

from click.testing import CliRunner

from moseq2_extract.project import generate_config, set_up
from moseq2_common.yaml import read_yaml

#: What a config value is allowed to be once written and read back.
SCALARS = (type(None), bool, int, float, str)


def plain(value):
    """Strip ruamel's container subclasses so comparisons are over plain types."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def generate(path):
    generate_config(str(path), overwrite=False)
    return plain(read_yaml(str(path)))


def settings(config, within=None):
    """Every setting by (section, key), the top-level ones under section None.

    A block inside a section (``computing``'s ``extract``) gives its settings
    as (section, block, key).
    """
    out = {}
    for key, value in config.items():
        if isinstance(value, dict):
            out.update(settings(value, (key,) if within is None else (*within, key)))
        else:
            out[(None, key) if within is None else (*within, key)] = value
    return out


def test_generated_config_is_unchanged(tmp_path, data_regression):
    """1. Every default, pinned.

    This is the cell's real test. The values come from a dependency's
    introspected defaults, so a change here is a change to what every user's
    pipeline runs with, whether or not anyone meant it.
    """
    data_regression.check(generate(tmp_path / "config.yaml"))


def test_the_config_holds_no_camera(tmp_path):
    """2. Extraction reads each recording's lens from the recording, so no camera is written."""
    assert not any("camera" in str(key) for key in settings(generate(tmp_path / "config.yaml")))


def test_every_value_is_a_plain_yaml_type(tmp_path):
    """3. Nothing in the config is a library object that leaked through.

    The click regression that broke this cell put a sentinel where a boolean
    belonged. A sentinel survives being written and comes back as something
    no downstream step can use, so the failure surfaced far from its cause.
    Checking the types here names it at the source.
    """
    config = settings(generate(tmp_path / "config.yaml"))
    bad = {}
    for key, value in config.items():
        if isinstance(value, list):
            if not all(isinstance(item, SCALARS) for item in value):
                bad[key] = value
        elif not isinstance(value, SCALARS):
            bad[key] = value
    assert not bad, f"config values that are not plain yaml types: {bad}"


def test_config_lands_where_the_notebook_puts_it(project, started, configured):
    """4. The file is written in the project folder, where every later cell finds it."""
    assert configured.exists()
    assert configured.parent == project
    assert configured.name == "config.yaml"

    assert started.config_file == configured


def test_setup_keeps_an_existing_config_as_it_is(tmp_path):
    """5a. Setup over an existing config.yaml writes nothing but the settings it is given."""
    path = tmp_path / "config.yaml"
    generate(path)
    path.write_text("extract:\n  edited_by_hand: true\n")

    set_up(tmp_path)
    assert path.read_text() == "extract:\n  edited_by_hand: true\n"

    set_up(tmp_path, settings={"tethered": True})
    assert plain(read_yaml(str(path))) == {"extract": {"edited_by_hand": True}, "tethered": True}


def test_standalone_generate_config_replaces_the_file(tmp_path):
    """5b. ``moseq2 standalone generate-config`` replaces the file it names with fresh defaults."""
    from moseq2_app.cli import cli

    path = tmp_path / "config.yaml"
    generate(path)
    path.write_text("extract:\n  edited_by_hand: true\n")

    before = os.getcwd()
    os.chdir(tmp_path)
    try:
        result = CliRunner().invoke(cli, ["standalone", "generate-config", "config.yaml"])
    finally:
        os.chdir(before)

    assert result.exit_code == 0, result.output
    assert result.stderr == "Wrote config.yaml.\n"
    rewritten = plain(read_yaml(str(path)))
    assert "edited_by_hand" not in rewritten["extract"]
    assert rewritten["extract"]["frame_trim"] == [0, 0]
