"""The command line shares one copy of its option helpers, in moseq2-common.

Reading a command's settings from its project's ``config.yaml`` and turning a
bad file into a command-line error are kept once in ``moseq2_common.options``
(``command_settings``), so a fix lands once, and no command-line module defines
its own copy.

Every ``cli.py`` the six packages hold, and each module of
``moseq2_app.commands`` (where the ``moseq2`` command's steps live), is read
from its installed source with ``ast``. Each package is looked up without being
imported, and only the ``cli.py`` files that exist are read.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import click
import pytest

from moseq2_common import options

HELPERS = ["command_settings"]
COPIED_NAMES = ["_read_config_file", "read_config_option", *HELPERS]
PACKAGES = ["moseq2_app", "moseq2_common", "moseq2_extract", "moseq2_pca", "moseq2_model", "moseq2_viz"]


def command_sources():
    """Every ``cli.py`` the six packages hold, then each module of ``moseq2_app.commands``."""
    folders = [Path(importlib.util.find_spec(pkg).origin).parent for pkg in PACKAGES]
    sources = [folder / "cli.py" for folder in folders if (folder / "cli.py").is_file()]
    commands = Path(importlib.import_module("moseq2_app.commands").__file__).parent
    return sources + sorted(commands.glob("*.py"))


@pytest.mark.parametrize("name", HELPERS)
def test_helper_lives_in_moseq2_common_options(name):
    assert callable(getattr(options, name, None))


def test_the_command_modules_are_read():
    names = {f"{path.parent.name}/{path.name}" for path in command_sources()}
    assert {"moseq2_app/cli.py", "commands/extract.py", "commands/pca.py", "commands/arena.py",
            "commands/setup.py", "commands/diagnostics.py", "commands/model.py", "commands/groups.py",
            "commands/analysis.py", "commands/status.py", "commands/records.py"} <= names


@pytest.mark.parametrize("path", command_sources(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_cli_defines_no_copy_of_a_shared_helper(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = [
        f"{path.parent.name}/{path.name}:{node.lineno} {node.name}"
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in COPIED_NAMES
    ]
    assert found == []


def _context(**params):
    """A command's context holding ``params``, as click gives the command."""
    ctx = click.Context(click.Command("train-pca"))
    ctx.params = {"config_file": None, **params}
    return ctx


def test_command_settings_outside_a_project_are_empty_and_say_so(tmp_path, monkeypatch, capsys):
    from moseq2_pca.options import TrainPCAOptions

    monkeypatch.chdir(tmp_path)
    assert options.command_settings(_context(), TrainPCAOptions) == {}
    assert "runs outside a project" in capsys.readouterr().out


def test_command_settings_stop_the_command_on_a_missing_file(tmp_path):
    from moseq2_pca.options import TrainPCAOptions

    missing = tmp_path / "config.yaml"
    with pytest.raises(click.ClickException, match=str(missing)):
        options.command_settings(_context(config_file=missing), TrainPCAOptions)
