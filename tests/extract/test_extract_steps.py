"""Each extraction step is one function, called by both front ends.

``moseq2 standalone extract`` resolves its settings into one options object
(``moseq2_extract.options``) and hands it to the file layer,
``moseq2_extract.steps``, as ``moseq2 standalone generate-config`` does.
``moseq2 setup`` and the notebook's Setup step both run
``moseq2_extract.project.set_up`` in the project, and ``moseq2 extract`` and the
notebook's Extract step both run ``moseq2_extract.project.extract``, each
handing it the settings typed (or changed on the page) for it to save. A
``--config-file`` that does not exist stops the command, naming the file, and
``moseq2 extract`` in a folder with no ``config.yaml`` stops, naming the folder.
"""

from __future__ import annotations

import contextlib
import os

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.yaml import write_yaml


@pytest.fixture
def steps():
    import moseq2_extract.steps

    return moseq2_extract.steps


@pytest.fixture
def project_steps():
    import moseq2_extract.project

    return moseq2_extract.project


@pytest.fixture
def options():
    import moseq2_extract.options

    return moseq2_extract.options


@pytest.fixture
def called(monkeypatch, steps, project_steps):
    """Each step replaced by a recorder of its options (or its arguments, for the project's extraction and Setup,
    and the file layer's config writer). Setup's probe measurement is stood in for too: the recording is empty."""
    calls = {name: [] for name in ("extract", "project_extract", "set_up", "generate_config")}

    def extract(input_file, output_dir, opts, **kwargs):
        calls["extract"].append(opts)
        return steps.ExtractResult(h5_file=None)

    def project_extract(project, *, recordings=None, settings=None, reporter=None):
        calls["project_extract"].append({"folder": os.path.realpath(project.folder), "recordings": recordings,
                                         "settings": settings})
        return project_steps.ExtractRun(extracted=[], failed={}, up_to_date=[], jobs={})

    def set_up(folder, *, settings=None):
        calls["set_up"].append({"folder": os.path.realpath(folder), "settings": settings})
        return project_steps.Project.at(folder)

    def generate_config(output_file, camera_type, *, overwrite):
        calls["generate_config"].append((output_file, camera_type))
        return output_file

    for name, function in (("extract", extract), ("generate_config", generate_config)):
        monkeypatch.setattr(steps, name, function)
    for name, function in (("extract", project_extract), ("set_up", set_up)):
        monkeypatch.setattr(project_steps, name, function)
    monkeypatch.setattr(project_steps, "measure_probes", lambda project, **kwargs: {})
    return calls


@pytest.fixture
def project(tmp_path):
    """A recording file (empty: the steps are stood in for) and a config.yaml."""
    recording = tmp_path / "session" / "depth.dat"
    recording.parent.mkdir()
    recording.write_bytes(b"")
    config = tmp_path / "config.yaml"
    write_yaml({"extract": {"num_frames": 20}, "computing": {"extract": {"cluster_type": "local"}}}, str(config))
    return tmp_path, recording, config


@contextlib.contextmanager
def working_in(folder):
    """Run with ``folder`` as the working folder, as a person running a command from the project does."""
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def invoke(*args, group=cli):
    """``ARGS`` on ``group``'s command line: ``moseq2`` unless ``group`` is another."""
    result = CliRunner().invoke(group, [str(a) for a in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


def test_every_extract_command_calls_its_step(project, called, options):
    root, recording, config = project

    invoke("standalone", "extract", recording, "--config-file", config, group=cli)
    with working_in(root):
        invoke("extract", group=cli)
        invoke("setup", "--cable", group=cli)
    invoke("standalone", "generate-config", root / "new_config.yaml", group=cli)

    (opts,) = called["extract"]
    assert type(opts) is options.ExtractOptions
    assert opts.num_frames == 20
    assert called["project_extract"] == [{"folder": os.path.realpath(root), "recordings": None, "settings": {}}]
    assert called["set_up"] == [{"folder": os.path.realpath(root), "settings": {"tethered": True}}]
    assert called["generate_config"] == [(str(root / "new_config.yaml"), "auto")]


def test_the_notebook_functions_call_the_steps(project, called, options):
    from moseq2_app.notebook import extract, setup

    root, recording, config = project

    with working_in(root):
        widget = extract()
        widget.start()
        run = widget.wait()
        settings = setup()
        settings._handle_custom_msg({"action": "save", "draft": {**settings.saved, "tethered": True}}, [])

    assert run["state"] == "finished", widget.problem
    assert settings.problem == {}
    assert called["project_extract"] == [{"folder": os.path.realpath(root), "recordings": None, "settings": {}}]
    assert called["set_up"] == [{"folder": os.path.realpath(root), "settings": {"tethered": True}}]


@pytest.mark.parametrize("command", ["standalone-extract", "extract"])
def test_extract_commands_stop_on_a_missing_config_file(project, command):
    """``--config-file`` naming no file stops ``moseq2 standalone extract``, naming it; ``moseq2 extract``, whose
    config file is the working folder's ``config.yaml``, stops in a folder without one, naming the folder."""
    root, recording, _ = project
    if command == "extract":
        elsewhere = root / "not_a_project"
        elsewhere.mkdir()
        missing = elsewhere / "config.yaml"
        with working_in(elsewhere):
            result = CliRunner().invoke(cli, ["extract"])
        assert result.exit_code != 0
        assert f"{elsewhere} has no config.yaml" in result.output
        assert not missing.exists()
        return
    missing = root / "missing.yaml"
    result = CliRunner().invoke(cli, ["standalone", "extract", str(recording), "--config-file", str(missing)])
    assert result.exit_code != 0
    assert str(missing) in result.output
    assert not missing.exists()


def test_batch_extract_hands_the_step_the_typed_extraction_options(project, called):
    """Every setting typed on ``moseq2 extract``'s command line, and only those, reaches the project's
    extraction as the settings it saves before the run: extraction's own (num_frames among them), the
    recordings search's and the computing block's; a recording named is handed on as named."""
    root, _, _ = project
    with working_in(root):
        invoke("extract", "--frame-trim", 5, 6, "--num-frames", 9, "--cluster-type", "local", "--cores", 2,
               "--max-depth", 2, "session/depth.dat", group=cli)

    (seen,) = called["project_extract"]
    assert seen["recordings"] == ["session/depth.dat"]
    assert seen["settings"] == {"frame_trim": (5, 6), "num_frames": 9, "cluster_type": "local", "cores": 2,
                                "max_depth": 2}


def test_batch_extract_without_typed_options_hands_the_step_none(project, called):
    root, _, _ = project
    with working_in(root):
        invoke("extract", group=cli)

    (seen,) = called["project_extract"]
    assert (seen["recordings"], seen["settings"]) == (None, {})


def test_the_cable_typed_reaches_both_extractions(project, called):
    """``--cable`` on ``moseq2 extract`` is a setting the project's extraction saves (at config.yaml's top
    level, where Setup saves it) before it runs; on ``moseq2 standalone extract``, which has no project, it is
    the run's track."""
    root, recording, config = project
    with working_in(root):
        invoke("extract", "--cable", group=cli)
    assert called["project_extract"][-1]["settings"] == {"tethered": True}

    invoke("standalone", "extract", recording, "--config-file", config, "--cable", group=cli)
    assert called["extract"][-1].tethered is True
