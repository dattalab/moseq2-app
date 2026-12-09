"""Every number setting's flag accepts exactly the range its GUI control declares.

A setting declared with a ``number`` control (``moseq2_common.options.Control``)
shows in a step's GUI as a box that holds a value from the control's minimum to
its maximum. Its command-line flag accepts that same range, in the units the
flag takes: Frames to train on is 1% to 100% in Train PCA's GUI and 0.01 to 1
for ``--train-on-subset``. A value saved from the command line is therefore
always one the GUI can show, and a value outside it stops the command before
anything is saved. A cluster job's memory and time keep SLURM's spellings
(``16GB``, ``6:00:00``) and are checked in gigabytes and hours.
"""

from __future__ import annotations

import dataclasses
import importlib
import os

import click
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from pca_projects import pca_project

from moseq2_app.cli import cli, settings_flags
from moseq2_common.computing import ComputingOptions
from moseq2_common.options import Control, Options, _spec, from_gui, option
from moseq2_common.yaml import read_yaml

#: The modules that declare the packages' settings.
MODULES = ("moseq2_common.computing", "moseq2_common.frames", "moseq2_common.slurm", "moseq2_extract.options",
           "moseq2_pca.options", "moseq2_model.options", "moseq2_viz.options")
PACKAGES = {name.split(".")[0] for name in MODULES}


def _classes(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _classes(sub)


def _number_settings() -> list[tuple[type[Options], str]]:
    """Each number setting the packages declare, once, with the first class that declares it."""
    for module in MODULES:
        importlib.import_module(module)
    seen, found = set(), []
    for cls in _classes(Options):
        if cls.__module__.split(".")[0] not in PACKAGES:
            continue
        for field in dataclasses.fields(cls):
            control = _spec(field)["control"]
            if control is not None and control.kind == "number" and id(field) not in seen:
                seen.add(id(field))
                found.append((cls, field.name))
    return found


NUMBER_SETTINGS = _number_settings()


def _flag(cls, name) -> str:
    return next(flag for flag in _spec(cls.__dataclass_fields__[name])["flags"] if flag.startswith("--"))


def _command(cls, name) -> click.Command:
    """A command whose only option is ``name``'s flag, as every ``moseq2`` command declares it."""
    @click.command()
    @settings_flags(cls, names=(name,))
    def command(**values):
        pass

    return command


def _tokens(value) -> list[str]:
    return [str(each) for each in value] if isinstance(value, tuple) else [str(value)]


def _invoke(command, args):
    return CliRunner().invoke(command, args, prog_name="moseq2")


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def test_a_flag_accepts_the_range_its_control_declares(tmp_path, monkeypatch):
    """``--train-on-subset 0.005`` (0.5%) is a usage error that saves nothing; 0.01 (1%, Frames to train on's
    minimum) trains, is saved, and shows in Train PCA's GUI at the control's minimum."""
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    project = pca_project(tmp_path / "project")

    refused = _run(["train-pca", "--train-on-subset", "0.005"], project.folder)

    assert refused.exit_code == 2, refused.output
    assert "Invalid value for '--train-on-subset': 0.005 is not in the range 0.01<=x<=1." in refused.output
    assert read_yaml(str(project.config_file))["pca"]["train_on_subset"] == 1
    assert not (tmp_path / "project" / "_pca").exists()

    # six frames of the three recordings' 600: fewer than the default 25 components, so 5
    trained = _run(["train-pca", "--train-on-subset", "0.01", "--rank", "5"], project.folder)

    assert trained.exit_code == 0, trained.output
    assert read_yaml(str(project.config_file))["pca"]["train_on_subset"] == 0.01
    monkeypatch.chdir(project.folder)
    from moseq2_app.notebook import train_pca

    widget = train_pca()
    frames = next(field for field in widget.sections[1]["fields"] if field["key"] == "train_on_subset")
    assert (frames["label"], frames["min"], frames["max"]) == ("Frames to train on", 1, 100)
    assert widget.saved["train_on_subset"] == pytest.approx(1)


@pytest.mark.parametrize("cls, name", NUMBER_SETTINGS, ids=[f"{cls.__name__}.{name}" for cls, name in NUMBER_SETTINGS])
def test_every_number_flag_takes_exactly_its_controls_range(cls, name):
    """For every number setting: its default, its control's minimum and its maximum are accepted, and one step
    past either is a usage error naming the value."""
    control = _spec(cls.__dataclass_fields__[name])["control"]
    command, flag = _command(cls, name), _flag(cls, name)
    step = control.step or 1

    assert _invoke(command, []).exit_code == 0, f"{cls.__name__}.{name}'s default is outside its control's range"
    for shown, accepted in ((control.minimum, True), (control.maximum, True),
                            (None if control.minimum is None else control.minimum - step, False),
                            (None if control.maximum is None else control.maximum + step, False)):
        if shown is None:
            continue
        typed = _tokens(from_gui(cls, {name: shown})[name])
        result = _invoke(command, [flag, *typed])
        if accepted:
            assert result.exit_code == 0, f"{flag} {' '.join(typed)} (the GUI's {shown:g}): {result.output}"
        else:
            assert result.exit_code == 2, f"{flag} {' '.join(typed)} (the GUI's {shown:g}) was accepted"
            assert "Invalid value for" in result.output and f"'{flag}'" in result.output


def test_the_target_syllable_length_takes_its_controls_range_or_median():
    """The target syllable length's control chooses the changepoints' median or a length in its range, so its flag
    takes ``median`` (no target, the default) or seconds from the control's minimum to its maximum, each length as
    the GUI's conversion gives it (``from_gui``)."""
    from moseq2_model.options import FitOptions

    control = _spec(FitOptions.__dataclass_fields__["target_duration"])["control"]
    command = _command(FitOptions, "target_duration")
    assert control.kind == "target"

    lengths = ((control.minimum, True), (control.maximum, True), (control.minimum - control.step, False),
               (control.maximum + control.step, False))
    cases = [([], True, "the default"), (["median"], True, "the changepoints' median")]
    for shown, accepted in lengths:
        cases.append((_tokens(from_gui(FitOptions, {"target_duration": shown})["target_duration"]), accepted,
                      f"the GUI's {shown:g}"))
    for typed, accepted, what in cases:
        result = _invoke(command, [*(["--target-duration"] if typed else []), *typed])
        if accepted:
            assert result.exit_code == 0, f"--target-duration {' '.join(typed)} ({what}): {result.output}"
        else:
            assert result.exit_code == 2, f"--target-duration {' '.join(typed)} ({what}) was accepted"
            assert "Invalid value for '--target-duration'" in result.output


def test_the_settings_whose_flags_have_a_range():
    """The number settings, by the class that declares them: each flag here accepts only its control's range."""
    assert {f"{cls.__name__}.{name}" for cls, name in NUMBER_SETTINGS} >= {
        "ComputingOptions.cores", "ComputingOptions.memory",
        "ExtractOptions.max_height", "ExtractOptions.crop_size",
        "TrainPCAOptions.train_on_subset", "TrainPCAOptions.rank",
        "ChangepointsOptions.threshold", "ChangepointsOptions.sigma", "ChangepointsOptions.dims",
        "TrainPCAComputing.nworkers", "TrainPCAComputing.memory", "TrainPCAComputing.wall_time",
        "ScoresComputing.nworkers", "ScoresComputing.wall_time",
    }


@pytest.mark.parametrize("args, message", [
    (["--memory", "1GB"], "1GB is not in the range 2GB to 512GB."),
    (["--memory", "40"], "40 is not in the range 2GB to 512GB. A number alone is megabytes, as SLURM reads it; "
                         "write 16GB for 16 gigabytes."),
    (["--memory", "lots"], "'lots' is not an amount of memory. Write it as SLURM does, such as 16GB or 512MB."),
    (["--wall-time", "0:30:00"], "0:30:00 is not in the range 1 to 72 hours."),
    (["--wall-time", "6"], "6 is not in the range 1 to 72 hours. A number alone is minutes, as SLURM reads it; "
                           "write 6:00:00 for 6 hours."),
    (["--wall-time", "soon"], "'soon' is not a time. Write it as hours:minutes:seconds, such as 6:00:00."),
])
def test_memory_and_time_per_job_say_what_they_take(args, message):
    from moseq2_pca.options import TrainPCAComputing

    command = _command(TrainPCAComputing, args[0][2:].replace("-", "_"))

    result = _invoke(command, args)

    assert result.exit_code == 2
    assert f"Invalid value for '{args[0]}': {message}" in result.output


@pytest.mark.parametrize("args", [["--memory", "512GB"], ["--memory", "2048MB"], ["--wall-time", "auto"],
                                  ["--wall-time", "3-00:00:00"], ["--wall-time", "90"]])
def test_memory_and_time_per_job_in_range_are_kept_as_typed(args):
    """SLURM's spellings in range are accepted and kept as typed; ``auto`` is the step's own time."""
    from moseq2_pca.options import TrainPCAComputing

    name = args[0][2:].replace("-", "_")
    seen = {}

    @click.command()
    @settings_flags(TrainPCAComputing, names=(name,))
    def command(**values):
        seen.update(values)

    result = _invoke(command, args)

    assert result.exit_code == 0, result.output
    assert seen[name] == args[1]


def test_a_number_control_needs_a_flag_it_can_limit():
    with pytest.raises(TypeError, match="type=int or type=float"):
        option(1, "--level", type=str, help="A level.", control=Control("number", "Level", minimum=1, maximum=5))
    with pytest.raises(TypeError, match=r"tuple type such as \(int, int\)"):
        option(80, "--side", type=int, help="A side.",
               control=Control("number", "Side", minimum=40, maximum=200, shown_as="square"))


def test_prefix_shown_on_the_cluster_keeps_its_flag_and_help():
    """Train PCA's and Scores and changepoints' GUIs show ``prefix``; its flag, type, help and default are every
    step's (``ComputingOptions``)."""
    from moseq2_pca.options import ScoresComputing, TrainPCAComputing

    base = _spec(ComputingOptions.__dataclass_fields__["prefix"])
    for cls in (TrainPCAComputing, ScoresComputing):
        field = cls.__dataclass_fields__["prefix"]
        spec = _spec(field)
        assert {key: value for key, value in spec.items() if key != "control"} == \
            {key: value for key, value in base.items() if key != "control"}
        assert field.default == ""
        assert (spec["control"].kind, spec["control"].show_if) == ("text", ("cluster_type", "slurm"))
