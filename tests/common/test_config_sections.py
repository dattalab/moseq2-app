"""``config.yaml`` has one section per stage, and each step reads only its own.

A 1.6 ``config.yaml`` holds the project settings at its top level and the settings
of each stage in a section of their own: ``extract``, ``pca``, ``model`` and
``analysis``, and ``computing`` holds where each step runs, in a block of its
own (``extract``, ``train-pca``, ``scores-and-changepoints``). A name that means
different things in two stages (``chunk_size``) or a compute
resource (``cluster_type``) has a value per stage or step, so setting it for
extraction leaves PCA alone. Both front ends
of a step resolve the same section the same way, with no difference in value or
type between the command line and the notebook.

A key in a section that no step of that stage declares is ignored, and the step
prints one message naming every such key with the declared name closest to it,
then runs. A setting this version no longer has (the extraction before version
2's, PCA's height range and filters, ``animals`` and ``camera_type`` at the top
level) is named in a message of its own that says to delete it, with no
suggestion of a setting it might have meant. A one-run switch (``skip_completed``, ``threads``) in a section, a
project setting (``tethered``) inside a section and a setting
at the top level outside the sections are ignored the same way, each with a message saying where the line
belongs. A ``config.yaml`` without sections was written by
1.5.0 or earlier and stops with the message that says how to finish that project.

``generate_config`` writes the sections, the same whatever the camera. The job
settings file a fit writes names the project it
belongs to, so the fit run from it finds the project and not the ``models/``
folder the file sits in.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_common.yaml import read_yaml, write_yaml


def sectioned(path: Path, **sections) -> Path:
    """A 1.6 config.yaml at ``path`` holding ``sections`` (and ``tethered: false``)."""
    data = {"tethered": False}
    data.update(sections)
    write_yaml(data, str(path))
    return path


@pytest.fixture
def pca_steps(monkeypatch):
    """moseq2_pca's three computations replaced by recorders of the options each is handed, in the file layer, so
    a project step resolves its settings as it does and hands them on; each recorder keeps (options, where it
    runs)."""
    import moseq2_pca.steps as steps

    calls = {"train_pca": [], "apply_pca": [], "compute_changepoints": []}
    results = {"train_pca": steps.TrainPCAResult(components_file=None),
               "apply_pca": steps.ApplyPCAResult(scores_file=Path("_pca/pca_scores.h5")),
               "compute_changepoints": steps.ChangepointsResult(changepoints_file=None)}

    def recorder(name):
        def record(extractions, *files, computing=None, **kwargs):
            calls[name].append((files[-1], computing))
            return results[name]
        return record

    for name in calls:
        monkeypatch.setattr(steps, name, recorder(name))
    return calls


def options_of(calls):
    return [opts for opts, _ in calls]


def listing_a_session(project: Path) -> Path:
    """``project`` with one session listed and the components the scores read, trained with the settings its
    config.yaml's ``pca`` section sets; the computations are stood in."""
    from configs import write_bookkeeping, write_session_labels
    from moseq2_pca.helpers.data import TRAINED_SETTINGS, write_trained_settings
    from moseq2_pca.options import TrainPCAOptions

    if (project / "_pca" / "components.h5").exists():
        return project
    write_bookkeeping(project, ["aggregate_results/s0"], components="_pca/components.h5")
    write_session_labels(project, ["aggregate_results/s0"])
    (project / "_pca").mkdir(exist_ok=True)
    section = (read_yaml(str(project / "config.yaml")) or {}).get("pca") or {}
    trained = TrainPCAOptions.resolve(config={k: v for k, v in section.items() if k in TRAINED_SETTINGS})
    with h5py.File(project / "_pca" / "components.h5", "w") as f:
        write_trained_settings(f, {k: list(v) if isinstance(v, tuple) else v for k, v in trained.as_dict().items()})
    return project


def run_pca(command, project, *typed):
    """``moseq2 <command>`` in ``project``, as typed."""
    import os

    from moseq2_app.cli import cli

    listing_a_session(project)
    before = os.getcwd()
    os.chdir(project)
    try:
        return CliRunner().invoke(cli, [command, *typed])
    finally:
        os.chdir(before)


def test_pca_has_no_height_range_of_its_own(tmp_path, pca_steps):
    """PCA has no height range: a height range in the ``pca`` section is named as a setting this version no
    longer has, and train-pca runs."""
    config = sectioned(tmp_path / "config.yaml", pca={"min_height": 5, "max_height": 90})

    result = run_pca("train-pca", tmp_path)

    assert result.exit_code == 0, result.output
    (opts,) = options_of(pca_steps["train_pca"])
    assert not hasattr(opts, "min_height") and not hasattr(opts, "max_height")
    message = (f"{config} has settings in its `pca` section that this version of MoSeq2 no longer has, so they "
               "are ignored: `max_height` and `min_height`. Delete those lines to silence this message.")
    assert message in " ".join(result.output.split()), result.output
    assert "did you mean" not in result.output


def test_settings_this_version_no_longer_has_are_named_to_delete(tmp_path, capsys):
    """The extraction before version 2 read ``chunk_size``, ``max_height`` and ``use_tracking_model``: they are
    named apart from a misspelt setting, with nothing they might have meant, and the misspelt one keeps its
    suggestion."""
    from moseq2_common.options import read_settings
    from moseq2_extract.options import EXTRACT_STAGE, ExtractOptions

    config = sectioned(tmp_path / "config.yaml", extract={"chunk_size": 1000, "max_height": 100,
                                                          "use_tracking_model": False, "frame_trm": [1, 1]})
    settings = read_settings(config, ExtractOptions, stage_classes=EXTRACT_STAGE)

    assert not {"chunk_size", "max_height", "use_tracking_model", "frame_trm"} & set(settings)
    printed = capsys.readouterr().out
    assert (f"{config} has settings in its `extract` section that this version of MoSeq2 no longer has, so they "
            "are ignored: the 3 listed below. Delete those lines to silence this message.\n"
            "  `chunk_size`\n  `max_height`\n  `use_tracking_model`") in printed, printed
    assert (f"{config} has settings in its `extract` section that no extract step reads, so they are ignored: "
            "`frame_trm` (did you mean `frame_trim`?).") in printed, printed
    assert printed.count("did you mean") == 1, printed


def test_animals_and_camera_type_at_the_top_level_are_named_to_delete(tmp_path, capsys):
    """The top level once held ``animals`` and ``camera_type``: they are named as settings this version no
    longer has, not as settings to move into a section."""
    from moseq2_common.options import read_settings
    from moseq2_extract.options import EXTRACT_STAGE, ExtractOptions

    config = tmp_path / "config.yaml"
    write_yaml({"tethered": False, "animals": "mice", "camera_type": "auto", "chunk_size": 250, "extract": {}},
               str(config))
    read_settings(config, ExtractOptions, stage_classes=EXTRACT_STAGE)

    printed = capsys.readouterr().out
    assert (f"{config} has settings at its top level that this version of MoSeq2 no longer has, so they are "
            "ignored: `animals` and `camera_type`. Delete those lines to silence this message.") in printed, printed
    stray = next(line for line in printed.splitlines() if "outside the sections" in line)
    assert "`chunk_size`" in stray and "`animals`" not in stray and "`camera_type`" not in stray


@pytest.mark.parametrize("section", ["", "extract", "pca"])
def test_no_setting_named_removed_is_one_a_step_reads(section):
    from moseq2_common.options import REMOVED_SETTINGS, TOP_LEVEL_KEYS
    from moseq2_extract.options import EXTRACT_STAGE
    from moseq2_pca.options import PCA_STAGE

    declared = set(TOP_LEVEL_KEYS) if section == "" else {
        field.name for cls in {"extract": EXTRACT_STAGE, "pca": PCA_STAGE}[section] for field in dataclasses.fields(cls)}
    assert not set(REMOVED_SETTINGS[section]) & declared


def test_choosing_slurm_for_extraction_leaves_pca_local(tmp_path, pca_steps):
    """``cluster_type`` is set per stage: SLURM extraction (``computing.extract``) does not send PCA to SLURM."""
    from moseq2_common.options import read_settings
    from moseq2_extract.options import ExtractComputing
    from moseq2_pca.options import ScoresComputing, TrainPCAComputing

    config = sectioned(tmp_path / "config.yaml", computing={"extract": {"cluster_type": "slurm"}})

    extraction = ExtractComputing.resolve(config=read_settings(config, ExtractComputing, stage_classes=()))
    pca = [cls.resolve(config=read_settings(config, cls, stage_classes=())) for cls in (TrainPCAComputing,
                                                                                         ScoresComputing)]

    assert extraction.cluster_type == "slurm"
    assert [computing.cluster_type for computing in pca] == ["local", "local"]
    result = run_pca("train-pca", tmp_path)
    assert result.exit_code == 0, result.output
    ((_, computing),) = pca_steps["train_pca"]
    assert computing.cluster_type == "local"


def test_unrecognized_settings_are_listed_and_ignored(tmp_path, pca_steps):
    """Keys no PCA step declares are named in one message, each with its closest name, and train-pca runs."""
    config = sectioned(tmp_path / "config.yaml",
                       pca={"chunk_size": 250, "train_on_subest": 0.5, "zzz_unheard_of": 1})

    result = run_pca("train-pca", tmp_path)

    assert result.exit_code == 0, result.output
    (opts,) = options_of(pca_steps["train_pca"])
    assert opts.chunk_size == 250
    assert opts.train_on_subset == 1
    message = (f"{config} has settings in its `pca` section that no pca step reads, so they are ignored: "
               "`train_on_subest` (did you mean `train_on_subset`?) and `zzz_unheard_of`. "
               "Correct or delete those lines to silence this message.")
    assert message in result.output, result.output
    assert result.output.count("no pca step reads") == 1, result.output


def test_a_one_run_switch_in_config_is_ignored_naming_its_flag(tmp_path, monkeypatch):
    """``skip_completed`` applies to one run; in config.yaml it is ignored, and the message names its flag."""
    import moseq2_extract.steps as extract_steps
    from moseq2_app.cli import cli

    extractions = []
    monkeypatch.setattr(extract_steps, "extract",
                        lambda recording, output_dir, opts, **kwargs: extractions.append(opts))
    config = sectioned(tmp_path / "config.yaml", extract={"skip_completed": True, "frame_trim": [5, 5]})
    recording = tmp_path / "depth.avi"
    recording.write_bytes(b"\0")  # a placeholder: the extraction is stood in

    result = CliRunner().invoke(cli, ["standalone", "extract", str(recording), "--config-file", str(config)],
                                prog_name="moseq2")

    assert result.exit_code == 0, result.output
    (opts,) = extractions
    assert opts.skip_completed is False
    assert opts.frame_trim == (5, 5)
    for named in ("`skip_completed`", "`extract`", str(config), "--skip-completed", "skip_completed=", "ignored"):
        assert named in result.output, (named, result.output)


def test_a_project_setting_inside_a_section_is_ignored(tmp_path, capsys):
    """tethered is read from the top level only; a copy inside a section is named and ignored."""
    from moseq2_common.options import read_settings
    from moseq2_extract.options import EXTRACT_STAGE, ExtractOptions

    config = sectioned(tmp_path / "config.yaml", tethered=False, extract={"tethered": True, "frame_trim": [2, 2]})
    settings = read_settings(config, ExtractOptions, stage_classes=EXTRACT_STAGE)
    assert settings["tethered"] is False
    assert list(settings["frame_trim"]) == [2, 2]

    write_yaml({"extract": {"tethered": True}, "pca": {}}, str(config))
    assert "tethered" not in read_settings(config, ExtractOptions, stage_classes=EXTRACT_STAGE)

    printed = capsys.readouterr().out
    assert printed.count("`tethered` in the `extract` section") == 2, printed
    for named in (str(config), "ignored", "top level"):
        assert named in printed, (named, printed)


def test_a_setting_outside_the_sections_is_ignored(tmp_path, pca_steps):
    """A setting at the top level beside the sections is named and ignored, and the step runs."""
    config = tmp_path / "config.yaml"
    write_yaml({"tethered": False, "pca": {"rank": 30}, "chunk_size": 250}, str(config))

    result = run_pca("train-pca", tmp_path)

    assert result.exit_code == 0, result.output
    (opts,) = options_of(pca_steps["train_pca"])
    assert opts.chunk_size == 4000
    assert opts.rank == 30
    for named in (str(config), "`chunk_size`", "top level", "ignored"):
        assert named in result.output, (named, result.output)


def test_command_line_pca_on_an_mkv_project_trains_with_the_defaults(tmp_path, pca_steps, monkeypatch):
    """``moseq2 setup`` in a folder of .mkv recordings writes the same settings as any other folder: PCA trains
    on the extracted frames as they are whatever the camera, so train-pca reads PCA's defaults. The
    recordings are empty stand-ins that are never extracted, so Extract is out of date and train-pca is told to go
    ahead."""
    from moseq2_app.cli import cli as moseq2
    from moseq2_pca.options import TrainPCAOptions

    for name in ("session_0", "session_1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "depth.mkv").write_bytes(b"")

    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        generated = CliRunner().invoke(moseq2, ["setup"])
    assert generated.exit_code == 0, generated.output
    result = run_pca("train-pca", tmp_path, "--even-if-out-of-date")

    (opts,) = options_of(pca_steps["train_pca"])
    assert opts == TrainPCAOptions()
    assert result.exit_code == 0, result.output


# --------------------------------------------------------------------------
# One resolution for both front ends
# --------------------------------------------------------------------------

def _same(cli_opts, notebook_opts):
    """Field by field, values and types."""
    assert type(cli_opts) is type(notebook_opts)
    for field in dataclasses.fields(cli_opts):
        a, b = getattr(cli_opts, field.name), getattr(notebook_opts, field.name)
        assert a == b and type(a) is type(b), (field.name, a, b)


@pytest.fixture
def project(tmp_path):
    """A project folder with the config.yaml Setup writes, and a moseq2-project.yaml naming a session, scores and
    changepoints, as the notebook functions read them."""
    from moseq2_extract.project import set_up

    set_up(tmp_path)
    (tmp_path / "aggregate_results").mkdir()
    (tmp_path / "_pca").mkdir()
    (tmp_path / "models").mkdir()
    write_yaml({"sessions": {"s0/depth.avi": {"recording": "s0/depth.avi", "folder": "aggregate_results/s0.h5",
                                              "uuid": "s0"}},
                "pca": {"scores": "_pca/pca_scores.h5", "changepoints": "_pca/changepoints.h5"}},
               str(tmp_path / "moseq2-project.yaml"))
    (tmp_path / "_pca" / "pca_scores.h5").write_bytes(b"")
    (tmp_path / "_pca" / "changepoints.h5").write_bytes(b"")
    return tmp_path


def test_both_front_ends_resolve_the_same_values(project, pca_steps, monkeypatch):
    """Each step with two front ends gets equal options from both, types included."""
    import moseq2_extract.project as extract_project
    import moseq2_model.project as fit_project
    from moseq2_app.cli import cli as moseq2_cli
    from moseq2_app.notebook import extract as extract_gui
    from moseq2_common.options import read_settings
    from moseq2_common.project import Project
    from moseq2_extract.project import generate_config
    from moseq2_app.notebook import scores_and_changepoints, train_pca
    from moseq2_model.options import MODEL_STAGE, FitOptions
    from extract_projects import cache_probe

    config = project / "config.yaml"

    # PCA, in a project of its own: each GUI's button, sending the settings it shows, then its `moseq2` command
    pca_project = project / "pca_project"
    pca_project.mkdir()
    generate_config(str(pca_project / "config.yaml"), overwrite=True)
    listing_a_session(pca_project)
    monkeypatch.chdir(pca_project)
    # the session's extraction and Train PCA's stand-in record nothing, so each step counts the one before it out of
    # date and is told to go ahead
    for step, command, told in ((train_pca, "train-pca", True),
                                (scores_and_changepoints, "scores-and-changepoints", True)):
        widget = step()
        widget.start(dict(widget.saved), even_if_out_of_date=told or None)
        run = widget.wait(timeout=120)
        assert run["state"] == "finished", (run, widget.problem)
        assert run_pca(command, pca_project, *(["--even-if-out-of-date"] if told else [])).exit_code == 0
    monkeypatch.chdir(project)
    for name, calls in pca_steps.items():
        (notebook, notebook_place), (command_line, command_line_place) = calls
        assert notebook.chunk_size == 4000 and type(notebook.chunk_size) is int, name
        _same(command_line, notebook)
        _same(command_line_place, notebook_place)

    # extraction: the Extract GUI's button, sending the settings it shows, then `moseq2 extract`
    (project / "s0").mkdir()
    (project / "s0" / "depth.avi").write_bytes(b"")
    cache_probe(Project.at(project), "s0/depth.avi")  # the placeholder is never measured
    extractions = []
    monkeypatch.setattr(extract_project, "extract_recording",
                        lambda project, input_file, opts, **kwargs: extractions.append((input_file, opts)))
    monkeypatch.chdir(project)
    widget = extract_gui()
    widget.start(dict(widget.saved))
    run = widget.wait(timeout=120)
    assert run["state"] == "finished", (run, widget.problem)
    result = CliRunner().invoke(moseq2_cli, ["extract"])
    assert result.exit_code == 0, result.output
    assert [input_file for input_file, _ in extractions] == [str(project / "s0" / "depth.avi")] * 2
    _same(extractions[1][1], extractions[0][1])

    # modeling: `moseq2 fit-model`, then the project layer's fit_model, which shares its settings with the
    # notebook's Fit model step; each fit's options as the job file it would run holds them
    fits = []
    monkeypatch.setattr(fit_project, "run_job", lambda job_file, **_: fits.append(
        FitOptions.resolve(config=read_settings(job_file, FitOptions, stage_classes=MODEL_STAGE))))
    data = read_yaml(str(config))
    data["model"]["target_duration"] = 0.4  # the changepoints file here is a placeholder, with nothing to aim for
    write_yaml(data, str(config))
    # the scores here are placeholders with no Train PCA behind them, so both fits are told to go ahead
    result = CliRunner().invoke(moseq2_cli, ["fit-model", "--even-if-out-of-date"])
    assert result.exit_code == 0, result.output
    (project / "models" / "fit-submitted.yaml").unlink()  # the stand-in fit left no progress: it is no longer going
    fit_project.fit_model(Project.at(project), even_if_out_of_date=True)
    _same(fits[1], fits[0])


# --------------------------------------------------------------------------
# Job files, and 1.5.0 projects
# --------------------------------------------------------------------------

def test_a_job_file_names_its_project(project, monkeypatch):
    """A fit's job settings file belongs to the project, not to models/."""
    import moseq2_model.project as fit_project
    from moseq2_common.project import Project, find_project

    rng = np.random.default_rng(0)
    scores = project / "_pca" / "pca_scores.h5"
    with h5py.File(scores, "w") as f:
        for key, n in {"s0": 120}.items():
            f[f"scores/{key}"] = rng.normal(size=(n, 10)).astype("float32")
            f[f"scores_idx/{key}"] = np.arange(n, dtype="float32")
    job_files = []
    monkeypatch.setattr(fit_project, "run_job", lambda job_file, **_: job_files.append(job_file))

    fit_project.fit_model(Project.at(project), settings={"target_duration": 0.4}, even_if_out_of_date=True)

    (job_file,) = job_files
    assert job_file.parent == project / "models"
    found = find_project(str(job_file))
    assert found is not None and found.folder.resolve() == project.resolve(), (job_file, found)


def test_a_flat_config_stops_with_the_old_project_message(tmp_path, pca_steps, monkeypatch):
    """A config.yaml without sections is a 1.5.0 project: the step stops and says how to finish it."""
    from moseq2_app.notebook import train_pca as train_pca_gui
    from moseq2_common.project import OldProjectError, Project
    from moseq2_pca.project import train_pca

    config = tmp_path / "config.yaml"
    write_yaml({"chunk_size": 250, "max_height": 110, "gaussfilter_space": [1.5, 1]}, str(config))

    result = run_pca("train-pca", tmp_path)

    assert result.exit_code == 1
    assert 'python -m pip install "moseq2-app==1.5.0"' in result.output, result.output
    assert str(config) in result.output
    assert pca_steps["train_pca"] == []
    with pytest.raises(OldProjectError, match="1.5.0"):
        train_pca(Project.at(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert 'python -m pip install "moseq2-app==1.5.0"' in train_pca_gui().problem["title"]


def test_the_notebook_shows_a_setting_no_step_reads_as_a_warning(tmp_path, raw_sessions, monkeypatch):
    """The notebook's Extract step names a key of config.yaml no step reads among its run's warnings, as
    ``moseq2 extract`` does on standard error."""
    from extract_projects import small_project
    from moseq2_app.notebook import extract
    from moseq2_common.yaml import write_config

    project = small_project(tmp_path / "project", raw_sessions, ("saline_example_0",))
    data = read_yaml(str(project.config_file))
    data["extract"]["fill_gaps"] = True
    write_config(data, str(project.config_file))
    monkeypatch.setattr("moseq2_extract.project.extract_recording", lambda *args, **kwargs: None)
    monkeypatch.chdir(project.folder)

    widget = extract()
    widget.start()
    run = widget.wait(120)

    assert run["state"] == "finished", widget.problem
    named = [line["text"] for line in widget.lines if line["kind"] == "warning" and "`fill_gaps`" in line["text"]]
    assert len(named) >= 1 and "`extract`" in named[0], widget.lines
