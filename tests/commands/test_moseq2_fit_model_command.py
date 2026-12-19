"""``moseq2 fit-model`` in a project, and the standalone ``fit-model``, ``apply-model`` and ``count-frames``.

``moseq2 fit-model`` runs Fit model in the project in the working folder: it
fits the included recordings' PC scores into ``models/model.p``, makes it the
project's model and saves its figures beside it, then computes the syllables'
results into ``models/model/syllables``. Settings typed as options are
saved to the project first; ``--target-duration`` takes seconds or ``median``,
the changepoints' median, and ``--no-robust`` fits the model that is not
robust, as ``robust: false`` in ``config.yaml`` does. On a cluster it submits
one job and says how to follow it, pointing at ``moseq2 show-status`` (W34);
run again while the job is queued or running it says where the fit stands
(W35), and ``--stop`` cancels it (W45). Ctrl-C while ``--wait`` follows a job
leaves the job running and says so. ``moseq2 run-job`` runs a fit's job file,
as the cluster job does.

``moseq2 standalone fit-model`` fits a scores file named, aiming for
``--target-duration`` seconds or the median time between the changepoints of
``--changepoints`` (W29 when given neither, or ``median`` without the
changepoints), ``standalone apply-model`` labels a scores file with a model,
and ``standalone count-frames`` counts the frames a fit would fit. The
``moseq2-model`` program is gone.
"""

from __future__ import annotations

import importlib.metadata
import json
import importlib.util
import os
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from model_projects import FPS, changepoints_median, model_project, set_section, write_changepoints, write_scores
from pca_projects import set_computing
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_app.cli import cli
from moseq2_common.bookkeeping import load
from moseq2_common.yaml import read_yaml

UUIDS = ["uuid-a", "uuid-b", "uuid-c"]
#: When the run started, today, as W8 and W35 say it ("it was started at 2:05 pm").
STARTED = r"it was started at (1[0-2]|[1-9]):[0-5]\d [ap]m"


def _run(args, cwd, **kwargs):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2", **kwargs)
    finally:
        os.chdir(before)


@pytest.fixture
def project(tmp_path):
    return model_project(tmp_path / "project")


def test_fit_model_writes_the_model_makes_it_current_and_saves_its_figures(project):
    result = _run(["fit-model", "--even-if-out-of-date"], project.folder)

    assert result.exit_code == 0, result.output
    models = Path(project.folder) / "models"
    assert "Round 3 of 3: syllables last " in result.output
    lines = result.output.strip().splitlines()
    fitted = next(line for line in lines if line.startswith("Fitted the model in "))
    assert re.fullmatch(
        r"Fitted the model in [0-9a-z ]+: \d+ syllables make up 99% of the times syllables occur, and syllables last "
        r"\d+\.\d\d s at the "
        rf"median \(aiming for \d+\.\d\d s\)\. Saved it as {re.escape(str(models / 'model.p'))}, with its figures "
        r"beside it; Assign groups and Analysis use it\.", fitted)
    # the same run goes on to the syllables' results, and says so last
    assert re.fullmatch(
        r"Computed each syllable's statistics, crowd movie, group and Syllable explorer measures for the \d+ "
        r"syllables that make up 99% of the times syllables occur in [0-9a-z ]+: .+\. They are in "
        rf"{re.escape(str(models / 'model' / 'syllables'))}\.", lines[-1])
    assert (models / "model" / "syllables" / "statistics.csv").is_file()
    assert (models / "model.yaml").is_file()
    for figure in ("syllable_lengths", "syllable_usage"):
        assert sorted(p.name for p in models.glob(f"{figure}.*")) == [f"{figure}.{ext}" for ext in ("pdf", "png",
                                                                                                     "yaml")]
    assert load(project).models["current"] == "models/model.p"
    assert load(project).models["fitted"] == ["models/model.p"]


def test_typed_settings_are_saved(project, monkeypatch):
    from moseq2_model import project as model

    ran = []
    monkeypatch.setattr(model, "run_job", lambda job_file, **kwargs: ran.append(job_file))

    result = _run(["fit-model", "--even-if-out-of-date", "--target-duration", "0.5", "--num-iter", "70",
                   "--cores", "1"], project.folder)

    assert result.exit_code == 0, result.output
    config = read_yaml(str(project.config_file))
    assert (config["model"]["target_duration"], config["model"]["num_iter"]) == (0.5, 70)
    assert config["computing"]["fit-model"]["cores"] == 1
    job = read_yaml(str(ran[0]))
    assert (job["model"]["target_duration"], job["job"]["target_frames"], job["job"]["cores"]) == (0.5, 15, 1)


def test_on_a_cluster_it_submits_says_where_the_fit_stands_and_stops_it(project, fake_slurm):
    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")

    submitted = _run(["fit-model", "--even-if-out-of-date"], project.folder)
    job_id = next(iter(fake_slurm.jobs()))
    # run again as a person would: that a fit runs comes before the question the out-of-date scores would ask
    again = _run(["fit-model"], project.folder)
    stopped = _run(["fit-model", "--stop"], project.folder)
    nothing = _run(["fit-model", "--stop"], project.folder)

    assert submitted.exit_code == 0, submitted.output
    assert submitted.output.strip().splitlines()[-1] == (
        f"Submitted the fit as job {job_id}. Run `moseq2 show-status` to see where it stands, `moseq2 fit-model "
        "--wait` to follow it, or `moseq2 fit-model --stop` to cancel it.")
    assert again.exit_code == 1
    assert re.search(rf"Error: A fit is already running in this project: {STARTED} on the "
                     rf"cluster \(job {job_id}\) and is at round 0 of 3\.", again.output)
    assert "goes ahead only when told to" not in again.output and "--even-if-out-of-date" not in again.output
    assert len(fake_slurm.calls("sbatch")) == 1
    assert stopped.exit_code == 0, stopped.output
    assert stopped.output.strip() == f"Stopped the fit (job {job_id}) at round 0 of 3; the model from before is kept."
    assert nothing.output.strip() == "No fit is queued or running in this project."


def test_ctrl_c_while_waiting_leaves_the_job_running(project, fake_slurm, monkeypatch):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "follow", interrupted)

    result = _run(["fit-model", "--even-if-out-of-date", "--wait"], project.folder)

    job_id = next(iter(fake_slurm.jobs()))
    assert result.exit_code == 1
    assert result.output.strip().splitlines()[-2:] == [
        f"Submitted the fit as job {job_id}.",
        "Stopped following; the fit keeps running. Run `moseq2 show-status` to see where it stands."]
    assert fake_slurm.calls("scancel") == []


def test_target_duration_median_aims_for_the_changepoints(project, monkeypatch):
    from moseq2_model import project as model

    ran = []
    monkeypatch.setattr(model, "run_job", lambda job_file, **kwargs: ran.append(job_file))
    set_section(project, "model", {"target_duration": 0.6})

    result = _run(["fit-model", "--even-if-out-of-date", "--target-duration", "median"], project.folder)

    assert result.exit_code == 0, result.output
    assert read_yaml(str(project.config_file))["model"]["target_duration"] is None
    job = read_yaml(str(ran[0]))
    assert job["model"]["target_duration"] is None
    uuids = [session.uuid for session in load(project).sessions.values()]
    assert job["job"]["target_duration"] == pytest.approx(changepoints_median(uuids))


@pytest.mark.parametrize("value, error", [
    ("5", "Error: Invalid value for '--target-duration': 5.0 is not in the range 0.1<=x<=2."),
    ("soon", "Error: Invalid value for '--target-duration': 'soon' is neither a number of seconds nor `median` "
             "(the median time between the changepoints)."),
], ids=["out of range", "not a number"])
def test_target_duration_takes_seconds_in_range_or_median(project, value, error):
    before = read_yaml(str(project.config_file)).get("model")
    result = _run(["fit-model", "--even-if-out-of-date", "--target-duration", value], project.folder)

    assert result.exit_code == 2
    assert result.output.strip().splitlines()[-1] == error
    assert read_yaml(str(project.config_file)).get("model") == before


@pytest.mark.parametrize("how", ["config", "option"])
def test_turning_robust_off_fits_the_model_that_is_not_robust(project, how):
    import numpy as np

    from moseq2_model.util import load_dict

    if how == "config":
        set_section(project, "model", {"robust": False})
    result = _run(["fit-model", "--even-if-out-of-date", *(["--no-robust"] if how == "option" else [])], project.folder)

    assert result.exit_code == 0, result.output
    fitted = load_dict(str(Path(project.folder) / "models" / "model.p"))
    parameters = fitted["model_parameters"]
    assert parameters["model_class"] == "CorrectedFastARHMM"
    assert np.isscalar(parameters["nu"]) and np.isnan(parameters["nu"])
    assert read_yaml(str(project.config_file))["model"]["robust"] is False


def test_standalone_fit_model_needs_a_target(tmp_path):
    from moseq2_model.util import load_dict

    scores = write_scores(tmp_path / "pca_scores.h5", UUIDS)
    changepoints = write_changepoints(tmp_path / "changepoints.h5", UUIDS)

    result = _run(["standalone", "fit-model", scores, "-o", "model.p", "--num-iter", "10", "--max-states", "10"],
                  tmp_path)

    assert result.exit_code == 1
    assert result.output.strip().splitlines() == [
        "Error: `moseq2 standalone fit-model` needs a syllable length to aim for, and neither `--target-duration` "
        "nor `--changepoints` was given.",
        "To fix it: add `--target-duration SECONDS`, or `--changepoints FILE` with the changepoints file `moseq2 "
        "standalone scores-and-changepoints` wrote, to aim for the median time between its changepoints.",
    ]
    assert not (tmp_path / "model.p").exists()

    result = _run(["standalone", "fit-model", scores, "-o", "model.p", "--num-iter", "10", "--max-states", "10",
                   "--changepoints", changepoints], tmp_path)

    assert result.exit_code == 0, result.output
    fitted = load_dict(str(tmp_path / "model.p"))
    assert fitted["run_parameters"]["target_frames"] == pytest.approx(changepoints_median(UUIDS) * FPS)
    assert (tmp_path / "model.yaml").is_file()
    assert list(tmp_path.glob("config.yaml")) == []

    result = _run(["standalone", "fit-model", scores, "-o", "other.p", "--num-iter", "10", "--max-states", "10",
                   "--target-duration", "median"], tmp_path)

    assert result.exit_code == 1
    assert result.output.strip().splitlines()[0] == (
        "Error: `--target-duration median` aims for the median time between the changepoints, and no "
        "`--changepoints` file was given.")
    assert not (tmp_path / "other.p").exists()


def test_standalone_apply_model_and_count_frames(tmp_path):
    from moseq2_model.util import load_dict

    scores = write_scores(tmp_path / "pca_scores.h5", UUIDS)
    fitted = _run(["standalone", "fit-model", scores, "-o", "model.p", "--num-iter", "10", "--max-states", "10",
                   "--kappa", "100"], tmp_path)
    applied = _run(["standalone", "apply-model", "model.p", scores, "-o", "labels.p"], tmp_path)
    counted = _run(["standalone", "count-frames", scores], tmp_path)

    assert fitted.exit_code == 0, fitted.output
    assert applied.exit_code == 0, applied.output
    labels = load_dict(str(tmp_path / "labels.p"))
    assert labels["keys"] == UUIDS
    assert [len(item) for item in labels["labels"]] == [200, 200, 200]
    assert all(list(item[:3]) == [-5, -5, -5] for item in labels["labels"])
    assert {"model_parameters", "run_parameters", "metadata", "whitening_parameters"} <= set(labels)
    assert (tmp_path / "labels.yaml").is_file()
    assert counted.exit_code == 0, counted.output
    assert counted.output.strip() == f"{scores} has 600 frames with scores."


def test_run_job_runs_a_fit_job_file(project, fake_slurm):
    from moseq2_common.up_to_date import judge

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    _run(["fit-model", "--even-if-out-of-date"], project.folder)
    job_file = Path(project.folder) / "models" / "fit-job.yaml"

    result = _run(["run-job", job_file], project.folder)

    assert result.exit_code == 0, result.output
    assert "Fitted the model in " in result.output
    assert "Computed each syllable's statistics, crowd movie, group and Syllable explorer measures" in result.output
    assert load(project).models["current"] == "models/model.p"
    progress = json.loads((Path(project.folder) / "models" / "fit-progress.json").read_text())
    # the progress file ends on the last stage of the syllables' results, every one of its steps done
    assert (progress["state"], progress["stage"]) == ("finished", "Measuring the syllables for the Syllable explorer")
    assert progress["done"] == progress["total"]
    # the model is up to date by its own record; the project's scores, written with none, are not
    assert judge(project, "fit-model").own == ()


def test_the_moseq2_model_script_is_gone(project):
    scripts = [ep.name for ep in importlib.metadata.entry_points(group="console_scripts")]
    assert "moseq2-model" not in scripts
    assert list(importlib.metadata.distribution("moseq2-model").entry_points) == []
    for gone in ("moseq2_model.cli", "moseq2_model.gui"):
        assert importlib.util.find_spec(gone) is None, gone

    listed = _run(["--help"], project.folder)
    standalone = _run(["standalone", "--help"], project.folder)

    assert re.search(r"^  fit-model\s", listed.output, re.MULTILINE)
    for command in ("standalone fit-model", "standalone apply-model", "standalone count-frames"):
        assert re.search(rf"^  {command}\s", listed.output, re.MULTILINE), command
    assert "fit-model" in standalone.output
