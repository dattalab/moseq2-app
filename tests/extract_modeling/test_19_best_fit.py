"""Cell 19: choose between the models that were fit.

    output_file = join(project.folder, 'model_vs_pc_changepoints')
    objective = 'duration (mean match)'

    best_model_fit = get_best_fit_model(str(project.folder), output_file, plot_all=True, objective=objective)

The last cell, and the reason cell 16 exists. Kappa decides how long the
model expects a syllable to last, and there is no way to know the right value
in advance, so a user fits several and compares. This cell does the
comparing: it reads every model in the folder, measures the syllable
durations each produced, and scores them against the model-free changepoints.

The chosen model is recorded as the project's current model in
``moseq2-project.yaml``, which is what the analysis notebook opens. That makes this cell the handover between the
two notebooks, and the only one whose output is a decision rather than a file.

With a single model in the folder the comparison is vacuous, so the chain
fits a second beside it with ``moseq2 standalone fit-model``, holding kappa at
100, far from where the project's fit took it. That is what a user comparing
kappas would have in front of them.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moseq2_viz.gui import get_best_fit_model

#: The kappa the second model is held at, so the comparison has a real choice to make.
SECOND_KAPPA = 100

#: The objectives the notebook names. The first is the default; the comment
#: in the cell says to switch to the third when choosing a final model.
OBJECTIVES = ("duration (mean match)", "jsd", "median_loglikelihood")

DEFAULT_OBJECTIVE = OBJECTIVES[0]

#: Written beside the models, one row per model compared.
STATS = "model_kappa_scan_stats.csv"


@pytest.fixture(scope="session")
def two_models(project, configured, model):
    """A second model beside the project's, fit by ``moseq2 standalone fit-model`` on the same scores with the same
    ``model`` section, but with kappa held at ``SECOND_KAPPA``."""
    import os

    from click.testing import CliRunner

    from moseq2_app.cli import cli

    second = model.parent / f"model_kappa_{SECOND_KAPPA}.p"
    before = os.getcwd()
    os.chdir(project)
    try:
        result = CliRunner().invoke(
            cli, ["standalone", "fit-model", "_pca/pca_scores.h5", "-o", str(second), "--config-file",
                  str(configured), "--kappa", str(SECOND_KAPPA)], prog_name="moseq2")
    finally:
        os.chdir(before)
    if result.exit_code != 0:
        raise RuntimeError(f"`moseq2 standalone fit-model` exited {result.exit_code}: {result.output}") \
            from result.exception
    return {"model.p": model, second.name: second}


@pytest.fixture(scope="session")
def comparison(two_models, model_settings, project):
    """Run the cell once over both models."""
    output_file = str(project / "model_vs_pc_changepoints")
    chosen = get_best_fit_model(
        model_settings, output_file, plot_all=True, objective=DEFAULT_OBJECTIVE
    )
    return chosen, project


def test_the_cell_chooses_one_of_the_models_that_were_fit(comparison, two_models):
    """1. The cell's decision.

    The choice has to be a model that exists, which sounds trivial until the
    folder holds a checkpoint or a half-written file and the comparison picks
    it.
    """
    chosen, _ = comparison
    best = chosen[f"best model - {DEFAULT_OBJECTIVE}"]

    assert best in {str(path) for path in two_models.values()}


def test_both_models_were_compared(comparison, two_models, project):
    """2. Nothing in the folder is skipped.

    A model silently left out of the comparison would be invisible: the cell
    would still name a winner and a user would never know it had a choice.
    """
    _, project = comparison
    stats = pd.read_csv(project / "models" / STATS)

    assert len(stats) == len(two_models)
    assert sorted(stats["file_name"]) == sorted(str(p) for p in two_models.values())
    import joblib

    kappas = {str(path): float(joblib.load(path)["model_parameters"]["kappa"]) for path in two_models.values()}
    assert kappas[str(two_models[f"model_kappa_{SECOND_KAPPA}.p"])] == SECOND_KAPPA
    assert sorted(stats["model_kappa"]) == pytest.approx(sorted(kappas.values()))


def test_each_model_is_measured_against_the_changepoints(comparison, project):
    """3. What the comparison is made of.

    Each model contributes the mean, median and mode of its syllable
    durations, set beside the same three taken from the model-free
    changepoints. The second three are a property of the data, so they are
    the same for every row.
    """
    _, project = comparison
    stats = pd.read_csv(project / "models" / STATS)

    for column in ("model_mean", "model_median", "model_mode", "pc_mean", "pc_median", "pc_mode"):
        assert column in stats.columns
        assert np.isfinite(stats[column]).all(), column
        assert (stats[column] > 0).all(), column

    for column in ("pc_mean", "pc_median", "pc_mode"):
        assert stats[column].nunique() == 1, f"{column} differs between models"


def test_the_chosen_model_is_the_closest_on_the_objective(comparison, project):
    """4. The choice is the one the objective implies.

    'duration (mean match)' means the model whose mean syllable duration is
    nearest the changepoints'. Recomputing that from the stats file is how we
    know the cell chose rather than took the first row.
    """
    chosen, project = comparison
    stats = pd.read_csv(project / "models" / STATS)

    distance = (stats["model_mean"] - stats["pc_mean"]).abs()
    expected = stats.loc[distance.idxmin(), "file_name"]

    assert chosen[f"best model - {DEFAULT_OBJECTIVE}"] == expected


def test_every_objective_names_a_model(two_models, model_settings, project):
    """5. The cell's comment tells a user to switch objectives.

    It says to use median_loglikelihood when picking a final model, so all
    three have to work, not just the default.
    """
    for objective in OBJECTIVES:
        chosen = get_best_fit_model(
            model_settings,
            str(project / "model_vs_pc_changepoints"),
            plot_all=True,
            objective=objective,
        )
        best = chosen[f"best model - {objective}"]
        assert best in {str(path) for path in two_models.values()}, objective


def test_the_comparison_figure_is_drawn(comparison, project):
    """6. What a user looks at before accepting the answer.

    The cell plots every model's duration distribution against the
    changepoints', which is how an answer that is technically closest but
    obviously wrong gets caught.
    """
    from PIL import Image

    _, project = comparison
    for suffix in ("png", "pdf"):
        assert (project / f"model_vs_pc_changepoints.{suffix}").exists()

    figure = Image.open(project / "model_vs_pc_changepoints.png").convert("L")
    pixels = np.asarray(figure)
    assert figure.size[0] >= 400 and figure.size[1] >= 300
    assert (pixels < 250).mean() > 0.01, "the comparison plot is blank"


def test_the_choice_is_handed_to_the_analysis_notebook(two_models, model_settings, project, tmp_path):
    """7. The handover between the two notebooks.

    The cell records the chosen model as the project's current model in
    ``moseq2-project.yaml``, which is what the analysis notebook is given. A
    choice that was made and not recorded would leave that notebook opening
    whichever model happened to be fit last. Run here again, since other
    tests here choose by other objectives.
    """
    from moseq2_common.yaml import read_yaml

    chosen = get_best_fit_model(str(project), str(tmp_path / "comparison"), plot_all=True,
                                objective=DEFAULT_OBJECTIVE)
    best = chosen[f"best model - {DEFAULT_OBJECTIVE}"]

    current = read_yaml(str(project / "moseq2-project.yaml"))["models"]["current"]
    assert project / current == Path(best)


def test_the_summary_reports_each_distance_under_its_own_name(comparison, project):
    """8. What the returned summary says about the two duration matches.

    Beside the chosen model the cell returns how far the closest model's
    median and mean durations sit from the changepoints'. Each has to be its
    own number, the one the stats file written beside the models implies.
    """
    chosen, project = comparison
    stats = pd.read_csv(project / "models" / STATS)

    median = (stats["model_median"] - stats["pc_median"]).abs().min()
    mean = (stats["model_mean"] - stats["pc_mean"]).abs().min()

    assert chosen["min duration median match (seconds)"] == pytest.approx(median, rel=1e-6)
    assert chosen["min duration mean match (seconds)"] == pytest.approx(mean, rel=1e-6)
