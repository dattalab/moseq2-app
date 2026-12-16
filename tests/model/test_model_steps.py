"""Each model step is one function in ``moseq2_model.steps``, which every front end calls.

``moseq2 fit-model`` (through the project layer), ``moseq2 standalone
fit-model`` and ``moseq2 standalone apply-model`` resolve their settings into
one options object and hand it to the same step, which runs the work. A step
also runs from a script, on its options class's defaults, with no
``config.yaml`` at all.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from click.testing import CliRunner

from model_projects import FAST, model_project, write_scores

from moseq2_app.cli import cli
from moseq2_common.yaml import write_yaml

UUIDS = ["s0", "s1", "s2"]


@pytest.fixture
def steps():
    import moseq2_model.steps

    return moseq2_model.steps


@pytest.fixture
def options():
    import moseq2_model.options

    return moseq2_model.options


@pytest.fixture
def scores(tmp_path):
    return write_scores(tmp_path / "pca_scores.h5", UUIDS)


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2", catch_exceptions=False)
    finally:
        os.chdir(before)


@pytest.fixture
def called(monkeypatch, steps):
    """Each step replaced by a recorder of its options object."""
    calls = {"fit_model": [], "apply_model": []}

    def fit_model(scores_file, output_file, opts, **kwargs):
        calls["fit_model"].append(opts)
        return steps.FitResult(model_file=output_file, kappa_history=[], median_history=[], syllables=0,
                               median_frames=0.0)

    def apply_model(model_file, scores_file, output_file, opts, **kwargs):
        calls["apply_model"].append(opts)
        return steps.ApplyResult(applied_file=output_file)

    monkeypatch.setattr(steps, "fit_model", fit_model)
    monkeypatch.setattr(steps, "apply_model", apply_model)
    return calls


def test_every_model_command_calls_its_step(tmp_path, scores, called, options, monkeypatch):
    from moseq2_model import project as model

    from moseq2_viz import syllable_results

    for name in ("_make_current", "_save_figures"):
        monkeypatch.setattr(model, name, lambda *args: None)
    monkeypatch.setattr(model, "closing_line", lambda *args: "")
    monkeypatch.setattr(syllable_results, "compute", lambda *args, **kwargs: None)
    project = model_project(tmp_path / "project")
    fitted = tmp_path / "model.p"
    fitted.write_bytes(b"a model")
    for args, cwd in ((["fit-model", "--even-if-out-of-date"], project.folder),
                      (["standalone", "fit-model", scores, "-o", tmp_path / "out.p", "--kappa", "100"], tmp_path),
                      (["standalone", "apply-model", fitted, scores, "-o", tmp_path / "applied.p"], tmp_path)):
        result = _run(args, cwd)
        assert result.exit_code == 0, result.output

    assert [type(o) for o in called["fit_model"]] == [options.FitOptions, options.FitOptions]
    assert [type(o) for o in called["apply_model"]] == [options.ApplyOptions]


def test_fit_model_runs_from_a_script_without_a_config_file(tmp_path, scores, steps, options):
    result = steps.fit_model(str(scores), str(tmp_path / "m.p"), options.FitOptions(**FAST), target_frames=10)

    assert result.model_file.is_file()
    assert list(tmp_path.rglob("config.yaml")) == []


def test_standalone_fit_model_reads_its_config_file(tmp_path, scores, called):
    config = tmp_path / "settings.yaml"
    write_yaml({"model": {"kappa": 1000, "num_iter": 7}}, str(config))

    def fit(*args):
        result = _run(["standalone", "fit-model", scores, "-o", tmp_path / "model.p", "--config-file", config,
                       *args], tmp_path)
        assert result.exit_code == 0, result.output
        return called["fit_model"].pop()

    opts = fit()
    assert (opts.kappa, opts.num_iter) == (1000, 7)

    opts = fit("--kappa", "50")
    assert (opts.kappa, opts.num_iter) == (50, 7)


def test_apply_model_uses_the_model_s_own_settings(tmp_path, scores, steps, options):
    """A fitted model carries its hyperparameters: apply-model labels with the model's lags, number of PCs
    and whitening, whatever a settings file's model section now sets for the next fit."""
    from moseq2_model.util import load_dict

    model = tmp_path / "model.p"
    steps.fit_model(str(scores), str(model), options.FitOptions(**FAST), target_frames=10)
    applied = {}
    for name, section in (("as_fit", {}), ("changed", {"nlags": 1, "npcs": 4, "whiten": "none"})):
        config = tmp_path / f"{name}.yaml"
        write_yaml({"model": section}, str(config))
        result = _run(["standalone", "apply-model", model, scores, "-o", tmp_path / f"{name}.p", "--config-file",
                       config], tmp_path)
        assert result.exit_code == 0, result.output
        applied[name] = load_dict(str(tmp_path / f"{name}.p"))

    for labels in applied["changed"]["labels"]:
        assert list(labels[:3]) == [-5] * 3 and labels[3] != -5
    assert applied["changed"]["run_parameters"]["npcs"] == 10
    for as_fit, changed in zip(applied["as_fit"]["labels"], applied["changed"]["labels"]):
        np.testing.assert_array_equal(as_fit, changed)


def test_fitting_recordings_the_scores_lack_says_both_ways_on(steps):
    """N10: a fit that includes recordings the scores file has no scores for says to compute them, or to leave the
    recordings out in Setup; more than two are listed last, one per line (N11)."""
    from moseq2_common.errors import ExpectedError

    scores = {"s0": np.zeros((5, 10))}

    with pytest.raises(ExpectedError) as raised:
        steps._selected(scores, ["s0", "s1", "s2", "s3"], "pca_scores.h5")

    assert raised.value.message == ("pca_scores.h5 has no scores for the 3 recordings listed below, by their uuids, "
                                    "which the fit includes.")
    assert raised.value.items == ["s1", "s2", "s3"]
    assert raised.value.fix == ("compute the scores again for every included recording (`moseq2 "
                                "scores-and-changepoints`, or the notebook's Scores and changepoints step), then fit "
                                "again. To leave a recording out instead, untick it in Setup's recording list (or "
                                "`moseq2 setup --exclude`), then fit again.")
    with pytest.raises(ExpectedError) as raised:
        steps._selected(scores, ["s0", "s1"], "pca_scores.h5")
    assert raised.value.message == "pca_scores.h5 has no scores for s1, which the fit includes."
    assert list(steps._selected(scores, ["s0"], "pca_scores.h5")) == ["s0"]
