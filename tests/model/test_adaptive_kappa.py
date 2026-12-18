"""Fit model aims its syllables at a length, by adjusting kappa after every round.

Kappa is the setting that decides how long syllables last. A fit starts it at
the number of frames it fits and, after every round of fitting
(``moseq2_model.train.util.train_model``), multiplies it by the target length
over the labels' median syllable length, both in frames, so the next round's
syllables move toward the target. A kappa set in the settings holds it there
for the whole fit instead. In a project the target is the median time between
the changepoints Scores and changepoints found, in frames at the recordings'
frame rate, unless ``target_duration`` sets it. The kappa every round ran with
and the median it gave are saved in the model file and its record.
"""

from __future__ import annotations

import pytest

from model_projects import FPS, changepoints_median, model_project
from pca_projects import SESSIONS
from reporting import CollectingReporter


class ScriptedModel:
    """A stand-in for the fitted model: after each round its labels' median syllable length is the next of
    ``medians``, in frames."""

    nlags = 3

    def __init__(self, kappa: float, medians):
        self.kappa = float(kappa)
        self._medians = list(medians)
        self.median_frames = None
        self.states_list = []

    def resample_model(self):
        self.median_frames = self._medians.pop(0)

    def set_kappa(self, value):
        self.kappa = float(value)

    def log_likelihood(self):
        return 0.0


@pytest.fixture
def project(tmp_path):
    return model_project(tmp_path / "project")


def test_kappa_follows_target_over_median_every_iteration():
    from moseq2_common.report import reporting
    from moseq2_model.train.util import FIT_BAR, train_model

    model = ScriptedModel(1000, [20, 5, 10, 8])
    reporter = CollectingReporter()
    with reporting(reporter):
        _, _, _, kappas, medians = train_model(model, 4, target_frames=10, fps=30, report_every=2)

    # 1000 x 10/20 = 500, then 500 x 10/5 = 1000, then 1000 x 10/10 = 1000; the last round changes nothing
    assert kappas == [1000, 500, 1000, 1000]
    assert medians == [20, 5, 10, 8]
    assert model.kappa == 1000
    assert reporter.statuses == [
        "Compiling the model for its first round; later rounds are faster…",
        "Round 2 of 4: syllables last 0.17 s at the median, aiming for 0.33 s.",
        "Round 4 of 4: syllables last 0.27 s at the median, aiming for 0.33 s.",
    ]
    assert [(bar.label, bar.total, bar.unit, bar.done) for bar in reporter.bars] == [(FIT_BAR, 4, "rounds", 4)]


def test_a_typed_kappa_stays_fixed(project):
    from moseq2_common.report import reporting
    from moseq2_model import project as model
    from moseq2_model.train.util import train_model
    from moseq2_model.util import load_dict

    scripted = ScriptedModel(100, [20, 5])
    reporter = CollectingReporter()
    with reporting(reporter):
        _, _, _, kappas, _ = train_model(scripted, 2, target_frames=None, report_every=1)
    assert kappas == [100, 100]
    assert reporter.statuses[-1] == "Round 2 of 2: syllables last 0.17 s at the median."

    reporter = CollectingReporter()
    model.fit_model(project, even_if_out_of_date=True, settings={"kappa": 100}, reporter=reporter)

    assert reporter.statuses[0] == (
        f"Kappa stays at 100 for the whole fit, as set in {project.config_file}, so syllable length follows from it "
        "rather than from a target. To aim for a syllable length instead, remove `kappa` from the `model` section.")
    fitted = load_dict(str(project.folder / "models" / "model.p"))
    assert fitted["kappa_history"] == [100.0, 100.0, 100.0]
    assert fitted["model_parameters"]["kappa"] == 100
    assert fitted["run_parameters"]["target_frames"] is None
    assert not any("aiming for" in line for line in reporter.statuses)


def test_the_default_target_is_the_changepoints_median_in_frames(project):
    from moseq2_common.records import read_record
    from moseq2_model import project as model
    from moseq2_model.util import load_dict

    median = changepoints_median([uuid for _, _, uuid, _ in SESSIONS])
    assert model.target_duration(project) == pytest.approx(median)

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    fitted = load_dict(str(project.folder / "models" / "model.p"))
    assert fitted["run_parameters"]["target_frames"] == pytest.approx(median * FPS)
    assert fitted["run_parameters"]["fps"] == FPS
    assert read_record(project.folder / "models" / "model.p")["notes"]["target_duration"] == pytest.approx(median)

    model.fit_model(project, even_if_out_of_date=True, settings={"target_duration": 0.5}, reporter=CollectingReporter())

    assert model.target_duration(project) == 0.5
    assert load_dict(str(project.folder / "models" / "model.p"))["run_parameters"]["target_frames"] == 15


def test_kappa_and_median_history_are_saved(project):
    from moseq2_common.records import read_record
    from moseq2_model import project as model
    from moseq2_model.util import load_dict

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    fitted = load_dict(str(project.folder / "models" / "model.p"))
    notes = read_record(project.folder / "models" / "model.p")["notes"]
    kappas, medians = fitted["kappa_history"], fitted["median_history"]
    assert len(kappas) == len(medians) == 3
    # kappa starts at the number of frames fitted: three recordings of 200
    assert kappas[0] == 600
    target = fitted["run_parameters"]["target_frames"]
    for before, after, median in zip(kappas, kappas[1:], medians):
        assert after == pytest.approx(before * target / median, rel=1e-6)
    assert notes["kappa_history"] == pytest.approx(kappas)
    assert notes["median_history"] == pytest.approx(medians)
