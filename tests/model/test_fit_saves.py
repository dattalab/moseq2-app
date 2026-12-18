"""A fit keeps a save of its state beside the model, and the same fit run again continues from it.

``moseq2_model.train.saves``: a fit that ends partway (Stop, a kill, a time limit) and is run again with the same
settings on the same scores continues from its last save and ends with the model a fit run straight through
gives; other settings or scores start over and say why; a finished fit removes its save. Before its first round a
fit says which stage it is at (``moseq2_model.stages``), in order.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from model_projects import write_scores
from reporting import CollectingReporter

from moseq2_common.errors import StepStopped

UUIDS = ["s0", "s1", "s2"]
ROUNDS = 12


@pytest.fixture
def scores(tmp_path):
    return write_scores(tmp_path / "pca_scores.h5", UUIDS)


def _fit(scores, output, reporter=None, **settings):
    from moseq2_model.options import FitOptions
    from moseq2_model.steps import fit_model

    np.random.seed(0)
    opts = FitOptions(**{"num_iter": ROUNDS, "max_states": 10, "kappa": 1e4, **settings})
    return fit_model(scores, output, opts, target_frames=None, reporter=reporter)


def _contents(model_file):
    from moseq2_model.util import load_model

    return load_model(str(model_file))


def _same_model(a, b):
    assert [np.asarray(x).tolist() for x in a["labels"]] == [np.asarray(x).tolist() for x in b["labels"]]
    for key in ("ar_mat", "sig"):
        np.testing.assert_array_equal(np.asarray(a["model_parameters"][key]), np.asarray(b["model_parameters"][key]))
    assert a["kappa_history"] == b["kappa_history"]


class _StopAfter(CollectingReporter):
    """A reporter whose Stop is pressed once the fit's bar has counted ``rounds`` rounds."""

    def __init__(self, rounds):
        super().__init__()
        self.rounds = rounds

    def stop_requested(self) -> bool:
        return any(bar.label == "Fitting the model" and bar.done >= self.rounds for bar in self.bars)


def test_a_stopped_fit_continues_to_the_model_a_straight_fit_gives(tmp_path, scores):
    from moseq2_model.train.saves import save_path

    straight = tmp_path / "straight" / "model.p"
    _fit(scores, straight)
    assert not save_path(straight).exists()

    output = tmp_path / "resumed" / "model.p"
    with pytest.raises(StepStopped):
        _fit(scores, output, reporter=_StopAfter(5))
    assert save_path(output).is_file() and not output.exists()

    reporter = CollectingReporter()
    _fit(scores, output, reporter=reporter)
    assert f"Continuing the fit from round 5 of {ROUNDS}, from its last save." in reporter.statuses
    bar = next(bar for bar in reporter.bars if bar.label == "Fitting the model")
    assert bar.done == ROUNDS
    assert not save_path(output).exists()
    _same_model(_contents(straight), _contents(output))


def test_a_killed_fit_continues_from_its_last_save(tmp_path, scores):
    """A fit killed outright (SIGKILL, as running out of memory ends it) continues from the last save it made."""
    from moseq2_model.train.saves import save_path

    straight = tmp_path / "straight" / "model.p"
    _fit(scores, straight)

    output = tmp_path / "killed" / "model.p"
    script = (
        "import sys, numpy as np\n"
        "import moseq2_model.train.saves as saves\n"
        "saves.SAVE_EVERY = 0.0\n"
        "import moseq2_model.train.util as util\n"
        "from moseq2_model.options import FitOptions\n"
        "from moseq2_model.steps import fit_model\n"
        "import time\n"
        "real = util.median_syllable_frames\n"
        "def slow(model):\n"
        "    time.sleep(0.5)\n"
        "    return real(model)\n"
        "util.median_syllable_frames = slow\n"
        "np.random.seed(0)\n"
        f"fit_model(sys.argv[1], sys.argv[2], FitOptions(num_iter={ROUNDS}, max_states=10, kappa=1e4), "
        "target_frames=None)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(scores), str(output)])
    save = save_path(output)
    try:
        end = time.monotonic() + 180
        while time.monotonic() < end:
            if save.is_file() and _saved_round(save) >= 3:
                break
            assert child.poll() is None, "the fit ended before it saved three rounds"
            time.sleep(0.1)
        else:
            pytest.fail("the fit saved no third round within three minutes")
        os.kill(child.pid, signal.SIGKILL)
    finally:
        child.wait()
    rounds = _saved_round(save)
    assert 3 <= rounds < ROUNDS

    reporter = CollectingReporter()
    _fit(scores, output, reporter=reporter)
    assert f"Continuing the fit from round {rounds} of {ROUNDS}, from its last save." in reporter.statuses
    _same_model(_contents(straight), _contents(output))


def _saved_round(save: Path) -> int:
    import pickle

    try:
        with open(save, "rb") as handle:
            return int(pickle.load(handle)["round"])
    except (OSError, EOFError, pickle.UnpicklingError, KeyError):
        return -1


def test_a_save_of_other_settings_is_not_continued(tmp_path, scores):
    output = tmp_path / "model.p"
    with pytest.raises(StepStopped):
        _fit(scores, output, reporter=_StopAfter(4))

    reporter = CollectingReporter()
    _fit(scores, output, reporter=reporter, kappa=2e4)
    assert f"The fit saved at round 4 of {ROUNDS} ran with other settings (kappa), so this fit starts from round 0." \
        in reporter.statuses
    assert not any(line.startswith("Continuing") for line in reporter.statuses)


def test_a_save_of_other_scores_is_not_continued(tmp_path, scores):
    output = tmp_path / "model.p"
    with pytest.raises(StepStopped):
        _fit(scores, output, reporter=_StopAfter(4))

    other = write_scores(tmp_path / "other_scores.h5", UUIDS[:2])
    reporter = CollectingReporter()
    _fit(other, output, reporter=reporter)
    assert any(line.startswith(f"The fit saved at round 4 of {ROUNDS} ran on other PC scores")
               for line in reporter.statuses)


def test_an_unreadable_save_starts_over_with_a_warning(tmp_path, scores):
    from moseq2_model.train.saves import save_path

    output = tmp_path / "model.p"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_path(output).write_bytes(b"not a save")
    reporter = CollectingReporter()
    _fit(scores, output, reporter=reporter)
    assert any(f"The fit's save in {save_path(output)} can't be read" in line for line in reporter.warnings)
    assert not save_path(output).exists()


def test_the_stage_lines_come_in_order(tmp_path, scores):
    from moseq2_model import stages

    reporter = CollectingReporter()
    _fit(scores, tmp_path / "model.p", reporter=reporter)
    said = [line for line in reporter.statuses if stages.starting_line(line)]
    assert said == [stages.LOADING_SCORES, stages.SETTING_UP, stages.COMPILING]
    assert reporter.statuses.index(stages.COMPILING) < len(reporter.statuses) - 1


def test_the_window_shows_the_stage_until_the_first_round_ends():
    from moseq2_model import stages
    from moseq2_model.project import FitRun, fit_running_text

    def text(**values):
        return fit_running_text(FitRun(state="running", where="notebook", started="2026-12-18T10:00:00-05:00",
                                       total=ROUNDS, **values))

    assert text(done=0) == stages.STARTING
    assert text(done=0, starting=stages.SETTING_UP) == stages.SETTING_UP
    assert text(done=0, starting=stages.COMPILING) == stages.COMPILING
    continuing = stages.CONTINUING.format(round=5, total=ROUNDS)
    assert text(done=5, starting=continuing) == continuing
    assert text(done=6).startswith(f"Fitting: round 6 of {ROUNDS}")
