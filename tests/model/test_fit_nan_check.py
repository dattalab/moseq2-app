"""A fit whose model goes NaN stops at that round, and the model from before is kept (W39).

JAX does not raise when a fit blows up numerically: a NaN in one round's
parameters spreads through every later round, and the fit would finish and
save a model full of NaNs. ``train_model`` therefore checks the model after
every round with ``jax_moseq.utils.check_for_nans``, the check keypoint-moseq
runs, and stops with ``FitNaNError``: the round, the rounds the fit was to run,
what went NaN in words, and what to do. Nothing is written, so a model already
at the output path stays as it was.

The NaNs are put into the model after a chosen round, by wrapping the
backend's ``resample_model``, on a small synthetic fit.
"""

from __future__ import annotations

import jax.numpy as jnp
import joblib
import numpy as np
import pytest

from model_projects import FAST, write_scores
from reporting import CollectingReporter

NUM_ITER = 6
UUIDS = ["s0", "s1", "s2"]


@pytest.fixture
def scores(tmp_path):
    return write_scores(tmp_path / "pca_scores.h5", UUIDS)


@pytest.fixture
def sweeps(monkeypatch):
    """Count rounds, and after round ``at`` apply ``poison`` to the model dict."""
    from moseq2_model.train.backend import JaxARHMM

    record = {"count": 0, "at": None, "poison": None}
    original = JaxARHMM.resample_model

    def resample_model(self):
        original(self)
        record["count"] += 1
        if record["count"] == record["at"]:
            record["poison"](self._model)

    monkeypatch.setattr(JaxARHMM, "resample_model", resample_model)
    return record


def nan_in_ab(model):
    """Twelve NaNs in state 0's AR matrix."""
    model["params"]["Ab"] = model["params"]["Ab"].at[0, :2, :6].set(jnp.nan)


def fit(scores, **settings):
    from moseq2_model import steps
    from moseq2_model.options import FitOptions

    model = scores.parent / "model.p"
    opts = FitOptions(**{**FAST, "num_iter": NUM_ITER, **settings})
    return model, steps.fit_model(scores, model, opts, target_frames=10, reporter=CollectingReporter())


def test_nans_stop_the_fit_and_no_model_is_written(scores, sweeps):
    from moseq2_model.train.util import FitNaNError

    previous = scores.parent / "model.p"
    previous.write_bytes(b"the model from before")
    sweeps.update(at=3, poison=nan_in_ab)

    with pytest.raises(FitNaNError) as raised:
        fit(scores)

    assert (raised.value.round, raised.value.total) == (3, NUM_ITER)
    assert sweeps["count"] == 3
    assert previous.read_bytes() == b"the model from before"
    assert not (scores.parent / "model.yaml").exists()


def test_the_message_names_the_round_what_went_nan_and_what_to_do(scores, sweeps):
    from moseq2_model.train.util import FitNaNError

    sweeps.update(at=2, poison=nan_in_ab)

    with pytest.raises(FitNaNError) as raised:
        fit(scores)

    assert str(raised.value) == ("The fit stopped at round 2 of 6: the model's movement dynamics (Ab) stopped being "
                                 "numbers (NaN). The model from before is kept.")
    assert raised.value.fix == (
        "run Extraction diagnostics and leave out any recording it flags, then run Train PCA and Scores and "
        "changepoints again before fitting again. If it stops at the same round, please report it at "
        "https://github.com/dattalab/moseq2-app/issues with the fit's log, this command's output.")
    assert raised.value.with_log("/p/models/fit-job.log").fix.endswith("with the fit's log, /p/models/fit-job.log.")


def test_nans_in_the_frame_weights_name_them(scores, sweeps):
    from moseq2_model.train.util import FitNaNError

    def nan_in_tau(model):
        tau = model["states"]["tau"]
        model["states"]["tau"] = tau.at[1, :7].set(jnp.nan)

    sweeps.update(at=1, poison=nan_in_tau)

    with pytest.raises(FitNaNError) as raised:
        fit(scores, robust=True)

    assert raised.value.parameter == ["frame weights (tau)"]
    assert raised.value.round == 1


def test_a_healthy_fit_runs_every_sweep_and_saves(scores, sweeps):
    model, _ = fit(scores)

    assert sweeps["count"] == NUM_ITER
    saved = joblib.load(model)
    assert np.isfinite(saved["model_parameters"]["ar_mat"]).all()


class Poisoned:
    """A model whose state is NaN from the first round."""

    nlags = 1
    states_list = ()
    _session_order = ["only"]
    kappa = 1.0

    def __init__(self):
        self.model_dict = {"params": {"Ab": jnp.zeros(3)}}

    def resample_model(self):
        self.model_dict = {"params": {"Ab": jnp.full(3, jnp.nan)}}

    def log_likelihood(self):
        return 0.0


def test_the_progress_bar_is_closed():
    from moseq2_common.report import reporting
    from moseq2_model.train.util import FitNaNError, train_model

    reporter = CollectingReporter()
    with reporting(reporter), pytest.raises(FitNaNError, match="movement dynamics"):
        train_model(Poisoned(), num_iter=2)

    assert [(bar.done, bar.closed) for bar in reporter.bars] == [(0, True)]
