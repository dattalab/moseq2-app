"""Fit model fits in single precision (float32), JAX's default.

Importing ``moseq2_model`` leaves JAX as it found it: nothing switches it to
64-bit, so a notebook that imports MoSeq2 next to other JAX code changes nothing
for that code. Every array a fit hands jax-moseq is float32, and so is every
array of the fitted model's parameters and states. The defaults are what the
pipeline fits with: the robust model, 300 rounds, kappa adjusted toward the
target syllable length.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from model_projects import FAST, write_scores


def test_importing_moseq2_model_leaves_jax_32_bit():
    code = ("import moseq2_model, moseq2_model.steps, moseq2_model.project, moseq2_model.train.backend, "
            "moseq2_model.helpers.wrappers\n"
            "import jax\n"
            "print(jax.config.jax_enable_x64, jax.numpy.zeros(1).dtype)")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.split() == ["False", "float32"]


def test_a_fit_holds_only_float32_arrays(tmp_path, monkeypatch):
    import jax

    from moseq2_model.helpers.wrappers import fit_scores
    from moseq2_model.options import FitOptions
    from moseq2_model.train import backend
    from moseq2_model.util import load_pcs

    handed = []
    real = backend.JaxARHMM.__init__

    def spy(self, *args, **kwargs):
        real(self, *args, **kwargs)
        handed.append(dict(self._data))

    monkeypatch.setattr(backend.JaxARHMM, "__init__", spy)
    scores = write_scores(tmp_path / "pca_scores.h5", ["a", "b", "c"])
    data, _ = load_pcs(str(scores), var_name="scores")

    contents = fit_scores(data, {uuid: "default" for uuid in data}, FitOptions(**FAST).as_dict(), target_frames=10)

    assert handed[0]["x"].dtype == np.float32
    assert handed[0]["mask"].dtype == np.float32
    state = contents["model"].model_dict
    floats = [leaf for leaf in jax.tree_util.tree_leaves({"params": state["params"], "states": state["states"]})
              if np.issubdtype(np.asarray(leaf).dtype, np.floating)]
    assert floats
    assert {np.asarray(leaf).dtype for leaf in floats} == {np.dtype("float32")}


def test_defaults_are_300_iterations_robust_and_adaptive():
    from moseq2_model.options import FitOptions

    opts = FitOptions()

    assert (opts.num_iter, opts.robust, opts.kappa, opts.target_duration) == (300, True, None, None)
