"""The settings the suite's pipeline chain (``conftest.py``'s step fixtures) runs its steps with.

Tests that check what a step did with them import them from here. They live
outside ``conftest.py`` because a test cannot import a conftest by name: a run
that collects ``tests/video_io`` makes that directory's own ``conftest.py`` the
module named ``conftest``.
"""

from __future__ import annotations

#: What ``moseq2 analyze`` computes the statistics with: usage as a probability
#: rather than a raw count, one row per session per syllable, syllables
#: numbered by how much they are used.
STATISTICS = {
    "count": "usage",
    "groupby": ["group", "uuid"],
    "usage_normalization": True,
    "syllable_key": "labels (usage sort)",
}

#: The model section the chain fits with: config.yaml's defaults, but 100 rounds rather than 300 and two folds, as
#: 1.x's chain had them. ``kappa`` stays empty, so the fit finds kappa for the median time between the changepoints.
MODEL_SETTINGS = {
    "npcs": 10,
    "max_states": 100,
    "robust": True,
    "save_model": True,
    "separate_trans": False,
    "num_iter": 100,
    "kappa": None,
    "target_duration": None,
    "hold_out": False,
    "nfolds": 2,
}
