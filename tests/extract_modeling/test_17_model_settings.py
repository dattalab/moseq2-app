"""Choose how the model is fit: the ``model`` section of config.yaml.

Nothing is computed here. The section holds the settings Fit model reads
(``moseq2 fit-model`` in the project folder, or the notebook's Fit model step),
and Fit model writes the model into the project's ``models/`` folder as
``model.p``.

Three choices matter: ``npcs`` decides how much of the pose the model sees,
``max_states`` caps how many syllables it may use, and ``target_duration``
sets how long they should last at the median. Leaving ``target_duration``
empty means the median time between the changepoints; setting ``kappa`` holds
kappa at that number instead of letting the fit find it.
"""

from __future__ import annotations

from moseq2_common.yaml import read_yaml

from chain_settings import MODEL_SETTINGS
from test_03_config import plain


def test_the_modelling_parameters_reach_the_configuration(model_settings, configured):
    """1. The section's whole product: Fit model reads these and nothing else."""
    config = plain(read_yaml(str(configured)))["model"]

    for key, value in MODEL_SETTINGS.items():
        assert config[key] == value, key


def test_the_fit_is_recorded_in_the_bookkeeping_file(model, project):
    """2. Where the model goes, and where the analysis finds it.

    Fit model writes the model into the project's ``models/`` folder and
    records it as fitted and current.
    """
    assert model == project / "models" / "model.p"
    models = read_yaml(str(project / "moseq2-project.yaml"))["models"]
    assert "models/model.p" in models["fitted"]
    assert models["current"] == "models/model.p"
