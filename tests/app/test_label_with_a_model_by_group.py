"""Labelling new recordings with a model fitted before, in a project with groups and a recording left out.

Fit model, with Setup's "Syllables from" set to "A model fitted before", labels
the project's included recordings with that model into ``models/model.p``.
Each recording keeps its group from ``config.yaml`` (``metadata.groups``), and a
model fitted with each group's own transitions labels it with its group's. A
recording listed under ``exclude`` is not labelled, and the run names it once.
The labels are in the model's numbering of its syllables and carry its record
of it, so a syllable has the same number here as in the project the model was
fitted in, and the analysis reads the labels as they are.

The model is fitted once for the module, with its own transitions for each of
two groups (``trained_projects``' steps on ``pca_projects``' three recordings,
in groups ``A``, ``B``, ``A``). The new project has three recordings of its own,
one in each group and one more in ``B`` that is left out.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from model_projects import FAST, set_groups, set_section
from pca_projects import SESSIONS, pca_project, set_exclude
from reporting import CollectingReporter
from trained_projects import NEW, TRAINED_SETTING, copied_and_scored, model_file, name_model, pca_machine

#: Each recording of the project the model is fitted in, by session key, and its group.
FITTED_GROUPS = dict(zip((key for key, *_ in SESSIONS), ("A", "B", "A")))
#: A third recording for the new project, left out.
CAT = ("cat/depth.avi", "cat", "uuid-cat", "2021-01-03T10:00:00.000000-05:00")
#: The new project's groups, by session key.
NEW_GROUPS = {"ant/depth.avi": "A", "bee/depth.avi": "B", "cat/depth.avi": "B"}


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The project the model was fitted in: each group its own transitions."""
    from moseq2_model import project as model
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(tmp_path_factory.mktemp("fitted") / "fitted")
    set_section(project, "model", {**FAST, "separate_trans": True})
    set_section(project, "pca", TRAINED_SETTING)
    set_groups(project, FITTED_GROUPS)
    reporter = CollectingReporter()
    with pca_machine():
        train_pca(project, reporter=reporter)
        scores_and_changepoints(project, reporter=reporter)
    model.fit_model(project, reporter=reporter)
    return project


def test_each_included_recording_is_labelled_with_its_groups_transitions(fitted, tmp_path, monkeypatch):
    from moseq2_model import project as model
    from moseq2_model import steps
    from moseq2_model.options import ApplyOptions
    from moseq2_model.train import backend
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.project import _load_model

    trained = joblib.load(model_file(fitted))
    assert type(trained["model"]).__name__ == "CorrectedRobustARHMMSeparateTrans"
    project = pca_project(tmp_path / "new", (*NEW, CAT))
    set_groups(project, NEW_GROUPS)
    set_exclude(project, [CAT[0]])
    name_model(project, model_file(fitted))
    copied_and_scored(project)
    labelled_in = []
    real = backend.JaxARHMM.heldout_viterbi

    def noted(self, data, group_id=None, **kwargs):
        labelled_in.append(group_id)
        return real(self, data, group_id=group_id, **kwargs)

    monkeypatch.setattr(backend.JaxARHMM, "heldout_viterbi", noted)
    reporter = CollectingReporter()

    model.fit_model(project, reporter=reporter)

    labels = joblib.load(model_file(project))
    assert labels["keys"] == ["uuid-ant", "uuid-bee"]
    assert labels["metadata"]["groups"] == {"uuid-ant": "A", "uuid-bee": "B"}
    assert labelled_in == ["A", "B"]
    assert reporter.statuses.count(
        f"Leaving out the 1 sessions unticked in Setup's recording list: {CAT[0]}.") == 1

    # the same labels as labelling each recording with its group by hand
    by_hand = tmp_path / "by_hand.p"
    steps.apply_model(model_file(fitted), Path(project.folder) / "_pca" / "pca_scores.h5", by_hand, ApplyOptions(),
                      sessions=["uuid-ant", "uuid-bee"], groups={"uuid-ant": "A", "uuid-bee": "B"},
                      reporter=CollectingReporter())
    for ours, theirs in zip(labels["labels"], joblib.load(by_hand)["labels"]):
        np.testing.assert_array_equal(ours, theirs)

    # in the model's numbering, recorded as it is in the model, and read by the analysis as it is
    assert labels["renumbered"] == trained["renumbered"]
    assert sorted(labels["renumbered"]["original"]) == list(range(FAST["max_states"]))
    read, original, _, groups = _load_model(model_file(project))
    assert original == trained["renumbered"]["original"]
    assert groups == {"uuid-ant": "A", "uuid-bee": "B"}
    for uuid, written in zip(labels["keys"], labels["labels"]):
        np.testing.assert_array_equal(read[uuid], written)
    parsed = parse_model_results(str(model_file(project)))
    for read_back, written in zip(parsed["labels"], labels["labels"]):
        np.testing.assert_array_equal(read_back, written)
