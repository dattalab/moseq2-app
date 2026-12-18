"""Whether the project's model is up to date with the project, and why not (W43).

Fit model's own reasons, as the judgement of whether an output is up to date
gives them (``moseq2_common.up_to_date``, ``Judged.own``): none before a fit and
none for a model fitted to the project's scores, its included recordings and
its settings as they stand; otherwise each says what changed: the scores were
computed again, a recording was left out or included again, or a fit setting
changed, with its value then and now.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from model_projects import model_project, set_section, write_scores
from pca_projects import set_exclude
from reporting import CollectingReporter


def _own(project, label=None) -> tuple[str, list[str]]:
    from moseq2_common.up_to_date import judge

    judged = judge(project, "fit-model", label=label)
    return judged.state, [reason.text for reason in judged.own]


def test_none_then_each_reason_of_its_own(tmp_path):
    from moseq2_app.status import step_status
    from moseq2_model import project as model

    project = model_project(tmp_path / "project", exclude=["yak/depth.avi"])
    assert _own(project) == ("none", [])
    assert step_status(project, "fit-model").text == "Not run yet."

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert _own(project)[1] == []

    set_exclude(project, [])
    assert _own(project)[1] == ["the model doesn't cover yak/depth.avi (Analysis leaves it out until Apply model "
                                "labels it or the model is fitted again; the help page "
                                '"Applying a model to new recordings" says how to open Apply model)']

    set_exclude(project, ["xerus/depth.avi", "yak/depth.avi"])
    assert _own(project)[1] == ["the model includes xerus/depth.avi, which Setup now leaves out"]

    set_exclude(project, ["xerus/depth.avi", "yak/depth.avi", "zebra/depth.avi"])
    assert _own(project, label=lambda key: key.split("/")[0])[1] == [
        "the model includes xerus and zebra, which Setup now leaves out"]

    set_exclude(project, ["yak/depth.avi"])
    set_section(project, "model", {"num_iter": 5, "max_states": 12})
    assert _own(project)[1] == ["Fit model's settings changed since the model was fitted: Fitting rounds "
                                "(`model.num_iter`) 3 → 5 and `model.max_states` 10 → 12"]

    set_section(project, "model", {"num_iter": 3, "max_states": 10})
    assert _own(project)[1] == []

    scores = Path(project.folder) / "_pca" / "pca_scores.h5"
    kept = shutil.copy(scores, tmp_path / "kept.h5")
    write_scores(scores, ["uuid-xerus", "uuid-yak", "uuid-zebra"], frames=210)
    assert _own(project)[1] == ["Scores and changepoints ran again since the model was fitted"]

    shutil.copy(kept, scores)
    assert _own(project)[1] == []
