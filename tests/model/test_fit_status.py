"""Whether the project's model is up to date with the project, and why not (W43).

``moseq2_model.project.status`` reads only Fit model's own output: no model is
"Not run yet."; a model fitted to the project's scores, its included recordings
and its settings as they stand is up to date; otherwise it is out of date, and
the text says why: the scores were computed again, a recording was left out
or included again, or a fit setting changed.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from model_projects import model_project, set_section, write_scores
from pca_projects import set_exclude
from reporting import CollectingReporter


def test_none_current_and_each_stale_reason(tmp_path):
    from moseq2_common.project import StepStatus
    from moseq2_model import project as model

    project = model_project(tmp_path / "project", exclude=["yak/depth.avi"])
    assert model.status(project) == StepStatus("none", "Not run yet.")

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    now = model.status(project)
    assert now.state == "current"
    when = r"(\d{4}-\d\d-\d\d at )?(1[0-2]|[1-9]):[0-5]\d [ap]m"  # moseq2_common.clock.time_of_day
    assert re.fullmatch(r"Up to date: fitted to all 2 included recordings, " + when + r"\.", now.text)

    set_exclude(project, [])
    assert model.status(project) == StepStatus(
        "stale", "Out of date: yak/depth.avi was included again since it was fitted.")

    set_exclude(project, ["xerus/depth.avi", "yak/depth.avi"])
    assert model.status(project) == StepStatus(
        "stale", "Out of date: xerus/depth.avi was left out after it was fitted.")

    set_exclude(project, ["xerus/depth.avi", "yak/depth.avi", "zebra/depth.avi"])
    assert model.status(project, label=lambda key: key.split("/")[0]) == StepStatus(
        "stale", "Out of date: xerus, zebra were left out after it was fitted.")

    set_exclude(project, ["yak/depth.avi"])
    set_section(project, "model", {"num_iter": 5, "max_states": 12})
    assert model.status(project) == StepStatus(
        "stale", "Out of date: its settings changed since it was fitted (num_iter, max_states).")

    set_section(project, "model", {"num_iter": 3, "max_states": 10})
    assert model.status(project).state == "current"

    scores = Path(project.folder) / "_pca" / "pca_scores.h5"
    kept = shutil.copy(scores, tmp_path / "kept.h5")
    write_scores(scores, ["uuid-xerus", "uuid-yak", "uuid-zebra"], frames=210)
    assert model.status(project) == StepStatus(
        "stale", "Out of date: Scores and changepoints ran again since it was fitted.")

    shutil.copy(kept, scores)
    assert model.status(project).state == "current"
