"""A fit in a project takes each recording's group from ``config.yaml``, and says nothing when there are none.

Groups matter to a fit only with ``separate_trans`` on, which fits each group
its own transitions between syllables. Without it, a project whose recordings
have no groups is fitted without a word about groups or a ``moseq2-index.yaml``
(1.5.0 warned that no groups were found). With it, a fit whose included
recordings are all in one group stops before any work and says how to give them
groups (W30): in ``config.yaml``'s words when it is on there, and in the fit's
own when it was typed for the fit (``tests/model/test_fit_lifecycle.py``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from model_projects import model_project, set_groups, set_section
from pca_projects import SESSIONS
from reporting import CollectingReporter


def test_a_project_fit_warns_nothing_about_groups(tmp_path, capsys):
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    reporter = CollectingReporter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_model(project, even_if_out_of_date=True, reporter=reporter)

    printed = capsys.readouterr()
    said = [*reporter.statuses, *reporter.warnings, *(str(w.message) for w in caught), printed.out, printed.err]
    assert reporter.warnings == []
    # the closing line names the step after Fit model, Assign groups, as the next step to use the model
    assert reporter.statuses[-1].endswith("Assign groups and Analysis use it.")
    said = [text.replace("Assign groups", "").replace(str(tmp_path), "") for text in said]
    assert not [text for text in said if "group" in text.lower() or "moseq2-index" in text]
    assert (Path(project.folder) / "models" / "model.p").is_file()


def test_separate_trans_with_one_group_stops_naming_assign_groups(tmp_path, monkeypatch):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model
    from moseq2_model import steps

    project = model_project(tmp_path / "project")
    set_groups(project, {key: "saline" for key, *_ in SESSIONS})
    set_section(project, "model", {"separate_trans": True})

    with pytest.raises(ExpectedError) as raised:
        model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    config = project.config_file
    assert str(raised.value) == (f"`separate_trans` is on in {config}, which fits each group its own transitions, "
                                 "and every included recording is in group saline.")
    assert raised.value.fix == (f"give the recordings their groups with `moseq2 assign-groups` before fitting, or set "
                                f"`separate_trans: false` in the `model` section of {config}.")
    assert not (Path(project.folder) / "models" / "fit-job.yaml").exists()

    fitted = []
    monkeypatch.setattr(steps, "fit_model", lambda *args, **kwargs: fitted.append(kwargs) or None)
    monkeypatch.setattr(model, "_make_current", lambda *args: None)
    monkeypatch.setattr(model, "_save_figures", lambda *args: None)
    monkeypatch.setattr(model, "closing_line", lambda *args: "")
    set_groups(project, {"xerus/depth.avi": "saline", "yak/depth.avi": "drug", "zebra/depth.avi": "drug"})

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert fitted[0]["groups"] == {"uuid-xerus": "saline", "uuid-yak": "drug", "uuid-zebra": "drug"}
    assert fitted[0]["sessions"] == ["uuid-xerus", "uuid-yak", "uuid-zebra"]
