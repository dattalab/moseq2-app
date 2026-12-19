"""The Syllable explorer's project layer (``moseq2_viz.explorer``).

What the page draws (``page``), the tags (``syllable_tags``: those saved for the
model as it is now, else those drawn from its measures; tags saved for an
earlier fit are left out and reported), saving them (``save_syllable_tags``),
the status line, the exports with the tags in them, and the tags an edited
copy of the spreadsheet gives (``read_tags_file``), with the errors that say
what to change.

The fit is of the small synthetic project of ``apply_projects``, its syllables'
results computed after the fit, in this process.
"""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timedelta

import pandas as pd
import pytest

from apply_projects import fitted_project
from model_projects import model_project

from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    from moseq2_viz.explorer import after_fit

    return fitted_project(tmp_path_factory.mktemp("syllable_explorer") / "project", after=after_fit)


@pytest.fixture
def project(fitted, tmp_path):
    shutil.copytree(fitted.folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def age_tags(project) -> None:
    """Make the saved tags read as given for an earlier fit: their record names the model as it ended a minute
    before it did."""
    from moseq2_common.records import sidecar_path
    from moseq2_viz.explorer import tags_file

    record_file = sidecar_path(tags_file(project))
    record = read_yaml(str(record_file))
    run = record["inputs"][0]["run"]
    run["ended"] = (datetime.fromisoformat(str(run["ended"])) - timedelta(minutes=1)).isoformat()
    write_yaml(record, str(record_file))


def _status(project) -> str:
    from moseq2_app.status import step_status

    return step_status(project, "syllable-explorer").text


# ------------------------------------------------------------------------------- what the page draws


def test_the_page_has_a_row_per_measure_and_a_map_per_perplexity(fitted):
    from moseq2_viz import explorer, explorer_measures, syllable_results

    drawn = explorer.page(fitted)
    found = syllable_results.explorer(fitted)
    ids = [int(s) for s in found.syllables.index]

    assert [item["id"] for item in drawn["syllables"]] == ids
    assert [row["key"] for row in drawn["rows"]] == [row[0] for row in explorer.ROWS] + ["heading"]
    for row in drawn["rows"]:
        assert set(row["values"]) == set(row["pct"]) == {str(s) for s in ids}, row["key"]
        if row["kind"] == "line":
            assert row["lo"] < row["hi"] and all(len(v) == explorer.GRID for v in row["violins"].values())
        else:
            assert all(len(v) == explorer.ROSE_BINS for v in row["roses"].values())
    assert [m["perplexity"] for m in drawn["maps"]] == [m["perplexity"] for m in found.maps]
    assert all(len(m["xy"]) == len(ids) for m in drawn["maps"])
    assert drawn["maps"][drawn["map_start"]]["perplexity"] == explorer_measures.START_PERPLEXITY
    assert drawn["found_tags"] == {str(s): found.tags.get(s, []) for s in ids}
    assert drawn["most"] == explorer.MOST == 5


def test_a_project_without_a_model_has_no_page_and_no_tags(tmp_path):
    from moseq2_viz import explorer

    project = model_project(tmp_path / "project")

    assert explorer.page(project) == {}
    assert explorer.syllable_tags(project).tags == {}
    assert explorer.missing_results(project) == ["statistics", "crowd_movies", "grouping", "explorer"]
    with pytest.raises(ExpectedError) as raised:
        explorer.save_syllable_tags(project, {0: ["rear"]})
    assert str(raised.value) == "This project has no fitted model yet, so there are no syllables to tag."
    assert raised.value.fix == "run Fit model first (`moseq2 fit-model`, or the notebook's Fit model step)."


# ------------------------------------------------------------------------------- the tags


def test_the_tags_start_as_those_drawn_from_the_data(project):
    from moseq2_viz import explorer, syllable_results

    found = explorer.syllable_tags(project)
    drawn = syllable_results.explorer(project).tags
    n = len(syllable_results.explorer(project).syllables)

    assert (found.saved, found.earlier) == (False, None)
    assert found.tags == drawn and not found.file.exists()
    k = sum(1 for tags in drawn.values() if tags)
    assert _status(project) == f"{k} of the {n} syllables have tags drawn from the data; none changed yet."


def test_a_change_saves_every_syllables_tags_with_a_record_of_the_model(project):
    from moseq2_common.records import read_record
    from moseq2_viz import explorer, syllable_results

    drawn = syllable_results.explorer(project).tags
    n = len(syllable_results.explorer(project).syllables)
    saved = explorer.save_syllable_tags(project, {0: [" rear ", "rear", "up"], 1: []})

    assert saved[0] == ["rear", "up"] and saved[1] == []
    assert {s: tags for s, tags in saved.items() if s not in (0, 1)} == \
           {s: tags for s, tags in drawn.items() if s not in (0, 1)}
    found = explorer.syllable_tags(project)
    assert (found.saved, found.tags) == (True, saved)
    assert read_yaml(str(found.file)) == {s: tags for s, tags in saved.items()}
    assert read_record(found.file)["step"] == "save-syllable-labels"
    k = sum(1 for tags in saved.values() if tags)
    assert _status(project) == f"{k} of the {n} syllables tagged."

    written = found.file.stat().st_mtime_ns
    explorer.save_syllable_tags(project, {0: ["rear", "up"]})
    assert found.file.stat().st_mtime_ns == written, "nothing is written when no tag changes"


def test_tags_saved_for_an_earlier_fit_are_left_out_and_replaced_by_the_next_change(project):
    from moseq2_viz import explorer, syllable_results

    explorer.save_syllable_tags(project, {0: ["old"], 1: ["older"]})
    age_tags(project)

    found = explorer.syllable_tags(project)
    drawn = syllable_results.explorer(project).tags
    assert (found.saved, found.tags) == (False, drawn)
    assert found.earlier["count"] == sum(1 for s, tags in {**drawn, 0: ["old"], 1: ["older"]}.items() if tags)
    assert re.fullmatch(r"Out of date: Fit model ran again since the syllable tags were saved \(.+\)\.",
                        _status(project))

    explorer.save_syllable_tags(project, {2: ["new"]})
    again = explorer.syllable_tags(project)
    assert again.saved and again.earlier is None
    assert again.tags[2] == ["new"] and again.tags.get(0, []) == drawn.get(0, [])


# ------------------------------------------------------------------------------- the exports


def test_the_exports_carry_the_tags_and_the_explorers_measures(project):
    from moseq2_viz import explorer, syllable_results

    explorer.save_syllable_tags(project, {0: ["rear", "up"]})
    written = explorer.write_exports(project)

    assert sorted(path.name for path in written if path.suffix == ".csv") == \
           sorted(f"{name}.csv" for name in explorer.EXPORT_TABLES)
    sheet = pd.read_csv(explorer.spreadsheet_file(project), encoding="utf-8-sig", keep_default_na=False)
    assert list(sheet.columns[:2]) == ["syllable", "tags"]
    assert sheet.loc[sheet["syllable"] == 0, "tags"].item() == "rear, up"
    for column in ("explorer_speed", "explorer_duration", "explorer_duration_p95", "explorer_heading_cos",
                   "explorer_instances"):
        assert column in sheet.columns, column
    assert "crowd_movie" in sheet.columns
    instances = pd.read_csv(explorer.spreadsheet_file(project).with_name("instances.csv"))
    assert len(instances) == len(syllable_results.explorer(project).instances)


# ------------------------------------------------------------------------------- an edited spreadsheet


def _sheet(path, rows, columns=("syllable", "tags")):
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)
    return path


def test_tags_are_read_from_an_edited_copy_split_at_commas(tmp_path):
    from moseq2_viz.explorer import read_tags_file

    path = _sheet(tmp_path / "copy.csv", [[0, "rear, up ,rear"], [1, ""], [None, "ignored"], ["2.0", "groom"]])

    assert read_tags_file(path) == {0: ["rear", "up"], 1: [], 2: ["groom"]}


def test_an_edited_copy_that_cant_be_used_says_what_to_change(tmp_path):
    from moseq2_viz.explorer import read_tags_file

    missing = tmp_path / "gone.csv"
    with pytest.raises(ExpectedError) as raised:
        read_tags_file(missing)
    assert str(raised.value) == f"The tags file {missing} doesn't exist."

    no_tags = _sheet(tmp_path / "no_tags.csv", [[0, "x"]], columns=("syllable", "name"))
    with pytest.raises(ExpectedError) as raised:
        read_tags_file(no_tags)
    assert str(raised.value).startswith(f"The tags file {no_tags} has no `tags` column")

    words = _sheet(tmp_path / "words.csv", [["rear", "x"]])
    with pytest.raises(ExpectedError) as raised:
        read_tags_file(words)
    assert str(raised.value) == (f'In the tags file {words}, the syllable column holds "rear" where a syllable\'s '
                                 "number belongs.")
    assert raised.value.fix.endswith(f"then run `moseq2 syllable-explorer --tags {words}` again.")

    twice = _sheet(tmp_path / "twice.csv", [[3, "a"], [3, "b"]])
    with pytest.raises(ExpectedError) as raised:
        read_tags_file(twice)
    assert str(raised.value) == f"The tags file {twice} gives syllable 3 more than one row of tags."

    unknown = _sheet(tmp_path / "unknown.csv", [[40, "a"], [41, "b"], [42, "c"]])
    with pytest.raises(ExpectedError) as raised:
        read_tags_file(unknown, syllables=range(10))
    assert str(raised.value).startswith(f"The tags file {unknown} tags the 3 syllables listed below, and the "
                                        "syllables to tag are numbered 0 to 9")
    assert raised.value.items == ["40", "41", "42"]
