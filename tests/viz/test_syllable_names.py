"""Name syllables' project layer (``moseq2_viz.names``) and where syllable names live (``moseq2_viz.labels``).

The names of the project's model's syllables are one file, ``syll_info.yaml`` in
the model's analysis folder, keyed by syllable number, each entry ``{"label":
name}``, with its record beside it naming the model. ``save_syllable_names``
saves names as typed (an empty one clears), and ``syllable_names`` gives only
the names saved for the model as it is now: names saved before Fit model ran
again are reported, never given as this model's, and saving refuses to add to
them until they are cleared.

Name syllables shows the syllables the fit's run computed results for, group by
group, with their key numbers (``page``), cut at another threshold for
exploring; it computes results a model lacks (a model fitted before the run
computed them) holding Fit model's lock and its own (``compute_results``), and
exports a spreadsheet of the syllables' numbers, names, groups and statistics
with the tables behind them (``write_spreadsheet``), which Fit model's run
writes too once its results are done (``after_fit``). On the command line it
reads names back from an edited copy of that spreadsheet (``read_names_file``,
``name_syllables``). The step is declared to the judgement of whether each
step's output is up to date: it waits for Fit model, says how many syllables
have names, and reads out of date once Fit model runs again.

The fits are of the small synthetic projects of ``apply_projects`` (PCA run, so
every step before Name syllables is up to date) and ``model_projects`` (a
synthetic PCA, for a model with no syllables' results), in this process.
"""

from __future__ import annotations

import csv
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from apply_projects import fitted_project
from model_projects import model_project
from reporting import CollectingReporter

from moseq2_common.errors import ExpectedError, StepRunning
from moseq2_common.project import Project, step_lock
from moseq2_common.records import read_record, sidecar_path
from moseq2_common.yaml import read_yaml, write_yaml

#: The tables Name syllables exports, as files.
EXPORTS = ["bouts.csv", "grouped_together.csv", "groups.csv", "similarity.csv", "syllables.csv",
           "syllables_by_recording.csv"]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A synthetic project run through Train PCA, Scores and changepoints and Fit model, its syllables' results
    computed after the fit, so that every step before Name syllables is up to date."""
    from moseq2_viz.names import after_fit

    return fitted_project(tmp_path_factory.mktemp("syllable_names") / "project", after=after_fit)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A synthetic project whose model was fitted with no syllables' results, as before the run computed them."""
    from moseq2_model import project as model

    project = model_project(tmp_path_factory.mktemp("syllable_names_bare") / "project")
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    return project


@pytest.fixture
def copy(fitted, tmp_path):
    """A copy of the fitted project, for a test to change."""
    shutil.copytree(fitted.folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _shown(project) -> list[int]:
    from moseq2_viz import syllable_results

    return [int(s) for s in syllable_results.summary(project)["syllable"]]


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _refit(project: Project) -> None:
    """Make the model read as fitted again: its record says it ended a minute later."""
    record_file = Path(project.folder) / "models" / "model.yaml"
    record = read_yaml(str(record_file))
    record["ended"] = (datetime.fromisoformat(str(record["ended"])) + timedelta(minutes=1)).isoformat()
    write_yaml(record, str(record_file))


def _age_names(project) -> None:
    """Make the saved names read as given for an earlier fit: their record names the model as it ended a minute
    before it did."""
    from moseq2_common.records import sidecar_path
    from moseq2_viz.labels import names_file

    record_file = sidecar_path(names_file(project))
    record = read_yaml(str(record_file))
    run = record["inputs"][0]["run"]
    run["ended"] = (datetime.fromisoformat(str(run["ended"])) - timedelta(minutes=1)).isoformat()
    write_yaml(record, str(record_file))


def _status(project) -> tuple[str, str]:
    from moseq2_app.status import step_status

    found = step_status(project, "name-syllables")
    return found.state, found.text


# ------------------------------------------------------------------------------- where names live


def test_names_are_saved_as_typed_in_the_analysis_folder_with_a_record_naming_the_model(copy):
    from moseq2_viz import labels

    saved = labels.save_syllable_names(copy, {0: "  rear ", 1: "dart"})
    path = Path(copy.folder) / "models" / "model" / "syll_info.yaml"

    assert saved == {0: "rear", 1: "dart"}
    assert labels.names_file(copy) == path
    assert read_yaml(str(path)) == {0: {"label": "rear"}, 1: {"label": "dart"}}
    assert [entry["path"] for entry in labels.labelled_in(path)] == [str(Path(copy.folder) / "models" / "model.p")]
    assert read_record(path)["step"] == labels.SYLLABLE_LABELS_STEP
    assert labels.syllable_names(copy).names == {0: "rear", 1: "dart"}

    # an empty name clears that syllable's; the others stay
    assert labels.save_syllable_names(copy, {1: ""}) == {0: "rear"}
    assert labels.syllable_names(copy).names == {0: "rear"}


def test_saving_the_names_already_saved_writes_nothing(copy):
    from moseq2_viz import labels

    labels.save_syllable_names(copy, {2: "groom"})
    path = labels.names_file(copy)
    before = (path.stat().st_mtime_ns, sidecar_path(path).stat().st_mtime_ns)
    assert labels.save_syllable_names(copy, {2: "groom"}) == {2: "groom"}
    assert (path.stat().st_mtime_ns, sidecar_path(path).stat().st_mtime_ns) == before


def test_other_keys_an_entry_holds_are_kept(copy):
    from moseq2_viz import labels

    path = labels.names_file(copy)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml({3: {"label": "", "desc": "a slow turn"}}, str(path))
    labels.save_syllable_names(copy, {3: "turn"})
    assert read_yaml(str(path)) == {3: {"label": "turn", "desc": "a slow turn"}}


def test_names_given_before_the_model_was_fitted_again_are_reported_and_never_added_to(copy):
    from moseq2_viz import labels

    labels.save_syllable_names(copy, {0: "rear", 1: "dart"})
    _refit(copy)
    found = labels.syllable_names(copy)

    assert found.names == {}
    assert found.earlier["count"] == 2 and found.earlier["fitted"]
    with pytest.raises(labels.EarlierNames) as caught:
        labels.save_syllable_names(copy, {2: "groom"})
    assert "were given for the model fitted" in caught.value.message
    assert caught.value.fix.startswith("press Clear the old names in Name syllables")
    assert caught.value.command_line_fix.startswith("run `moseq2 name-syllables --clear-old-names`")
    assert read_yaml(str(labels.names_file(copy))) == {0: {"label": "rear"}, 1: {"label": "dart"}}

    assert labels.clear_earlier_names(copy) == 2
    assert not labels.names_file(copy).exists() and not sidecar_path(labels.names_file(copy)).exists()
    assert labels.save_syllable_names(copy, {2: "groom"}) == {2: "groom"}
    assert labels.clear_earlier_names(copy) == 0, "names for the model as it is now are not cleared"


def test_names_with_no_record_fit_whatever_model_is_there(copy):
    from moseq2_viz import labels

    path = labels.names_file(copy)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml({0: {"label": "rear"}, 4: "walk"}, str(path))
    assert labels.syllable_names(copy).names == {0: "rear", 4: "walk"}
    assert _status(copy) == ("current", f"2 of the {len(_shown(copy))} syllables named.")


def test_without_a_model_there_is_nothing_to_name(tmp_path):
    from moseq2_viz import labels

    project = model_project(tmp_path / "project")
    assert labels.syllable_names(project).names == {}
    with pytest.raises(ExpectedError) as caught:
        labels.save_syllable_names(project, {0: "rear"})
    assert caught.value.message == labels.NO_MODEL


# ------------------------------------------------------------------------------- the judgement


def test_the_step_waits_for_fit_model_then_counts_the_names_and_is_out_of_date_after_a_refit(tmp_path, copy):
    from moseq2_viz import labels

    waiting = model_project(tmp_path / "waiting")
    assert _status(waiting) == ("blocked", "Waiting for Fit model, which hasn't been run yet. Run it first.")

    n = len(_shown(copy))
    assert _status(copy) == ("none", "No syllables named yet.")
    labels.save_syllable_names(copy, {0: "rear"})
    assert _status(copy) == ("current", f"1 of the {n} syllables named.")
    labels.save_syllable_names(copy, {0: ""})
    assert _status(copy) == ("none", "No syllables named yet."), "a names file naming nothing names nothing"

    labels.save_syllable_names(copy, {0: "rear", 1: "dart"})
    _age_names(copy)
    state, text = _status(copy)
    assert state == "stale"
    assert text.startswith("Out of date: Fit model ran again since the syllable names were given ("), text


# ------------------------------------------------------------------------------- what the page shows


def test_the_page_shows_every_syllable_once_group_by_group_with_its_key_numbers(fitted):
    from moseq2_viz import names, syllable_results

    page = names.page(fitted)
    summary = syllable_results.summary(fitted).set_index("syllable")
    shown = _shown(fitted)

    assert [item["syllable"] for item in page.syllables] == shown
    for item in page.syllables:
        row = summary.loc[item["syllable"]]
        assert item["usage"] == pytest.approx(row["share_of_bouts"])
        assert item["median_s"] == pytest.approx(row["median_bout_s"])
        assert item["speed"] == pytest.approx(row["speed_mm_s"])
        assert item["height"] == pytest.approx(row["height_mm"])
        assert item["movie"] == (syllable_results.crowd_movie(fitted, item["syllable"]) is not None)
    grouped = [s for group in page.groups for s in group["syllables"]]
    assert sorted(grouped) == shown, "every syllable is in one group or among those in no group"
    numbers = [group["number"] for group in page.groups]
    assert numbers == sorted(n for n in numbers if n is not None) + [None] * numbers.count(None)
    assert page.tau == page.fitted_tau == pytest.approx(0.9)
    assert page.missing == [] and page.added == []


def test_cutting_the_groups_at_another_threshold_saves_nothing(copy):
    from moseq2_viz import names
    from moseq2_viz.syllable_files import results_folder

    folder = results_folder(copy)
    before = {path: path.stat().st_mtime_ns for path in folder.rglob("*") if path.is_file()}
    page = names.page(copy, 0.5)

    assert page.tau == pytest.approx(0.5) and page.fitted_tau == pytest.approx(0.9)
    assert sorted(s for group in page.groups for s in group["syllables"]) == _shown(copy)
    assert {path: path.stat().st_mtime_ns for path in folder.rglob("*") if path.is_file()} == before


def test_the_page_names_the_recordings_labelled_after_the_fit(copy):
    from moseq2_viz import names
    from moseq2_viz.project import _index

    files = _index(copy, quiet=True)["files"]
    record_file = Path(copy.folder) / "models" / "model.yaml"
    record = read_yaml(str(record_file))
    record.setdefault("notes", {})["applied"] = {"notes": {"uuids": [str(files[0]["uuid"])]}}
    write_yaml(record, str(record_file))

    assert names.page(copy).added == [files[0]["key"]]


# ------------------------------------------------------------------------------- computing what is missing


def test_a_model_without_results_has_them_computed_holding_both_locks(bare, tmp_path):
    from moseq2_viz import names
    from moseq2_viz.syllable_files import STAGES

    shutil.copytree(bare.folder, tmp_path / "project")
    project = Project.at(tmp_path / "project")
    assert names.missing_results(project) == list(STAGES)
    assert names.page(project).syllables == []

    for step in ("fit-model", "name-syllables"):
        with step_lock(project, step), pytest.raises(StepRunning):
            names.compute_results(project, reporter=CollectingReporter())
    reporter = CollectingReporter()
    done = names.compute_results(project, reporter=reporter)

    assert done.written == list(STAGES)
    assert names.missing_results(project) == []
    assert sorted(path.name for path in (Path(project.folder) / "exports" / "name-syllables").iterdir()) == EXPORTS
    assert not (Path(project.folder) / ".moseq2" / "fit-model.running").exists()
    assert not (Path(project.folder) / ".moseq2" / "name-syllables.running").exists()


# ------------------------------------------------------------------------------- the exports


def test_fit_models_run_writes_the_spreadsheet_once_its_results_are_done(fitted):
    from moseq2_viz import syllable_results

    folder = Path(fitted.folder) / "exports" / "name-syllables"
    assert sorted(path.name for path in folder.iterdir()) == EXPORTS

    sheet = _rows(folder / "syllables.csv")
    summary = syllable_results.summary(fitted)
    columns = list(sheet[0])
    assert columns[:3] == ["syllable", "name", "group"]
    assert columns[3:-1] == list(summary.columns.drop("syllable")) and columns[-1] == "crowd_movie"
    assert [int(row["syllable"]) for row in sheet] == _shown(fitted)
    for row in sheet:
        movie = syllable_results.crowd_movie(fitted, int(row["syllable"]))
        assert row["crowd_movie"] == ("" if movie is None else movie.relative_to(fitted.folder).as_posix())

    by_recording = _rows(folder / "syllables_by_recording.csv")
    assert list(by_recording[0])[:5] == ["recording", "uuid", "syllable", "name", "group"]
    bouts = _rows(folder / "bouts.csv")
    assert {int(row["syllable"]) for row in bouts} <= set(_shown(fitted)) and "shown" not in bouts[0]
    groups = _rows(folder / "groups.csv")
    assert list(groups[0])[:3] == ["group", "syllables", "size"] and groups[0]["cut"] == "0.9"
    together = _rows(folder / "grouped_together.csv")
    assert [row["syllable"] for row in together] == [column for column in together[0] if column != "syllable"]


def test_the_spreadsheet_carries_the_names_and_groups(copy):
    from moseq2_viz import labels, names

    labels.save_syllable_names(copy, {0: "rear"})
    names.write_spreadsheet(copy)
    page = names.page(copy)
    groups = {s: group["number"] for group in page.groups for s in group["syllables"]}
    sheet = _rows(names.spreadsheet_file(copy))

    assert [row["name"] for row in sheet] == ["rear" if int(row["syllable"]) == 0 else "" for row in sheet]
    assert [row["group"] for row in sheet] == [
        "" if groups[int(row["syllable"])] is None else str(groups[int(row["syllable"])]) for row in sheet]


# ------------------------------------------------------------------------------- names from an edited spreadsheet


def _write(path: Path, rows: list[list], encoding="utf-8-sig") -> Path:
    with path.open("w", newline="", encoding=encoding) as stream:
        csv.writer(stream).writerows(rows)
    return path


def test_an_edited_spreadsheet_gives_each_syllables_name(tmp_path):
    from moseq2_viz.names import read_names_file

    path = _write(tmp_path / "names.csv", [["syllable", "Name", "usage"], ["0", " rear ", "0.2"], ["1", "", "0.1"],
                                            ["", "a note", ""], ["2.0", "dart", ""]])
    assert read_names_file(path) == {0: "rear", 1: "", 2: "dart"}

    saved = _write(tmp_path / "excel.csv", [["syllable", "name"], ["0", "élan"]], encoding="cp1252")
    assert read_names_file(saved) == {0: "élan"}, "a spreadsheet program's own encoding reads too"


@pytest.mark.parametrize("rows, start", [
    ([["number", "label"], ["0", "rear"]], "The names file {path} has no `syllable` or `name` column"),
    ([["syllable", "label"], ["0", "rear"]], "The names file {path} has no `name` column"),
    ([["syllable", "name"], ["zero", "rear"], ["1.5", "dart"]],
     'In the names file {path}, the syllable column holds "zero" and "1.5" where'),
    ([["syllable", "name"], ["0", "rear"], ["0", "dart"]],
     "The names file {path} gives syllable 0 more than one name."),
])
def test_an_edited_spreadsheet_that_cant_say_which_name_is_whose_stops(tmp_path, rows, start):
    from moseq2_viz.names import read_names_file

    path = _write(tmp_path / "names.csv", rows)
    with pytest.raises(ExpectedError) as caught:
        read_names_file(path)
    assert caught.value.message.startswith(start.format(path=path)), caught.value.message
    assert caught.value.fix.endswith(f"then run `moseq2 name-syllables --names {path}` again.")


def test_an_edited_spreadsheet_naming_syllables_there_are_none_of_stops_with_them_last(tmp_path):
    from moseq2_viz.names import read_names_file

    path = _write(tmp_path / "names.csv", [["syllable", "name"], ["0", "a"], ["7", "b"], ["8", "c"], ["9", "d"]])
    with pytest.raises(ExpectedError) as caught:
        read_names_file(path, syllables=range(5))
    assert caught.value.message == (f"The names file {path} names the 3 syllables listed below, and the syllables to "
                                    "name are numbered 0 to 4, the 5 that make up 99% of the times syllables occur.")
    assert caught.value.items == ["7", "8", "9"]

    with pytest.raises(ExpectedError) as caught:
        read_names_file(tmp_path / "missing.csv")
    assert caught.value.message == f"The names file {tmp_path / 'missing.csv'} doesn't exist."


def test_name_syllables_saves_the_names_an_edited_copy_gives_and_exports_them(copy, tmp_path):
    from moseq2_viz import labels, names

    first = names.name_syllables(copy)
    assert first.computed is None and first.changed == 0 and first.names.names == {}
    sheet = _rows(names.spreadsheet_file(copy))
    edited = [["syllable", "name", "group"]] + [[row["syllable"], "rear" if row["syllable"] == "0" else "",
                                                 row["group"]] for row in sheet]
    path = _write(tmp_path / "edited.csv", edited)

    done = names.name_syllables(copy, names_file=path)
    assert done.changed == 1 and done.names.names == {0: "rear"}
    assert labels.syllable_names(copy).names == {0: "rear"}
    assert _rows(names.spreadsheet_file(copy))[0]["name"] == "rear"
    assert names.name_syllables(copy, names_file=path).changed == 0
