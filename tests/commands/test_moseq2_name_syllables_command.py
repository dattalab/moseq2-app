"""``moseq2 name-syllables`` in a project folder.

It writes the spreadsheet of the syllables' numbers, names, groups and
statistics to ``exports/name-syllables/syllables.csv`` (with the tables behind
it beside it), computing the syllables' statistics, crowd movies and groups
first when the model has none, then lists the groups of similar syllables, each
syllable with its name, and says how many have names and how to name the rest.
``--names FILE`` saves the names an edited copy of the spreadsheet gives, as the
notebook's Name syllables step saves them; ``--clear-old-names`` deletes names
given for an earlier fit, which it warns of until then, refusing to save new
names beside them. Outside a project, without a model, and with a spreadsheet
that can't say which name is whose, it stops saying what to do.
"""

from __future__ import annotations

import csv
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

# Importing Fit model's project layer starts JAX, which logs a line; done here, before any command (see
# test_moseq2_show_status_command.py).
import moseq2_model.project  # noqa: F401
from apply_projects import fitted_project
from model_projects import model_project

from moseq2_app.cli import cli
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A synthetic project run through Train PCA, Scores and changepoints and Fit model with no syllables' results,
    as before the run computed them."""
    return fitted_project(tmp_path_factory.mktemp("name_syllables_command") / "project")


@pytest.fixture(scope="module")
def named(bare, tmp_path_factory):
    """The same project after a first `moseq2 name-syllables`, which computed the results, and what it printed."""
    folder = tmp_path_factory.mktemp("name_syllables_named") / "project"
    shutil.copytree(bare.folder, folder)
    return Project.at(folder), _run(["name-syllables"], folder)


@pytest.fixture
def project(named, tmp_path):
    shutil.copytree(named[0].folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _sheet(project) -> list[dict]:
    with (Path(project.folder) / "exports" / "name-syllables" / "syllables.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _edited(project, path: Path, names: dict) -> Path:
    """An edited copy of the spreadsheet at ``path``: ``names`` typed into its name column."""
    rows = _sheet(project)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "name": names.get(int(row["syllable"]), row["name"])})
    return path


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


def test_a_first_run_computes_the_missing_results_writes_the_spreadsheet_and_lists_the_groups(named):
    from moseq2_viz import names

    project, result = named
    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    sheet = names.spreadsheet_file(project)
    n = len(_sheet(project))

    for title in ("each syllable's statistics", "each syllable's crowd movie", "the groups of similar syllables",
                  "each group's movie"):
        assert f"Wrote {title}." in lines
    assert (f"Wrote the spreadsheet of the syllables' numbers, names, groups and statistics to {sheet}; the other "
            "tables are beside it.") in lines
    assert f"The {n} syllables, with similar ones grouped together:" in lines
    listed = [line for line in lines if line.startswith(("  Group ", "  In no group: "))]
    numbers = [int(s) for line in listed for s in line.split(": ", 1)[1].split(", ")]
    assert sorted(numbers) == list(range(n))
    assert lines[-1] == (f"0 of the {n} syllables have names. To name the others, write each one's name in the name "
                         f"column of a copy of {sheet}, then run `moseq2 name-syllables --names <the copy>`.")


def test_names_from_an_edited_copy_are_saved_and_listed(project, tmp_path):
    from moseq2_viz import labels

    edited = _edited(project, tmp_path / "edited.csv", {0: "rear", 1: "dart"})
    result = _run(["name-syllables", "--names", edited], project.folder)

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert lines[0] == f"Saved 2 names from {edited} to {labels.names_file(project)}."
    assert labels.syllable_names(project).names == {0: "rear", 1: "dart"}
    assert [row["name"] for row in _sheet(project)][:2] == ["rear", "dart"]
    assert any("0 (rear)" in line for line in lines) and any("1 (dart)" in line for line in lines)

    again = _run(["name-syllables", "--names", edited], project.folder)
    assert again.stderr.splitlines()[0] == f"Nothing to save: the names in {edited} are the ones already saved."


def test_every_syllable_named_says_how_to_change_them(project, tmp_path):
    from moseq2_viz.names import spreadsheet_file

    n = len(_sheet(project))
    edited = _edited(project, tmp_path / "edited.csv", {s: f"move {s}" for s in range(n)})
    result = _run(["name-syllables", "--names", edited], project.folder)

    assert result.stderr.splitlines()[-1] == (
        f"All {n} syllables have names. To change them, edit the name column of a copy of {spreadsheet_file(project)}, "
        "then run `moseq2 name-syllables --names <the copy>`.")


def test_names_from_an_earlier_fit_are_warned_of_refused_and_cleared_on_request(project, tmp_path):
    from moseq2_viz import labels

    labels.save_syllable_names(project, {0: "rear"})
    _age_names(project)
    names_file = labels.names_file(project)

    warned = _run(["name-syllables"], project.folder)
    assert warned.exit_code == 0, warned.output
    assert any(line.startswith(f"Warning: The syllable names in {names_file} were given for the model fitted")
               and line.endswith(f"To fix it: run `moseq2 name-syllables --clear-old-names`, after copying "
                                 f"{names_file} somewhere safe if you want to keep them.")
               for line in warned.stderr.splitlines()), warned.stderr

    edited = _edited(project, tmp_path / "edited.csv", {1: "dart"})
    refused = _run(["name-syllables", "--names", edited], project.folder)
    assert refused.exit_code == 1
    assert refused.stderr.splitlines()[-1] == (f"To fix it: run `moseq2 name-syllables --clear-old-names`, after "
                                               f"copying {names_file} somewhere safe if you want to keep them.")

    cleared = _run(["name-syllables", "--clear-old-names", "--names", edited], project.folder)
    assert cleared.exit_code == 0, cleared.output
    assert cleared.stderr.splitlines()[:2] == ["Cleared the names of 1 syllable given for an earlier fit of the model.",
                                               f"Saved 1 name from {edited} to {names_file}."]
    assert labels.syllable_names(project).names == {1: "dart"}


def test_a_spreadsheet_that_cant_say_which_name_is_whose_stops_before_anything_is_saved(project, tmp_path):
    from moseq2_viz import labels

    path = tmp_path / "names.csv"
    path.write_text("number,label\n0,rear\n", encoding="utf-8")
    result = _run(["name-syllables", "--names", path], project.folder)

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        f"Error: The names file {path} has no `syllable` or `name` column, so it can't be told which name belongs "
        "to which syllable.",
        "To fix it: keep the `syllable` and `name` columns of the spreadsheet `moseq2 name-syllables` writes (other "
        f"columns are ignored), then run `moseq2 name-syllables --names {path}` again."]
    assert labels.syllable_names(project).names == {}


def test_outside_a_project_or_without_a_model_it_says_what_to_do(tmp_path):
    outside = _run(["name-syllables"], tmp_path)
    assert outside.exit_code == 1
    assert outside.stderr.splitlines()[0] == (f"Error: `moseq2 name-syllables` runs in a project folder, and "
                                              f"{tmp_path} has no config.yaml.")

    project = model_project(tmp_path / "project")
    no_model = _run(["name-syllables"], project.folder)
    assert no_model.exit_code == 1
    assert no_model.stderr.splitlines() == [
        "Error: There are no syllables to name: this project has no model yet.",
        "To fix it: fit one with `moseq2 fit-model` (or the notebook's Fit model step) first."]


def test_show_status_has_name_syllables_as_step_8(project, tmp_path):
    from moseq2_viz import labels

    labels.save_syllable_names(project, {0: "rear"})
    result = _run(["show-status"], project.folder)
    lines = [line for line in result.stdout.splitlines() if line[:3] in ("7. ", "8. ", "9. ")]
    assert lines[1] == f"8. Name syllables: 1 of the {len(_sheet(project))} syllables named."
    assert lines[2].startswith("9. Assign groups: ")
