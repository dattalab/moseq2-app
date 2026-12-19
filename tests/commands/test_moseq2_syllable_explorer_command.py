"""``moseq2 syllable-explorer``: the Syllable explorer on the command line.

It computes the syllables' results when the model's are missing, writes the
spreadsheet of the syllables' numbers, tags, measures and statistics to
``exports/syllable-explorer/syllables.csv``, and lists each syllable's tags;
``--tags FILE`` saves the tags an edited copy of that spreadsheet gives, to the
file the notebook's Syllable explorer saves them to.

The fits are of the small synthetic projects of ``apply_projects`` and
``model_projects``, in this process.
"""

from __future__ import annotations

import csv
import os
import shutil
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


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A synthetic project run through Fit model with no syllables' results, as before the run computed them."""
    return fitted_project(tmp_path_factory.mktemp("explorer_command") / "project")


@pytest.fixture(scope="module")
def explored(bare, tmp_path_factory):
    """The same project after a first `moseq2 syllable-explorer`, which computed the results, and what it
    printed."""
    folder = tmp_path_factory.mktemp("explorer_command_run") / "project"
    shutil.copytree(bare.folder, folder)
    return Project.at(folder), _run(["syllable-explorer"], folder)


@pytest.fixture
def project(explored, tmp_path):
    shutil.copytree(explored[0].folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _sheet(project) -> list[dict]:
    with (Path(project.folder) / "exports" / "syllable-explorer" / "syllables.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_a_first_run_computes_the_results_and_lists_the_syllables_with_their_tags(explored):
    from moseq2_viz import explorer

    project, result = explored
    rows = _sheet(project)
    lines = result.stderr.splitlines()
    sheet = Path(project.folder) / "exports" / "syllable-explorer" / "syllables.csv"

    assert result.exit_code == 0, result.output
    assert explorer.missing_results(project) == []
    assert f"Wrote the spreadsheet of the syllables' numbers, tags, measures and statistics to {sheet}; the other " \
           "tables are beside it." in lines
    assert f"The {len(rows)} syllables and their tags:" in lines
    k = sum(1 for row in rows if row["tags"])
    assert lines[-1].startswith(f"{k} of the {len(rows)} syllables have tags. To change them, edit the tags column "
                                f"of a copy of {sheet}")
    assert sorted(p.name for p in sheet.parent.glob("*.csv")) == sorted(f"{t}.csv" for t in explorer.EXPORT_TABLES)


def test_tags_from_an_edited_copy_are_saved(project, tmp_path):
    from moseq2_viz import explorer

    rows = _sheet(project)
    rows[0]["tags"] = "rear, up"
    rows[1]["tags"] = ""
    copy = tmp_path / "copy.csv"
    with copy.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:2])
    before = explorer.syllable_tags(project).tags

    result = _run(["syllable-explorer", "--tags", copy], project.folder)

    assert result.exit_code == 0, result.output
    found = explorer.syllable_tags(project)
    assert found.saved and found.tags[0] == ["rear", "up"] and found.tags[1] == []
    changed = sum(1 for s in (0, 1) if before.get(s, []) != found.tags[s])
    noun = "syllable" if changed == 1 else "syllables"
    assert f"Saved the tags of {changed} {noun} from {copy} to {found.file}." in result.stderr.splitlines()
    assert "  0: rear, up" in result.stderr.splitlines()
    assert _sheet(project)[0]["tags"] == "rear, up"


def test_a_tags_file_naming_syllables_the_model_lacks_is_refused(project, tmp_path):
    copy = tmp_path / "copy.csv"
    copy.write_text("syllable,tags\n900,rear\n", encoding="utf-8")

    result = _run(["syllable-explorer", "--tags", copy], project.folder)

    assert result.exit_code == 1
    assert result.stderr.splitlines()[0].startswith(f"Error: The tags file {copy} tags syllable 900, and the "
                                                    "syllables to tag are numbered 0 to ")


def test_outside_a_project_or_without_a_model_it_says_what_to_do(tmp_path):
    outside = _run(["syllable-explorer"], tmp_path)
    assert outside.exit_code == 1
    assert outside.stderr.splitlines()[0] == (f"Error: `moseq2 syllable-explorer` runs in a project folder, and "
                                              f"{tmp_path} has no config.yaml.")

    project = model_project(tmp_path / "project")
    no_model = _run(["syllable-explorer"], project.folder)
    assert no_model.exit_code == 1
    assert no_model.stderr.splitlines() == [
        "Error: This project has no fitted model yet, so there are no syllables to tag.",
        "To fix it: run Fit model first (`moseq2 fit-model`, or the notebook's Fit model step)."]


def test_show_status_has_the_syllable_explorer_as_step_8(project):
    from moseq2_viz import explorer

    explorer.save_syllable_tags(project, {0: ["rear"]})
    k = sum(1 for tags in explorer.syllable_tags(project).tags.values() if tags)
    result = _run(["show-status"], project.folder)
    lines = [line for line in result.stdout.splitlines() if line[:3] in ("7. ", "8. ", "9. ")]

    assert lines[1] == f"8. Syllable explorer: {k} of the {len(_sheet(project))} syllables tagged."
    assert lines[2].startswith("9. Assign groups: ")
