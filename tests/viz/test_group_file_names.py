"""Group names in Analysis's files: any name a lab types is written on any system.

A group is whatever a person types in Assign groups ("Shank3 -/-", "5 mg/kg",
"WT"), and Analysis writes files named after each group: its transition
matrix and syllable counts, and, with crowd movies rendered per group, a folder
of movies. ``moseq2_viz.steps.group_file_names`` gives the form of each name a
file or folder name holds: a slash or a space can't be in a file name, and two
groups whose names differ only in case ("WT", "wt") would share a file on a
file system that ignores case (macOS, Windows). The files hold numbers as 1.x
wrote them, so a 1.x script reading them with pandas still does; the name stays
as typed on the figures and in the record.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_projects import analysis_files, light_copy
from moseq2_common.yaml import read_yaml, write_config

#: Groups as a lab might type them, two differing only in case.
TYPED = ("Shank3 -/-", "WT", "wt")


def _regroup(groups: dict[str, str]) -> dict[str, str]:
    """Each recording of ``groups`` (by uuid or key, in order) in one of ``TYPED`` in turn."""
    return {item: TYPED[i % len(TYPED)] for i, item in enumerate(sorted(groups))}


def test_a_name_becomes_one_a_file_can_have():
    from moseq2_viz.steps import group_file_names

    names = group_file_names(["Shank3 -/-", "5 mg/kg", "WT", "wt", "Wt", "CON", "..", " saline ", "x" * 100,
                              "amph", "groupe.v2"])

    assert names == {
        "Shank3 -/-": "Shank3_-_-",
        "5 mg/kg": "5_mg_kg",
        "WT": "WT",
        "Wt": "Wt_2",
        "wt": "wt_3",
        "CON": "CON_",
        "..": "group",
        " saline ": "saline",
        "x" * 100: "x" * 64,
        "amph": "amph",
        "groupe.v2": "groupe.v2",
    }
    # no two share a file, even where case is ignored
    assert len({name.casefold() for name in names.values()}) == len(names)


def test_the_same_groups_get_the_same_names_whatever_their_order():
    from moseq2_viz.steps import group_file_names

    assert group_file_names(["wt", "WT", "Shank3 -/-"]) == group_file_names(["Shank3 -/-", "WT", "wt"])


def test_transition_matrices_name_each_file_safely_and_write_it_as_1x_did(analysis_project_1_6, tmp_path,
                                                                         monkeypatch):
    """Each group's matrix and counts are written under the safe form of its name, as 1.x wrote them: the matrix
    numbers only, the counts under 1.x's comment line naming their columns, so ``numpy.loadtxt`` and 1.x's
    ``pandas.read_csv(path, header=None)`` read each. The figure titles each matrix with the name as typed, and
    the record notes each name with its file's."""
    from moseq2_viz import steps

    model, extractions, _, groups = analysis_files(analysis_project_1_6)
    drawn = []
    real = steps.save_figure

    def kept(figure, *args, **kwargs):
        drawn.append(figure)
        return real(figure, *args, **kwargs)

    monkeypatch.setattr(steps, "save_figure", kept)
    result = steps.transition_matrices(model, extractions, tmp_path / "analysis",
                                       tmp_path / "analysis" / "plots" / "transition_matrices", max_syllable=10,
                                       groups=_regroup(groups))

    folder = tmp_path / "analysis"
    assert sorted(result.matrices) == sorted(TYPED)
    assert {group: path.name for group, path in result.matrices.items()} == {
        "Shank3 -/-": "Shank3_-_-_bigram_transition_matrix.csv", "WT": "WT_bigram_transition_matrix.csv",
        "wt": "wt_2_bigram_transition_matrix.csv"}
    assert {group: path.name for group, path in result.counts.items()} == {
        "Shank3 -/-": "Shank3_-_-_syllable_counts.csv", "WT": "WT_syllable_counts.csv",
        "wt": "wt_2_syllable_counts.csv"}
    assert sorted(path.name for path in folder.glob("*.csv")) == sorted(
        [path.name for path in result.matrices.values()] + [path.name for path in result.counts.values()])
    for group in TYPED:
        matrix, counts = result.matrices[group], result.counts[group]
        assert not [line for line in matrix.read_text(encoding="utf-8").splitlines() if line.startswith("#")]
        assert [line for line in counts.read_text(encoding="utf-8").splitlines() if line.startswith("#")] == [
            "# syllable id,counts"]
        numbers = np.loadtxt(matrix, delimiter=",")
        assert numbers.shape == (10, 10)
        # pandas' default float parser can land one unit in the last place away from numpy's
        np.testing.assert_allclose(pd.read_csv(matrix, header=None).to_numpy(), numbers, rtol=1e-15, atol=0)
        counted = np.loadtxt(counts, delimiter=",")
        assert counted.shape[1] == 2
        read = pd.read_csv(counts, header=None)
        assert read.iloc[0].tolist() == ["# syllable id", "counts"]
        np.testing.assert_array_equal(read.iloc[1:].to_numpy(dtype=float), counted)
    (figure,) = drawn
    assert sorted(axes.get_title() for axes in figure.axes if axes.get_title()) == sorted(TYPED)
    record = read_yaml(str(folder / "plots" / "transition_matrices.yaml"))
    assert record["notes"]["group_files"] == {"Shank3 -/-": "Shank3_-_-", "WT": "WT", "wt": "wt_2"}


def test_analysis_with_such_groups_is_up_to_date_once_run(analysis_project_1_6, tmp_path, monkeypatch):
    """A project whose groups need safe names: its transition matrices, once written, are up to date, and the
    status finds their files."""
    from moseq2_viz import project as analysis

    project = light_copy(analysis_project_1_6, tmp_path / "project")
    config = read_yaml(str(project.config_file))
    config["groups"] = _regroup(config["groups"])
    write_config(config, str(project.config_file))
    real = analysis._parts
    monkeypatch.setattr(analysis, "_parts",
                        lambda ctx, crowd: [part for part in real(ctx, crowd) if part.key == "transition_matrices"])

    run = analysis.analyze(project, even_if_out_of_date=True)

    assert run.written == ["transition_matrices"] and sorted(run.groups) == sorted(TYPED)
    assert analysis.status_by_part(project).parts == {"transition_matrices": "current"}
    folder = analysis.analysis_folder(project)
    assert {path.name for path in folder.glob("*_syllable_counts.csv")} == {
        "Shank3_-_-_syllable_counts.csv", "WT_syllable_counts.csv", "wt_2_syllable_counts.csv"}


def test_crowd_movies_rendered_per_group_get_a_folder_each(monkeypatch, tmp_path):
    """With ``separate_by`` groups, each group's movies go in a folder named by the safe form of its name; the
    movies found are still listed under the name as typed."""
    import moseq2_viz.io.video as video
    from moseq2_viz.model.util import make_separate_crowd_movies

    rendered = {}

    def write_crowd_movies(sorted_index, config_data, ordering, labels, label_uuids, output_dir, label=""):
        rendered[label] = Path(output_dir)
        return [str(Path(output_dir) / "syllable_00.mp4")]

    monkeypatch.setattr(video, "write_crowd_movies", write_crowd_movies)
    keys = {"Shank3 -/-": ["a"], "WT": ["b"], "wt": ["c"]}
    index = {"files": {uuid: {"path": (f"{uuid}.h5",)} for uuid in "abc"}, "pca_path": ""}
    labels = {uuid: np.zeros(5, int) for uuid in "abc"}

    found = make_separate_crowd_movies({}, index, keys, labels, str(tmp_path), [0])

    assert sorted(found) == sorted(keys)
    assert {label: path.name for label, path in rendered.items()} == {
        "Rendering crowd movies (Shank3 -/-)": "Shank3_-_-", "Rendering crowd movies (WT)": "WT",
        "Rendering crowd movies (wt)": "wt_2"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["Shank3_-_-", "WT", "wt_2"]
    json.dumps(found)
