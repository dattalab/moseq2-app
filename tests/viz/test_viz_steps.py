"""Each part of the analysis is one function in ``moseq2_viz.steps``, called by the project layer.

``moseq2 analyze`` (and the notebook's Analysis step) runs
``moseq2_viz.project.analyze``, which hands each part's files, the recordings'
groups and its options object to its step in ``moseq2_viz.steps``, and writes
the figures into the model's analysis folder's ``plots/``. The file layer takes
files and a groups mapping, never a project. Its crowd movies
(``make_crowd_movies``) are the file layer's alone: Fit model renders each
syllable's crowd movie in a project.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from analysis_projects import light_copy

#: The steps ``analyze`` calls with an options object, that object's class in ``moseq2_viz.options`` and the
#: figure the step draws, in ``plots/``.
STEPS = {
    "plot_scalar_summary": ("ScalarSummaryOptions", "scalars"),
    "plot_group_position_heatmaps": ("HeatmapOptions", "group_heat_map"),
    "plot_verbose_position_heatmaps": ("HeatmapOptions", "session_heat_map"),
    "plot_transition_graph": ("TransitionGraphOptions", "transitions"),
    "plot_stats": ("StatsPlotOptions", "syll_stat"),
}

#: Every step of the file layer.
FILE_LAYER = ("make_df", "transition_matrices", "fingerprints", "make_crowd_movies", *STEPS)


@pytest.fixture(scope="module")
def called(analysis_project_1_6, tmp_path_factory):
    """``analyze`` run on a copy of the analysis project with every step replaced by a recorder of what it is
    given, positional and keyword."""
    import moseq2_viz.steps as steps
    from moseq2_viz.project import analyze

    project = light_copy(analysis_project_1_6, tmp_path_factory.mktemp("viz_steps") / "project")
    calls = {}

    def recorder(name):
        def record(*args, **kwargs):
            calls[name] = (args, kwargs)
        return record

    with pytest.MonkeyPatch.context() as patch:
        for name in FILE_LAYER:
            patch.setattr(steps, name, recorder(name))
        analyze(project, even_if_out_of_date=True)
    return project, calls


@pytest.mark.parametrize("step", STEPS)
def test_analyze_calls_each_step_with_its_options(step, called):
    import moseq2_viz.options as options

    _, calls = called
    args, kwargs = calls[step]
    given = [value for value in [*args, *kwargs.values()] if hasattr(value, "as_dict")]
    assert [type(value) for value in given] == [getattr(options, STEPS[step][0])]


@pytest.mark.parametrize("step", [step for step, (_, figure) in STEPS.items() if figure])
def test_each_figure_lands_in_the_analysis_folders_plots(step, called):
    project, calls = called
    args, _ = calls[step]
    plots = Path(project.folder) / "models" / "model" / "plots"
    assert Path(next(arg for arg in args if isinstance(arg, Path) and arg.parent == plots)) == plots / STEPS[step][1]


def test_the_file_layer_takes_files_not_a_project():
    """No step of ``moseq2_viz.steps`` takes a project, its bookkeeping file or a session index: each takes the
    files it reads, and the groups by uuid."""
    import moseq2_viz.steps as steps

    for name in FILE_LAYER:
        parameters = inspect.signature(getattr(steps, name)).parameters
        assert not {"project", "project_file", "index", "index_file", "sessions"} & set(parameters), name
        if name != "fingerprints":  # the one that compares no groups
            assert "groups" in parameters, name
    assert list(inspect.signature(steps.make_df).parameters) == ["model_file", "extractions", "scores_file",
                                                                 "output_folder", "groups", "record"]
