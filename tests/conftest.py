"""Fixtures shared by the whole suite.

The pipeline notebook's steps are a pipeline: each consumes the directory tree
the previous step wrote. Running that pipeline once per test is unaffordable,
and running all of it inside a single fixture turns any mid-pipeline break into
an error reported against whichever test happened to ask for it first.

So each step gets its own session-scoped fixture that depends on the previous
step's. The work happens once, and a failure inside one of them errors that
step's test and everything downstream, which is the right signal: the pipeline
stopped there. This file holds what every step needs.
"""

from __future__ import annotations

import os
import shutil

# Before anything imports matplotlib. Nothing here has a display.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

from fixtures import fetch_analysis_bundle, fetch_raw_sessions
from widgets import capture_display


@pytest.fixture
def displayed(monkeypatch):
    """Capture whatever moseq2-app hands to ``display()`` during this test."""
    return capture_display(monkeypatch)


@pytest.fixture(scope="session")
def raw_sessions():
    """The downloaded, read-only tier of four cut-down depth recordings."""
    return fetch_raw_sessions()


@pytest.fixture(scope="session")
def analysis_bundle():
    """The downloaded, read-only snapshot of a finished twenty-session project."""
    return fetch_analysis_bundle()


@pytest.fixture(scope="session")
def analysis_project(tmp_path_factory, analysis_bundle):
    """A writable copy of a finished project, for the tests of the analysis.

    This is where the analysis starts, and it is a different starting point
    from ``project``: twenty sessions extracted, decomposed and modeled,
    rather than four recordings and nothing else. The 1.5.0 extraction and
    modeling notebook produced it, so the suite reads it rather than
    building it. Eighty seconds of mouse yields syllables that are noise, and
    the dendrogram, the transition matrix and the group comparisons are only
    worth testing against syllables that are not.

    The bundle is a project 1.5.0 made; ``project_1_6_from_bundle`` lays the
    copy out as a 1.6 project, whose ``moseq2-project.yaml`` holds every path
    relative to the project folder, so the copy works wherever it landed.
    The tests of the analysis write into it.
    """
    from fixtures import project_1_6_from_bundle

    return project_1_6_from_bundle(analysis_bundle, tmp_path_factory.mktemp("analysis"))


@pytest.fixture(scope="session")
def analysis_project_1_6(tmp_path_factory, analysis_bundle):
    """A second copy of the finished project, never analyzed: what ``moseq2 analyze`` starts from.

    Shared and read-only: a test that writes into it takes its own copy
    (``analysis_projects.light_copy``), and a step run on its files writes
    elsewhere. Its model was fitted by 1.5.0, before records, so Fit model is
    out of date there, and Analysis asks whether to go ahead with the model as
    it is (``moseq2_common.project.EarlierOutOfDate``); a test that runs it
    answers yes (``even_if_out_of_date``, ``--even-if-out-of-date``).
    """
    from fixtures import project_1_6_from_bundle

    return project_1_6_from_bundle(analysis_bundle, tmp_path_factory.mktemp("analysis_1_6"))


@pytest.fixture(scope="session")
def analysis_started(analysis_project):
    """The project the analysis works in.

    Every later cell takes the project folder and reads what it needs from
    the project's ``moseq2-project.yaml``.
    """
    from moseq2_common.project import Project

    return Project.at(analysis_project)


@pytest.fixture(scope="session")
def analysis(analysis_project):
    """The model the analysis reads, and the folder its analysis goes in.

    The project's model (``moseq2_viz.project.model_file``), as the extraction
    and modeling notebook left it, and its analysis folder beside it, named
    after it (``moseq2_viz.project.analysis_folder``). Everything the analysis
    produces belongs to that model: the figures, the crowd movies, the syllable
    names and the tables, all inside its analysis folder.
    """
    from analysis_projects import ModelAnalysis
    from moseq2_common.project import Project
    from moseq2_viz.project import analysis_folder, model_file

    project = Project.at(analysis_project)
    folder = analysis_folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    return ModelAnalysis(project=project, model=model_file(project), folder=folder)


@pytest.fixture(scope="session")
def sorted_index(analysis):
    """The project's sessions, by uuid, as the analysis reads them.

    Built from ``moseq2-project.yaml`` and ``config.yaml``'s groups. Everything
    downstream addresses sessions by uuid, and this is where that mapping
    comes from.
    """
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.util import parse_index

    _, index = parse_index(session_index(analysis.project))
    return index


@pytest.fixture(scope="session")
def analyzed(tmp_path_factory, analysis_project_1_6):
    """``moseq2 analyze`` in a copy of the finished project: everything the analysis notebook computes, written once.

    Run in the project folder, as a person types it, with
    ``--even-if-out-of-date`` since the bundle's model is out of date
    (``analysis_project_1_6``), the command writes the
    syllable statistics, the transition matrices, the figures and a crowd
    movie of each syllable into the model's analysis folder, each with its
    record. The copy (``analysis_projects.light_copy``) keeps what it wrote
    apart from what the 1.x notebook cells write into ``analysis_project``.
    Returns the project, its model, its analysis folder and the command's
    result.
    """
    from click.testing import CliRunner

    from analysis_projects import Analyzed, light_copy
    from moseq2_app.cli import cli
    from moseq2_viz.project import analysis_folder, model_file

    project = light_copy(analysis_project_1_6, tmp_path_factory.mktemp("analyzed") / "project")
    before = os.getcwd()
    os.chdir(project.folder)
    try:
        result = CliRunner().invoke(cli, ["analyze", "--even-if-out-of-date"], prog_name="moseq2")
    finally:
        os.chdir(before)
    assert result.exit_code == 0, result.output
    return Analyzed(project=project, model=model_file(project), folder=analysis_folder(project), result=result)


@pytest.fixture(scope="session")
def made_df(analyzed):
    """Cell 4, first half: the dataframe and its statistics, as ``moseq2 analyze`` wrote them.

    Both are in the model's analysis folder as parquet, which reads back
    with the types they were written with, and as csv beside it.
    """
    from moseq2_viz.steps import MakeDfResult

    tables = [analyzed.folder / f"{name}.{suffix}" for name in ("moseq_df", "stats_df")
              for suffix in ("parquet", "csv")]
    return MakeDfResult(dataframe_file=analyzed.folder / "moseq_df.parquet",
                        stats_file=analyzed.folder / "stats_df.parquet", files=tables)


@pytest.fixture(scope="session")
def moseq_df(made_df):
    """Cell 4, second half: one row per frame, scalars beside syllable labels.

    The join the whole notebook rests on. Each recording's extraction
    scalars are read out of its h5 and lined up with the syllable the model
    assigned to that frame, so that every later question (which syllables
    does this group use, what is the mouse doing during one) is a groupby
    on this table.

    Big enough to be worth building once: seven hundred thousand rows over
    the fixture's twenty sessions.
    """
    import pandas as pd

    return pd.read_parquet(made_df.dataframe_file)


#: What ``moseq2 analyze`` computes the statistics with: usage as a probability
#: rather than a raw count, one row per session per syllable, syllables
#: numbered by how much they are used.
STATISTICS = {
    "count": "usage",
    "groupby": ["group", "uuid"],
    "usage_normalization": True,
    "syllable_key": "labels (usage sort)",
}


@pytest.fixture(scope="session")
def stats_df(made_df):
    """Cell 6: one row per session per syllable, as ``moseq2 analyze`` wrote it.

    Collapses the frame-by-frame table into the unit every later cell
    works in. How much each session used each syllable, how long its bouts
    lasted, and what the mouse's scalars looked like while it was doing
    it. The dendrogram, the fingerprint, the hypothesis tests and the
    transition graphs all read this.
    """
    import pandas as pd

    return pd.read_parquet(made_df.stats_file)


@pytest.fixture(scope="session")
def covered(analysis):
    """How many syllables the analysis looks at: the ones that occur most, which make up 99% of the times
    syllables occur in the model's labels (``moseq2_viz.project.covering``), as the Analysis step counts them.

    A model fitted with a hundred states uses some of them for a handful of
    frames. The transition matrices and the dendrogram take this as their
    ``max_syllables``, so they cover the syllables worth looking at.
    """
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.project import covering

    return covering(list(parse_model_results(str(analysis.model))["labels"]))


#: How cell 12 normalises its transition matrices: every entry is the share
#: of all transitions that went from one syllable to another.
TRANSITION_NORMALIZE = "bigram"


@pytest.fixture(scope="session")
def transitions(analysis, covered):
    """Cell 12's computing half: a matrix and a usage count per group.

    Usage says how often a syllable happens; a transition matrix says
    what it follows and what follows it. Two groups can use the same
    syllables equally often and string them together quite differently.

    Cell 12 draws these and cell 13 exports them, so the computation is
    shared.
    """
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.model.trans_graph import get_group_trans_mats, get_trans_graph_groups
    from moseq2_viz.model.util import parse_model_results, relabel_by_usage, report_group_changes

    model_data = parse_model_results(str(analysis.model))
    model_data["labels"] = relabel_by_usage(model_data["labels"], count="usage")[0]

    index = session_index(analysis.project)
    report_group_changes(model_data, index, str(analysis.model))
    label_group, uuids = get_trans_graph_groups(model_data, index, str(analysis.model))
    group = sorted({g for g in label_group if g is not None})
    trans_mats, usages = get_group_trans_mats(
        model_data["labels"], label_group, group, covered, normalize=TRANSITION_NORMALIZE
    )
    return {
        "group": group,
        "label_group": label_group,
        "uuids": uuids,
        "trans_mats": trans_mats,
        "usages": usages,
    }


@pytest.fixture(scope="session")
def arena(project, started, configured, flipped):
    """Cell 5: the per-recording parameters extraction reads.

    The cell opens the arena mask widget on the project folder. Opening it
    writes nothing: the widget shows each recording's settings, with its
    camera parameters detected. Clicking "save session parameters and move to
    next" once per recording is what the walkthrough did; each click saves
    that recording's arena settings as its entry in ``session_config.yaml``,
    which is the state the walkthrough's own session config is in. Advancing
    also computes each recording's arena mask and a short test extraction, so
    the chain reaches cell 6 having already exercised both.
    """
    import panel as pn

    from moseq2_app.roi.widget import ArenaMaskWidget

    from widgets import buttons_of, click

    pn.extension()

    widget = ArenaMaskWidget(str(project))
    buttons = buttons_of(widget.view)
    for _ in widget.sessions:
        click(buttons["Save session parameters and move to next"])
    return project / "session_config.yaml"


@pytest.fixture(scope="session")
def aggregation(tmp_path_factory, project, started, extracted):
    """The project's sessions, as extraction listed them.

    Extraction lists every recording it plans as one of the project's sessions
    in ``moseq2-project.yaml`` before it extracts any, each with its folder in
    ``aggregate_results/`` and its uuid. That file is what every step from here
    on reads its sessions from.

    Returns the bookkeeping file and a copy of it as extraction wrote it, since
    later steps add their outputs to it and the chain may already have gone past
    them when a test describing extraction's listing runs.
    """
    bookkeeping = project / "moseq2-project.yaml"

    as_written = tmp_path_factory.mktemp("aggregated") / "moseq2-project.yaml"
    shutil.copy2(bookkeeping, as_written)
    return bookkeeping, as_written


@pytest.fixture(scope="session")
def aggregated(aggregation):
    """The project's ``moseq2-project.yaml``, as later steps change it."""
    return aggregation[0]


@pytest.fixture(scope="session")
def bookkeeping_as_aggregated(aggregation):
    """A copy of ``moseq2-project.yaml`` as extraction wrote it: the sessions and nothing else."""
    return aggregation[1]


@pytest.fixture(scope="session")
def extracted(project, configured, arena):
    """The notebook's Extract step: extract every recording in the project.

    The heaviest step, and the one the rest of the pipeline is built on. The
    cell opens the Extract GUI in the project folder; pressing its button
    lists every recording as a session and extracts each into its folder in
    ``aggregate_results/``, in the background, and the chain waits for it. A
    second run extracts nothing: every recording is up to date.
    """
    from moseq2_app.notebook import extract

    before = os.getcwd()
    os.chdir(project)
    try:
        widget = extract()
        widget.start()
        run = widget.wait()
    finally:
        os.chdir(before)
    if run["state"] != "finished" or any(item["state"] != "done" for item in run["items"].values()):
        raise RuntimeError(f"the Extract step's run ended {run['state']}: {run['items']}; {widget.problem}")
    return project


@pytest.fixture(scope="session")
def flipped(project, configured, raw_sessions):
    """Cell 4's effect, without the download.

    The cell fetches a flip classifier and writes its path into the config.
    The classifier it fetches by default ships in the fixture bundle already,
    so the chain points the config at that copy and reaches the same state
    offline. Whether the download itself works is cell 4's own network test.
    """
    from configs import edit_config

    classifier = raw_sessions / "flip_classifier_k2_c57_10to13weeks.npz"
    with edit_config(configured, section="extract") as config:
        config["flip_classifier"] = str(classifier)
    return classifier


#: The group the chain gives the recordings whose name holds each text: the two conditions the fixture
#: recordings come from.
CONDITIONS = {"saline": "saline", "amphetamine": "amph"}


@pytest.fixture(scope="session")
def grouped(project, aggregated):
    """Assign groups: put each recording in the condition it belongs to.

    Until this runs every recording is in group ``default`` and a group
    comparison compares the experiment against itself. The chain runs
    ``moseq2 assign-groups --matching TEXT GROUP`` in the project folder once
    per condition, which saves each recording's group in config.yaml's
    ``groups``.

    Returns the project folder.
    """
    from click.testing import CliRunner

    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(project)
    try:
        for text, group in CONDITIONS.items():
            result = CliRunner().invoke(cli, ["assign-groups", "--matching", text, group], prog_name="moseq2")
            if result.exit_code != 0:
                raise RuntimeError(f"`moseq2 assign-groups --matching {text} {group}` exited {result.exit_code}: "
                                   f"{result.output}") from result.exception
    finally:
        os.chdir(before)
    return project


def _pressed(project, step, **settings):
    """A pipeline step's GUI opened in the project folder, ``settings`` changed on the page and its button
    pressed; the chain waits for the run, which must finish."""
    before = os.getcwd()
    os.chdir(project)
    try:
        widget = step()
        widget.start({**widget.saved, **settings})
        run = widget.wait()
    finally:
        os.chdir(before)
    if run["state"] != "finished":
        raise RuntimeError(f"the {type(widget).__name__} run ended {run['state']}: {widget.problem}")
    return widget


@pytest.fixture(scope="session")
def pca(project, started, configured, grouped):
    """Step 5, Train PCA: learn the pose basis every later step works in.

    Eighty by eighty pixels of mouse is too much to model directly, so the
    extracted frames are reduced to a handful of components describing how a
    mouse's shape varies. Everything from here on is expressed in that basis
    rather than in pixels.

    The cell opens the Train PCA GUI in the project folder; its button trains
    under dask on the ``pca`` section's settings, at the defaults config.yaml
    holds, with CPU cores set to 1 on the page (one dask worker, as 1.x's
    ``nworkers`` default had it).
    """
    from moseq2_app.notebook import train_pca

    _pressed(project, train_pca, cores=1)
    return project / "_pca"


@pytest.fixture(scope="session")
def scores(project, pca):
    """Step 6, Scores and changepoints: express every frame in the basis Train PCA learned, then find where the
    mouse's pose changes, without a model.

    The decomposition describes how a mouse's shape varies; this projects
    each recording's frames onto it, turning 6400 pixels per frame into a
    couple of dozen coordinates. The model is fit on these. The same run
    computes the changepoints (``changepoints``).
    """
    from moseq2_app.notebook import scores_and_changepoints

    _pressed(project, scores_and_changepoints, cores=1)
    return pca / "pca_scores.h5"


@pytest.fixture(scope="session")
def changepoints(project, configured, scores):
    """The changepoints Scores and changepoints found with the scores.

    A model-free estimate of how long a behavioural unit lasts, computed from
    the PC scores alone. Fit model aims for the median time between them, so
    this is the yardstick rather than an output.
    """
    return scores.parent / "changepoints.h5"


#: The model section the chain fits with: config.yaml's defaults, but 100 rounds rather than 300 and two folds, as
#: 1.x's chain had them. ``kappa`` stays empty, so the fit finds kappa for the median time between the changepoints.
MODEL_SETTINGS = {
    "npcs": 10,
    "max_states": 100,
    "robust": True,
    "save_model": True,
    "separate_trans": False,
    "num_iter": 100,
    "kappa": None,
    "target_duration": None,
    "hold_out": False,
    "nfolds": 2,
}


@pytest.fixture(scope="session")
def model_settings(project, configured, changepoints):
    """Choose how the model is fit: the ``model`` section of config.yaml, which Fit model reads.

    Nothing is computed here. Returns the project folder.
    """
    from configs import edit_config

    with edit_config(configured, section="model") as config:
        config.update(MODEL_SETTINGS)
    return project


@pytest.fixture(scope="session")
def model(model_settings):
    """Fit model, as ``moseq2 fit-model`` runs it in the project folder: the robust AR-HMM, into the project's
    ``models/model.p``, made the project's model.

    The heaviest step in the pipeline. One fit, shared by the whole suite.
    """
    from click.testing import CliRunner

    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(model_settings)
    try:
        result = CliRunner().invoke(cli, ["fit-model"], prog_name="moseq2")
    finally:
        os.chdir(before)
    if result.exit_code != 0:
        raise RuntimeError(f"`moseq2 fit-model` exited {result.exit_code}: {result.output}") from result.exception
    return model_settings / "models" / "model.p"


@pytest.fixture(scope="session")
def configured(project, started):
    """The Setup step: its GUI, opened in the project folder, saved as it opens, which writes the config file
    every later step reads its parameters from."""
    from moseq2_app.notebook import setup

    before = os.getcwd()
    os.chdir(project)
    try:
        widget = setup()
        # the page's Save, as ipywidgets hands a message from the page to the widget
        widget._handle_custom_msg({"action": "save", "draft": dict(widget.saved)}, [])
    finally:
        os.chdir(before)
    assert widget.problem == {}, widget.problem
    return project / "config.yaml"


@pytest.fixture(scope="session")
def started(project):
    """The project the chain works in: a folder that holds nothing but recordings, which is where a user starts.

    Every later step takes the project folder and reads what earlier steps
    recorded from its ``moseq2-project.yaml``.
    """
    from moseq2_common.project import Project

    return Project.at(project)


@pytest.fixture(scope="session")
def project(tmp_path_factory, raw_sessions):
    """A writable project directory holding the four recordings.

    This is where a user starts: a folder with one subdirectory per recording
    and nothing else. Every later fixture in the chain builds on it, so it is
    copied out of the read-only cache once per session.
    """
    root = tmp_path_factory.mktemp("project")
    shutil.copytree(raw_sessions, root, dirs_exist_ok=True)
    return root
