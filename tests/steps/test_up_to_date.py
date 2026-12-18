"""Whether each step's output is up to date, and why not: one rule, judged in one place (``moseq2_common.up_to_date``).

Each test is a row of a table: a kind of change upstream of a step (its step run
again, a setting that changes it changed, a recording left out or added, the step
before it running or never run, a setting that says only where or how fast a step
runs changed) and, for each step after it, the state, the status line and the
question the step asks before it goes ahead (``StepStatus.earlier``), as
``moseq2 show-status`` and each step's GUI show them.

The projects are built the way the pipeline's tests build them:

- Extract, Train PCA, Scores and changepoints and Fit model on a copy of a small
  project of synthetic extractions (``pca_projects.pca_project``) where all four
  ran, in order, and are up to date (``fitted``);
- Extraction diagnostics on a copy of the extracted chain's sessions
  (``conftest.extracted``), compared once;
- Analysis on a light copy of the project ``moseq2 analyze`` ran in
  (``conftest.analyzed``), whose model 1.5.0 fitted, before records, so Fit model
  there is out of date and only Analysis's own reasons (``Judged.own``) and its
  parts' states are read.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
from datetime import datetime
from pathlib import Path

import h5py
import pytest

from model_projects import FAST, set_section
from pca_projects import SESSIONS, pca_project, record_extraction, set_computing, set_exclude, write_extraction
from reporting import CollectingReporter

from moseq2_common.project import OutOfDateEarlier, step_lock
from moseq2_common.yaml import read_yaml, write_yaml

#: A time of day as a reason says it (``moseq2_common.clock.time_of_day``).
T = r"(\d{4}-\d\d-\d\d at )?(1[0-2]|[1-9]):[0-5]\d [ap]m"
#: The small project's recordings, and one more.
X, Y, Z = (key for key, *_ in SESSIONS)
W = "wombat/depth.avi"
#: The steps of the small project, in order.
CHAIN = ("extract", "train-pca", "scores-and-changepoints", "fit-model")


def _pattern(text: str) -> str:
    """``text`` as a pattern, each ``{T}`` a time of day."""
    return re.escape(text).replace(re.escape("{T}"), T)


def _matches(text, expected) -> bool:
    return expected is None if text is None else expected is not None and re.fullmatch(_pattern(expected), text)


def _rows(project, steps=CHAIN) -> dict:
    """Each of ``steps``' state, status line and question (the note naming the step before), as its GUI shows it."""
    from moseq2_app.status import step_status

    out = {}
    for step in steps:
        found = step_status(project, step)
        out[step] = (found.state, found.text, found.earlier.note if found.earlier is not None else None)
    return out


def _check(rows: dict, expected: dict) -> None:
    for step, (state, text, note) in expected.items():
        got = rows[step]
        assert got[0] == state, (step, got)
        assert _matches(got[1], text), (step, got[1], text)
        assert _matches(got[2], note), (step, got[2], note)


def _h5(project, key) -> Path:
    where = next(where for name, where, *_ in [*SESSIONS, (W, "wombat")] if name == key)
    return Path(project.folder) / "aggregate_results" / where / "results.h5"


def _add_session(project, *, extracted: bool) -> None:
    """List a fourth recording, wombat, in ``moseq2-project.yaml``; with ``extracted``, with its extraction and its
    record."""
    if extracted:
        write_extraction(_h5(project, W), "uuid-wombat", "wombat", "2020-01-04T10:00:00.000000-05:00")
    bookkeeping = read_yaml(str(project.bookkeeping_file))
    bookkeeping["sessions"][W] = {"recording": W, "folder": "aggregate_results/wombat", "uuid": "uuid-wombat"}
    write_yaml(bookkeeping, str(project.bookkeeping_file))
    if extracted:
        record_extraction(project, W, _h5(project, W))


def _recordings_in_place(project) -> None:
    """Put the small project's recordings in its folder, as empty files: nothing judged here reads them, and an
    extraction whose recording is gone is kept as it is whatever setting changes (``moseq2_extract.project.plan``)."""
    for key, *_ in SESSIONS:
        (Path(project.folder) / key).parent.mkdir(parents=True, exist_ok=True)
        (Path(project.folder) / key).touch()


# ------------------------------------------------------------------------------- Extract to Fit model


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The small project with Extract, Train PCA, Scores and changepoints and Fit model run, in order: every step up
    to date."""
    from moseq2_model import project as model
    from moseq2_pca import project as pca

    project = pca_project(tmp_path_factory.mktemp("up_to_date") / "project")
    set_section(project, "model", FAST)
    pca.train_pca(project, reporter=CollectingReporter())
    pca.scores_and_changepoints(project, reporter=CollectingReporter())
    model.fit_model(project, reporter=CollectingReporter())
    return project


@pytest.fixture
def chain(fitted, tmp_path):
    """A copy of ``fitted`` for one test to change."""
    from moseq2_common.project import Project

    shutil.copytree(fitted.folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


UP_TO_DATE = {
    "extract": ("current", "3 extracted.", None),
    "train-pca": ("current", "Up to date: trained on all 3 included recordings, {T}.", None),
    "scores-and-changepoints": ("current", "Up to date: computed for all 3 included recordings, {T}.", None),
    "fit-model": ("current", "Up to date: fitted to all 3 included recordings, {T}.", None),
}


def test_every_step_is_up_to_date_after_running_each_in_order(chain):
    _check(_rows(chain), UP_TO_DATE)


def test_an_extraction_run_again_puts_every_step_after_it_out_of_date(chain):
    record_extraction(chain, X, _h5(chain, X))
    pca_reason = f"{X} was extracted again since the PCA was trained ({{T}})"
    scores_reason = f"{X} was extracted again since the scores were computed ({{T}})"
    _check(_rows(chain), {
        "extract": UP_TO_DATE["extract"],
        "train-pca": ("stale", f"Out of date: {pca_reason}.", None),
        "scores-and-changepoints": ("stale", f"Out of date: {scores_reason}.",
                                    f"Train PCA is out of date: {pca_reason}."),
        "fit-model": ("stale", f"Out of date: {scores_reason}.",
                      f"Scores and changepoints is out of date: {scores_reason}."),
    })


def test_train_pca_run_again_puts_the_steps_after_it_out_of_date(chain):
    from moseq2_pca import project as pca

    pca.train_pca(chain, replace_existing=True, reporter=CollectingReporter())
    reason = "Train PCA was trained again since the scores were computed ({T})"
    _check(_rows(chain), {
        "train-pca": UP_TO_DATE["train-pca"],
        "scores-and-changepoints": ("stale", f"Out of date: {reason}.", None),
        "fit-model": ("stale", f"Out of date: {reason}.", f"Scores and changepoints is out of date: {reason}."),
    })


def test_scores_and_changepoints_run_again_puts_fit_model_out_of_date(chain):
    from moseq2_pca import project as pca

    pca.scores_and_changepoints(chain, replace_existing=True, reporter=CollectingReporter())
    _check(_rows(chain), {
        "scores-and-changepoints": UP_TO_DATE["scores-and-changepoints"],
        "fit-model": ("stale", "Out of date: Scores and changepoints ran again since the model was fitted ({T}).",
                      None),
    })


def test_an_extraction_setting_changed_puts_extract_out_of_date_and_train_pca_asks(chain):
    _recordings_in_place(chain)
    set_section(chain, "extract", {"frame_trim": [2, 0]})
    reason = ("the extraction settings changed since all 3 recordings were extracted: `extract.frame_trim` [0, 0] → "
              "[2, 0]")
    _check(_rows(chain), {
        "extract": ("stale", "3 to redo.", None),
        "train-pca": ("stale", f"Out of date: {reason}.", f"Extract is out of date: {reason}."),
        "scores-and-changepoints": ("stale", f"Out of date: {reason}.", f"Train PCA is out of date: {reason}."),
        "fit-model": ("stale", f"Out of date: {reason}.", f"Scores and changepoints is out of date: {reason}."),
    })


def test_an_extraction_setting_changed_keeps_extractions_whose_recordings_are_gone(chain):
    """Recordings moved to other storage after extraction can't be extracted again, so their extractions are kept
    as they are, and every step made from them stays up to date."""
    set_section(chain, "extract", {"frame_trim": [2, 0]})
    _check(_rows(chain), UP_TO_DATE)


def test_a_train_pca_setting_changed_puts_it_out_of_date_and_scores_ask(chain):
    """Rank changes the components; Scores and changepoints asks rather than waits, and going ahead computes the
    scores with the PCA as it was trained, which read out of date for the same reason."""
    from moseq2_pca import project as pca

    set_section(chain, "pca", {"rank": 20})
    reason = "Train PCA's settings changed since the PCA was trained: Components to compute (`pca.rank`) 25 → 20"
    expected = {
        "train-pca": ("stale", f"Out of date: {reason}.", None),
        "scores-and-changepoints": ("stale", f"Out of date: {reason}.", f"Train PCA is out of date: {reason}."),
        "fit-model": ("stale", f"Out of date: {reason}.", f"Scores and changepoints is out of date: {reason}."),
    }
    _check(_rows(chain), expected)

    pca.scores_and_changepoints(chain, replace_existing=True, even_if_out_of_date=True, reporter=CollectingReporter())
    _check(_rows(chain), {"scores-and-changepoints": expected["scores-and-changepoints"]})
    with h5py.File(Path(chain.folder) / "_pca" / "pca_scores.h5", "r") as f:
        assert f["scores/uuid-xerus"].shape[1] == 25


def test_a_changepoints_setting_changed_puts_scores_out_of_date_and_fit_model_asks(chain):
    set_section(chain, "pca", {"threshold": 0.6})
    reason = ("Scores and changepoints' settings changed since the changepoints were found: How big a change counts "
              "(`pca.threshold`) 0.5 → 0.6")
    _check(_rows(chain), {
        "train-pca": UP_TO_DATE["train-pca"],
        "scores-and-changepoints": ("stale", f"Out of date: {reason}.", None),
        "fit-model": ("stale", f"Out of date: {reason}.", f"Scores and changepoints is out of date: {reason}."),
    })


def test_a_fit_setting_changed_puts_fit_model_out_of_date(chain):
    set_section(chain, "model", {"num_iter": 4})
    _check(_rows(chain), {
        "scores-and-changepoints": UP_TO_DATE["scores-and-changepoints"],
        "fit-model": ("stale", "Out of date: Fit model's settings changed since the model was fitted: "
                               "Fitting rounds (`model.num_iter`) 3 → 4.", None),
    })


def test_a_recording_left_out_is_said_once_by_each_step(chain):
    set_exclude(chain, [Z])
    pca_reason = f"the PCA includes {Z}, which Setup now leaves out"
    scores_reason = f"the scores include {Z}, which Setup now leaves out"
    _check(_rows(chain), {
        "extract": ("current", "2 extracted.", None),
        "train-pca": ("stale", f"Out of date: {pca_reason}.", None),
        "scores-and-changepoints": ("stale", f"Out of date: {scores_reason}.",
                                    f"Train PCA is out of date: {pca_reason}."),
        "fit-model": ("stale", f"Out of date: the model includes {Z}, which Setup now leaves out.",
                      f"Scores and changepoints is out of date: {scores_reason}."),
    })


def _analysis_written(monkeypatch) -> None:
    """Make ``moseq2_viz.project.analyze`` write each part's files, empty, with the record the part writes, in place
    of computing it: only the records matter here."""
    import dataclasses

    from moseq2_common.records import record_text
    from moseq2_viz import project as analysis

    def write(part, record):
        for path in map(Path, part.outputs):
            if path.suffix:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")
            else:
                path.mkdir(parents=True, exist_ok=True)
        Path(part.record).write_text(record_text(record.finish({"files": [str(path) for path in part.outputs]})))

    real = analysis._parts
    monkeypatch.setattr(analysis, "_parts", lambda ctx: [
        dataclasses.replace(part, run=lambda record, part=part: write(part, record)) for part in real(ctx)])


def test_a_recording_added_and_extracted_is_scored_with_the_pca_as_it_is(chain, monkeypatch):
    """A recording Setup includes that the PCA wasn't trained on leaves Train PCA up to date, saying so in a note no
    step after it repeats: Scores and changepoints computes the recording's scores with the PCA as it is, then a
    refit covers it, and Analysis runs on that model, each without a question."""
    from moseq2_common.up_to_date import judge
    from moseq2_model import project as model
    from moseq2_pca import project as pca
    from moseq2_viz import project as analysis

    _add_session(chain, extracted=True)
    note = f"The PCA was trained without {W}; Scores and changepoints computes its scores with the PCA as it is."
    trained = ("current", f"Up to date: trained on 3 of the 4 included recordings, {{T}}. {note}", None)
    scores_reason = f"the scores don't cover {W}"
    _check(_rows(chain), {
        "extract": ("current", "4 extracted.", None),
        "train-pca": trained,
        "scores-and-changepoints": ("stale", f"Out of date: {scores_reason}.", None),
        "fit-model": ("stale", f"Out of date: the model doesn't cover {W} (Analysis leaves it out until Apply model "
                               "labels it or the model is fitted again; the help page "
                               '"Applying a model to new recordings" says how to open Apply model).',
                      f"Scores and changepoints is out of date: {scores_reason}."),
    })

    pca.scores_and_changepoints(chain, replace_existing=True, reporter=CollectingReporter())
    _check(_rows(chain), {
        "train-pca": trained,
        "scores-and-changepoints": ("current", "Up to date: computed for all 4 included recordings, {T}.", None),
        "fit-model": ("stale", f"Out of date: the model doesn't cover {W} (Analysis leaves it out until Apply model "
                               "labels it or the model is fitted again; the help page "
                               '"Applying a model to new recordings" says how to open Apply model); '
                               "Scores and changepoints ran again since the "
                               "model was fitted ({T}).", None),
    })

    model.fit_model(chain, reporter=CollectingReporter())
    _check(_rows(chain), {
        "train-pca": trained,
        "fit-model": ("current", "Up to date: fitted to all 4 included recordings, {T}.", None),
    })

    _analysis_written(monkeypatch)
    analysis.analyze(chain, reporter=CollectingReporter())
    judged = judge(chain, "analyze")
    assert (judged.state, judged.reasons, judged.earlier) == ("current", (), None)
    assert set(analysis.status_by_part(chain).parts.values()) == {"current"}


def test_a_recording_added_without_its_extraction_is_nothing_to_run_on(chain):
    """An included recording with no extraction is an input missing: the PCA steps wait, with no question."""
    _add_session(chain, extracted=False)
    waiting = ("Waiting for Extract: 1 recording hasn't finished extracting. To go on without it, untick it in "
               "Setup's recording list (or `moseq2 setup --exclude`).")
    _check(_rows(chain), {
        "train-pca": ("blocked", waiting, None),
        "scores-and-changepoints": ("blocked", waiting, None),
    })


@pytest.mark.parametrize("step, title", [("extract", "Extract"), ("train-pca", "Train PCA"),
                                         ("scores-and-changepoints", "Scores and changepoints")])
def test_a_step_running_puts_the_steps_after_it_out_of_date_and_they_ask(chain, step, title):
    after = CHAIN[CHAIN.index(step) + 1:]
    # where the run started is said, not detected: a test before this one may have left an IPython shell
    with step_lock(chain, step, where="script"):
        rows = _rows(chain)
    running = "3 extracted." if step == "extract" else "Running: started {T} in a Python script."
    _check(rows, {step: ("running", running, None)})
    reason = f"{title} is running now"
    first = after[0]
    _check(rows, {first: ("stale", f"Out of date: {reason}.", f"{reason}.")})
    for later in after[1:]:
        earlier = {"scores-and-changepoints": "Train PCA", "fit-model": "Scores and changepoints"}[later]
        _check(rows, {later: ("stale", f"Out of date: {reason}.", f"{earlier} is out of date: {reason}.")})


def test_a_step_two_or_more_before_running_is_waited_for_then_the_rest_run(chain):
    """While Train PCA runs, Fit model and Analysis each ask about the step right before them, say going ahead reads
    out of date until Train PCA finishes, and without a terminal say to wait for Train PCA, then run the steps
    after it."""
    from click.testing import CliRunner

    from moseq2_app.cli import cli
    from moseq2_common.up_to_date import earlier_out_of_date

    def run(command):
        before = os.getcwd()
        os.chdir(chain.folder)
        try:
            return CliRunner().invoke(cli, [command], prog_name="moseq2")
        finally:
            os.chdir(before)

    with step_lock(chain, "train-pca"):
        fit, analysis = (earlier_out_of_date(chain, step) for step in ("fit-model", "analyze"))
        refused = {command: run(command) for command in ("fit-model", "analyze")}

    assert fit == OutOfDateEarlier("fit-model", "scores-and-changepoints", why="Train PCA is running now",
                                   run_first=("scores-and-changepoints",), waiting_for="train-pca")
    assert analysis == OutOfDateEarlier("analyze", "fit-model", why="Train PCA is running now",
                                        run_first=("scores-and-changepoints", "fit-model"), waiting_for="train-pca")
    for found, step in ((fit, "Fit model"), (analysis, "Analysis")):
        assert found.means == (f"Going ahead uses its results from before, and what {step} makes will read out of "
                               f"date until Train PCA finishes and {step} runs again.")
    wait = "wait for Train PCA to finish (`moseq2 show-status` says where it stands), then run"
    assert (refused["fit-model"].exit_code, refused["fit-model"].stderr) == (1, (
        "Error: Scores and changepoints is out of date: Train PCA is running now. `moseq2 fit-model` goes ahead "
        "only when told to.\n"
        f"To fix it: {wait} `moseq2 scores-and-changepoints`, or run `moseq2 fit-model` again with "
        "`--even-if-out-of-date` to go ahead with what Scores and changepoints made before.\n"))
    assert (refused["analyze"].exit_code, refused["analyze"].stderr) == (1, (
        "Error: Fit model is out of date: Train PCA is running now. `moseq2 analyze` goes ahead only when told to.\n"
        f"To fix it: {wait} `moseq2 scores-and-changepoints`, then `moseq2 fit-model`, or run `moseq2 analyze` "
        "again with `--even-if-out-of-date` to go ahead with what Fit model made before.\n"))


def test_a_step_whose_input_is_missing_waits_and_refuses_without_asking(chain):
    """With the scores gone, Fit model and Analysis wait rather than ask, and each refuses with its own message
    (W28; Analysis's missing input) instead of offering to go ahead with scores there are none of."""
    from moseq2_common.errors import ExpectedError
    from moseq2_common.records import InputError
    from moseq2_common.up_to_date import judge
    from moseq2_model import project as model
    from moseq2_viz import project as analysis

    scores = Path(chain.folder) / "_pca" / "pca_scores.h5"
    scores.unlink()
    _check(_rows(chain), {"fit-model": (
        "blocked", "Waiting for Scores and changepoints: this project has no PC scores yet. Run it first.", None)})
    with pytest.raises(ExpectedError, match="Fit model needs the PC scores and changepoints, and this project has "
                                            "no PC scores yet"):
        model.fit_model(chain, reporter=CollectingReporter())

    judged = judge(chain, "analyze")
    assert (judged.state, judged.earlier) == ("blocked", None)
    assert judged.waiting == (f"Can't be analyzed. Analysis needs {scores}, which does not exist. Compute the PC "
                              "scores again (`moseq2 scores-and-changepoints`, or the notebook's Scores and "
                              "changepoints step), or give the scores file it wrote.")
    with pytest.raises(InputError, match="Analysis needs"):
        analysis.analyze(chain, reporter=CollectingReporter())


def test_fit_model_running_says_how_far_it_has_got(chain):
    write_yaml({"where": "notebook", "pid": os.getpid(), "host": socket.gethostname(), "rounds": 3, "log": None,
                "started": datetime.now().astimezone().isoformat(timespec="seconds")},
               str(Path(chain.folder) / "models" / "fit-submitted.yaml"))
    (Path(chain.folder) / "models" / "fit-progress.json").unlink(missing_ok=True)
    _check(_rows(chain), {"fit-model": ("running", "Starting the fit…", None)})


def test_a_step_never_run_leaves_the_steps_after_it_waiting(tmp_path):
    project = pca_project(tmp_path / "project")
    _check(_rows(project), {
        "extract": UP_TO_DATE["extract"],
        "train-pca": ("none", "Not run yet.", None),
        "scores-and-changepoints": ("blocked", "Waiting for Train PCA, which hasn't been run yet. Run it first.", None),
        "fit-model": ("blocked", "Waiting for Scores and changepoints, which hasn't been run yet. Run it first.",
                      None),
    })
    with step_lock(project, "train-pca"):
        _check(_rows(project), {"scores-and-changepoints": (
            "blocked", "Waiting for Train PCA, which is running now. Scores and changepoints can run once it finishes.",
            None)})


def test_settings_that_say_where_or_how_fast_a_step_runs_change_nothing(chain):
    """The computing blocks, the PCA's pieces, and the extraction settings that change no extraction: what happens
    to a ``.dat`` recording afterwards."""
    for step in ("extract", "train-pca", "scores-and-changepoints", "fit-model"):
        set_computing(chain, step, cores=2)
    set_section(chain, "pca", {"chunk_size": 1234, "dask_port": "8788", "local_processes": True})
    set_section(chain, "extract", {"compress": True, "compress_chunk_size": 1000})
    _check(_rows(chain), UP_TO_DATE)


def test_going_ahead_never_reads_up_to_date(chain):
    """A model fitted by going ahead says it is out of date, and why, for as long as it exists (review finding 6)."""
    from moseq2_model import project as model

    set_exclude(chain, [Z])
    model.fit_model(chain, even_if_out_of_date=True, reporter=CollectingReporter())
    reason = f"the scores include {Z}, which Setup now leaves out"
    _check(_rows(chain), {"fit-model": ("stale", f"Out of date: {reason}.",
                                        f"Scores and changepoints is out of date: {reason}.")})


def test_the_question_names_what_to_run_first(chain):
    from moseq2_common.up_to_date import earlier_out_of_date

    set_section(chain, "pca", {"rank": 20})
    found = earlier_out_of_date(chain, "fit-model")
    assert found == OutOfDateEarlier(
        "fit-model", "scores-and-changepoints",
        why="Train PCA's settings changed since the PCA was trained: Components to compute (`pca.rank`) 25 → 20",
        run_first=("train-pca", "scores-and-changepoints"))


# ------------------------------------------------------------------------------- what a status read reads


#: The recordings of the larger project: as many as tell a read that grows with them from one that doesn't.
MANY = tuple((f"rec{i:02d}/depth.avi", f"rec{i:02d}", f"uuid-{i:02d}", f"2020-02-{1 + i // 20:02d}T{i % 20:02d}:00:00"
              f".000000-05:00") for i in range(32))


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    """A project of 32 recordings with Extract, Train PCA, Scores and changepoints and Fit model run, in order."""
    from moseq2_model import project as model
    from moseq2_pca import project as pca

    project = pca_project(tmp_path_factory.mktemp("many") / "project", MANY)
    set_section(project, "model", FAST)
    pca.train_pca(project, reporter=CollectingReporter())
    pca.scores_and_changepoints(project, reporter=CollectingReporter())
    model.fit_model(project, reporter=CollectingReporter())
    return project


def _counted(monkeypatch, read) -> tuple[int, dict]:
    """How many times ``read()`` parses ``moseq2-project.yaml``, and how many times it opens each extraction."""
    from collections import Counter

    import moseq2_common.reading as reading
    import moseq2_common.yaml as common_yaml

    parses, opens = [0], Counter()
    make, init = common_yaml._parser, h5py.File.__init__

    class Counted:
        def __init__(self):
            self._inner = make()

        def load(self, stream):
            if Path(str(getattr(stream, "name", ""))).name == "moseq2-project.yaml":
                parses[0] += 1
            return self._inner.load(stream)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def opened(self, name, *args, **kwargs):
        if isinstance(name, (str, os.PathLike)) and Path(name).name == "results.h5":
            opens[os.path.realpath(name)] += 1
        init(self, name, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(common_yaml, "_parser", Counted)
        patched.setattr(h5py.File, "__init__", opened)
        # what this process kept from earlier reads is dropped, so the count is of one read from cold
        patched.setattr(reading, "_KEPT", {})
        read()
    return parses[0], dict(opens)


def _show_status(project):
    from moseq2_app.status import project_status

    project_status(project)


def _plan(project):
    from moseq2_extract.project import plan

    plan(project)


def _status(step):
    def read(project):
        from moseq2_app.status import gui_labels, step_status

        step_status(project, step, label=gui_labels(project))

    return read


@pytest.mark.parametrize("read", [_show_status, _plan, *(_status(step) for step in (*CHAIN, "analyze"))],
                         ids=["show-status", "extract-plan", *(f"{step}-status" for step in (*CHAIN, "analyze"))])
def test_a_status_read_parses_the_bookkeeping_file_once_and_opens_each_extraction_once(fitted, many, read,
                                                                                     monkeypatch):
    """However many recordings a project has, a read of its state (``moseq2 show-status``, Extract's plan, a step's
    status line) parses ``moseq2-project.yaml`` as often as for three, and opens each extraction at most once."""
    few, _ = _counted(monkeypatch, lambda: read(fitted))
    parses, opens = _counted(monkeypatch, lambda: read(many))

    assert parses == few == 1
    assert len(opens) == len(MANY) and set(opens.values()) == {1}, opens


def test_a_question_asked_and_refused_refreshes_no_other_page(fitted, tmp_path, monkeypatch):
    """Pressing a step's button while the step before is out of date asks before anything runs, and nothing ran,
    so no other open page reads the project again; a run that goes ahead does refresh them."""
    import moseq2_app.notebook as notebook
    from moseq2_common.project import Project

    shutil.copytree(fitted.folder, tmp_path / "project")
    project = Project.at(tmp_path / "project")
    monkeypatch.chdir(project.folder)
    fit = notebook.fit_model()
    scores = notebook.scores_and_changepoints()
    refreshed = []
    real = fit.refresh
    monkeypatch.setattr(fit, "refresh", lambda: (refreshed.append(True), real()))
    set_section(project, "pca", {"rank": 20})

    scores.start(dict(scores.saved))
    scores.wait(60)
    assert scores.status["question"]["title"].startswith("Train PCA is out of date: ")
    scores._on_msg(scores, {"action": "cancel"}, [])
    assert refreshed == []

    scores.start(dict(scores.saved))
    scores.wait(60)
    scores._on_msg(scores, {"action": "go_ahead"}, [])
    assert scores.wait(300)["state"] == "finished", scores.problem
    assert refreshed


# ------------------------------------------------------------------------------- how a reason names things


def test_a_long_list_of_recordings_ends_the_line_and_every_one_is_all_of_them(many, tmp_path):
    """Past two recordings a reason refers to the list its status line ends with, every one of them, one per line
    (walkthrough note N11); every recording it could name is all of them. The recordings are named by folder, as
    the GUIs name them."""
    from moseq2_app.status import gui_labels, step_status
    from moseq2_common.project import Project

    shutil.copytree(many.folder, tmp_path / "project")
    project = Project.at(tmp_path / "project")
    keys = [key for key, *_ in MANY]

    set_exclude(project, keys[:6])
    assert step_status(project, "train-pca", label=gui_labels(project)).text.splitlines() == [
        "Out of date: the PCA includes the 6 recordings listed below, which Setup now leaves out.",
        *(f"  {label}" for label in ("rec00", "rec01", "rec02", "rec03", "rec04", "rec05"))]

    set_exclude(project, [])
    for key, where, *_ in MANY:
        record_extraction(project, key, Path(project.folder) / "aggregate_results" / where / "results.h5")
    assert re.fullmatch(_pattern("Out of date: all 32 recordings were extracted again since the PCA was trained "
                                 "({T})."), step_status(project, "train-pca", label=gui_labels(project)).text)


def test_a_setting_two_outputs_of_a_step_hold_is_named_once_by_it(chain):
    """The scores and the changepoints both hold where the frames are read from; Scores and changepoints says a change
    to it once, with the scores, and the changepoints' reason names only their own setting. Train PCA, which holds it
    too, says it as its own reason."""
    from moseq2_app.status import step_status

    set_section(chain, "pca", {"h5_path": "/frames_again", "threshold": 0.6})
    text = step_status(chain, "scores-and-changepoints").text
    assert text == ("Out of date: Scores and changepoints' settings changed since the scores were computed: "
                    "`pca.h5_path` /frames → /frames_again; Scores and changepoints' settings changed since the "
                    "changepoints were found: How big a change counts (`pca.threshold`) 0.5 → 0.6; Train PCA's "
                    "settings changed since the PCA was trained: `pca.h5_path` /frames → /frames_again."), text


def test_a_fit_waiting_in_the_clusters_queue_is_said_to_wait_there(chain, monkeypatch):
    """A fit whose job waits in the cluster's queue reads so in Fit model's own line, and the steps after it say it
    waits there, not that it runs."""
    from moseq2_model import project as model
    from moseq2_viz import project as analysis

    _analysis_written(monkeypatch)
    analysis.analyze(chain, reporter=CollectingReporter())
    queued = model.FitRun("queued", "cluster", started=datetime.now().astimezone().isoformat(), job_id="1234")
    monkeypatch.setattr(model, "fit_run", lambda project: queued)

    rows = _rows(chain, ("fit-model", "analyze"))
    _check(rows, {"fit-model": ("running", "Waiting in the cluster's queue since {T}.", None),
                  "analyze": ("stale", "Out of date: Fit model is waiting in the cluster's queue.",
                              "Fit model is waiting in the cluster's queue.")})


def test_extract_running_here_counts_what_it_has_to_do_in_progress(chain):
    """While a run on this computer holds Extract's lock, a recording to extract again reads in progress, as one
    whose cluster job runs does."""
    from moseq2_app.status import step_status

    _recordings_in_place(chain)
    set_section(chain, "extract", {"frame_trim": [2, 0]})
    assert step_status(chain, "extract").text == "3 to redo."
    with step_lock(chain, "extract", where="script"):
        found = step_status(chain, "extract")
    assert (found.state, found.text) == ("running", "3 in progress.")


# ------------------------------------------------------------------------------- Extraction diagnostics


@pytest.fixture
def compared(tmp_path, extracted):
    """A copy of the chain's extracted sessions, without the recordings, compared once by Extraction
    diagnostics."""
    from moseq2_app.diagnostics import check_extractions
    from moseq2_common.project import Project

    root = tmp_path / "project"
    root.mkdir()
    for name in ("config.yaml", "moseq2-project.yaml"):
        if (Path(extracted) / name).exists():
            shutil.copy2(Path(extracted) / name, root / name)
    shutil.copytree(Path(extracted) / "aggregate_results", root / "aggregate_results")
    project = Project.at(root)
    check_extractions(project)
    return project


def _diagnostics(project):
    return _rows(project, ("check-extractions",))["check-extractions"]


def _first_extraction(project) -> tuple[str, Path]:
    from moseq2_common.bookkeeping import load

    key, session = sorted(load(project).sessions.items())[0]
    return key, Path(project.folder) / session.folder / "results.h5"


def test_diagnostics_is_up_to_date_after_it_compared(compared):
    state, text, note = _diagnostics(compared)
    assert state == "current" and note is None
    assert re.fullmatch(r"\d+ of 4 recordings had the most extreme values: a place to start looking\.|"
                        r"No recording's values were far from the others'\.", text)


def test_diagnostics_goes_out_of_date_when_an_extraction_is_run_again(compared):
    from moseq2_common.records import read_record, write_h5_record

    key, h5 = _first_extraction(compared)
    record = read_record(h5)
    record["ended"] = datetime.now().astimezone().isoformat()
    with h5py.File(h5, "a") as f:
        write_h5_record(f, record)
    state, text, _ = _diagnostics(compared)
    assert state == "stale"
    assert re.fullmatch(_pattern(f"Out of date: {key} was extracted again since the recordings were compared ({{T}})")
                        + r"(; .*)?\.", text)


def test_diagnostics_goes_out_of_date_when_its_threshold_changes_and_not_when_a_recording_is_left_out(compared):
    from moseq2_common.bookkeeping import load
    from moseq2_common.options import save_settings
    from moseq2_extract.options import DiagnosticsOptions

    set_exclude(compared, [sorted(load(compared).sessions)[0]])
    assert _diagnostics(compared)[0] == "current"
    save_settings(compared, DiagnosticsOptions, {"mouse_threshold": 3})
    assert _diagnostics(compared) == (
        "stale", "Out of date: Extraction diagnostics' settings changed since the recordings were compared: "
                 "`extract.mouse_threshold` 0 → 3.", None)


def test_diagnostics_says_while_extract_runs(compared):
    with step_lock(compared, "extract"):
        assert _diagnostics(compared)[:2] == ("stale", "Out of date: Extract is running now.")


# ------------------------------------------------------------------------------- Analysis


@pytest.fixture
def analysis_copy(analyzed, tmp_path):
    from analysis_projects import light_copy

    return light_copy(analyzed.project.folder, tmp_path / "project")


def _analysis(project):
    """Analysis's state, its own reasons, each part's state and the step before it that it can go ahead on."""
    from moseq2_common.up_to_date import judge

    judged = judge(project, "analyze")
    return judged, [reason.text for reason in judged.own], {name: state.state for name, state in judged.outputs.items()}


def test_analysis_is_up_to_date_by_its_own_record_after_it_ran(analysis_copy):
    """The bundle's model was fitted before records, so Fit model is out of date and Analysis says so; its own
    record, and every part's, is up to date."""
    from moseq2_viz.project import PARTS

    judged, own, parts = _analysis(analysis_copy)
    assert (judged.state, own, parts) == ("stale", [], dict.fromkeys(PARTS, "current"))
    assert judged.earlier.earlier == "fit-model" and not judged.earlier.running


def test_fit_model_run_again_puts_every_part_of_analysis_out_of_date(analysis_copy):
    """A refit that changes how many syllables cover most frames is said once, as the model fitted again: the count
    the parts take from the model is not one of Analysis's settings."""
    import joblib
    import numpy as np

    from moseq2_common.records import start_record, write_record
    from moseq2_viz.project import PARTS, _context, model_file

    model = model_file(analysis_copy)
    before = _context(analysis_copy, quiet=True).syllables
    fitted = joblib.load(model)
    fitted["labels"] = [np.where(np.asarray(labels) >= 0, 0, labels) for labels in fitted["labels"]]
    model.unlink()  # a link to the original's model in the light copy
    joblib.dump(fitted, model)
    write_record(model, start_record("fit-model", {}, [], project=analysis_copy).finish({"files": [str(model)]}))
    assert (before, _context(analysis_copy, quiet=True).syllables) != (before, before)
    judged, own, parts = _analysis(analysis_copy)
    assert len(own) == 1 and re.fullmatch(_pattern("Fit model ran again since the analysis ran ({T})"), own[0])
    assert parts == dict.fromkeys(PARTS, "stale")


def test_a_view_setting_changed_puts_only_the_views_out_of_date(analysis_copy):
    """The view settings say how the groups are compared, never what the parts compute."""
    from moseq2_common.options import save_settings
    from moseq2_viz.options import AnalysisOptions
    from moseq2_viz.project import PARTS, view_settings

    assert view_settings(analysis_copy).test == "none"
    save_settings(analysis_copy, AnalysisOptions, {"test": "parametric"})
    judged, own, parts = _analysis(analysis_copy)
    assert own == ["Analysis's settings changed since the analysis ran: `analysis.test` none → parametric"]
    assert parts == {key: "stale" if key == "views" else "current" for key in PARTS}


def test_a_recording_left_out_puts_every_part_of_analysis_out_of_date(analysis_copy):
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.project import PARTS

    key = session_index(analysis_copy)["files"][0]["key"]
    set_exclude(analysis_copy, [key])
    judged, own, parts = _analysis(analysis_copy)
    assert own == [f"the analysis includes {key}, which Setup now leaves out"]
    assert parts == dict.fromkeys(PARTS, "stale")


def test_a_group_changed_puts_the_parts_that_compare_groups_out_of_date(analysis_copy):
    from model_projects import set_groups
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.project import PARTS

    files = session_index(analysis_copy)["files"]
    groups = {entry["key"]: str(entry["group"]) for entry in files}
    key = files[0]["key"]
    other = next(group for group in groups.values() if group != groups[key])
    set_groups(analysis_copy, {**groups, key: other})
    judged, own, parts = _analysis(analysis_copy)
    assert own == [f"groups changed since the analysis ran: {key} {groups[key]} → {other}"]
    assert parts == {part: "current" if part == "measures" else "stale" for part in PARTS}


def test_new_syllable_names_put_only_the_views_out_of_date(analysis_copy):
    """Names given in the Name syllables step label the views' figures and exports, and nothing else."""
    from analysis_projects import name_syllables
    from moseq2_viz.project import PARTS

    name_syllables(analysis_copy, {0: "rear"})
    judged, own, parts = _analysis(analysis_copy)
    assert len(own) == 1 and re.fullmatch(_pattern("the syllable names changed since the analysis ran") +
                                          rf"( \({T}\))?", own[0])
    assert parts == {key: "stale" if key == "views" else "current" for key in PARTS}


def test_analysis_asks_while_fit_model_runs_and_waits_while_it_has_never_run(analysis_copy):
    from moseq2_viz.project import model_file

    models = Path(analysis_copy.folder) / "models"
    write_yaml({"where": "notebook", "pid": os.getpid(), "host": socket.gethostname(), "rounds": 3, "log": None,
                "started": datetime.now().astimezone().isoformat(timespec="seconds")},
               str(models / "fit-submitted.yaml"))
    judged, own, _ = _analysis(analysis_copy)
    assert (judged.state, own) == ("stale", [])
    assert "Fit model is running now" in [reason.text for reason in judged.reasons]
    assert judged.earlier == OutOfDateEarlier("analyze", "fit-model", running=True)

    (models / "fit-submitted.yaml").unlink()
    model_file(analysis_copy).unlink()
    judged, _, parts = _analysis(analysis_copy)
    assert (judged.state, judged.waiting, judged.earlier, parts) == (
        "blocked", "Waiting for Fit model, which hasn't been run yet. Run it first.", None, {})


