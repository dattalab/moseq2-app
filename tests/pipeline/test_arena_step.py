"""The notebook's Arena tool: ``from moseq2_app.notebook import arena_tool`` then ``arena_tool()``.

The cell shows today's arena widget under a frame. The frame says nothing unless
head/tail detection matters: the first time the tool opens in a project whose
published classifier is not in the project folder yet, one line while it
downloads, gone once it is in; a problem panel if the download fails, with the
widget still open below it. The widget's extraction preview uses the project's
head/tail detection, as extraction does. The widget lists every recording in the
project, extracted or not, so an extracted recording's arena can be checked or
adjusted and the recording extracted again. Outside a project the frame says how
to start one, and no widget opens.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

from extract_projects import CLASSIFIER, recorded_extraction, small_project
from widgets import buttons_of, click

#: The download line (approved in the design record).
DOWNLOADING = "Getting head/tail detection for adult C57 mice (first time only)…"


@pytest.fixture(autouse=True)
def panel_extension():
    import panel as pn

    pn.extension()


@pytest.fixture
def no_download(monkeypatch):
    """A download that fails the test: nothing here may reach the network."""
    def urlretrieve(url, target):
        raise AssertionError(f"downloaded {url}")

    monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)


def _open(project, monkeypatch):
    from moseq2_app.notebook import arena_tool

    monkeypatch.chdir(project.folder)
    return arena_tool()


def test_the_first_open_downloads_then_says_nothing(tmp_path, raw_sessions, monkeypatch):
    from moseq2_extract.steps import FLIP_CLASSIFIERS

    project = small_project(tmp_path / "project", raw_sessions, classifier=False)
    release = threading.Event()
    fetched = []

    def urlretrieve(url, target):
        fetched.append(url)
        assert release.wait(60)
        shutil.copy(Path(raw_sessions) / CLASSIFIER, target)

    monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)

    tool = _open(project, monkeypatch)

    assert tool.frame.detection == {"state": "downloading", "text": DOWNLOADING}
    assert tool.frame.problem == {}
    assert tool.arena.view is not None
    release.set()
    tool.frame.wait(60)

    assert tool.frame.detection == {"state": "ready"}
    assert tool.frame.problem == {}
    assert fetched == [FLIP_CLASSIFIERS["adult male c57s (K2)"]]
    assert (Path(project.folder) / CLASSIFIER).is_file()

    again = _open(project, monkeypatch)
    assert again.frame.detection == {"state": "ready"}
    assert len(fetched) == 1


def test_a_failed_download_shows_the_problem_and_the_tool_still_opens(tmp_path, raw_sessions, monkeypatch):
    from moseq2_extract.project import HeadTailDownloadError

    project = small_project(tmp_path / "project", raw_sessions, classifier=False)

    def urlretrieve(url, target):
        Path(target).write_bytes(b"half")
        raise OSError("Network is unreachable")

    monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)

    tool = _open(project, monkeypatch)
    tool.frame.wait(60)

    assert tool.frame.detection == {"state": "failed"}
    assert tool.frame.problem == {
        "kind": "expected",
        "title": "Couldn't get head/tail detection for adult C57 mice",
        "text": "The download didn't finish (Network is unreachable). The arena tool's previews and extraction "
                "can't run without it.",
        "fix": "check this computer's internet connection, then run this cell again.",
        "help": "Why do you need to know what my animals are?",
    }
    assert tool.arena.view is not None
    assert list(tool.arena.sessions) == ["saline_example_0/depth.avi"]
    with pytest.raises(HeadTailDownloadError):
        tool.arena.compute_extraction()
    assert sorted(p.name for p in Path(project.folder).iterdir() if not p.name.startswith(".")) == [
        "config.yaml", "saline_example_0"]


def test_previews_use_the_projects_head_tail_detection(tmp_path, raw_sessions, monkeypatch, no_download):
    import moseq2_app.roi.widget as widget_module
    from moseq2_extract.project import TRAINED_FLIP_CLASSIFIER

    project = small_project(tmp_path / "project", raw_sessions, classifier=False)
    published = Path(project.folder) / CLASSIFIER
    shutil.copy(Path(raw_sessions) / CLASSIFIER, published)  # downloaded on an earlier open
    used = []
    extract_chunk = widget_module.extract_chunk

    def recorded(*args, **kwargs):
        used.append(kwargs["flip_classifier"])
        return extract_chunk(*args, **kwargs)

    monkeypatch.setattr(widget_module, "extract_chunk", recorded)
    tool = _open(project, monkeypatch)
    tool.arena.session_data.frames_to_extract = 20

    click(buttons_of(tool.arena.view)["Compute extraction"])

    assert [Path(path).resolve() for path in used] == [published.resolve()]
    assert len(tool.arena.session_data.images["Extracted mouse"]) == 20

    # a classifier trained in the project takes the published one's place
    class Checked(Exception):
        pass

    def validate_flip_classifier(settings, recording=None):
        used.append(settings["flip_classifier"])
        raise Checked

    monkeypatch.setattr(widget_module, "validate_flip_classifier", validate_flip_classifier)
    trained = Path(project.folder) / TRAINED_FLIP_CLASSIFIER
    trained.write_bytes(b"a classifier the flip-classifier notebook trained")
    with pytest.raises(Checked):
        tool.arena.compute_extraction()
    assert Path(used[-1]).resolve() == trained.resolve()


def test_with_detection_present_no_line_shows(tmp_path, raw_sessions, monkeypatch, no_download):
    from IPython import display as ipython_display

    project = small_project(tmp_path / "project", raw_sessions)

    tool = _open(project, monkeypatch)
    tool.frame.wait(5)

    assert tool.frame.detection == {"state": "ready"}
    assert tool.frame.problem == {}
    shown = []
    monkeypatch.setattr(ipython_display, "display", lambda *objects, **kwargs: shown.extend(objects))
    tool._ipython_display_()
    assert shown == [tool.frame, tool.arena]


def test_every_recording_is_listed_extracted_or_not(tmp_path, raw_sessions, monkeypatch, no_download):
    project = small_project(tmp_path / "project", raw_sessions, ("saline_example_0", "saline_example_1"))
    recorded_extraction(project, "saline_example_0/depth.avi")

    tool = _open(project, monkeypatch)

    listed = ["saline_example_0/depth.avi", "saline_example_1/depth.avi"]
    assert list(tool.arena.sessions) == listed
    assert tool.arena.session_data.param.path.objects == listed
    assert tool.frame.lines == []


def test_a_project_with_every_recording_extracted_still_opens_them(tmp_path, raw_sessions, monkeypatch,
                                                                   no_download):
    project = small_project(tmp_path / "project", raw_sessions)
    recorded_extraction(project, "saline_example_0/depth.avi")

    tool = _open(project, monkeypatch)

    assert tool.arena.view is not None
    assert list(tool.arena.sessions) == ["saline_example_0/depth.avi"]
    assert tool.frame.lines == []
    assert tool.frame.problem == {}


def test_adjusting_an_extracted_recordings_arena_plans_it_again(tmp_path, raw_sessions, monkeypatch,
                                                                no_download):
    from moseq2_extract import project as extraction

    project = small_project(tmp_path / "project", raw_sessions, ("saline_example_0", "saline_example_1"))
    extracted, other = "saline_example_0/depth.avi", "saline_example_1/depth.avi"
    recorded_extraction(project, extracted)
    tool = _open(project, monkeypatch)

    tool.arena.session_data.path = extracted
    tool.arena.session_data.crop_size = 100
    click(buttons_of(tool.arena.view)["Save session parameters"])

    plans = {p.key: (p.plan, p.reason) for p in extraction.plan(project)}
    assert plans == {extracted: ("redo", "its arena was adjusted"), other: ("new", "")}


def test_outside_a_project_the_tool_says_how_to_start_one(tmp_path, monkeypatch, no_download):
    from IPython import display as ipython_display
    from moseq2_app.notebook import arena_tool

    folder = tmp_path / "not_a_project"
    folder.mkdir()
    monkeypatch.chdir(folder)

    tool = arena_tool()

    assert tool.frame.problem["title"] == (f"This notebook isn't in a MoSeq2 project folder yet: there's no "
                                           f"config.yaml in {folder}.")
    assert tool.arena is None
    shown = []
    monkeypatch.setattr(ipython_display, "display", lambda *objects, **kwargs: shown.extend(objects))
    tool._ipython_display_()
    assert shown == [tool.frame]
    assert list(folder.iterdir()) == []
