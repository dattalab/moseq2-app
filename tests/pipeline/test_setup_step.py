"""The notebook's Setup step: ``from moseq2_app.notebook import setup`` then ``setup()``.

Running the cell opens the GUI on the notebook's folder, a project or not yet:
the installation checks, then the project settings (whether the animals wear a
cable or an implant, and the recordings included), each recording with its
camera and length. Opening it measures, behind the page, the startup probe of
each included recording that has none cached, saying how far it has got; then
the page reads the project again. The Animals note says what the probes show
about cables: green on the suggested choice, amber on the other (the setting
decides), amber on both when the recordings look mixed, and the cabled track's
refusal on Cable or implant when recordings show rats. A recording whose
probe failed is measured once and listed above the settings with its error's
message and fix. In a folder that is not a project yet the suggestion is the
setting's default. Save writes the
settings, starting the project when the folder has no ``config.yaml``, and
every GUI open on the project reads it again. A message from the page reaches
the widget as ``_handle_custom_msg``, the way ipywidgets hands it on.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config
from extract_projects import cache_probe, small_project
from fixtures import fetch_azure_mkv

TWO = ("saline_example_0", "saline_example_1")
KEYS = tuple(f"{name}/depth.avi" for name in TWO)


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


def _recordings(folder: Path, raw_sessions, names=TWO) -> Path:
    """A folder holding ``names`` from the fixture and nothing else: where a person starts."""
    folder.mkdir(parents=True)
    for name in names:
        shutil.copytree(Path(raw_sessions) / name, folder / name)
    return folder


def _azure_folder(folder: Path) -> Path:
    (folder / "session_1").mkdir(parents=True)
    shutil.copy(Path(fetch_azure_mkv()) / "depth.mkv", folder / "session_1" / "depth.mkv")
    return folder


def _set(config_file, **top_level):
    data = read_yaml(str(config_file))
    data.update(top_level)
    write_config(data, str(config_file))


def _open(folder, in_folder, step="setup"):
    import moseq2_app.notebook as notebook

    in_folder(folder)
    return getattr(notebook, step)()


def _field(widget, key):
    return next(field for section in widget.sections for field in section["fields"] if field["key"] == key)


def _save(widget, **changes):
    widget._handle_custom_msg({"action": "save", "draft": {**widget.saved, **changes}}, [])


def _listing(root: Path) -> list:
    return sorted(p.relative_to(root) for p in Path(root).rglob("*") if not p.name.startswith(".nfs"))


def test_setup_shows_every_check_and_the_project_settings(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    before = _listing(tmp_path)

    widget = _open(project.folder, in_folder)

    assert [check["id"] for check in widget.checks] == ["moseq2"]
    for check in widget.checks:
        assert check["status"] in ("good", "warning", "critical") and check["label"] and check["value"]
    assert [section["title"] for section in widget.sections] == ["Project settings"]
    fields = widget.sections[0]["fields"]
    assert [(f["key"], f["type"], f["label"]) for f in fields] == [
        ("tethered", "choice", "Animals"), ("exclude", "checklist", "Included")]
    assert [(c["value"], c["label"]) for c in _field(widget, "tethered")["choices"]] == [
        (False, "No cable"), (True, "Cable or implant")]
    assert widget.saved == {"tethered": False, "exclude": []}
    assert [(item["id"], item["label"]) for item in _field(widget, "exclude")["items"]] == list(zip(KEYS, TWO))
    assert not _field(widget, "tethered").get("hint"), "no recording has a probe yet"
    assert widget.project_exists is True
    assert widget.problem == {}
    assert _listing(tmp_path) == before


def test_save_writes_animals_and_exclude_and_updates_every_open_gui(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    extract = _open(project.folder, in_folder, "extract")
    assert [r["id"] for r in extract.recordings] == list(KEYS)
    setup = _open(project.folder, in_folder)
    other_setup = _open(project.folder, in_folder)

    _save(setup, tethered=True, exclude=[KEYS[1]])

    assert setup.problem == {}
    data = read_yaml(str(project.config_file))
    assert (data["tethered"], data["exclude"]) == (True, [KEYS[1]])
    assert "camera_type" not in data
    assert setup.saved == {"tethered": True, "exclude": [KEYS[1]]}
    assert setup.saved_at.startswith("at ")
    assert other_setup.saved == setup.saved
    assert [r["id"] for r in extract.recordings] == [KEYS[0]]

    _save(setup, exclude=[])
    assert read_yaml(str(project.config_file))["exclude"] == []
    assert [r["id"] for r in extract.recordings] == list(KEYS)


def test_save_in_a_folder_without_a_project_writes_config_yaml(tmp_path, raw_sessions, in_folder):
    folder = _recordings(tmp_path / "project", raw_sessions)
    extract = _open(folder, in_folder, "extract")
    assert extract.problem["title"].startswith("This notebook isn't in a MoSeq2 project folder yet")

    setup = _open(folder, in_folder)
    assert setup.problem == {}
    assert setup.project_exists is False
    assert setup.saved == {"tethered": False, "exclude": []}
    assert [item["id"] for item in _field(setup, "exclude")["items"]] == list(KEYS)
    assert not (folder / "config.yaml").exists()

    _save(setup)

    assert setup.problem == {}
    assert setup.project_exists is True
    data = read_yaml(str(folder / "config.yaml"))
    assert (data["tethered"], data["exclude"]) == (False, [])
    assert "camera_type" not in data
    assert {"extract", "pca", "computing"} <= set(data)
    assert extract.problem == {}
    assert [r["id"] for r in extract.recordings] == list(KEYS)


def test_unticking_in_a_new_folder_starts_the_project_with_it_left_out(tmp_path, raw_sessions, in_folder):
    folder = _recordings(tmp_path / "project", raw_sessions)
    setup = _open(folder, in_folder)

    _save(setup, exclude=[KEYS[0]], tethered=True)

    data = read_yaml(str(folder / "config.yaml"))
    assert (data["tethered"], data["exclude"]) == (True, [KEYS[0]])


NO_CABLE = ("No cable or implant shows in any of the 2 recordings. A thin dark cable can go unseen; pick Cable or "
            "implant if your animals wear one.")
CABLE = "A cable or implant shows in 2 of the 2 recordings."


def _notes(field):
    """Each choice's note as the page shows it when that choice is picked: its warning (amber) or the hint
    (green)."""
    return {choice["label"]: (("amber", choice["warning"]) if choice.get("warning") else ("green", field["hint"]))
            for choice in field["choices"]}


def test_the_animals_note_says_what_the_cached_probes_show(tmp_path, raw_sessions, in_folder):
    """Each recording's cached probe holds its cable score: the suggested choice's note is green, the other's
    amber, saying the setting decides. The saved setting does not change the notes."""
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    for key in KEYS:
        cache_probe(project, key, cable_score=0.0)
    field = _field(_open(project.folder, in_folder), "tethered")
    assert _notes(field) == {
        "No cable": ("green", NO_CABLE),
        "Cable or implant": ("amber", f"{NO_CABLE} Animals is set to Cable or implant, so the recordings are "
                                      "extracted as that says.")}

    _set(project.config_file, tethered=True)
    again = _open(project.folder, in_folder)
    assert again.saved["tethered"] is True
    assert _field(again, "tethered") == field

    for key in KEYS:
        cache_probe(Project.at(project.folder), key, cable_score=0.6)
    assert _notes(_field(_open(project.folder, in_folder), "tethered")) == {
        "No cable": ("amber", f"{CABLE} Animals is set to No cable, so the recordings are extracted as that says."),
        "Cable or implant": ("green", CABLE)}


def test_a_mixed_project_is_amber_on_either_choice(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    cache_probe(project, KEYS[0], cable_score=0.3)
    cache_probe(project, KEYS[1], cable_score=0.0)
    for name in ("amphetamine_example_0", "amphetamine_example_1"):
        shutil.copytree(Path(raw_sessions) / name, Path(project.folder) / name)
        cache_probe(project, f"{name}/depth.avi", cable_score=0.0)

    notes = _notes(_field(_open(project.folder, in_folder), "tethered"))

    mixed = ("A cable or implant shows in only 1 of the 4 recordings. If some animals wear one and some don't, "
             "extract them in separate projects.")
    assert notes == {"No cable": ("amber", mixed),
                     "Cable or implant": ("amber", f"{mixed} Animals is set to Cable or implant, so the recordings "
                                                   "are extracted as that says.")}


def test_cable_or_implant_with_rats_shows_the_refusal(tmp_path, raw_sessions, in_folder):
    """The cabled track refuses a rat-sized recording when it is extracted; Setup says so on that choice first."""
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    for key in KEYS:
        cache_probe(project, key, grid_scale=0.45, cable_score=0.9)

    notes = _notes(_field(_open(project.folder, in_folder), "tethered"))

    assert notes == {
        "No cable": ("green", "The recordings show rats, and the cable repair is for mice, so they are extracted "
                              "without it."),
        "Cable or implant": ("amber", "The recordings show rats, and the cable repair was trained on mice and can't "
                                      "be used on a rat's recording, so with Animals set to Cable or implant, "
                                      "extracting them stops with an error. Set Animals to No cable to extract them "
                                      "without the cable repair.")}


def test_in_a_new_folder_the_suggestion_is_the_default_and_save_writes_it(tmp_path, raw_sessions, in_folder):
    folder = _recordings(tmp_path / "project", raw_sessions)
    for key in KEYS:
        cache_probe(Project.at(folder), key, cable_score=0.6)

    setup = _open(folder, in_folder)
    assert setup.saved == {"tethered": True, "exclude": []}

    _save(setup)

    assert read_yaml(str(folder / "config.yaml"))["tethered"] is True
    assert setup.saved == {"tethered": True, "exclude": []}


@pytest.mark.setup_measures
def test_opening_measures_the_recordings_without_a_probe_behind_the_page(tmp_path, raw_sessions, in_folder,
                                                                          monkeypatch):
    """Each included recording without a cached probe is measured once, one at a time, with ``measuring`` saying
    how far it has got; then the page reads the project again and the note appears. Nothing but the probes is
    written."""
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    before = _listing(tmp_path)
    shown = []

    from moseq2_app.notebook.setup import SetupWidget

    real = SetupWidget.__init__

    def watching(self, *args, **kwargs):
        self.observe(lambda change: shown.append(dict(change["new"])), "measuring")
        real(self, *args, **kwargs)

    monkeypatch.setattr(SetupWidget, "__init__", watching)
    widget = _open(project.folder, in_folder)
    assert widget.idle(timeout=300)

    assert shown == [{"done": 0, "total": 2, "current": TWO[0]}, {"done": 1, "total": 2, "current": TWO[1]}, {}]
    assert widget.measuring == {}
    assert _field(widget, "tethered")["hint"] == NO_CABLE
    probes = sorted(p.name for p in (Path(project.folder) / ".moseq2" / "probes").iterdir())
    assert len(probes) == 2
    assert {p for p in _listing(tmp_path) if p not in before} == {
        Path("project/.moseq2"), Path("project/.moseq2/probes"),
        *(Path("project/.moseq2/probes") / name for name in probes)}


@pytest.mark.setup_measures
def test_a_recording_that_cannot_be_measured_is_asked_for_once(tmp_path, raw_sessions, in_folder, monkeypatch):
    from moseq2_extract import project as extraction

    asked = []
    monkeypatch.setattr(extraction, "measure_probes",
                        lambda project, *, recordings, **kwargs: asked.append([key for key, _ in recordings]) or {})
    project = small_project(tmp_path / "project", raw_sessions, TWO)

    widget = _open(project.folder, in_folder)
    assert widget.idle(timeout=60)
    widget.refresh()
    assert widget.idle(timeout=60)

    assert asked == [[KEYS[0]], [KEYS[1]]]
    assert not _field(widget, "tethered").get("hint")



@pytest.mark.setup_measures
def test_a_recording_whose_animal_cannot_be_measured_is_listed_with_its_fix(tmp_path, raw_sessions, in_folder):
    """A file that is not a video can't be opened: its probe fails once, the page lists it with the error's fix,
    and opening the page again measures nothing."""
    from moseq2_extract import project as extraction
    from moseq2_extract.depth.reader import RecordingError
    from moseq2_extract.depth.run import measure_probe

    project = small_project(tmp_path / "project", raw_sessions, TWO)
    for key in KEYS:
        cache_probe(project, key, cable_score=0.0)
    broken = Path(project.folder) / "broken" / "depth.avi"
    broken.parent.mkdir()
    broken.write_bytes(b"not a video")
    with pytest.raises(RecordingError) as raised:
        measure_probe(broken)

    widget = _open(project.folder, in_folder)
    assert widget.idle(timeout=300)

    assert widget.failures == [{
        "title": "broken: measuring the animal failed",
        "text": f"{raised.value.headline} {extraction.PROBE_FAILED_NOTE}",
        "fix": raised.value.fix, "help": raised.value.help_page or "", "items": []}]
    assert _field(widget, "tethered")["hint"] == NO_CABLE
    again = _open(project.folder, in_folder)
    assert again._measurer is None and again.measuring == {}
    assert again.failures == widget.failures


@pytest.mark.setup_measures
def test_an_empty_recording_is_listed_as_empty_before_it_is_measured(tmp_path, raw_sessions, in_folder,
                                                                   monkeypatch):
    """The input check that says a file is empty comes before the startup probe, which would say only that the
    file can't be opened as a video."""
    from moseq2_extract import project as extraction
    from moseq2_extract.depth import run as depth_run
    from moseq2_extract.steps import RECORDING_ADVICE

    project = small_project(tmp_path / "project", raw_sessions, TWO)
    for key in KEYS:
        cache_probe(project, key, cable_score=0.0)
    empty = Path(project.folder) / "empty" / "depth.avi"
    empty.parent.mkdir()
    empty.write_bytes(b"")
    measured = []
    monkeypatch.setattr(depth_run, "measure_probe", lambda recording, **kwargs: measured.append(recording))

    widget = _open(project.folder, in_folder)
    assert widget.idle(timeout=300)

    assert widget.failures == [{
        "title": "empty: measuring the animal failed",
        "text": f"extract needs {empty}, which is empty. {RECORDING_ADVICE} {extraction.PROBE_FAILED_NOTE}",
        "fix": "", "help": "", "items": []}]
    assert measured == []


def test_each_recording_shows_its_camera_and_length(tmp_path, raw_sessions, in_folder):
    from moseq2_common.project import Project
    from moseq2_extract.project import recordings_info

    folder = _recordings(tmp_path / "project", raw_sessions)
    shutil.copytree(_azure_folder(tmp_path / "azure") / "session_1", folder / "session_1")

    items = _field(_open(folder, in_folder), "exclude")["items"]

    info = recordings_info(Project.at(folder))
    assert [(r.key, r.camera) for r in info] == [(KEYS[0], "kinect"), (KEYS[1], "kinect"),
                                                ("session_1/depth.mkv", "azure")]
    assert all(0 < r.minutes < 1 for r in info)
    # each under a minute, so in seconds
    seconds = [round(r.minutes * 60) for r in info]
    assert [(item["id"], item["meta"]) for item in items] == [
        (KEYS[0], f"Kinect v2, {seconds[0]} s"), (KEYS[1], f"Kinect v2, {seconds[1]} s"),
        ("session_1/depth.mkv", f"Azure Kinect or Orbbec Femto, {seconds[2]} s")]


@pytest.mark.parametrize("seconds, shown", [(0.2, "0 s"), (40, "40 s"), (59.4, "59 s"), (59.6, "1 min"),
                                            (100, "2 min"), (750, "12 min")])
def test_a_recording_under_a_minute_shows_its_length_in_seconds(seconds, shown):
    from moseq2_app.notebook.setup import _meta

    assert _meta(SimpleNamespace(camera="kinect", minutes=seconds / 60)) == f"Kinect v2, {shown}"
    assert _meta(SimpleNamespace(camera=None, minutes=seconds / 60)) == shown
