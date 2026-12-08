"""The notebook's Setup step: ``from moseq2_app.notebook import setup`` then ``setup()``.

Running the cell opens the GUI on the notebook's folder, a project or not yet:
the installation checks, then the project settings (the camera, the animals and
the recordings included), each recording with its camera and length. The
Animals setting's hint says which head/tail detection extraction will use: the
one for the animals chosen, the project's trained classifier in its place, or,
for implant animals on an Azure camera, that there is no version for that
camera. Save writes the settings, starting the project when the folder has no
``config.yaml``, and every GUI open on the project reads it again. A message
from the page reaches the widget as ``_handle_custom_msg``, the way ipywidgets
hands it on.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from moseq2_common.yaml import read_yaml, write_config
from extract_projects import small_project
from fixtures import fetch_azure_mkv

TWO = ("saline_example_0", "saline_example_1")
KEYS = tuple(f"{name}/depth.avi" for name in TWO)
#: What Setup shows of where the syllables come from while they are learnt from the recordings.
LEARNING = {"syllables_from": "learn", "trained_model": "", "trained_pca": ""}

#: The Animals hint with the project's trained classifier (W19).
TRAINED_HINT = "Head/tail detection: your trained classifier, used in place of the Animals choice."
#: The Animals note for implant animals on an Azure Kinect or Orbbec Femto camera (design record).
AZURE_NOTE = ("There's no version of this for Azure Kinect or Orbbec Femto cameras yet, so MoSeq2 would use the "
              "one for adult C57 mice.")


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Model fitting's check sees one CPU, as on a computer without a GPU."""
    monkeypatch.setattr("jax.devices", lambda *args, **kwargs: [SimpleNamespace(platform="cpu")])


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
    project = small_project(tmp_path / "project", raw_sessions, TWO, classifier=False)
    before = _listing(tmp_path)

    widget = _open(project.folder, in_folder)

    assert [check["id"] for check in widget.checks] == ["moseq2", "model_fitting"]
    for check in widget.checks:
        assert check["status"] in ("good", "warning", "critical") and check["label"] and check["value"]
    assert [section["title"] for section in widget.sections] == ["Project settings"]
    fields = widget.sections[0]["fields"]
    assert [(f["key"], f["type"], f["label"]) for f in fields] == [
        ("camera_type", "choice", "Camera"), ("animals", "choice", "Animals"), ("exclude", "checklist", "Included"),
        ("syllables_from", "choice", "Syllables from"), ("trained_model", "text", "Model"),
        ("trained_pca", "text", "Its PCA")]
    assert [c["value"] for c in _field(widget, "camera_type")["choices"]] == ["auto", "kinect", "azure"]
    assert [c["value"] for c in _field(widget, "animals")["choices"]] == ["c57", "fiber", "inscopix", "other"]
    assert widget.saved == {"camera_type": "auto", "animals": "c57", "exclude": [], **LEARNING}
    assert [(item["id"], item["label"]) for item in _field(widget, "exclude")["items"]] == list(zip(KEYS, TWO))
    assert _field(widget, "animals")["hint"] == "Head/tail detection: adult C57 mice."
    assert widget.project_exists is True
    assert widget.problem == {}
    assert _listing(tmp_path) == before


def test_save_writes_camera_animals_and_exclude_and_updates_every_open_gui(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO, classifier=False)
    extract = _open(project.folder, in_folder, "extract")
    assert [r["id"] for r in extract.recordings] == list(KEYS)
    setup = _open(project.folder, in_folder)
    other_setup = _open(project.folder, in_folder)

    _save(setup, camera_type="kinect", animals="fiber", exclude=[KEYS[1]])

    assert setup.problem == {}
    data = read_yaml(str(project.config_file))
    assert (data["camera_type"], data["animals"], data["exclude"]) == ("kinect", "fiber", [KEYS[1]])
    assert setup.saved == {"camera_type": "kinect", "animals": "fiber", "exclude": [KEYS[1]], **LEARNING}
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
    assert setup.saved == {"camera_type": "auto", "animals": "c57", "exclude": [], **LEARNING}
    assert [item["id"] for item in _field(setup, "exclude")["items"]] == list(KEYS)
    assert not (folder / "config.yaml").exists()

    _save(setup)

    assert setup.problem == {}
    assert setup.project_exists is True
    data = read_yaml(str(folder / "config.yaml"))
    assert (data["camera_type"], data["animals"], data["exclude"]) == ("auto", "c57", [])
    assert {"extract", "pca", "computing"} <= set(data)
    assert extract.problem == {}
    assert [r["id"] for r in extract.recordings] == list(KEYS)


def test_unticking_in_a_new_folder_starts_the_project_with_it_left_out(tmp_path, raw_sessions, in_folder):
    folder = _recordings(tmp_path / "project", raw_sessions)
    setup = _open(folder, in_folder)

    _save(setup, exclude=[KEYS[0]], camera_type="azure")

    data = read_yaml(str(folder / "config.yaml"))
    assert (data["camera_type"], data["exclude"]) == ("azure", [KEYS[0]])
    assert data["extract"]["crop_size"] == [120, 120], "the Azure camera's preset settings"


def test_azure_with_implant_animals_shows_the_azure_note(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "chosen", raw_sessions, TWO[:1], classifier=False)
    _set(project.config_file, camera_type="azure", animals="fiber")
    animals = _field(_open(project.folder, in_folder), "animals")
    assert animals["hint"] == AZURE_NOTE
    assert animals["azure_note"] == AZURE_NOTE, "the page shows it as the camera and animals are changed"

    _set(project.config_file, camera_type="kinect")
    assert _field(_open(project.folder, in_folder), "animals")["hint"] == \
        "Head/tail detection: large mice with fiber implants."

    detected = _azure_folder(tmp_path / "detected")
    _save(_open(detected, in_folder), animals="inscopix")
    assert read_yaml(str(detected / "config.yaml"))["camera_type"] == "azure"
    _set(detected / "config.yaml", camera_type="auto")
    animals = _field(_open(detected, in_folder), "animals")
    assert animals["detected_camera"] == "azure"
    assert animals["hint"] == AZURE_NOTE


def test_a_trained_classifier_shows_in_the_animals_hint(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], classifier=False)
    assert _field(_open(project.folder, in_folder), "animals")["hint"] == "Head/tail detection: adult C57 mice."

    (Path(project.folder) / "flip_classifier_trained.pkl").write_bytes(b"a trained classifier")

    animals = _field(_open(project.folder, in_folder), "animals")
    assert animals["hint"] == TRAINED_HINT
    assert animals["fixed_hint"] == TRAINED_HINT, "the hint stays whatever Animals the page picks"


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
