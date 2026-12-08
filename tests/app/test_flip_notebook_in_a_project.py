"""The Flip-Classifier-Training notebook works in the project it sits in.

Its cells name no paths. They run in the notebook's kernel's working folder,
the project folder, as the pipeline notebook's steps do: the labeling widget
shows the extractions of the sessions the project's ``moseq2-project.yaml``
lists, training reads the project's settings and saves the classifier to one
fixed file in the project folder (``flip_classifier_trained.pkl``), applying
uses that file, and the preview shows the project's extractions. From then on
extraction uses that classifier in place of Setup's Animals choice
(``moseq2_extract.project.head_tail_detection``). Training given a path saves a
second classifier there and leaves the project's alone. Outside a project each
of them stops and says how to start one.
"""

from __future__ import annotations

import json
import pickle

import h5py
import numpy as np
import pytest

from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_common.records import read_record
from moseq2_common.yaml import write_yaml

from cells import NOTEBOOKS
from extract_projects import small_project

NOTEBOOK = "Flip-Classifier-Training-Notebook.ipynb"
TRAINED = "flip_classifier_trained.pkl"

#: The modules removed with the 1.x Extract-Modeling, Analysis and Apply notebooks.
REMOVED_MODULES = ("moseq2_app.main", "moseq2_app.util", "moseq2_app.gui", "moseq2_app.stat", "moseq2_app.viz",
                   "moseq2_app.scalars")


def _code_cells():
    cells = json.loads((NOTEBOOKS / NOTEBOOK).read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def _config(root):
    """``root`` as a project: its config.yaml, as a Kinect v2 project's is written."""
    from moseq2_extract.project import generate_config

    root.mkdir(parents=True, exist_ok=True)
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    return Project.at(root)


def _labels(root, size=20, n=30):
    """Saved flip labels in ``root``: ``n`` frames of one session, ``size`` x ``size``, a body and a head, every
    frame labeled facing right, as the labeling widget's Save Labels writes them."""
    rng = np.random.default_rng(0)
    session = root / "labeled" / "results.h5"
    session.parent.mkdir(parents=True)
    s = size // 20
    frames = np.zeros((n, size, size), dtype=np.uint8)
    frames[:, 8 * s:12 * s, 2 * s:10 * s] = 50
    frames[:, 6 * s:14 * s, 10 * s:16 * s] = 80
    with h5py.File(session, "w") as f:
        f["frames"] = frames + rng.integers(0, 5, size=frames.shape, dtype=np.uint8)
    index = root / "flip-training-frame-ranges.p"
    with index.open("wb") as f:
        pickle.dump(({"session": str(session)}, {"session": [(False, range(0, n))]}), f)
    return index


def _extraction(h5, frames=10):
    """A finished extraction at ``h5``: its frames, angles and uuid."""
    h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5, "w") as f:
        f["frames"] = np.zeros((frames, 20, 20), dtype=np.uint8)
        f["scalars/angle"] = np.zeros(frames)
        f["metadata/uuid"] = h5.parent.name


@pytest.fixture
def extracted_project(tmp_path, monkeypatch):
    """A project whose moseq2-project.yaml lists three sessions, two of them extracted, with a finished
    extraction outside the sessions' folders that it does not list; the notebook runs in its folder."""
    import panel as pn

    pn.extension()
    project = _config(tmp_path / "project")
    root = project.folder
    for name in ("session_a", "session_b"):
        _extraction(root / "aggregate_results" / name / "results.h5")
    _extraction(root / "copied_elsewhere" / "results.h5")
    write_yaml({"sessions": {f"{name}/depth.avi": {"recording": f"{name}/depth.avi",
                                                   "folder": f"aggregate_results/{name}", "uuid": name}
                             for name in ("session_a", "session_b", "session_c")}},
               str(project.bookkeeping_file))
    monkeypatch.chdir(root)
    return project


def test_the_notebook_cells_name_no_paths():
    cells = _code_cells()

    assert not [cell for cell in cells if "/path/to" in cell]
    train = next(cell for cell in cells if "train_flip_classifier(" in cell)
    assert "out_path=" in train, "the training cell does not say how to save a second classifier"


def test_the_flip_notebook_calls_no_removed_function():
    """Every name the notebook's cells import from MoSeq2 is in this version, and none comes from a module removed
    with the 1.x notebooks: the preview cell imports ``preview_extractions`` from ``moseq2_app.flip.preview``."""
    import ast
    import importlib

    imported = []
    for cell in _code_cells():
        for node in ast.walk(ast.parse(cell)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("moseq2"):
                imported += [(node.module, alias.name) for alias in node.names]

    assert ("moseq2_app.flip.preview", "preview_extractions") in imported
    for module, name in imported:
        assert not any(module == removed or module.startswith(f"{removed}.") for removed in REMOVED_MODULES), (
            f"the notebook imports {name} from {module}, which was removed")
        assert hasattr(importlib.import_module(module), name), f"{module} has no {name}"


def test_training_saves_to_the_projects_fixed_file(tmp_path, monkeypatch):
    from moseq2_app.flip.train import default_classifier_path
    from moseq2_app.steps import train_flip_classifier

    project = _config(tmp_path / "project")
    index = _labels(project.folder)
    monkeypatch.chdir(project.folder)

    trained = train_flip_classifier(str(index), classifier="RF")

    assert default_classifier_path(project) == project.folder / TRAINED
    assert trained.classifier == project.folder / TRAINED
    assert trained.classifier.is_file()
    record = read_record(trained.classifier)
    assert record["step"] == "train-flip-classifier"
    assert str(project.config_file) in [entry["path"] for entry in record["inputs"]]


def test_out_path_saves_a_second_classifier_and_leaves_the_first(tmp_path, monkeypatch):
    from moseq2_app.steps import train_flip_classifier
    from moseq2_extract.project import head_tail_detection

    project = _config(tmp_path / "project")
    index = _labels(project.folder)
    monkeypatch.chdir(project.folder)
    first = train_flip_classifier(str(index)).classifier
    kept = first.read_bytes()

    second = train_flip_classifier(str(index), out_path="second_classifier.pkl").classifier

    assert second.resolve() == (project.folder / "second_classifier.pkl").resolve()
    assert second.is_file()
    assert first.read_bytes() == kept
    assert head_tail_detection(project).path == project.folder / TRAINED


def test_extraction_uses_the_trained_classifier_once_it_exists(tmp_path, raw_sessions, monkeypatch):
    """Goal 6 and R17, end to end: before training, extraction would use the published classifier for the
    project's animals; once the notebook has trained one, extraction uses it, and downloads nothing. The arena
    tool's previews resolve their classifier the same way (``head_tail_detection``)."""
    from moseq2_app.steps import train_flip_classifier
    from moseq2_extract import project as extraction
    from moseq2_extract.recordings import session_outputs

    downloads = []
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, target: downloads.append(url))
    project = small_project(tmp_path / "project", raw_sessions, classifier=False, num_frames=30)
    assert extraction.head_tail_detection(project).source == "published"
    index = _labels(project.folder, size=80)
    monkeypatch.chdir(project.folder)

    trained = train_flip_classifier(str(index)).classifier

    detection = extraction.head_tail_detection(project)
    assert (detection.source, detection.path) == ("trained", trained)
    run = extraction.extract(project)
    assert run.failed == {} and len(run.extracted) == 1
    h5 = session_outputs(project, run.extracted[0]).h5
    assert read_record(h5)["options"]["flip_classifier"] == str(trained)
    assert downloads == []


def test_the_widget_finds_the_projects_extractions(extracted_project):
    from moseq2_app.flip.widget import FlipClassifierWidget

    root = extracted_project.folder

    widget = FlipClassifierWidget()

    assert {name: str(path) for name, path in widget.sessions.items()} == {
        "session_a/results.h5": str(root / "aggregate_results" / "session_a" / "results.h5"),
        "session_b/results.h5": str(root / "aggregate_results" / "session_b" / "results.h5"),
    }
    assert widget.training_data_path == str(root / "flip-training-frame-ranges.p")


def test_applying_and_previewing_use_the_project(extracted_project, monkeypatch, displayed):
    """Applying with no classifier named uses the project's trained one, and stops before any frame changes
    when the project has none; the preview with no folder shows the project's extractions."""
    import ipywidgets as widgets

    from moseq2_app.flip import widget as flip
    from moseq2_app.flip.preview import preview_extractions

    root = extracted_project.folder
    used = []
    monkeypatch.setattr(flip, "get_flips", lambda frames, flip_file, **kw: used.append(flip_file)
                        or np.zeros(len(frames), dtype=bool))
    opened = flip.FlipClassifierWidget()

    with pytest.raises(FileNotFoundError) as missing:
        opened.apply_flip_classifier(verbose=False)
    assert str(root / TRAINED) in str(missing.value)
    assert used == []

    (root / TRAINED).write_bytes(b"a classifier the notebook trained")
    opened.apply_flip_classifier(verbose=False)
    assert set(used) == {str(root / TRAINED)}

    for name in ("session_a", "session_b"):
        (root / "aggregate_results" / name / "results.mp4").write_bytes(b"")
    preview_extractions()
    assert sorted(dict(displayed.one(widgets.Dropdown).options).values()) == [
        str(root / "aggregate_results" / name / "results.mp4") for name in ("session_a", "session_b")]


def test_outside_a_project_the_notebook_says_how_to_start_one(tmp_path, monkeypatch):
    from moseq2_app.flip.widget import FlipClassifierWidget
    from moseq2_app.flip.preview import preview_extractions
    from moseq2_app.steps import train_flip_classifier

    index = _labels(tmp_path)
    monkeypatch.chdir(tmp_path)

    for run in (lambda: train_flip_classifier(str(index)), FlipClassifierWidget, preview_extractions):
        with pytest.raises(ExpectedError) as stopped:
            run()
        assert str(stopped.value) == (f"This notebook isn't in a MoSeq2 project folder yet: there's no config.yaml "
                                      f"in {tmp_path}.")
        assert stopped.value.fix.startswith("run Setup (step 1) and press Save")
    assert not (tmp_path / TRAINED).exists()
