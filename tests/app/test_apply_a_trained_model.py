"""Labelling new recordings with a model fitted before: Setup's "Syllables from", then Train PCA and Fit model.

Setup's "Syllables from" is "Learn them from these recordings" or "A model fitted
before", which names the model and its PCA (``trained_model``, ``trained_pca``
in ``config.yaml``; the PCA is ``_pca/pca.h5`` in the model's project unless
named). In that mode Train PCA copies the PCA into the project with a record
naming its source and writes its trained settings to the ``pca`` section, so
Scores and changepoints runs on it unchanged, and stops when the project crops
to another size, naming the size the PCA was trained on. Fit model labels every
included recording with the model into ``models/model.p``, which becomes the
current model, as a fit's does, and labels as ``moseq2 standalone apply-model``
does. ``moseq2 setup --trained-model PATH [--trained-pca PATH]`` sets the mode
and ``--trained-model none`` goes back. Switching modes makes Train PCA and Fit
model out of date, and going back puts the ``pca`` settings the copy wrote back
as they were before it.

The model is fitted once for the module (``trained_projects.fitted_project``:
real Train PCA, Scores and changepoints and a three-round fit on three
synthetic recordings); each test labels a new project of two other synthetic
recordings with it.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import joblib
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError
from moseq2_common.project import StepStatus
from moseq2_common.yaml import read_yaml
from model_projects import set_section
from reporting import CollectingReporter
from trained_projects import (TRAINED_SETTING, copied_and_scored, fitted_project, model_file, name_model,
                              new_project, pca_file, pca_machine)

#: Setup's hint under "A model fitted before" (W52).
W52_HINT = ("Your recordings get that model's syllables, so they can be compared with the recordings it was fitted "
            "to. Its PCA is found beside the model unless it was moved.")
#: What to do about a PCA Setup names where there is none (W54).
W54_FIX = ("find `pca.h5` in the `_pca` folder of the project the model was fitted in, and set it as Its PCA in "
           "Setup (`moseq2 setup --trained-pca PATH`).")
#: What to do about a file that is not a usable model (W55).
W55_FIX = ("set Model in Setup to the `models/model.p` of the project it was fitted in (`moseq2 setup "
           "--trained-model PATH`), or refit that project with this version.")


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The project the model was fitted in."""
    return fitted_project(tmp_path_factory.mktemp("fitted") / "fitted")


def _open(step, project, monkeypatch):
    import moseq2_app.notebook as notebook

    monkeypatch.chdir(project.folder)
    return getattr(notebook, step)()


def _fields(widget) -> dict:
    return {field["key"]: field for section in widget.sections for field in section["fields"]}


def _save(widget, **changes):
    widget._handle_custom_msg({"action": "save", "draft": {**widget.saved, **changes}}, [])


def _config(project) -> dict:
    return read_yaml(str(project.config_file))


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def _said(text: str, output: str) -> bool:
    """Whether ``output`` says ``text``, however the terminal wrapped it."""
    return " ".join(text.split()) in " ".join(output.split())


def _when(record) -> str:
    return time_of_day(record["ended"])


def test_setup_saves_the_model_and_its_pca(tmp_path, fitted, monkeypatch):
    project = new_project(tmp_path / "new")
    setup = _open("setup", project, monkeypatch)
    from moseq2_app.notebook.setup import NO_MODEL

    fields = _fields(setup)
    assert list(fields) == ["camera_type", "animals", "exclude", "syllables_from", "trained_model", "trained_pca"]
    assert [(c["value"], c["label"]) for c in fields["syllables_from"]["choices"]] == [
        ("learn", "Learn them from these recordings"), ("trained", "A model fitted before")]
    assert fields["syllables_from"]["trained_hint"] == W52_HINT
    assert [(fields[key]["type"], fields[key]["label"], fields[key]["show_if"]) for key in ("trained_model",
                                                                                          "trained_pca")] == [
        ("text", "Model", {"key": "syllables_from", "value": "trained"}),
        ("text", "Its PCA", {"key": "syllables_from", "value": "trained"})]
    assert {key: setup.saved[key] for key in ("syllables_from", "trained_model", "trained_pca")} == {
        "syllables_from": "learn", "trained_model": "", "trained_pca": ""}

    # a path typed relative to the project is saved whole; the PCA is then found beside the model
    _save(setup, syllables_from="trained", trained_model=os.path.relpath(model_file(fitted), project.folder))
    assert setup.problem == {}
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(model_file(fitted)), None)
    assert {key: setup.saved[key] for key in ("syllables_from", "trained_model", "trained_pca")} == {
        "syllables_from": "trained", "trained_model": str(model_file(fitted)), "trained_pca": ""}
    assert "note" not in _fields(setup)["trained_model"] and "note" not in _fields(setup)["trained_pca"]

    other = tmp_path / "kept" / "pca.h5"
    other.parent.mkdir()
    shutil.copy(pca_file(fitted), other)
    _save(setup, trained_pca=str(other))
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(model_file(fitted)), str(other))

    # another model, named without its PCA, takes the PCA beside it; files that aren't there are noted
    missing = tmp_path / "elsewhere" / "models" / "model.p"
    _save(setup, trained_model=str(missing))
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(missing), None)
    fields = _fields(setup)
    assert (fields["trained_model"]["note"], fields["trained_model"]["note_warn"]) == (
        f"There's no file at {missing}.", True)
    assert fields["trained_pca"]["note"] == f"There's no file at {tmp_path / 'elsewhere' / '_pca' / 'pca.h5'}."

    before = _config(project)
    _save(setup, trained_model="")
    assert setup.problem["title"] == NO_MODEL
    assert _config(project) == before

    _save(setup, syllables_from="learn")
    assert setup.problem == {}
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (None, None)
    assert setup.saved["syllables_from"] == "learn"


def test_train_pca_copies_the_pca_with_a_record_naming_its_source(tmp_path, fitted, monkeypatch):
    from moseq2_app.notebook.pca import USES_PCA
    from moseq2_common.bookkeeping import load
    from moseq2_common.records import read_record, run_of

    project = new_project(tmp_path / "new")
    name_model(project, model_file(fitted))
    source = pca_file(fitted)
    widget = _open("train_pca", project, monkeypatch)
    assert widget.mode == "trained"
    assert widget.sections == [{"title": "The PCA", "fields": [],
                                "note": USES_PCA.format(pca=source, project=Path(fitted.folder))}]
    assert widget.status["text"] == "Not run yet."

    with pca_machine():
        widget.start(dict(widget.saved))
        run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    copy = pca_file(project)
    with h5py.File(copy, "r") as mine, h5py.File(source, "r") as theirs:
        np.testing.assert_array_equal(mine["components"][()], theirs["components"][()])
    record = read_record(copy)
    assert (record["step"], record["notes"]["source"]) == ("adopt-pca", str(source))
    assert next(item for item in record["inputs"] if item["path"] == str(source))["run"] == run_of(source)
    assert load(project).pca["components"] == "_pca/pca.h5"
    for stem in ("pca_components", "pca_scree"):
        for suffix in (".png", ".pdf"):
            assert (copy.parent / f"{stem}{suffix}").read_bytes() == (source.parent / f"{stem}{suffix}").read_bytes()
        assert read_yaml(str(copy.parent / f"{stem}.yaml")) == record
    assert widget.status == {"state": "current", "blocked": False,
                             "text": f"Up to date: uses the PCA from {Path(fitted.folder)}, copied {_when(record)}."}


def test_the_pcas_trained_settings_are_written_so_scores_run(tmp_path, fitted):
    from moseq2_pca import project as pca
    from moseq2_pca.helpers.data import read_trained_settings

    project = new_project(tmp_path / "new")
    name_model(project, model_file(fitted))
    reporter = CollectingReporter()
    with pca_machine():
        pca.train_pca(project, reporter=reporter)

    trained = read_trained_settings(str(pca_file(fitted)))
    assert trained["gaussfilter_time"] == TRAINED_SETTING["gaussfilter_time"]
    assert read_trained_settings(str(pca_file(project))) == trained
    section = _config(project)["pca"]
    assert {key: section[key] for key in trained} == trained

    with pca_machine():
        result = pca.scores_and_changepoints(project, reporter=reporter)
    with h5py.File(result.scores_file, "r") as f:
        assert sorted(f["scores"]) == ["uuid-ant", "uuid-bee"]
    from moseq2_app.status import step_status

    assert step_status(project, "scores-and-changepoints").state == "current"


def test_a_different_crop_size_stops_with_the_fix(tmp_path, fitted):
    from moseq2_pca.project import CropSizeError, train_pca

    project = new_project(tmp_path / "new")
    set_section(project, "extract", {"crop_size": [120, 120]})
    name_model(project, model_file(fitted))
    before = _config(project)

    with pytest.raises(CropSizeError) as raised:
        train_pca(project, reporter=CollectingReporter())

    assert raised.value.message == (f"The PCA at {pca_file(fitted)} was trained on 80 × 80 pixel crops, and this "
                                    "project crops to 120 × 120.")
    assert raised.value.fix == (f"set the crop size to 80 pixels in Extract's More settings (`crop_size` in "
                                f"{project.config_file}) and extract again, so the recordings match the model.")
    assert not pca_file(project).exists()
    assert _config(project) == before


def _wide_pca(folder: Path, fitted, *, crop_size=None) -> Path:
    """A PCA trained on crops of 60 x 100 pixels: the fitted project's PCA, its components cut to 6000 pixels, in
    ``folder``'s ``_pca``; with ``crop_size``, the extract section of ``folder``'s ``config.yaml`` names it."""
    from moseq2_common.yaml import write_config

    wide = folder / "_pca" / "pca.h5"
    wide.parent.mkdir(parents=True)
    shutil.copy(pca_file(fitted), wide)
    with h5py.File(wide, "a") as f:
        components = f["components"][()]
        del f["components"]
        f["components"] = components[:, :6000]
    if crop_size is not None:
        write_config({"extract": {"crop_size": crop_size}}, str(folder / "config.yaml"))
    return wide


def test_a_non_square_pca_names_the_crop_size_it_was_trained_on(tmp_path, fitted):
    from moseq2_pca.project import CropSizeError, train_pca

    project = new_project(tmp_path / "new")
    wide = _wide_pca(tmp_path / "wide", fitted, crop_size=[60, 100])
    name_model(project, model_file(fitted), wide)

    with pytest.raises(CropSizeError) as raised:
        train_pca(project, reporter=CollectingReporter())

    assert raised.value.message == (f"The PCA at {wide} was trained on 60 × 100 pixel crops, and this project crops "
                                    "to 80 × 80.")
    assert raised.value.fix == (f"set `crop_size` to [60, 100] in the extract section of {project.config_file} and "
                                "extract again, so the recordings match the model.")
    assert not pca_file(project).exists()


def test_a_pca_of_crops_nothing_names_says_how_many_pixels(tmp_path, fitted):
    from moseq2_pca.project import CropSizeError, train_pca

    project = new_project(tmp_path / "new")
    wide = _wide_pca(tmp_path / "wide", fitted)
    name_model(project, model_file(fitted), wide)

    with pytest.raises(CropSizeError) as raised:
        train_pca(project, reporter=CollectingReporter())

    assert raised.value.message == (f"The PCA at {wide} was trained on crops of 6000 pixels, and this project crops "
                                    "to 80 × 80 (6400 pixels).")
    assert raised.value.fix == (f"set `crop_size` in the extract section of {project.config_file} to the crop size "
                                f"the model's recordings were extracted with (`crop_size` in "
                                f"{tmp_path / 'wide' / 'config.yaml'}) and extract again, so the recordings match "
                                "the model.")


def test_fit_model_applies_the_model_and_analysis_reads_it(tmp_path, fitted, monkeypatch):
    from moseq2_app.notebook.fit import LABELS_APART, LABELS_WITH
    from moseq2_common.bookkeeping import load
    from moseq2_model import project as model
    from moseq2_viz.model.util import parse_model_results

    project = new_project(tmp_path / "new")
    name_model(project, model_file(fitted))
    copied_and_scored(project)
    widget = _open("fit_model", project, monkeypatch)
    assert widget.mode == "trained"
    assert [(s["title"], s.get("note")) for s in widget.sections] == [
        ("The model", LABELS_WITH.format(model=model_file(fitted), project=Path(fitted.folder))),
        ("Where it runs", LABELS_APART)]
    assert "target_duration" not in _fields(widget) and "num_iter" not in _fields(widget)

    widget.start(dict(widget.saved))
    run = widget.wait(600)

    assert run["state"] == "finished", widget.problem
    models = Path(project.folder) / "models"
    record = read_yaml(str(models / "model.yaml"))
    assert (record["step"], record["notes"]["trained_model"]) == ("apply-model", str(model_file(fitted)))
    assert widget.status == {"state": "current", "blocked": False,
                             "text": f"Up to date: all 2 included recordings labelled with the model from "
                                     f"{Path(fitted.folder)}, {_when(record)}."}
    assert widget.results["target"] is None and widget.results["used"] >= 1
    assert load(project).models["current"] == "models/model.p"
    for stem in model.FIGURES:
        assert (models / f"{stem}.png").is_file(), stem

    labels = joblib.load(model_file(project))
    assert labels["keys"] == ["uuid-ant", "uuid-bee"]
    with h5py.File(Path(project.folder) / "_pca" / "pca_scores.h5", "r") as f:
        assert [len(item) for item in labels["labels"]] == [len(f["scores"][uuid]) for uuid in labels["keys"]]
    parsed = parse_model_results(str(model_file(project)), map_uuid_to_keys=True)
    assert sorted(parsed["labels"]) == ["uuid-ant", "uuid-bee"]


def test_the_labels_match_standalone_apply_model(tmp_path, fitted):
    project = new_project(tmp_path / "new")
    name_model(project, model_file(fitted))
    copied_and_scored(project)

    result = _run(["fit-model"], project.folder)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == (f"Labelling the included recordings with the model from "
                                             f"{Path(fitted.folder)}, as Setup says.")
    assert _said(f"Labelled 2 recordings with the model from {Path(fitted.folder)} in", result.output)
    standalone = tmp_path / "standalone" / "labels.p"
    scores = Path(project.folder) / "_pca" / "pca_scores.h5"
    result = _run(["standalone", "apply-model", model_file(fitted), scores, "-o", standalone], tmp_path)
    assert result.exit_code == 0, result.output
    mine, theirs = joblib.load(model_file(project)), joblib.load(standalone)
    assert mine["keys"] == theirs["keys"] == ["uuid-ant", "uuid-bee"]
    for ours, standalone_labels in zip(mine["labels"], theirs["labels"]):
        np.testing.assert_array_equal(ours, standalone_labels)


def test_a_file_that_is_not_a_model_says_so(tmp_path, fitted):
    from moseq2_model import project as model

    project = new_project(tmp_path / "new")
    files = tmp_path / "files"
    files.mkdir()
    not_pickled = files / "notes.p"
    not_pickled.write_text("not a model")
    labels_only = files / "labels.p"
    joblib.dump({"labels": [], "keys": []}, labels_only)
    fitted_model = joblib.load(model_file(fitted))
    older = files / "older.p"
    joblib.dump({key: value for key, value in fitted_model.items() if key != "whitening_parameters"}, older)
    expected = {
        not_pickled: f"{not_pickled} isn't a MoSeq2 model.",
        labels_only: f"{labels_only} isn't a MoSeq2 model: it has no `model`, `model_parameters`, `run_parameters`.",
        older: (f"{older} was fitted by an older MoSeq2, which didn't save what labelling new recordings needs (the "
                "model has no `whitening_parameters`)."),
    }
    for path, message in expected.items():
        name_model(project, path)
        with pytest.raises(ExpectedError) as raised:
            model.fit_model(project, reporter=CollectingReporter())
        assert (raised.value.message, raised.value.fix) == (message, W55_FIX)
    assert not (Path(project.folder) / "models").exists()


def test_a_missing_pca_names_where_it_looked(tmp_path, fitted):
    from moseq2_common.records import read_record
    from moseq2_pca.project import train_pca

    moved = tmp_path / "moved" / "models" / "model.p"
    moved.parent.mkdir(parents=True)
    shutil.copy(model_file(fitted), moved)
    project = new_project(tmp_path / "new")
    name_model(project, moved)

    with pytest.raises(ExpectedError) as raised:
        train_pca(project, reporter=CollectingReporter())

    looked = tmp_path / "moved" / "_pca" / "pca.h5"
    assert (raised.value.message, raised.value.fix) == (f"There is no PCA at {looked}, beside the model.", W54_FIX)
    assert not pca_file(project).exists()

    gone = tmp_path / "gone" / "pca.h5"
    name_model(project, moved, gone)
    with pytest.raises(ExpectedError) as raised:
        train_pca(project, reporter=CollectingReporter())
    assert (raised.value.message, raised.value.fix) == (f"Setup names the PCA at {gone}, and there is no file there.",
                                                        W54_FIX)

    name_model(project, moved, pca_file(fitted))
    with pca_machine():
        train_pca(project, reporter=CollectingReporter())
    assert read_record(pca_file(project))["notes"]["source"] == str(pca_file(fitted))


def test_switching_back_makes_pca_and_fit_out_of_date(tmp_path, fitted):
    from moseq2_app.status import step_status
    from moseq2_model import project as model

    project = new_project(tmp_path / "new")
    name_model(project, model_file(fitted))
    copied_and_scored(project)
    model.fit_model(project, reporter=CollectingReporter())
    assert [step_status(project, step).state for step in ("train-pca", "scores-and-changepoints", "fit-model")] == [
        "current", "current", "current"]

    # naming another model, or another PCA, makes them out of date
    moved = tmp_path / "moved" / "models" / "model.p"
    moved.parent.mkdir(parents=True)
    shutil.copy(model_file(fitted), moved)
    name_model(project, moved, pca_file(fitted))
    assert step_status(project, "train-pca").state == "current"
    assert step_status(project, "fit-model") == StepStatus("stale", "Out of date: Setup names a different model.")
    other = tmp_path / "other" / "pca.h5"
    other.parent.mkdir()
    shutil.copy(pca_file(fitted), other)
    name_model(project, moved, other)
    assert step_status(project, "train-pca") == StepStatus("stale", "Out of date: Setup names a different PCA.")

    # and so does going back to learning the syllables
    name_model(project, None)

    from moseq2_common.up_to_date import judge

    source = Path(fitted.folder)
    adopted = f"the PCA is the one from {source}, and Setup now says to learn syllables from these recordings"
    assert step_status(project, "train-pca") == StepStatus("stale", f"Out of date: {adopted}.")
    labelled = (f"these recordings were labelled with the model from {source}, and Setup now says to learn "
                "syllables from them")
    assert [reason.text for reason in judge(project, "fit-model").own] == [labelled]
    fit = step_status(project, "fit-model")
    assert (fit.state, fit.text) == ("stale", f"Out of date: {labelled}; {adopted}.")
    # with scores to go ahead on (decision 9)
    assert fit.earlier.earlier == "scores-and-changepoints"


def test_going_back_to_learning_puts_back_the_pca_settings_the_copy_wrote(tmp_path, fitted, monkeypatch):
    """Use it writes the settings the PCA was trained with into the ``pca`` section; once Setup goes back to
    learning the syllables, each it still holds as written goes back to what it was before the copy (or out, when
    the section didn't hold it), so the next Train PCA trains with this project's own settings. A setting changed
    since the copy is kept. Naming the model again then makes the copy out of date until Use it runs again."""
    from moseq2_app.status import step_status
    from moseq2_common.records import read_record
    from moseq2_pca.helpers.data import read_trained_settings

    from moseq2_common.yaml import write_config

    project = new_project(tmp_path / "new")
    config = _config(project)
    config["pca"]["min_height"] = 5
    del config["pca"]["mask_threshold"]
    write_config(config, str(project.config_file))
    before = _config(project)["pca"]
    trained = read_trained_settings(str(pca_file(fitted)))
    assert (before["gaussfilter_time"], before["min_height"]) != (trained["gaussfilter_time"], trained["min_height"])
    name_model(project, model_file(fitted))
    with pca_machine():
        from moseq2_pca.project import train_pca

        train_pca(project, reporter=CollectingReporter())
    copied = _config(project)["pca"]
    assert {key: copied[key] for key in trained} == trained
    assert read_record(pca_file(project))["notes"]["settings_before"] == {
        key: before[key] for key in trained if key in before}

    set_section(project, "pca", {"max_height": 90})
    setup = _open("setup", project, monkeypatch)
    _save(setup, syllables_from="learn")

    assert setup.problem == {}
    assert _config(project)["pca"] == {**before, "max_height": 90}

    name_model(project, model_file(fitted))
    found = step_status(project, "train-pca")
    assert found.state == "stale"
    assert found.text.startswith("Out of date: Train PCA's settings changed since the PCA was copied: "), found.text
    assert sorted(re.findall(r"`pca\.(\w+)`", found.text)) == ["gaussfilter_time", "max_height", "min_height"]
    assert f"`pca.max_height` {trained['max_height']} → 90" in found.text


def test_moseq2_setup_takes_the_trained_model_flags(tmp_path, fitted, monkeypatch):
    monkeypatch.setattr("jax.devices", lambda *args, **kwargs: [SimpleNamespace(platform="cpu")])
    project = new_project(tmp_path / "new")

    result = _run(["setup", "--trained-model", os.path.relpath(model_file(fitted), project.folder)], project.folder)

    assert result.exit_code == 0, result.output
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(model_file(fitted)), None)
    assert _said(f"Saved trained_model, trained_pca in {project.config_file}.", result.output)
    assert _said(f"Syllables from: the model at {model_file(fitted)}, with its PCA at {pca_file(fitted)}. Train PCA "
                 "uses that PCA and Fit model labels the recordings with that model.", result.output)

    other = tmp_path / "other.h5"
    shutil.copy(pca_file(fitted), other)
    result = _run(["setup", "--trained-pca", other], project.folder)
    assert result.exit_code == 0, result.output
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(model_file(fitted)), str(other))

    missing = tmp_path / "gone" / "models" / "model.p"
    result = _run(["setup", "--trained-model", missing], project.folder)
    assert result.exit_code == 0, result.output
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (str(missing), None)
    assert _said(f"Setup names the model at {missing}, and there is no file there.", result.output)
    assert _said(f"There is no PCA at {tmp_path / 'gone' / '_pca' / 'pca.h5'}, beside the model. To fix it: "
                 f"{W54_FIX}", result.output)

    result = _run(["setup", "--trained-model", "none"], project.folder)
    assert result.exit_code == 0, result.output
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (None, None)
    assert "Syllables from" not in result.output

    result = _run(["setup", "--trained-pca", other], project.folder)
    assert result.exit_code != 0
    assert _said(f"`--trained-pca {other}` names the PCA of a model fitted before, and this project names no such "
                 "model, so it learns its syllables from its own recordings.", result.output)
    assert _said("To fix it: name the model too, with `moseq2 setup --trained-model PATH --trained-pca PATH`.",
                 result.output)
    assert (_config(project)["trained_model"], _config(project)["trained_pca"]) == (None, None)
