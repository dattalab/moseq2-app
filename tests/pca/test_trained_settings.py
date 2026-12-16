"""PCA components carry the setting they were trained with.

Train PCA learns its components from the extracted frames as they are, or from
each frame's 2D Fourier transform (``use_fft``). The scores must describe each
session's frames the same way, or they describe frames the components never
saw. So the components file holds that setting, as a YAML attribute
``/settings`` of the ``.h5``, and Scores and changepoints takes it from there
(``moseq2_pca.steps.TRAINED_SETTINGS``); there is no ``pca.yaml`` beside it.

When the project's ``config.yaml`` sets it to another value than the components
were trained with, Train PCA reads out of date, so Scores and changepoints asks
before any work whether to go ahead with the components as they are (decision
9), and going ahead scores with the trained value. Components named from
elsewhere (``components_file``) stop it before any work instead, naming the
setting, both values and both files, and saying to set it back or train again.
A setting typed for ``moseq2 train-pca`` is saved to ``config.yaml`` before
training, so the two always agree after it. Components an earlier version
trained with missing-data PCA, or on frames it cleaned first (filters, the tail
filter, a height range), which this version no longer does, say to train again.
"""

from __future__ import annotations

import io
import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from pca_projects import record_extractions

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml

#: (session key, folder in aggregate_results/, uuid, start time)
SESSIONS = (
    ("cohort/a/depth.avi", "cohort_a", "uuid-a", "2020-01-01T10:00:00.000000-05:00"),
    ("cohort/b/depth.avi", "cohort_b", "uuid-b", "2020-01-02T10:00:00.000000-05:00"),
)

#: What the project trains with, away from the defaults where a test looks for the value.
TRAINED = {"use_fft": True}

#: The settings an earlier version cleaned the frames with before training, as its components carry them: the
#: defaults of a Kinect project.
EARLIER_CLEANING = {"gaussfilter_space": [1.5, 1], "gaussfilter_time": 0, "medfilter_space": [0],
                    "medfilter_time": [0], "tailfilter_shape": "ellipse", "tailfilter_size": [9, 9],
                    "min_height": 10, "max_height": 120}


def set_pca(project, **settings):
    config = read_yaml(str(project / "config.yaml"))
    for key, value in settings.items():
        if value is None:
            config["pca"].pop(key, None)
        else:
            config["pca"][key] = value
    write_yaml(config, str(project / "config.yaml"))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project of two small sessions, trained with ``TRAINED``."""
    from moseq2_extract.project import generate_config
    from moseq2_pca.project import train_pca

    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    root = tmp_path / "project"
    root.mkdir()
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    rng = np.random.default_rng(0)
    for key, folder, uuid, start in SESSIONS:
        path = root / "aggregate_results" / folder
        path.mkdir(parents=True)
        with h5py.File(path / "results.h5", "w") as f:
            f["frames"] = rng.integers(0, 60, (100, 80, 80)).astype("uint8")
            f["timestamps"] = np.arange(100) * 33.3
            f["metadata/uuid"] = uuid
            f["metadata/acquisition/SessionName"] = key.split("/")[1]
            f["metadata/acquisition/StartTime"] = start
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS}},
               str(root / "moseq2-project.yaml"))
    set_pca(root, dask_cache_path=str(tmp_path / "cache"), **TRAINED)
    config = read_yaml(str(root / "config.yaml"))
    for step in ("train-pca", "scores-and-changepoints"):
        config["computing"][step]["cores"] = 1
    write_yaml(config, str(root / "config.yaml"))
    record_extractions(Project.at(root))
    train_pca(Project.at(root))
    return root


def scores_and_changepoints(project, **answers):
    from moseq2_pca.project import scores_and_changepoints

    return scores_and_changepoints(Project.at(project), **answers)


def moseq2(project, *args):
    """``moseq2 <args>`` typed in the project folder."""
    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(project)
    try:
        return CliRunner().invoke(cli, [str(arg) for arg in args], catch_exceptions=False)
    finally:
        os.chdir(before)


def stored_settings(components):
    with h5py.File(components, "r") as f:
        return read_yaml(io.StringIO(f.attrs["settings"]))


def test_components_carry_their_training_settings(project):
    from moseq2_pca.steps import TRAINED_SETTINGS

    components = project / "_pca" / "pca.h5"
    stored = stored_settings(components)

    assert set(stored) == set(TRAINED_SETTINGS) == {"use_fft"}
    assert stored["use_fft"] is True
    assert not set(stored) & {"missing_data", *EARLIER_CLEANING}
    assert not (project / "_pca" / "pca.yaml").exists()


def test_apply_pca_uses_the_trained_settings(project, monkeypatch):
    """config.yaml no longer sets use_fft, so it reads as off: scoring uses the trained value, and prepares the
    frames in no other way."""
    import moseq2_pca.helpers.wrappers as wrappers

    used = {}
    monkeypatch.setattr(wrappers, "apply_pca_dask", lambda **kwargs: used.update(kwargs))
    set_pca(project, use_fft=None)

    # Train PCA counts its settings as changed, so Scores and changepoints is told to go ahead (decision 9)
    scores_and_changepoints(project, even_if_out_of_date=True)

    assert used["use_fft"] is True
    assert not {"clean_params", "mask_params", "missing_data"} & set(used)


def w10(project, setting, trained, configured):
    return (f"The PCA components in {project / '_pca' / 'pca.h5'} were trained with {setting} {trained}, but the "
            f"pca section of {project / 'config.yaml'} sets {configured}. Scores and changepoints must use the "
            f"trained value: set {setting} back to {trained} in {project / 'config.yaml'}, or train PCA again "
            "with these settings.")


def test_apply_pca_stops_when_config_settings_differ_from_the_trained_ones(project, monkeypatch):
    """Components named from elsewhere stop the step before any work (W10); the project's own ask first, naming
    the same settings as Train PCA's reason."""
    import moseq2_pca.helpers.wrappers as wrappers
    from moseq2_common.project import EarlierOutOfDate

    def reached(*args, **kwargs):
        raise AssertionError("the step started its work")

    monkeypatch.setattr(wrappers, "load_and_check_data", reached)
    set_pca(project, use_fft=False)

    with pytest.raises(ValueError) as e:
        scores_and_changepoints(project, components_file=str(project / "_pca" / "pca.h5"))

    assert str(e.value) == w10(project, "use_fft", "true", "false")

    with pytest.raises(EarlierOutOfDate) as asked:
        scores_and_changepoints(project)
    assert asked.value.found.earlier == "train-pca"
    assert asked.value.found.why == ("Train PCA's settings changed since the PCA was trained: "
                                     "`pca.use_fft` true → false")


def test_the_command_line_stops_with_the_message_and_writes_nothing(project):
    """Without a terminal, ``moseq2 scores-and-changepoints`` stops naming the setting that differs, what to run
    first and ``--even-if-out-of-date``, and writes nothing."""
    set_pca(project, use_fft=False)

    result = moseq2(project, "scores-and-changepoints")

    assert result.exit_code == 1
    assert result.stderr == (
        "Error: Train PCA is out of date: Train PCA's settings changed since the PCA was trained: "
        "`pca.use_fft` true → false. `moseq2 scores-and-changepoints` goes ahead only when told to.\n"
        "To fix it: run `moseq2 train-pca` first to bring Train PCA up to date, or run "
        "`moseq2 scores-and-changepoints` again with `--even-if-out-of-date` to go ahead with what Train PCA made "
        "before.\n")
    assert not (project / "_pca" / "pca_scores.h5").exists()


def test_components_without_settings_stop_apply_pca(project):
    """A components file from before 1.6.0, which carries no settings, says to train again."""
    with h5py.File(project / "_pca" / "pca.h5", "a") as f:
        del f.attrs["settings"]

    with pytest.raises(ValueError, match=r"Train PCA again: `moseq2 train-pca` \(or the notebook's Train PCA step\)"):
        scores_and_changepoints(project)


def test_components_trained_with_missing_data_pca_say_to_train_again(project):
    """Components an earlier version trained with missing-data PCA stop the scores before any work: this version
    scores the frames as extraction saved them, which is not how those components saw them."""
    from moseq2_pca.helpers.data import SETTINGS_ATTRIBUTE, TrainedSettingsError

    from moseq2_common.yaml import dump_block_yaml

    components = project / "_pca" / "pca.h5"
    with h5py.File(components, "a") as f:
        f.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({**stored_settings(components), "missing_data": True})

    with pytest.raises(TrainedSettingsError) as raised:
        scores_and_changepoints(project, even_if_out_of_date=True)

    assert str(raised.value) == (
        f"The PCA components in {components} were trained with missing-data PCA, which filled in the parts of the "
        "mouse that cables or implants hid. This version has no missing-data PCA: it takes the extracted frames as "
        "they are, so these components cannot score them the way they were trained.")
    assert raised.value.fix == "train PCA again: `moseq2 train-pca` (or the notebook's Train PCA step)."
    assert not (project / "_pca" / "pca_scores.h5").exists()


def test_components_trained_on_cleaned_frames_say_to_train_again(project):
    """Components an earlier version trained on frames it cleaned first stop the scores before any work, naming
    each cleaning setting they carry with its value: this version scores the frames as extraction saved them,
    which is not how those components saw them."""
    from moseq2_pca.helpers.data import SETTINGS_ATTRIBUTE, TrainedSettingsError

    from moseq2_common.yaml import dump_block_yaml

    components = project / "_pca" / "pca.h5"
    with h5py.File(components, "a") as f:
        f.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({"use_fft": False, **EARLIER_CLEANING})

    with pytest.raises(TrainedSettingsError) as raised:
        scores_and_changepoints(project, even_if_out_of_date=True)

    assert raised.value.message == (
        f"The PCA components in {components} were trained by an earlier version of MoSeq2, on frames it cleaned "
        "first with the 8 settings listed below. This version trains and scores on the extracted frames as they "
        "are, with no filters and no height range, so these components cannot score them the way they were "
        "trained.")
    assert raised.value.items == ["gaussfilter_space [1.5, 1]", "gaussfilter_time 0", "medfilter_space [0]",
                                  "medfilter_time [0]", "tailfilter_shape ellipse", "tailfilter_size [9, 9]",
                                  "min_height 10", "max_height 120"]
    assert raised.value.fix == "train PCA again: `moseq2 train-pca` (or the notebook's Train PCA step)."
    assert not (project / "_pca" / "pca_scores.h5").exists()


def test_components_with_one_cleaning_setting_name_it_in_the_sentence(project):
    """Any cleaning setting is enough to refuse the components; two or fewer are named in the sentence."""
    from moseq2_pca.helpers.data import SETTINGS_ATTRIBUTE, TrainedSettingsError, read_trained_settings

    from moseq2_common.yaml import dump_block_yaml

    components = project / "_pca" / "pca.h5"
    with h5py.File(components, "a") as f:
        f.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({"use_fft": False, "max_height": 120})

    with pytest.raises(TrainedSettingsError) as raised:
        read_trained_settings(str(components))

    assert "on frames it cleaned first with max_height 120. This version" in raised.value.message
    assert raised.value.items == []


def test_a_trained_setting_typed_for_train_pca_is_saved_so_the_later_steps_run(project, monkeypatch):
    """A typed setting wins for the run, so the components are trained with it, and it is saved to config.yaml,
    so Scores and changepoints, which compares the two, goes ahead."""
    import moseq2_pca.steps as steps

    started = []
    monkeypatch.setattr(steps, "train_pca_wrapper", lambda sessions, config, *_: started.append(config) or {})

    set_pca(project, use_fft=False)

    result = moseq2(project, "train-pca", "--use-fft", "--rank", "20", "--overwrite-pca-train", "true")

    assert result.exit_code == 0, result.output
    assert "will stop until" not in result.stderr
    assert (started[0]["use_fft"], started[0]["rank"]) == (True, 20)
    section = read_yaml(str(project / "config.yaml"))["pca"]
    assert (section["use_fft"], section["rank"]) == (True, 20)


@pytest.mark.parametrize("flag, values", [
    ("--gaussfilter-space", ("1.5", "1")), ("--gaussfilter-time", ("1",)), ("--medfilter-space", ("3",)),
    ("--medfilter-time", ("3",)), ("--tailfilter-size", ("9", "9")), ("--tailfilter-shape", ("ellipse",)),
    ("--min-height", ("10",)), ("--max-height", ("120",)),
])
def test_train_pca_has_no_cleaning_flags(tmp_path, flag, values):
    """Train PCA cleans nothing, so ``moseq2 train-pca`` takes none of the cleaning flags it used to, and stops
    before reading anything."""
    result = moseq2(tmp_path, "train-pca", flag, *values)

    assert result.exit_code == 2
    assert f"No such option '{flag}'" in result.stderr
