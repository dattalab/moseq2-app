"""Settings an earlier development build of MoSeq2 1.6 wrote to ``config.yaml`` and this version no longer uses.

A project made by an earlier build keeps settings later work removed: the trained-model mode's ``trained_model``
and ``trained_pca``, the fit's ``gpus``, missing-data PCA's settings, dask's ``nworkers``, the ``crowd_movies``
section. They are not names nobody knows, so they get no "did you mean" hint and no advice to move them: the file
gets one message naming every one of them, wherever it sits, saying they are no longer used and that deleting
them silences it (``moseq2_common.options.removed_message``). It is shown the first time a step reads the file in
a process, whichever step that is, and again only once the file holds others. A name no version knows keeps its
own message, beside it. Each is ignored, and the step reads the rest.

``test_removed_settings/config_from_a_development_build.yaml`` is the ``config.yaml`` of a project an earlier
build made, without its recordings' ``exclude`` and ``groups``. A setting removed later from a step makes it
fail here as a name no step reads until ``REMOVED_SETTINGS`` lists it.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from moseq2_common.options import (REMOVED_SETTINGS, SECTIONS, TOP_LEVEL_KEYS, WHERE_IT_RUNS_NOW, read_settings,
                                   removed_message)
from moseq2_common.yaml import read_yaml, write_yaml

OLD_CONFIG = Path(__file__).with_suffix("") / "config_from_a_development_build.yaml"

#: What the earlier build's file holds that this version no longer uses, in the file's order.
NO_LONGER_USED = [
    "`pca.h5_mask_path`", "`pca.mask_height_threshold`", "`pca.mask_threshold`", "`pca.missing_data`",
    "`pca.missing_data_iters`", "`pca.processes`", "`pca.recon_pcs`", "`pca.timeout`",
    "`crowd_movies` (the whole section)", "`computing.fit-model.gpus`", "`computing.scores-and-changepoints.nworkers`",
    "`computing.train-pca.nworkers`", "`trained_model`", "`trained_pca`",
]


def every_step():
    """(options class, the classes of its stage) for every step that reads config.yaml, Setup's top-level settings
    and each step's ``computing`` block included."""
    from moseq2_extract.options import EXTRACT_STAGE, ExtractComputing, ProjectOptions
    from moseq2_model.options import COMPUTING as MODEL_COMPUTING
    from moseq2_model.options import MODEL_STAGE
    from moseq2_pca.options import COMPUTING as PCA_COMPUTING
    from moseq2_pca.options import PCA_STAGE
    from moseq2_viz.options import ANALYSIS_STAGE

    steps = [(ProjectOptions, (ProjectOptions,))]
    for stage in (EXTRACT_STAGE, PCA_STAGE, MODEL_STAGE, ANALYSIS_STAGE):
        steps += [(cls, stage) for cls in stage]
    steps += [(cls, (cls,)) for cls in (ExtractComputing, *PCA_COMPUTING, *MODEL_COMPUTING)]
    return steps


def read_by_every_step(config):
    for cls, stage in every_step():
        read_settings(config, cls, stage_classes=stage)


def test_a_config_from_an_earlier_build_gets_one_message_naming_what_is_no_longer_used(tmp_path, capsys):
    config = Path(shutil.copy(OLD_CONFIG, tmp_path / "config.yaml"))

    read_by_every_step(config)

    printed = capsys.readouterr().out
    head = (f"{config} holds settings that earlier versions of MoSeq2 wrote and this version no longer uses, so they "
            "are ignored: the 14 listed below. Delete those lines from the file to silence this message.")
    assert printed == "\n".join([head, *(f"  {name}" for name in NO_LONGER_USED)]) + "\n"


def test_each_step_reads_the_rest_of_the_file(tmp_path):
    from moseq2_model.options import FitComputing, FitOptions, MODEL_STAGE
    from moseq2_pca.options import PCA_STAGE, TrainPCAOptions

    config = Path(shutil.copy(OLD_CONFIG, tmp_path / "config.yaml"))

    pca = read_settings(config, TrainPCAOptions, stage_classes=PCA_STAGE)
    fit = read_settings(config, FitComputing, stage_classes=())

    assert "mask_threshold" not in pca and "processes" not in pca
    assert (pca["chunk_size"], pca["gaussfilter_space"]) == (4000, [1.5, 1])
    assert TrainPCAOptions.resolve(config=pca).chunk_size == 4000
    assert "gpus" not in fit and fit["memory"] == "16GB"
    assert FitOptions.resolve(config=read_settings(config, FitOptions, stage_classes=MODEL_STAGE)).whiten == "all"


def test_the_message_comes_once_per_file_until_the_file_holds_others(tmp_path, capsys):
    from moseq2_pca.options import PCA_STAGE, TrainPCAOptions

    config = tmp_path / "config.yaml"
    write_yaml({"camera_type": "auto", "trained_model": None,
                "pca": {"chunk_size": 250, "mask_threshold": -16, "missing_data": False}}, str(config))
    twin = tmp_path / "twin" / "config.yaml"
    twin.parent.mkdir()
    shutil.copy(config, twin)

    for _ in range(3):
        read_settings(config, TrainPCAOptions, stage_classes=PCA_STAGE)
    read_settings(twin, TrainPCAOptions, stage_classes=PCA_STAGE)
    printed = capsys.readouterr().out
    assert printed.count("no longer uses") == 2, printed
    assert printed.count(f"{config} holds settings") == 1 and printed.count(f"{twin} holds settings") == 1, printed

    data = read_yaml(str(config))
    del data["pca"]["missing_data"], data["trained_model"]
    write_yaml(data, str(config))
    read_settings(config, TrainPCAOptions, stage_classes=PCA_STAGE)
    assert capsys.readouterr().out == (
        f"{config} holds settings that earlier versions of MoSeq2 wrote and this version no longer uses, so they are "
        "ignored: `pca.mask_threshold`. Delete those lines from the file to silence this message.\n")

    del data["pca"]["mask_threshold"]
    write_yaml(data, str(config))
    read_settings(config, TrainPCAOptions, stage_classes=PCA_STAGE)
    assert capsys.readouterr().out == ""


def test_a_name_no_version_knows_keeps_its_own_message_with_its_hint(tmp_path, capsys):
    """``mask_threshold`` is named as no longer used, with no hint of ``threshold``; the misspelt and the unheard-of
    names keep the message about names no step reads."""
    from moseq2_pca.options import PCA_STAGE, TrainPCAOptions

    config = tmp_path / "config.yaml"
    write_yaml({"camera_type": "auto", "pca": {"mask_threshold": -16, "gausfilter_space": [2, 2],
                                               "zzz_unheard_of": 1}}, str(config))

    settings = read_settings(config, TrainPCAOptions, stage_classes=PCA_STAGE)

    assert settings == {}
    printed = capsys.readouterr().out
    assert (f"{config} has settings in its `pca` section that no pca step reads, so they are ignored: "
            "`gausfilter_space` (did you mean `gaussfilter_space`?) and `zzz_unheard_of`. Correct or delete those "
            "lines to silence this message.") in printed, printed
    assert "ignored: `pca.mask_threshold`." in printed, printed
    assert "did you mean `threshold`" not in printed and "`mask_threshold` (" not in printed, printed


def test_settings_that_said_where_a_step_ran_point_to_the_computing_section(tmp_path):
    with_memory = {"camera_type": "auto", "model": {"memory": "16GB", "check_every": 5}}
    without = {"camera_type": "auto", "model": {"check_every": 5}}

    message = removed_message(tmp_path / "config.yaml", with_memory)

    assert message == (f"{tmp_path / 'config.yaml'} holds settings that earlier versions of MoSeq2 wrote and this "
                       "version no longer uses, so they are ignored: `model.memory` and `model.check_every`. Where "
                       "each step runs is set in its block of the `computing` section now. Delete those lines from "
                       "the file to silence this message.")
    assert WHERE_IT_RUNS_NOW not in removed_message(tmp_path / "config.yaml", without)
    assert removed_message(tmp_path / "config.yaml", {"camera_type": "auto", "model": {"num_iter": 3}}) is None


def test_no_setting_listed_as_removed_is_one_a_step_reads():
    """Each place's removed names are declared by none of the classes that read that place: a setting a step still
    declares, or a one-run switch, is never called no longer used."""
    declared = {"": set(TOP_LEVEL_KEYS) | set(SECTIONS)}
    for cls, stage in every_step():
        place = (f"computing.{cls.STEP}" if cls.SECTION == "computing" else cls.SECTION)
        declared.setdefault(place, set()).update(f.name for c in stage for f in dataclasses.fields(c))
    for place, names in REMOVED_SETTINGS.items():
        assert place in declared, f"{place!r} is no place a step reads"
        assert not set(names) & declared[place], (place, sorted(set(names) & declared[place]))


@pytest.mark.parametrize("stray", [["chunk_size"], ["chunk_size", "num_iter", "fps_hint"]])
def test_the_top_level_message_names_what_the_top_level_holds(tmp_path, capsys, stray):
    from moseq2_extract.options import ProjectOptions

    config = tmp_path / "config.yaml"
    write_yaml({"camera_type": "auto", "animals": "c57", "pca": {}, **{key: 1 for key in stray}}, str(config))

    read_settings(config, ProjectOptions, stage_classes=(ProjectOptions,))

    printed = capsys.readouterr().out
    assert "The top level holds only camera_type, animals, groups and exclude;" in printed, printed
    for key in stray:
        assert f"`{key}`" in printed, printed
