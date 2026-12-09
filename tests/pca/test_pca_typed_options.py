"""An option typed on ``moseq2 train-pca``'s command line outranks the config file,
including when the typed value equals the option's default (moseq2-extract#24
names the extract side), and is saved to it. An option not typed takes the
config file's value."""

from __future__ import annotations

import os

import h5py
import pytest
from click.testing import CliRunner

import moseq2_pca.steps as pca_steps
from configs import write_bookkeeping, write_session_labels
from moseq2_app.cli import cli
from moseq2_common.yaml import read_yaml, write_yaml


def moseq2(project, *args):
    """``moseq2 <args>`` typed in the project folder ``project``."""
    before = os.getcwd()
    os.chdir(project)
    try:
        return CliRunner().invoke(cli, [str(arg) for arg in args], catch_exceptions=False)
    finally:
        os.chdir(before)


@pytest.fixture
def received(monkeypatch, tmp_path):
    """What ``train-pca`` hands its wrapper, instead of training, in a project (``tmp_path``) of one session."""
    write_bookkeeping(tmp_path, ["aggregate_results/session_0"])
    write_session_labels(tmp_path, ["aggregate_results/session_0"])
    calls = []

    def record(input_dir, config, output_dir, output_file):
        calls.append(dict(config))
        return config

    monkeypatch.setattr(pca_steps, "train_pca_wrapper", record)
    return calls


@pytest.mark.parametrize(
    "typed, expected",
    [(("--rank", "25"), 25), (("--rank", "30"), 30), ((), 50)],
    ids=["typed-default", "typed-other", "not-typed"],
)
def test_train_pca_rank(typed, expected, tmp_path, received):
    config = tmp_path / "config.yaml"
    write_yaml({"pca": {"rank": 50}}, str(config))

    result = moseq2(tmp_path, "train-pca", *typed)
    assert result.exit_code == 0, result.output

    assert received[0]["rank"] == expected
    assert read_yaml(str(config))["pca"]["rank"] == expected


# A config value that is falsy (0, 0.0, False) still replaces the option's
# default. ``min_height: 0`` keeps every pixel above the floor where the default
# zeroes those below 10 mm, and ``sigma: 0`` turns off the changepoint
# smoothing, which ``get_changepoints`` handles as its own case. A typed option
# still wins over either.


@pytest.mark.parametrize(
    "typed, expected",
    [((), 0), (("--min-height", "15"), 15), (("--min-height", "10"), 10)],
    ids=["not-typed", "typed-other", "typed-default"],
)
def test_train_pca_zero_min_height_from_config(typed, expected, tmp_path, received):
    config = tmp_path / "config.yaml"
    write_yaml({"pca": {"min_height": 0}}, str(config))

    result = moseq2(tmp_path, "train-pca", *typed)
    assert result.exit_code == 0, result.output

    assert received[0]["min_height"] == expected


@pytest.fixture
def changepoints_received(monkeypatch, tmp_path):
    """What ``moseq2 scores-and-changepoints`` hands its changepoints wrapper, instead of computing, in a project
    (``tmp_path``) of one session; its scores are an empty file."""
    write_bookkeeping(tmp_path, ["aggregate_results/session_0"])
    write_session_labels(tmp_path, ["aggregate_results/session_0"])
    calls = []

    def scores(input_dir, config, output_dir, output_file):
        h5py.File(os.path.join(output_dir, f"{output_file}.h5"), "w").close()
        return config, True

    def record(input_dir, config, output_dir, output_file):
        calls.append(dict(config))
        return config

    monkeypatch.setattr(pca_steps, "apply_pca_wrapper", scores)
    monkeypatch.setattr(pca_steps, "compute_changepoints_wrapper", record)
    return calls


@pytest.mark.parametrize(
    "config_values, typed, expected",
    [
        ({"sigma": 0, "threshold": 0.0}, (), {"sigma": 0, "threshold": 0.0}),
        ({"sigma": 0}, ("--sigma", "2"), {"sigma": 2, "threshold": 0.5}),
        ({"sigma": None}, (), {"sigma": 3.5, "threshold": 0.5}),
    ],
    ids=["falsy-config", "typed-over-falsy", "null-config"],
)
def test_compute_changepoints_falsy_config(
    config_values, typed, expected, tmp_path, changepoints_received
):
    config = tmp_path / "config.yaml"
    write_yaml({"pca": config_values}, str(config))
    (tmp_path / "_pca").mkdir()
    h5py.File(tmp_path / "_pca" / "pca.h5", "w").close()  # the components it reads; the work is stubbed

    # nothing records the making of the components, so Train PCA counts as out of date: told to go ahead
    result = moseq2(tmp_path, "scores-and-changepoints", "--even-if-out-of-date", *typed)
    assert result.exit_code == 0, result.output

    got = changepoints_received[0]
    assert {k: got[k] for k in expected} == expected
