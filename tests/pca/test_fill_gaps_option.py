"""The scores always fill dropped frames when a recording has timestamps.

Every later step treats a row of PC scores as one frame step, so scores
without the empty rows would make the model and the changepoints assume
nothing was dropped. There is no option to turn it off. A config file that still
holds ``fill_gaps`` in its ``pca`` section (1.x's ``apply-pca`` wrote every option
it ran with back into it) gets the message every setting no step reads gets,
naming it, among what the step printed, and the scores are computed.
"""

from __future__ import annotations

import os

import h5py
import pytest
from click.testing import CliRunner

import moseq2_pca.steps as pca_steps
from configs import write_bookkeeping, write_session_labels
from moseq2_app.cli import cli
from moseq2_common.yaml import write_yaml


@pytest.fixture
def received(monkeypatch, tmp_path):
    """What ``moseq2 scores-and-changepoints`` hands its scores wrapper, instead of computing scores, in a project
    (``tmp_path``) of one session; the changepoints are not computed."""
    write_bookkeeping(tmp_path, ["aggregate_results/session_0"])
    write_session_labels(tmp_path, ["aggregate_results/session_0"])
    calls = []

    def record(input_dir, config, output_dir, output_file):
        calls.append(dict(config))
        return config, True

    monkeypatch.setattr(pca_steps, "apply_pca_wrapper", record)
    return calls


def scores_and_changepoints(tmp_path, *args):
    (tmp_path / "_pca").mkdir(exist_ok=True)
    h5py.File(tmp_path / "_pca" / "pca.h5", "w").close()  # the components it reads; the scores are stubbed
    before = os.getcwd()
    os.chdir(tmp_path)
    try:
        # nothing records the making of the components, so Train PCA counts as out of date: told to go ahead
        return CliRunner().invoke(cli, ["scores-and-changepoints", "--even-if-out-of-date", *args])
    finally:
        os.chdir(before)


def test_fill_gaps_is_not_a_documented_option():
    result = CliRunner().invoke(cli, ["scores-and-changepoints", "--help"])
    assert result.exit_code == 0
    assert "fill-gaps" not in result.output


def test_a_config_file_holding_fill_gaps_is_named_and_the_scores_computed(tmp_path, received):
    """No PCA step has a fill_gaps setting: the message names the key and its section, and the scores run."""
    write_yaml({"pca": {"fill_gaps": True}}, str(tmp_path / "config.yaml"))
    result = scores_and_changepoints(tmp_path)
    assert result.exit_code == 0, result.output
    named = [line for line in result.stderr.splitlines() if "`fill_gaps`" in line]
    assert len(named) == 1 and named[0].startswith("Warning: ") and "`pca`" in named[0], result.stderr
    assert len(received) == 1
    assert "fill_gaps" not in received[0]
