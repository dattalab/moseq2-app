"""What Fit model does with a ``kappa`` or ``target_duration`` it cannot fit with.

A fit aims for ``target_duration`` seconds, or holds kappa at ``kappa``: each a
positive number, or null. 1.x's model cell wrote ``kappa: scan`` into
``config.yaml`` when a kappa scan was set up, and a value written by hand can be
anything. Such a value stops the fit before anything is read, naming the file,
the value and what to do, rather than reaching JAX.
"""

from __future__ import annotations

import pytest

from model_projects import model_project, set_section, write_scores
from reporting import CollectingReporter


@pytest.fixture
def project(tmp_path):
    return model_project(tmp_path / "project")


@pytest.fixture
def fits(monkeypatch):
    """The job file each project fit would run, instead of fitting."""
    from moseq2_model import project as model

    received = []
    monkeypatch.setattr(model, "run_job", lambda job_file, **kwargs: received.append(job_file))
    return received


def test_a_kappa_that_is_not_a_number_stops_fit_model_naming_the_file(project, fits):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    set_section(project, "model", {"kappa": "scan"})

    with pytest.raises(ExpectedError) as raised:
        model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert str(raised.value) == (f"`kappa` is 'scan' in the `model` section of {project.config_file}, and a fit "
                                 "holds kappa at one positive number.")
    assert raised.value.fix == ("delete `kappa` there to have the fit find kappa for the target syllable length, or "
                                "set it to a number to hold kappa at it for the whole fit.")
    assert not fits


@pytest.mark.parametrize("value", ["long", 0, -0.4, True])
def test_a_target_that_is_not_a_positive_number_stops_fit_model(project, fits, value):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    set_section(project, "model", {"target_duration": value})

    with pytest.raises(ExpectedError, match=r"^`target_duration` is .* in the `model` section of "):
        model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert not fits


@pytest.mark.parametrize("kappa", [1000, 1e6, None])
def test_a_number_or_null_kappa_is_fitted(project, fits, kappa):
    from moseq2_common.yaml import read_yaml
    from moseq2_model import project as model

    set_section(project, "model", {"kappa": kappa})

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    job = read_yaml(str(fits[0]))
    assert job["model"]["kappa"] == kappa
    assert (job["job"]["target_frames"] is None) == (kappa is not None)


def test_a_standalone_fit_checks_its_settings_file(tmp_path):
    from click.testing import CliRunner

    from moseq2_app.cli import cli
    from moseq2_common.yaml import write_yaml

    scores = write_scores(tmp_path / "pca_scores.h5", ["a", "b", "c"])
    settings = tmp_path / "settings.yaml"
    write_yaml({"model": {"kappa": "scan"}}, str(settings))

    result = CliRunner().invoke(cli, ["standalone", "fit-model", str(scores), "-o", str(tmp_path / "model.p"),
                                      "--config-file", str(settings), "--target-duration", "0.4"],
                                prog_name="moseq2")

    assert result.exit_code == 1
    assert f"Error: `kappa` is 'scan' in the `model` section of {settings}" in result.output
    assert not (tmp_path / "model.p").exists()
