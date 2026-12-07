"""Setup's installation checks: ``moseq2_app.checks.installation_checks``.

Two checks, each a tile in Setup's GUI and a line from ``moseq2 setup``: MoSeq2's
six parts are installed at one version, and which devices model fitting will use.
Parts at different versions are critical, with the upgrade line; no GPU is a
warning, since fitting still works. MoSeq2 reads recordings without ffmpeg, so no
check asks for it. The versions and jax's devices are stood in for.
"""

from __future__ import annotations

from types import SimpleNamespace

from moseq2_app.checks import installation_checks

PARTS = ("moseq2-app", "moseq2-common", "moseq2-extract", "moseq2-pca", "moseq2-model", "moseq2-viz")


def _versions(monkeypatch, **different):
    versions = {part: "2.0.0" for part in PARTS}
    versions.update({part.replace("_", "-"): value for part, value in different.items()})
    monkeypatch.setattr("moseq2_app.checks.version", lambda name: versions[name])


def _devices(monkeypatch, *platforms):
    monkeypatch.setattr("jax.devices", lambda *args, **kwargs: [SimpleNamespace(platform=p) for p in platforms])


def _by_id(checks):
    return {check.id: check for check in checks}


def test_parts_at_one_version_are_good(monkeypatch):
    _versions(monkeypatch)
    _devices(monkeypatch, "cpu")

    moseq2 = _by_id(installation_checks())["moseq2"]

    assert (moseq2.status, moseq2.label, moseq2.value) == ("good", "MoSeq2", "2.0.0")
    assert moseq2.title == "MoSeq2 2.0.0"
    assert moseq2.explanation == "All of MoSeq2's parts are installed and at the same version."
    assert moseq2.fix is None


def test_versions_that_differ_are_critical_with_the_upgrade_line(monkeypatch):
    _versions(monkeypatch, moseq2_pca="1.9.0")
    _devices(monkeypatch, "cpu")

    moseq2 = _by_id(installation_checks())["moseq2"]

    assert moseq2.status == "critical"
    assert moseq2.label == "MoSeq2"
    assert moseq2.title == ("MoSeq2's parts are at different versions (moseq2-app 2.0.0, moseq2-common 2.0.0, "
                            "moseq2-extract 2.0.0, moseq2-pca 1.9.0, moseq2-model 2.0.0, moseq2-viz 2.0.0).")
    assert moseq2.fix == "`python -m pip install --upgrade moseq2-app`, then restart the kernel."


def test_no_ffmpeg_check(monkeypatch):
    _versions(monkeypatch)
    _devices(monkeypatch, "cpu")

    checks = installation_checks()

    assert [check.id for check in checks] == ["moseq2", "model_fitting"]
    for check in checks:
        text = " ".join(str(value) for value in vars(check).values()).lower()
        assert "ffmpeg" not in text


def test_no_gpu_is_a_warning(monkeypatch):
    _versions(monkeypatch)
    _devices(monkeypatch, "cpu")

    fitting = _by_id(installation_checks())["model_fitting"]

    assert (fitting.status, fitting.label, fitting.value) == ("warning", "Model fitting", "CPU")
    assert fitting.title == "Model fitting will use the CPU"
    assert fitting.explanation == "No GPU was found, so fitting works but takes much longer."


def test_a_gpu_is_good(monkeypatch):
    _versions(monkeypatch)
    _devices(monkeypatch, "gpu")

    fitting = _by_id(installation_checks())["model_fitting"]

    assert (fitting.status, fitting.value, fitting.title) == ("good", "1 GPU", "Model fitting will use 1 GPU")
    assert fitting.explanation == "Fitting the model runs on the GPU, which is much faster than on the CPU."

    _devices(monkeypatch, "gpu", "gpu")
    assert _by_id(installation_checks())["model_fitting"].value == "2 GPUs"
