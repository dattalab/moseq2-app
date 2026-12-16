"""Setup's installation checks: ``moseq2_app.checks.installation_checks``.

One check, a tile in Setup's GUI and a line from ``moseq2 setup``: MoSeq2's six
parts are installed at one version. Parts at different versions are critical,
with the upgrade line. MoSeq2 reads recordings without ffmpeg, so no check asks
for it, and model fitting runs wherever JAX does, so none asks about devices.
The versions are stood in for.
"""

from __future__ import annotations

from moseq2_app.checks import installation_checks

PARTS = ("moseq2-app", "moseq2-common", "moseq2-extract", "moseq2-pca", "moseq2-model", "moseq2-viz")


def _versions(monkeypatch, **different):
    versions = {part: "2.0.0" for part in PARTS}
    versions.update({part.replace("_", "-"): value for part, value in different.items()})
    monkeypatch.setattr("moseq2_app.checks.version", lambda name: versions[name])


def _by_id(checks):
    return {check.id: check for check in checks}


def test_parts_at_one_version_are_good(monkeypatch):
    _versions(monkeypatch)

    moseq2 = _by_id(installation_checks())["moseq2"]

    assert (moseq2.status, moseq2.label, moseq2.value) == ("good", "MoSeq2", "2.0.0")
    assert moseq2.title == "MoSeq2 2.0.0"
    assert moseq2.explanation == "All of MoSeq2's parts are installed and at the same version."
    assert moseq2.fix is None


def test_versions_that_differ_are_critical_with_the_upgrade_line(monkeypatch):
    _versions(monkeypatch, moseq2_pca="1.9.0")

    moseq2 = _by_id(installation_checks())["moseq2"]

    assert moseq2.status == "critical"
    assert moseq2.label == "MoSeq2"
    assert moseq2.title == "MoSeq2's parts are at different versions (the 6 listed below)."
    assert moseq2.items == ("moseq2-app 2.0.0", "moseq2-common 2.0.0", "moseq2-extract 2.0.0", "moseq2-pca 1.9.0",
                            "moseq2-model 2.0.0", "moseq2-viz 2.0.0")
    assert moseq2.fix == "`python -m pip install --upgrade moseq2-app`, then restart the kernel."


def test_no_ffmpeg_or_device_check(monkeypatch):
    _versions(monkeypatch)

    checks = installation_checks()

    assert [check.id for check in checks] == ["moseq2"]
    for check in checks:
        text = " ".join(str(value) for value in vars(check).values()).lower()
        assert "ffmpeg" not in text and "gpu" not in text

