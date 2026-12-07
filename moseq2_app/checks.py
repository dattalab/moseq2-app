"""Setup's installation checks: is MoSeq2 installed whole, and what will model fitting run on.

``installation_checks()`` gives one ``Check`` per question, in the order Setup
shows them, each a tile in the notebook's Setup step and a line from
``moseq2 setup``:

- ``moseq2``: MoSeq2's six parts (``moseq2-app`` and the five packages it
  drives) are installed at one version. Parts at different versions are
  critical: a step can fail, or compute differently, when one part expects
  another's newer or older code. The fix is the upgrade line.
- ``model_fitting``: the devices jax sees. Fitting runs on a GPU when there is
  one; without one it still works, much more slowly, so that is a warning.

A check reads the installation and writes nothing. MoSeq2 reads recordings
without ffmpeg, so no check asks for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

__all__ = ["PARTS", "Check", "installation_checks"]

#: MoSeq2's parts, as they are installed.
PARTS = ("moseq2-app", "moseq2-common", "moseq2-extract", "moseq2-pca", "moseq2-model", "moseq2-viz")

#: The help page every installation problem links to.
SETUP_HELP = "Getting Started with MoSeq"

#: What to do when the parts are at different versions (W26).
UPGRADE = "`python -m pip install --upgrade moseq2-app`, then restart the kernel."


@dataclass(frozen=True)
class Check:
    """One installation check, as Setup shows it."""

    #: Which check: ``moseq2`` or ``model_fitting``.
    id: str
    #: ``good``, ``warning`` or ``critical``.
    status: str
    #: The tile's label and value ("Model fitting", "1 GPU").
    label: str
    value: str
    #: What was found, as a sentence's start ("Model fitting will use 1 GPU"), and what it means.
    title: str
    explanation: str
    #: What to do about a problem; None when there is nothing to do.
    fix: str | None = None
    #: The help page that explains more.
    help: str | None = None


def _version(part: str) -> str | None:
    try:
        return version(part)
    except PackageNotFoundError:
        return None


def _moseq2() -> Check:
    versions = {part: _version(part) for part in PARTS}
    found = set(versions.values())
    if len(found) == 1 and None not in found:
        (number,) = found
        return Check("moseq2", "good", "MoSeq2", number, f"MoSeq2 {number}",
                     "All of MoSeq2's parts are installed and at the same version.")
    parts = ", ".join(f"{part} {number}" if number else f"{part} not installed" for part, number in versions.items())
    return Check("moseq2", "critical", "MoSeq2", "parts differ", f"MoSeq2's parts are at different versions ({parts}).",
                 "", fix=UPGRADE, help=SETUP_HELP)


def _gpus() -> int:
    """How many GPUs jax sees; none when jax cannot say."""
    try:
        import jax

        return sum(1 for device in jax.devices() if device.platform in ("gpu", "cuda", "rocm"))
    except Exception:  # noqa: BLE001 -- jax that cannot list its devices fits on no GPU
        return 0


def _model_fitting() -> Check:
    gpus = _gpus()
    if gpus:
        devices = "1 GPU" if gpus == 1 else f"{gpus} GPUs"
        return Check("model_fitting", "good", "Model fitting", devices, f"Model fitting will use {devices}",
                     "Fitting the model runs on the GPU, which is much faster than on the CPU.")
    return Check("model_fitting", "warning", "Model fitting", "CPU", "Model fitting will use the CPU",
                 "No GPU was found, so fitting works but takes much longer.", help=SETUP_HELP)


def installation_checks() -> list[Check]:
    """The installation checks, in the order Setup shows them (module docstring)."""
    return [_moseq2(), _model_fitting()]
