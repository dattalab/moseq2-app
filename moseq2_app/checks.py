"""Setup's installation check: is MoSeq2 installed whole.

``installation_checks()`` gives one ``Check`` per question, in the order Setup
shows them, each a tile in the notebook's Setup step and a line from
``moseq2 setup``:

- ``moseq2``: MoSeq2's six parts (``moseq2-app`` and the five packages it
  drives) are installed at one version. Parts at different versions are
  critical: a step can fail, or compute differently, when one part expects
  another's newer or older code. The fix is the upgrade line.

A check reads the installation and writes nothing. MoSeq2 reads recordings
without ffmpeg, so no check asks for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from moseq2_common.errors import in_sentence, listed_last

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

    #: Which check: ``moseq2``.
    id: str
    #: ``good``, ``warning`` or ``critical``.
    status: str
    #: The tile's label and value ("MoSeq2", "1.6.0").
    label: str
    value: str
    #: What was found, as a sentence's start ("MoSeq2 1.6.0"), and what it means.
    title: str
    explanation: str
    #: What to do about a problem; None when there is nothing to do.
    fix: str | None = None
    #: The help page that explains more.
    help: str | None = None
    #: The list its text ends with, after the fix, one per line (``moseq2_common.errors``); empty when there are
    #: two or fewer, which the title names.
    items: tuple = ()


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
    parts = [f"{part} {number}" if number else f"{part} not installed" for part, number in versions.items()]
    return Check("moseq2", "critical", "MoSeq2", "parts differ",
                 f"MoSeq2's parts are at different versions ({in_sentence(parts, below='the {n} listed below')}).",
                 "", fix=UPGRADE, help=SETUP_HELP, items=tuple(listed_last(parts)))


def installation_checks() -> list[Check]:
    """The installation checks, in the order Setup shows them (module docstring)."""
    return [_moseq2()]
