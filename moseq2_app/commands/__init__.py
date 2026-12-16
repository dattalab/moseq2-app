"""The ``moseq2`` command's commands, grouped in the modules of this package.

Each module declares ``ORDER``, its place in ``moseq2 --help``: setup 10, arena
20, extract 30, diagnostics 40, pca 50 (Train PCA, and Scores and
changepoints), model 60 (Fit model), names 65 (Name syllables), groups 70
(Assign groups), analysis 80, status 85 and records 90. Its commands are in four tuples: ``STEPS``
(``moseq2 <step>``, run in the project in the working folder), ``STANDALONE``
(``moseq2 standalone <step>``, on files named) and ``RECORDS`` (what a project
or an output holds: ``show-status``, ``print-record``), each listed under its own
heading of ``moseq2 --help``, and ``HIDDEN`` (run by MoSeq2 itself and left out
of the help: ``run-job``, which a cluster job, or a fit started from the
notebook, runs). A module leaves out a tuple it has nothing for. ``moseq2_app.cli``
imports every module here (``modules``) and builds the command from them, so
commands are added by adding them to a module's tuples, or a module here.
"""

from __future__ import annotations

import importlib
import pkgutil


def modules() -> list:
    """Every module of this package, in ``ORDER``."""
    found = [importlib.import_module(f"{__name__}.{info.name}") for info in pkgutil.iter_modules(__path__)]
    return sorted(found, key=lambda module: getattr(module, "ORDER", 100))
