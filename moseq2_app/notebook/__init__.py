"""The pipeline notebook's steps: each cell is ``from moseq2_app.notebook import <step>`` then ``<step>()``.

Each function opens its step's GUI on the project in the kernel's working folder,
where the notebook sits: ``setup``, ``extraction_preview``, ``extract``,
``diagnostics``, ``train_pca``, ``scores_and_changepoints``, ``fit_model``, ``syllable_explorer``,
``assign_groups`` and ``analysis``. ``apply_model`` opens the same way but is
not one of the notebook's cells: it labels recordings added to the project after
the model was fitted, in a cell a person adds as its help page says. Running a cell only opens the
GUI; its buttons do the work through the step's project layer
(``moseq2_<package>.project``, or ``moseq2_viz.explorer`` for the Syllable explorer,
``moseq2_app.groups`` for Assign groups and ``moseq2_app.apply`` for Apply
model), the same functions ``moseq2 <step>`` calls, a long step's in the
background. The Extraction preview has no command: it calls
``moseq2_app.preview`` and changes no setting.

Each step lives in a module of its own here (``_STEPS``), imported when its
function is first asked for, so importing this package imports no step.
``_widget`` holds what every step's GUI shares, ``_state`` the GUIs open on each
project, and ``static/`` their scripts and styles.

``setup``, ``extract``, ``diagnostics`` and ``analysis`` are each the name of
both a step's function and its module. Importing a module binds it in its
package under its name, so the package's class (``_StepsPackage``) binds the
function in its place: each step's name here is its function, whether the
module or the name was imported first. The module itself is
``importlib.import_module("moseq2_app.notebook.<module>")``, and
``from moseq2_app.notebook.<module> import <name>`` imports from it;
``import moseq2_app.notebook.<module> as name`` gives the function.
"""

from __future__ import annotations

import importlib
import sys
import types

#: Each step's function and the module defining it.
_STEPS = {
    "setup": "setup",
    "extraction_preview": "preview",
    "extract": "extract",
    "diagnostics": "diagnostics",
    "train_pca": "pca",
    "scores_and_changepoints": "scores",
    "fit_model": "fit",
    "syllable_explorer": "explorer",
    "assign_groups": "groups",
    "analysis": "analysis",
    "apply_model": "apply",
}

__all__ = list(_STEPS)


def __getattr__(name: str):
    if name not in _STEPS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    function = getattr(importlib.import_module(f"{__name__}.{_STEPS[name]}"), name)
    globals()[name] = function
    return function


class _StepsPackage(types.ModuleType):
    """This package, whose step names stay bound to the steps' functions when their modules are imported."""

    def __setattr__(self, name: str, value) -> None:
        # the import system binds a module it imported in its package under its name
        if (isinstance(value, types.ModuleType) and _STEPS.get(name) == name
                and value.__name__ == f"{self.__name__}.{name}"):
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _StepsPackage
