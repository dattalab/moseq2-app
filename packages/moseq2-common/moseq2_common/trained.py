"""A model fitted before, as a project's Setup names it: where the project's syllables come from.

A project learns its syllables from its own recordings (Train PCA trains the
components, Fit model fits the model) unless Setup's "Syllables from" names a
model fitted before: ``config.yaml``'s top-level ``trained_model``, the model
file, and ``trained_pca``, its PCA. Then Train PCA copies that PCA into the
project and Fit model labels the recordings with that model, so they get its
syllables and can be compared with the recordings it was fitted to.

The two settings are declared, with their flags and GUI controls, in
``moseq2_extract.options.ProjectOptions``; the PCA and model packages read them
here, since they do not depend on ``moseq2-extract``. ``trained(project)`` is
what Setup names, as absolute paths: a relative path is taken from the project
folder. Without ``trained_pca`` the PCA is ``_pca/pca.h5`` in the model's
project (``default_pca``), the folder above the model's ``models/`` folder
(``project_of``). ``normalized`` turns the values Setup's two front ends are
given into the values saved, and ``missing_model``, ``missing_pca`` and
``own_file`` are the problems a named file can have before any step reads it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from moseq2_common.errors import ExpectedError

__all__ = ["NONE", "TRAINED_MODEL", "TRAINED_PCA", "TrainedModel", "default_pca", "missing_model", "missing_pca",
           "normalized", "own_file", "project_of", "trained"]

#: The top-level keys of ``config.yaml`` naming the model fitted before and its PCA.
TRAINED_MODEL = "trained_model"
TRAINED_PCA = "trained_pca"
#: What sets either back to nothing on the command line.
NONE = "none"

#: The folders a project keeps its model and its PCA in, and the PCA's file.
_MODELS = "models"
_PCA = "_pca"
_COMPONENTS = "pca.h5"


@dataclass(frozen=True)
class TrainedModel:
    """The model fitted before that Setup names, and its PCA."""

    #: The model file.
    model: Path
    #: Its PCA: ``trained_pca``, else ``_pca/pca.h5`` in the model's project.
    pca: Path
    #: Whether Setup names the PCA (``trained_pca``) rather than leaving it to be found beside the model.
    pca_named: bool

    @property
    def project(self) -> Path:
        """The project the model was fitted in."""
        return project_of(self.model)


def project_of(path: str | os.PathLike) -> Path:
    """The project folder a model or PCA file belongs to: the folder above its ``models/`` or ``_pca/`` folder,
    else the folder it is in."""
    path = Path(path)
    return path.parent.parent if path.parent.name in (_MODELS, _PCA) else path.parent


def default_pca(model: str | os.PathLike) -> Path:
    """Where a model's PCA is when Setup names none: ``_pca/pca.h5`` in the model's project."""
    return project_of(model) / _PCA / _COMPONENTS


def _absolute(folder: str | os.PathLike, value) -> Path:
    """``value``, a path typed in Setup, as an absolute path: a relative one is taken from ``folder``."""
    return Path(os.path.abspath(Path(folder) / os.path.expanduser(str(value))))


def trained(project) -> TrainedModel | None:
    """The model fitted before that ``project``'s Setup names, with its PCA; None when the project learns its
    syllables from its own recordings (no ``trained_model``) or has no ``config.yaml`` yet. An unreadable
    ``config.yaml`` raises ``moseq2_common.options.ConfigFileError``."""
    from moseq2_common.options import read_config

    if not Path(project.config_file).is_file():
        return None
    data = read_config(project.config_file)
    model = data.get(TRAINED_MODEL)
    if not model:
        return None
    model = _absolute(project.folder, model)
    pca = data.get(TRAINED_PCA)
    return TrainedModel(model=model, pca=_absolute(project.folder, pca) if pca else default_pca(model),
                        pca_named=bool(pca))


def _value(value):
    """A front end's value for either setting: None for nothing, an empty text or ``none``."""
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.lower() == NONE else text


def normalized(project, values: Mapping) -> dict:
    """``values``, the ``trained_model`` and ``trained_pca`` a front end was given, as Setup saves them.

    Nothing, an empty text or ``none`` is None, and a path is made absolute from the project folder. A model
    other than the saved one, given without a PCA, leaves ``trained_pca`` None, so the new model's PCA is found
    beside it, and a model set to None takes its PCA with it. A PCA given while no model is named (given or
    saved) stops with what to do. Returns only the keys that change what is saved.
    """
    out = {}
    saved = trained(project)
    saved_model = None if saved is None else str(saved.model)
    if TRAINED_MODEL in values:
        model = _value(values[TRAINED_MODEL])
        out[TRAINED_MODEL] = None if model is None else str(_absolute(project.folder, model))
        if TRAINED_PCA not in values and out[TRAINED_MODEL] != saved_model:
            out[TRAINED_PCA] = None
    if TRAINED_PCA in values:
        pca = _value(values[TRAINED_PCA])
        model = out[TRAINED_MODEL] if TRAINED_MODEL in out else saved_model
        if pca is not None and model is None:
            raise ExpectedError(
                f"`--trained-pca {values[TRAINED_PCA]}` names the PCA of a model fitted before, and this project "
                "names no such model, so it learns its syllables from its own recordings.",
                fix="name the model too, with `moseq2 setup --trained-model PATH --trained-pca PATH`.")
        out[TRAINED_PCA] = None if pca is None else str(_absolute(project.folder, pca))
    return out


def missing_model(path: str | os.PathLike) -> ExpectedError:
    """Setup names a model where there is no file (Claude's draft, after W54)."""
    return ExpectedError(
        f"Setup names the model at {path}, and there is no file there.",
        fix="find `model.p` in the `models` folder of the project the model was fitted in, and set it as Model in "
            "Setup (`moseq2 setup --trained-model PATH`).")


def missing_pca(path: str | os.PathLike) -> ExpectedError:
    """W54: Setup names a PCA, or the model's project holds one, where there is no file."""
    return ExpectedError(
        f"Setup names the PCA at {path}, and there is no file there.",
        fix="find `pca.h5` in the `_pca` folder of the project the model was fitted in, and set it as Its PCA in "
            "Setup (`moseq2 setup --trained-pca PATH`).")


def own_file(path: str | os.PathLike, what: str) -> ExpectedError:
    """Setup names this project's own model or PCA (``what``) as the one fitted before (Claude's draft)."""
    return ExpectedError(
        f"Setup names {path} as the {what} of a model fitted before, and it is this project's own {what}, which "
        "this project's steps write.",
        fix="set Model in Setup to the `models/model.p` of the project the model was fitted in "
            "(`moseq2 setup --trained-model PATH`), or set Syllables from back to Learn them from these recordings "
            "(`moseq2 setup --trained-model none`).")
