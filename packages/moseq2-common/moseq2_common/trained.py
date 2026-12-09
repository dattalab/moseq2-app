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

Train PCA's copy of the PCA (record step ``adopt-pca``) also writes the
settings the PCA was trained with into ``config.yaml``'s ``pca`` section, and
its record notes what the section held of each before (``SETTINGS_BEFORE``).
When Setup goes back to learning the syllables, ``restore_learned_settings``
puts back each of those the section still holds as the copy wrote it, so the
next Train PCA trains with the project's own settings
(``moseq2_extract.project.set_up`` calls it).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from moseq2_common.errors import ExpectedError

__all__ = ["ADOPT_STEP", "NONE", "SETTINGS_BEFORE", "TRAINED_MODEL", "TRAINED_PCA", "TrainedModel", "default_pca",
           "missing_model", "missing_pca", "normalized", "own_file", "project_of", "restore_learned_settings",
           "settings_before_copy", "trained"]

#: The top-level keys of ``config.yaml`` naming the model fitted before and its PCA.
TRAINED_MODEL = "trained_model"
TRAINED_PCA = "trained_pca"
#: What sets either back to nothing on the command line.
NONE = "none"

#: The folders a project keeps its model and its PCA in, and the PCA's file.
_MODELS = "models"
_PCA = "_pca"
_COMPONENTS = "pca.h5"

#: The step of the record of a PCA Train PCA copied from a model fitted before.
ADOPT_STEP = "adopt-pca"
#: The note of that record holding what ``config.yaml``'s ``pca`` section held, before the copy, of each setting the
#: copy wrote there; a setting the section did not hold is not in it.
SETTINGS_BEFORE = "settings_before"
#: The section of ``config.yaml`` the copy writes the PCA's trained settings into.
_SECTION = "pca"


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


def missing_pca(path: str | os.PathLike, *, named: bool = True) -> ExpectedError:
    """W54: there is no file where Setup names the PCA (``named``), or, when it names none, beside the model (that
    form Claude's draft, for John)."""
    found = f"Setup names the PCA at {path}, and there is no file there." if named else \
        f"There is no PCA at {path}, beside the model."
    return ExpectedError(
        found,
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


# ------------------------------------------------------------------------------- a copied PCA's settings


def _copy_record(project) -> Mapping | None:
    """The record of the project's components when they are a PCA Train PCA copied (``ADOPT_STEP``); None when
    they are not, are not there yet, or carry no record that can be read."""
    from moseq2_common.bookkeeping import load, resolve_path
    from moseq2_common.records import read_record

    try:
        stored = load(project).pca.get("components")
    except Exception:  # noqa: BLE001 -- a bookkeeping file that can't be read names no components
        stored = None
    path = resolve_path(project, stored) if stored else Path(project.folder) / _PCA / _COMPONENTS
    if not Path(path).is_file():
        return None
    try:
        record = read_record(path)
    except Exception:  # noqa: BLE001 -- components whose record can't be read are no copy this can undo
        return None
    return record if isinstance(record, Mapping) and record.get("step") == ADOPT_STEP else None


def _plain(value):
    return [_plain(item) for item in value] if isinstance(value, (list, tuple)) else value


def _undone(section: Mapping, record: Mapping) -> dict:
    """``section``, a ``pca`` section, with each setting the copy ``record`` wrote that it still holds as written
    put back to what it held before the copy (``SETTINGS_BEFORE``), or taken out when it held none."""
    out = dict(section)
    before = (record.get("notes") or {}).get(SETTINGS_BEFORE)
    if not isinstance(before, Mapping):  # a copy that noted nothing before it: its settings stay
        return out
    for key, value in (record.get("options") or {}).items():
        if key in out and _plain(out[key]) == _plain(value):
            if key in before:
                out[key] = before[key]
            else:
                del out[key]
    return out


def settings_before_copy(project) -> dict:
    """``config.yaml``'s ``pca`` section as it would be without the copy of a PCA the project's components are:
    each setting the copy wrote that the section still holds as written, as it was before the copy. The section as
    it is when the components are no copy."""
    from moseq2_common.options import read_config

    section = read_config(project.config_file).get(_SECTION)
    section = dict(section) if isinstance(section, Mapping) else {}
    record = _copy_record(project)
    return _undone(section, record) if record is not None else section


def restore_learned_settings(project) -> list[str]:
    """Put back, in ``config.yaml``'s ``pca`` section, the settings a copied PCA wrote there
    (``settings_before_copy``), so that once Setup goes back to learning the syllables, Train PCA trains with the
    project's own settings. A setting changed since the copy is kept. The names of the settings put back, sorted;
    none when the project's components are no copy."""
    from moseq2_common.options import read_config
    from moseq2_common.yaml import write_config

    record = _copy_record(project) if Path(project.config_file).is_file() else None
    if record is None:
        return []
    data = read_config(project.config_file)
    section = data.get(_SECTION)
    section = dict(section) if isinstance(section, Mapping) else {}
    undone = _undone(section, record)
    missing = object()
    changed = sorted(key for key in {*section, *undone} if section.get(key, missing) != undone.get(key, missing))
    if changed:
        data[_SECTION] = undone
        path = Path(project.config_file)
        temporary = path.with_name(f".{path.name}.tmp")
        write_config(data, str(temporary))
        os.replace(temporary, path)
    return changed
