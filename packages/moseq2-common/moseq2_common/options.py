"""A step's options, declared once and resolved in one order.

Each step's settings are one frozen dataclass whose fields are made with
``option``: the field's default, its command-line flags, its click type and its
help text live together. From that class:

- ``Options.resolve`` builds the settings a run uses: the class defaults, then
  ``config.yaml``'s section for the step's stage, then the session's entry in
  ``session_config.yaml``, then the values passed explicitly (options the user
  typed, arguments a script passes).
- ``read_settings`` reads a stage's section of ``config.yaml`` for ``resolve``,
  printing one message naming the keys no step of that stage reads, which it
  ignores. Settings an earlier development build of MoSeq2 1.6 wrote and this
  version no longer uses (``REMOVED_SETTINGS``) are not unknown names: a file
  holding any gets one message naming them all, once per file
  (``removed_message``).
- ``click_options`` writes the command's ``click.option`` decorators, in the
  order the command's help lists them. A number setting's flag accepts exactly
  the range its GUI control declares (``flag_type``).
- ``explicit_values`` returns the options the user typed on the command line,
  including one typed at its default value.
- ``command_project`` is the one project a command runs on: ``--project-file``'s
  folder (``project_file_option``), else ``--config-file``'s project, else the
  working folder's. ``command_settings`` reads that project's settings and
  ``output_folder`` is where its outputs go by default.
- ``ProjectGroup`` is the click group of every command-line program: each of
  its commands first stops on a project made by MoSeq2 1.5.0 or earlier
  (``moseq2_common.project.check_not_old``).
- ``described_argument`` is a required command-line argument that, when left
  out, says what it is and where it usually is in a project, instead of click's
  bare "Missing argument". ``project_argument`` is one that, left out in a
  project, is the project's file (``ProjectDefault``: its PC scores, its current
  model, a folder in it); outside a project it is required.
- ``setting_named`` is how a message names a setting: its page's label with its
  ``config.yaml`` key after it, or the key alone for a setting no page shows.
- ``exclude_options`` are ``--exclude KEY`` and ``--no-exclude``, the sessions
  a step after extraction leaves out for one run in place of ``config.yaml``'s
  ``exclude``; ``typed_exclude`` reads them.

``config.yaml`` has one section per stage, named by each class's ``SECTION``
(``extract``, ``pca``, ``model``, ``analysis``), and ``camera_type`` at its
top level. A field declared with ``setting=False`` is a one-run switch: a flag on
the command line and an argument of the notebook's function, never read from
``config.yaml``, a session entry or a job file.

A field is *tuple-valued* when it is declared ``multiple=True`` or with a tuple
``type`` (``type=(float, float)``); its default is a tuple, and ``resolve``
hands it a tuple whatever shape ``config.yaml`` holds.
"""

from __future__ import annotations

import dataclasses
import difflib
import math
import os
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import click
from click.core import ParameterSource
from ruamel.yaml import YAMLError

from moseq2_common import report
from moseq2_common.errors import INLINE_UP_TO, ExpectedError, in_sentence, listed_last, several_lists, with_list
from moseq2_common.yaml import read_yaml, write_config

__all__ = [
    "REMOVED_SETTINGS",
    "SECTIONS",
    "TOP_LEVEL_KEYS",
    "AmountRange",
    "ConfigFileError",
    "Control",
    "Options",
    "ProjectCommand",
    "ProjectGroup",
    "arena_fields",
    "click_options",
    "command_settings",
    "explicit_values",
    "command_project",
    "described_argument",
    "exclude_options",
    "flag_type",
    "from_gui",
    "gui_fields",
    "option",
    "output_folder",
    "project_argument",
    "project_file_option",
    "ProjectDefault",
    "PROJECT_CHANGEPOINTS",
    "PROJECT_FOLDER",
    "PROJECT_MODEL",
    "PROJECT_SCORES",
    "in_project",
    "read_config",
    "read_settings",
    "removed_message",
    "removed_settings",
    "save_settings",
    "setting_fields",
    "setting_named",
    "to_gui",
    "typed_exclude",
    "unknown_names",
    "with_control",
]

_KEY = "moseq2_option"

#: The sections of config.yaml: one per stage, and ``computing``, which holds a block per step that does long
#: work (``moseq2_common.computing``).
SECTIONS = ("extract", "pca", "model", "analysis", "computing")

#: The keys config.yaml holds at its top level, outside the sections; ``job`` is a job settings file's.
TOP_LEVEL_KEYS = ("camera_type", "animals", "groups", "exclude", "job")

#: The settings an earlier development build of MoSeq2 1.6 wrote to config.yaml that this version reads nowhere, by
#: where they sit in the file: ``""`` for the top level, where a section that is gone (``crowd_movies``) is named
#: too, a section's name, or ``computing.<step>`` for a step's block. A file holding any of them gets one message
#: naming them all, whichever step reads it (``removed_message``), instead of the message about names no step
#: declares. No step declares any of them: a one-run switch an earlier build saved (``threads``,
#: ``skip_completed``) has its own message, saying how to pass it.
REMOVED_SETTINGS: Mapping[str, tuple[str, ...]] = {
    "": ("crowd_movies", "trained_model", "trained_pca"),
    "extract": ("cluster_type", "extract_out_script", "format", "fps", "memory", "ncpus", "partition", "prefix",
                "recompute_bg", "skip_checks", "wall_time"),
    "pca": ("cluster_type", "cores", "fps", "h5_mask_path", "mask_height_threshold", "mask_threshold", "memory",
            "missing_data", "missing_data_iters", "nworkers", "processes", "queue", "recon_pcs", "timeout",
            "wall_time"),
    "model": ("check_every", "checkpoint_freq", "cluster_type", "default_group", "load_groups", "max_kappa",
              "memory", "min_kappa", "n_models", "ncpus", "out_script", "partition", "prefix", "progressbar",
              "scan_scale", "use_checkpoint", "wall_time"),
    "computing.fit-model": ("gpus",),
    "computing.scores-and-changepoints": ("nworkers",),
    "computing.train-pca": ("nworkers",),
}

#: The settings of ``REMOVED_SETTINGS`` in a stage's section that said where its steps ran, which each step's block
#: of the ``computing`` section says.
WHERE_IT_RUNS = frozenset({"cluster_type", "cores", "memory", "ncpus", "partition", "prefix", "queue", "wall_time"})

O = TypeVar("O", bound="Options")
F = TypeVar("F", bound=Callable[..., Any])


@dataclasses.dataclass(frozen=True)
class Control:
    """How a step's GUI shows one setting.

    ``kind`` is the control: ``number``, ``toggle``, ``choice`` (a dropdown),
    ``segmented`` (a few choices side by side), ``text`` or ``checklist``.
    ``label`` is its name in the GUI; the setting's ``help`` is shown under it.
    A number has ``minimum``, ``maximum``, ``step`` and ``unit``, and a slider
    beside its box with ``slider``; its ``minimum`` and ``maximum`` are also
    the range the setting's flag accepts (``flag_type``), so a value saved from
    the command line is always one the control can show. A choice has
    ``choices``, (value, label) pairs; the text a dropdown sends for one is
    saved as its value (``from_gui``). ``placeholder`` is a text box's hint,
    ``link`` the title of the help page that explains more, and ``show_if``
    (key, value) shows the control only while that other setting holds that
    value. ``shown_as`` converts the value
    between the settings file and the control (``to_gui``, ``from_gui``):
    ``gigabytes`` (``"16GB"`` is 16), ``hours`` (``"4:00:00"`` is 4, ``auto``
    stays), ``percent`` (0.5 is 50) and ``square`` (``(80, 80)`` is 80).
    ``help`` is the GUI's form of the setting's help, given where the flag's
    help names the command line's values or forms (``local``, ``16GB``), which
    the GUI shows otherwise; without it the GUI shows the setting's help.
    """

    kind: str
    label: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    unit: str = ""
    slider: bool = False
    choices: tuple = ()
    placeholder: str = ""
    link: str = ""
    show_if: tuple | None = None
    shown_as: str = ""
    help: str = ""


def option(default, *flags: str, help: str, type=None, multiple: bool = False,
           is_flag: bool = False, arena: bool = False, setting: bool = True,
           control: Control | None = None) -> dataclasses.Field:
    """Declare one setting: its default, flags, click type, help text and GUI control.

    ``type`` is the flag's click type (a Python type, a ``click.ParamType`` or a
    tuple of types); for a number setting, one whose ``control`` is a
    ``number``, click is given ``flag_type(type, control)``, which accepts only
    the control's range. ``arena`` marks a setting the arena tool detects for
    each recording. ``setting=False`` marks a one-run switch, which ``resolve``
    never takes from ``config.yaml`` or a session entry and ``generate_config``
    never writes. ``help`` is the setting's one plain-language description, shown
    by the command line's help, the GUI and the settings docs; ``control`` is how
    a step's GUI shows it (``Control``), None for a setting no GUI shows.
    """
    spec = {"flags": flags, "help": help, "type": flag_type(type, control), "declared_type": type,
            "multiple": multiple, "is_flag": is_flag, "arena": arena, "setting": setting, "control": control}
    return dataclasses.field(default=default, metadata={_KEY: spec})


def with_control(cls: type[Options], name: str, control: Control) -> dataclasses.Field:
    """``cls``'s setting ``name`` declared again with ``control``: its default, flags, type and help as ``cls``
    declares them. A subclass uses it for a setting its base declares and the subclass's step's GUI shows."""
    field = cls.__dataclass_fields__[name]
    spec = _spec(field)
    return option(field.default, *spec["flags"], help=spec["help"], type=spec["declared_type"],
                  multiple=spec["multiple"], is_flag=spec["is_flag"], arena=spec["arena"],
                  setting=spec["setting"], control=control)


class AmountRange(click.ParamType):
    """A cluster job's memory (``16GB``) or time (``6:00:00``) in SLURM's spelling, accepted only within the
    range a number control declares in gigabytes or hours (``unit``, ``Control.shown_as``). The value is kept
    as typed; a time may also be ``auto``, the step's own time."""

    name = "text"

    def __init__(self, unit: str, minimum: float | None, maximum: float | None):
        if unit not in ("gigabytes", "hours"):
            raise ValueError(f"AmountRange reads gigabytes or hours, not {unit!r}.")
        self.unit, self.minimum, self.maximum = unit, minimum, maximum

    def to_info_dict(self) -> dict:
        return {**super().to_info_dict(), "unit": self.unit, "min": self.minimum, "max": self.maximum}

    def __repr__(self) -> str:
        return f"AmountRange({self.unit!r}, {self.minimum!r}, {self.maximum!r})"

    def _range(self) -> str:
        form = (lambda bound: f"{bound:g}GB") if self.unit == "gigabytes" else (lambda bound: f"{bound:g} hours")
        if self.minimum is None:
            return f"the range up to {form(self.maximum)}"
        if self.maximum is None:
            return f"the range from {form(self.minimum)}"
        if self.unit == "gigabytes":
            return f"the range {form(self.minimum)} to {form(self.maximum)}"
        return f"the range {self.minimum:g} to {form(self.maximum)}"

    def convert(self, value, param, ctx):
        from moseq2_common.computing import gigabytes, hours

        text = str(value).strip()
        if self.unit == "hours":
            if text == "auto":
                return value
            try:
                amount = hours(text)
            except ValueError:
                self.fail(f"{value!r} is not a time. Write it as hours:minutes:seconds, such as 6:00:00.", param, ctx)
            bare = ":" not in text and "-" not in text
            note = " A number alone is minutes, as SLURM reads it; write 6:00:00 for 6 hours."
        else:
            try:
                amount = gigabytes(text)
            except ValueError as error:
                self.fail(str(error), param, ctx)
            bare = text[-1:].isdigit() or text[-1:] == "."
            note = " A number alone is megabytes, as SLURM reads it; write 16GB for 16 gigabytes."
        if (self.minimum is not None and amount < self.minimum) or (self.maximum is not None and amount > self.maximum):
            self.fail(f"{value} is not in {self._range()}." + (note if bare else ""), param, ctx)
        return value


def _whole(bound):
    """A range's bound as it reads best: ``1.0`` as ``1``."""
    return int(bound) if isinstance(bound, float) and bound.is_integer() else bound


def flag_type(declared, control: Control | None):
    """The click type of a setting's flag: ``declared``, limited for a number setting to its control's range.

    A ``number`` control's ``minimum`` and ``maximum`` become a ``click.IntRange`` or ``click.FloatRange`` (for
    a flag of type ``int`` or ``float``) in the units the flag takes: a ``percent`` control's 1 to 100 is a
    flag's 0.01 to 1, and each side of a ``square`` is limited alike. A flag that takes SLURM's spelling of
    memory or time (``gigabytes``, ``hours``) gets an ``AmountRange``. Any other setting's flag is ``declared``.
    """
    if control is None or control.kind != "number" or (control.minimum is None and control.maximum is None):
        return declared
    if isinstance(declared, tuple):
        if control.shown_as not in ("", "square"):
            raise TypeError(f"A number control shown as {control.shown_as!r} cannot limit a flag that takes "
                            f"{len(declared)} values.")
        each = dataclasses.replace(control, shown_as="")
        return tuple(flag_type(kind, each) for kind in declared)
    if control.shown_as in ("gigabytes", "hours"):
        return AmountRange(control.shown_as, control.minimum, control.maximum)
    if control.shown_as == "square":
        raise TypeError(f"A number control shown as {control.shown_as!r} limits a flag that takes two values, and "
                        f"this flag's type is {declared!r}: declare it with a tuple type such as (int, int).")
    low, high = (None if bound is None else _whole(_from_gui(bound, control.shown_as))
                 for bound in (control.minimum, control.maximum))
    if declared is int:
        return click.IntRange(low, high)
    if declared is float:
        return click.FloatRange(low, high)
    raise TypeError(f"A number control limits a flag of type int or float, and this flag's type is {declared!r}: "
                    "declare it with type=int or type=float.")


def _spec(field: dataclasses.Field) -> dict:
    return field.metadata[_KEY]


def _is_tuple_valued(spec: Mapping) -> bool:
    return spec["multiple"] or isinstance(spec["type"], tuple)


def _as_tuple(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Options:
    """Base class of every step's options."""

    #: The config.yaml section the class reads; None for a class with no section.
    SECTION: ClassVar[str | None] = None

    @classmethod
    def resolve(cls: type[O], config: Mapping | None = None, entry: Mapping | None = None,
                explicit: Mapping | None = None) -> O:
        """Class defaults, then ``config``, then ``entry``, then ``explicit``.

        From ``config`` and ``entry`` only the settings the class declares are
        read (never a ``setting=False`` switch), and a null never replaces the
        value before it. A list or a scalar for a tuple-valued field becomes a
        tuple; every other value is taken as it is. ``explicit`` applies as
        given, and a key the class does not declare in it raises ``TypeError``.
        """
        fields = {f.name: f for f in dataclasses.fields(cls)}
        values = {}
        for layer in (config, entry):
            for name, value in (layer or {}).items():
                if name not in fields or value is None or not _spec(fields[name])["setting"]:
                    continue
                if _is_tuple_valued(_spec(fields[name])):
                    value = _as_tuple(value)
                values[name] = value
        undeclared = sorted(set(explicit or {}) - set(fields))
        if undeclared:
            raise unknown_names(cls.__name__, undeclared, known=fields, noun="option",
                                end="Pass only these names.")
        values.update(explicit or {})
        return cls(**values)

    def as_dict(self) -> dict:
        """Every field by name, values as held (tuples stay tuples)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def settings(self) -> dict:
        """The fields a settings file holds: every field but the ``setting=False`` switches."""
        return {name: value for name, value in self.as_dict().items() if name in setting_fields(type(self))}

    def to_yaml(self, path: str | os.PathLike, *, job: Mapping) -> Path:
        """Write these options to ``path`` as a SLURM job's settings file, and return its path.

        The file is in ``config.yaml``'s shape: ``settings()`` in the class's
        section (``camera_type`` at the top level, where config.yaml holds it),
        and ``job`` as the top-level ``job:`` block, which names the project
        (``moseq2_common.project.find_project`` reads it) and the session or
        model. It is written whole, through a temporary file renamed into place.
        """
        settings = self.settings()
        data = {}
        if "camera_type" in settings:
            data["camera_type"] = settings.pop("camera_type")
        data[self.SECTION] = settings
        data["job"] = dict(job)
        path = Path(path)
        temporary = path.with_name(f".{path.name}.tmp")
        write_config(data, str(temporary))
        os.replace(temporary, path)
        return path


#: What ``unknown_names`` says (Claude's drafts, for John): the names ``owner`` doesn't have, then the ones it has.
NO_SUCH_NAME = "{owner} has no {noun} {names}."
NONE_OF_THESE = "{owner} has none of the {n} {noun}s listed below."
ITS_NAMES = "Its {noun}s are {names}."


def unknown_names(owner: str, unknown: Sequence[str], *, known: Sequence[str] = (), noun: str = "setting",
                  end: str = "") -> TypeError:
    """The error for names ``owner`` (a step, an options class) doesn't have, passed to a Python function: each
    named with ``repr``, then the names it has when ``known`` is given, then ``end``. More than two of either are
    the lists the message ends with, one per line (``moseq2_common.errors``)."""
    unknown, known = [repr(name) for name in unknown], [str(name) for name in known]
    head = (NO_SUCH_NAME.format(owner=owner, noun=noun if len(unknown) == 1 else f"{noun}s", names=in_sentence(unknown))
            if len(unknown) <= INLINE_UP_TO
            else NONE_OF_THESE.format(owner=owner, n=len(unknown), noun=noun))
    parts = [(head, (listed_last(unknown),))]
    if known:
        parts.append((ITS_NAMES.format(noun=noun, names=in_sentence(known)), (listed_last(known),)))
    texts, lines = several_lists(parts)
    return TypeError(with_list(" ".join([*texts, *([end] if end else [])]), lines))


def setting_fields(cls: type[Options]) -> tuple[str, ...]:
    """The names of the fields ``config.yaml`` may set (not the ``setting=False`` switches)."""
    return tuple(f.name for f in dataclasses.fields(cls) if _spec(f)["setting"])


class ConfigFileError(ExpectedError, ValueError):
    """A config file named by the user is missing, empty or unreadable."""


def read_config(path: str | os.PathLike) -> dict:
    """Return the settings in the config file at ``path``.

    Raises ``ConfigFileError`` naming the file when it is missing, unreadable,
    empty, not YAML, or holds something other than ``name: value`` settings.
    """
    advice = (
        "Check that the path is the project's config.yaml, or write a new one with "
        f"`moseq2 standalone generate-config {path}`."
    )
    try:
        data = read_yaml(path)
    except FileNotFoundError:
        raise ConfigFileError(f"The config file {path} does not exist. {advice}") from None
    except OSError as error:
        raise ConfigFileError(
            f"The config file {path} could not be read ({error.strerror}). "
            "Check that it is a file you have permission to read."
        ) from None
    except YAMLError as error:
        raise ConfigFileError(
            f"The config file {path} is not valid YAML:\n{error}\n"
            "Correct the line named above, or replace the file with one written by "
            f"`moseq2 standalone generate-config {path}`."
        ) from None
    if data is None:
        raise ConfigFileError(f"The config file {path} is empty. {advice}")
    if not isinstance(data, Mapping):
        holds = "a list" if isinstance(data, list) else "a single value"
        raise ConfigFileError(
            f"The config file {path} holds {holds}, not settings "
            f"written as `name: value` lines. {advice}"
        )
    return dict(data)


def _closest(key: str, names) -> str | None:
    """The name in ``names`` closest to ``key``, or None when none is close."""
    matches = difflib.get_close_matches(key, sorted(names), n=1, cutoff=0.6)
    return matches[0] if matches else None


def check_top_level(config_file, data: Mapping) -> None:
    """Stop on a config.yaml without sections (1.5.0's) or with a section that does not hold settings."""
    from moseq2_common.project import OldProjectError, old_project_message

    present = [name for name in SECTIONS if name in data]
    if not present and _stray_keys(data):
        raise OldProjectError(old_project_message(Path(config_file), "its settings have no sections"))
    for name in present:
        if data[name] is not None and not isinstance(data[name], Mapping):
            holds = "a list" if isinstance(data[name], list) else "a single value"
            raise ConfigFileError(
                f"{config_file}'s `{name}` section holds {holds}, not settings written as "
                f"`name: value` lines indented below `{name}:`. Correct the section, or replace the "
                f"file with one written by `moseq2 standalone generate-config {config_file}`."
            )


def _stray_keys(data: Mapping) -> list[str]:
    """The keys at config.yaml's top level that are neither a section nor a top-level key."""
    return [key for key in data if key not in SECTIONS and key not in TOP_LEVEL_KEYS]


def _switch_message(config_file, section: str, key: str, field: dataclasses.Field) -> str:
    flags = [flag for flag in _spec(field)["flags"] for flag in flag.split("/") if flag.startswith("--")]
    flag = flags[0] if flags else f"--{key.replace('_', '-')}"
    return (f"`{key}` in the `{section}` section of {config_file} is ignored: it applies to one run and is "
            f"never read from config.yaml. Pass `{flag}` on the command line, or `{key}=` to the notebook "
            "function, and delete the line to silence this message.")


def _ignored_settings(config_file, section: str, settings: Mapping,
                     stage_classes: Sequence[type[Options]]) -> tuple[list[str], list[str]]:
    """The keys of ``section`` no step reads, and the messages that name them.

    The keys no class of ``stage_classes`` declares share one message, each
    with the declared setting closest to it; a one-run switch
    (``setting=False``) and ``camera_type``, which is read from the top level
    only, each get a message of their own. A setting ``REMOVED_SETTINGS`` lists
    for ``section`` is ignored with no message here: the file's message about
    them names it (``removed_message``).
    """
    fields = {}
    for cls in stage_classes:
        for field in dataclasses.fields(cls):
            fields.setdefault(field.name, field)
    settings_names = {name for name, field in fields.items() if _spec(field)["setting"]}
    removed = set(REMOVED_SETTINGS.get(section, ()))
    ignored, unknown, messages = [], [], []
    for key in settings:
        if key in settings_names and key != "camera_type":
            continue
        ignored.append(key)
        if key in removed and key not in fields:
            continue
        if key == "camera_type":
            messages.append(
                f"`camera_type` in the `{section}` section of {config_file} is ignored: camera_type is read "
                "only from the top level of config.yaml, by every stage. Move the line to the top level "
                "(no indent), or delete it, to silence this message."
            )
        elif key in fields:
            messages.append(_switch_message(config_file, section, key, fields[key]))
        else:
            closest = _closest(key, settings_names - {"camera_type"})
            unknown.append(f"`{key}`" + (f" (did you mean `{closest}`?)" if closest else ""))
    if unknown:
        messages.insert(0, with_list(
            f"{config_file} has settings in its `{section}` section that no {section} step reads, so they "
            f"are ignored: {in_sentence(unknown)}. Correct or delete those lines to silence this message.", unknown))
    return ignored, messages


def _stray_message(config_file, stray: list[str]) -> str:
    ticked = [f"`{key}`" for key in stray]
    held = [key for key in TOP_LEVEL_KEYS if key != "job"]
    return with_list(f"{config_file} has settings at its top level, outside the sections, that no step reads, so "
                     f"they are ignored: {in_sentence(ticked)}. The top level holds only {', '.join(held[:-1])} and "
                     f"{held[-1]}; move each of those lines into the section of its stage (extract, pca, model or "
                     "analysis), or delete it, to silence this message.", ticked)


#: What ``removed_message`` says: the settings no longer used, then, when any of them said where a step ran, where
#: that is set (Claude's drafts).
NO_LONGER_USED = ("{config_file} holds settings that earlier versions of MoSeq2 wrote and this version no longer "
                  "uses, so they are ignored: {names}.")
WHERE_IT_RUNS_NOW = "Where each step runs is set in its block of the `computing` section now."
DELETE_TO_SILENCE = "Delete those lines from the file to silence this message."
#: How the message names a section that is gone as a whole (Claude's draft).
WHOLE_SECTION = "{name} (the whole section)"


def removed_settings(data: Mapping) -> list[tuple[str, str]]:
    """The settings of ``REMOVED_SETTINGS`` that ``data``, a config.yaml's contents, holds, in the file's order, as
    (place, key): ``("", "trained_model")``, ``("pca", "mask_threshold")``, ``("computing.fit-model", "gpus")``."""
    found = []
    for key, value in data.items():
        if key in REMOVED_SETTINGS[""]:
            found.append(("", key))
            continue
        if key not in SECTIONS or not isinstance(value, Mapping):
            continue
        blocks = ([(f"computing.{step}", block) for step, block in value.items() if isinstance(block, Mapping)]
                  if key == "computing" else [(key, value)])
        for place, block in blocks:
            found += [(place, name) for name in block if name in REMOVED_SETTINGS.get(place, ())]
    return found


def removed_message(config_file, data: Mapping) -> str | None:
    """The message about the settings no longer used that ``config_file``, holding ``data``, has
    (``removed_settings``), each named by its place in the file (`pca.mask_threshold`), a section that is gone named
    once as a whole, with the list last; None when it has none."""
    found = removed_settings(data)
    if not found:
        return None
    names = [WHOLE_SECTION.format(name=f"`{key}`") if not place and isinstance(data.get(key), Mapping)
             else f"`{f'{place}.' if place else ''}{key}`" for place, key in found]
    moved = any(place in SECTIONS and key in WHERE_IT_RUNS for place, key in found)
    text = " ".join([NO_LONGER_USED.format(config_file=config_file, names=in_sentence(names)),
                     *([WHERE_IT_RUNS_NOW] if moved else []), DELETE_TO_SILENCE])
    return with_list(text, names)


#: The settings no longer used that each config file was last told to hold, by its absolute path: the message is
#: shown once per file in a process, whichever steps read it, and again only once the file holds others.
_REMOVED_TOLD: dict[str, tuple] = {}


def _tell_removed(config_file, data: Mapping) -> None:
    """Show ``removed_message`` for ``config_file`` (``_tell``), unless it was shown for the same settings in this
    process already."""
    path = os.path.abspath(config_file)
    found = tuple(removed_settings(data))
    if _REMOVED_TOLD.get(path) == found:
        return
    _REMOVED_TOLD[path] = found
    message = removed_message(config_file, data)
    if message is not None:
        _tell(message)


#: The messages about settings each running step's reporter has shown: a step that reads one section for
#: several of its classes says each once.
_TOLD: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _tell(message: str) -> None:
    """Show ``message``, about settings read and ignored: a warning of the step running, which its interface
    shows (``Warning:`` on the command line, a warning row in a notebook GUI), once per run; printed outside
    any step."""
    reporter = report.running()
    if reporter is None:
        click.echo(message)
        return
    try:
        told = _TOLD.setdefault(reporter, set())
    except TypeError:  # a reporter that cannot be weakly referenced is told every time
        told = set()
    if message not in told:
        told.add(message)
        reporter.warning(message)


def read_settings(config_file: str | os.PathLike | None, cls: type[Options], *,
                  stage_classes: Sequence[type[Options]]) -> dict:
    """The settings ``cls`` reads from ``config_file``: its section, checked, and ``camera_type``.

    The section named by ``cls.SECTION`` is checked against every field of
    ``stage_classes`` (the classes of every step of that stage), and the
    top-level ``camera_type`` is added when ``cls`` declares it. A key no step
    of the stage reads (``_ignored_settings``) and a setting at the top level
    outside the sections are left out, and a message naming them is shown
    (``_tell``). The settings of the whole file that this version no longer uses
    (``REMOVED_SETTINGS``) are named in one message of their own, shown the first
    time a step reads the file in this process (``removed_message``).
    A class with no section, or no ``config_file``, reads nothing. A computing
    class (``SECTION`` ``computing``) reads its step's block, ``computing.<STEP>``,
    checked against its own fields; a class whose ``SECTION`` is ``""`` reads the
    top-level keys it declares.

    Raises ``ConfigFileError`` for a file that cannot be read or a section that
    does not hold settings, and ``moseq2_common.project.OldProjectError`` for a
    file without sections.
    """
    if cls.SECTION is None or not config_file:
        return {}
    data = read_config(config_file)
    check_top_level(config_file, data)
    _tell_removed(config_file, data)
    stray = [key for key in _stray_keys(data) if key not in REMOVED_SETTINGS[""]]
    if stray:
        _tell(_stray_message(config_file, stray))
    names = {f.name for f in dataclasses.fields(cls)}
    if cls.SECTION == "":
        return {name: data[name] for name in names if data.get(name) is not None}
    section = cls.SECTION
    settings = dict(data.get(cls.SECTION) or {})
    if cls.SECTION == "computing":
        section = f"computing.{cls.STEP}"
        block = settings.get(cls.STEP)
        if block is not None and not isinstance(block, Mapping):
            raise ConfigFileError(
                f"{config_file}'s `{section}` holds {type(block).__name__}, not settings written as `name: value` "
                f"lines indented below `{cls.STEP}:`. Correct it, or delete it to use the defaults.")
        settings = dict(block or {})
        stage_classes = (cls,)
    ignored, messages = _ignored_settings(config_file, section, settings, stage_classes)
    for message in messages:
        _tell(message)
    for key in ignored:
        del settings[key]
    if "camera_type" in names and data.get("camera_type") is not None:
        settings["camera_type"] = data["camera_type"]
    return settings


def command_settings(ctx: click.Context, cls: type[Options], *,
                     stage_classes: Sequence[type[Options]] = ()) -> dict:
    """A command's settings: ``read_settings`` from its project's config, its errors as click's.

    The settings come from ``--config-file`` or, without one, from the
    ``config.yaml`` of the project the command runs on (``command_project``),
    when it has one. Without a project, one line says the command runs outside
    a project.
    """
    from moseq2_common.project import OldProjectError, standalone_note

    project = command_project(ctx)
    if project is None:
        click.echo(standalone_note(Path.cwd()))
    source = ctx.params.get("config_file")
    if not source and project is not None and Path(project.config_file).is_file():
        source = project.config_file
    try:
        return read_settings(source, cls, stage_classes=stage_classes or (cls,))
    except (ConfigFileError, OldProjectError) as error:
        raise click.ClickException(str(error)) from None


def arena_fields(cls: type[Options]) -> tuple[str, ...]:
    """The names of the fields declared with ``arena=True``."""
    return tuple(f.name for f in dataclasses.fields(cls) if _spec(f)["arena"])


def click_options(cls: type[Options], *, order: Sequence[str],
                  others: Mapping[str, Callable[[F], F]] = {}) -> Callable[[F], F]:
    """The click options of ``cls`` and ``others``, in the help order ``order``.

    Each name in ``order`` is a field of ``cls``, written as its
    ``click.option``, or a key of ``others``, whose decorator is used as it is.
    ``order`` must name every field and every key of ``others`` exactly once.
    """
    fields = {f.name: f for f in dataclasses.fields(cls)}
    both = sorted(set(fields) & set(others))
    counts = {name: list(order).count(name) for name in order}
    twice = sorted(name for name, n in counts.items() if n > 1)
    unknown = sorted(name for name in counts if name not in fields and name not in others)
    missing = [name for name in [*fields, *others] if name not in counts]
    problems = [
        f"{label}: {', '.join(names)}"
        for label, names in (("declared both as a field and in others", both),
                             ("named more than once", twice),
                             ("neither a field nor in others", unknown),
                             ("missing from order", missing))
        if names
    ]
    if problems:
        raise ValueError(
            f"The help order given for {cls.__name__} does not name each option once ("
            + "; ".join(problems) + ")."
        )

    decorators = []
    for name in order:
        if name in others:
            decorators.append(others[name])
            continue
        field = fields[name]
        spec = _spec(field)
        decorators.append(click.option(
            name, *spec["flags"], default=field.default, type=spec["type"],
            multiple=spec["multiple"], is_flag=spec["is_flag"], help=spec["help"],
        ))

    def apply(function: F) -> F:
        # click lists options in the order their decorators are written, top
        # first, so they are applied bottom first.
        for decorator in reversed(decorators):
            function = decorator(function)
        return function

    return apply


def explicit_values(ctx: click.Context, cls: type[Options]) -> dict:
    """The fields of ``cls`` the user typed on the command line, with their values."""
    return {
        f.name: ctx.params[f.name]
        for f in dataclasses.fields(cls)
        if ctx.get_parameter_source(f.name) is ParameterSource.COMMANDLINE
    }


def project_file_option(help: str):
    """``--project-file``: a project's ``moseq2-project.yaml``, by default the one in the working folder."""
    return click.option("--project-file", type=click.Path(dir_okay=False), default=None, help=help)


#: Where ``command_project`` keeps the project it resolved, in the command's ``ctx.meta``.
_PROJECT = "moseq2_common.project"


def _command_name(ctx: click.Context) -> str:
    """The command as a person types it: ``moseq2-viz make-df``, named by the program it belongs to, or
    ``moseq2 standalone copy-slice`` under the ``moseq2`` command (``moseq2_app.cli``)."""
    root = ctx.find_root().command if ctx.parent is not None else ctx.command
    callback = root.callback or ctx.command.callback
    package = callback.__module__.split(".")[0] if callback else ""
    if package == "moseq2_app":
        names, context = [], ctx
        while context.parent is not None:
            names.append(context.info_name)
            context = context.parent
        return " ".join(["moseq2", *reversed(names)])
    return f"{package.replace('_', '-')} {ctx.info_name}".strip()


class DescribedArgument(click.Argument):
    """A required argument that, when left out, says what it is and where it usually is (``missing``)."""

    def __init__(self, *args, missing: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.missing = missing

    def process_value(self, ctx: click.Context, value: Any) -> Any:
        try:
            return super().process_value(ctx, value)
        except click.MissingParameter:
            raise click.UsageError(
                f"`{_command_name(ctx)}` needs {(self.metavar or self.name).upper()}, {self.missing}", ctx=ctx
            ) from None


def described_argument(name: str, *, missing: str, **kwargs) -> Callable[[F], F]:
    """A required ``click.argument`` whose absence is explained by ``missing``, a sentence that completes
    "`moseq2 standalone fit-model` needs SCORES, ": what the argument is and where it usually is in a project.
    """
    return click.argument(name, cls=DescribedArgument, missing=missing, **kwargs)


@dataclasses.dataclass(frozen=True)
class ProjectDefault:
    """What a ``project_argument`` left out is in a project.

    ``what`` names it in messages and help ("the project's PC scores"); ``find(project, params)`` returns its
    path, or None when the project holds none yet (``params`` are the command's other values, such as the
    model an applied model is named after); ``make`` is the sentence saying how to make it.
    """

    what: str
    find: Callable[[Any, Mapping], Any]
    make: str = ""


def _recorded_pca(output: str):
    def find(project, params):
        from moseq2_common.bookkeeping import load, resolve_path

        stored = load(project).pca.get(output)
        return resolve_path(project, stored) if stored else None
    return find


def _current_model(project, params):
    from moseq2_common.bookkeeping import load, resolve_path

    stored = load(project).models.get("current")
    return resolve_path(project, stored) if stored else None


#: The PC scores, changepoints and current model the project's ``moseq2-project.yaml`` names, and its folder.
PROJECT_SCORES = ProjectDefault(
    "the project's PC scores", _recorded_pca("scores"),
    "Compute them with `moseq2 scores-and-changepoints` in the project folder (or the notebook's Scores and "
    "changepoints step).")
PROJECT_CHANGEPOINTS = ProjectDefault(
    "the project's changepoints", _recorded_pca("changepoints"),
    "Compute them with `moseq2 scores-and-changepoints` in the project folder (or the notebook's Scores and "
    "changepoints step).")
PROJECT_MODEL = ProjectDefault(
    "the project's current model", _current_model,
    "Fit one with `moseq2 fit-model` in the project folder (or the notebook's Fit model step).")
PROJECT_FOLDER = ProjectDefault("the project folder", lambda project, params: Path(project.folder))


def in_project(*parts: str, make: str = "") -> ProjectDefault:
    """A path in the project folder, such as ``models/model.p``."""
    return ProjectDefault(f"{'/'.join(parts)} in the project folder",
                          lambda project, params: Path(project.folder, *parts), make)


#: click's marker for a value not given, in the versions that have one.
_UNSET = getattr(getattr(click, "_utils", None), "UNSET", None)


def _left_out(value) -> bool:
    return value is None or (_UNSET is not None and value is _UNSET)


class ProjectArgument(DescribedArgument):
    """A command-line argument that may be left out in a project, where it is ``project_default``.

    Parsing only collects the values typed; ``fill_project_arguments`` settles which argument each is, fills
    the ones left out from the project, and converts them all, when the command runs. An argument with no
    ``project_default`` is required, and is given before any left out after it: in a usage line
    ``[INPUT_FILE] COUNT``, one value is ``COUNT``.
    """

    def __init__(self, *args, missing: str, project_default: ProjectDefault | None = None, **kwargs):
        # required (shown without brackets in the usage line) only when it has no project default
        super().__init__(*args, missing=missing, required=project_default is None, **kwargs)
        self.project_default = project_default

    def process_value(self, ctx: click.Context, value: Any) -> Any:
        # the value as typed: fill_project_arguments settles its place, checks it is there and converts it
        return None if _left_out(value) else value

    @property
    def shown_name(self) -> str:
        return (self.metavar or self.name).upper()

    def missing_message(self, ctx: click.Context) -> str:
        message = f"`{_command_name(ctx)}` needs {self.shown_name}, {self.missing}"
        if self.project_default is not None:
            message += (f" It can be left out when run from a project folder, to use "
                        f"{self.project_default.what}.")
        return message


def project_argument(name: str, *, missing: str, default: ProjectDefault | None = None,
                     **kwargs) -> Callable[[F], F]:
    """A ``described_argument`` that, left out in a project, is ``default`` (``ProjectDefault``).

    Outside a project it is required, and its message says it can be left out when run from a project folder.
    The command must be a ``ProjectCommand``, which fills it when it runs. Every positional argument of a
    command that has one is a ``project_argument`` (with no ``default`` when it has none).
    """
    return click.argument(name, cls=ProjectArgument, missing=missing, project_default=default, **kwargs)


def _project_arguments(command: click.Command) -> list[ProjectArgument]:
    return [param for param in command.params if isinstance(param, ProjectArgument)]


def fill_project_arguments(ctx: click.Context) -> None:
    """Settle the values typed for a command's ``project_argument``s, fill the ones left out from its project,
    and convert them.

    The values typed go, in order, to the arguments with no project default and to as many of the others,
    leftmost first, as the values allow. A required argument with no value stops the command
    (``ProjectArgument.missing_message``), and so does one left out outside a project, or in a project that
    does not hold its file yet, or holds it at a path that does not exist.
    """
    arguments = _project_arguments(ctx.command)
    if not arguments:
        return
    typed = [ctx.params.get(argument.name) for argument in arguments]
    typed = [value for value in typed if not _left_out(value)]
    required = [argument for argument in arguments if argument.project_default is None]
    filled = max(0, len(typed) - len(required))
    given = []
    for argument in arguments:
        if argument.project_default is None:
            given.append(argument)
        elif filled:
            given.append(argument)
            filled -= 1
    values = dict(zip((argument.name for argument in given), typed))
    for argument in arguments:  # the first one missing, in order, before any default is worked out
        if argument.name not in values and (argument.project_default is None or command_project(ctx) is None):
            raise click.UsageError(argument.missing_message(ctx), ctx=ctx)
    converted = {}
    for argument in arguments:
        if argument.name in values:
            converted[argument.name] = argument.type_cast_value(ctx, values[argument.name])
    for argument in arguments:
        if argument.name not in values:
            converted[argument.name] = _from_project(ctx, argument, {**ctx.params, **converted})
    ctx.params.update(converted)


def _from_project(ctx: click.Context, argument: ProjectArgument, params: Mapping) -> Any:
    """``argument``'s value when left out: its project default, converted; the command stops when there is
    none to use."""
    from moseq2_common.bookkeeping import BOOKKEEPING_NAME

    project = command_project(ctx)
    if project is None:
        raise click.UsageError(argument.missing_message(ctx), ctx=ctx)
    default = argument.project_default
    name = argument.shown_name
    path = default.find(project, params)
    make = f"{default.make} " if default.make else ""
    if path is None:
        raise click.ClickException(
            f"`{_command_name(ctx)}` was run without {name}, so it uses {default.what}, and "
            f"{Path(project.folder) / BOOKKEEPING_NAME} names none yet. {make}Or give {name} on the command line."
        )
    try:
        return argument.type_cast_value(ctx, str(path))
    except click.BadParameter:
        raise click.ClickException(
            f"`{_command_name(ctx)}` was run without {name}, so it uses {default.what}, {path}, which does not "
            f"exist. {make}Or give {name} on the command line."
        ) from None


def project_defaults_help(command: click.Command) -> str | None:
    """The help paragraph naming what each of ``command``'s arguments is when left out in a project."""
    defaults = [f"{argument.shown_name} ({argument.project_default.what})"
                for argument in _project_arguments(command) if argument.project_default is not None]
    if not defaults:
        return None
    return f"In a project these can be left out: {', '.join(defaults)}."


EXCLUDE_HELP = ("A session to leave out of this run, named by its recording's path in the project, as "
                "moseq2-project.yaml lists it (for example cohort1/mouse_1/depth.avi); repeat it for each "
                "session. The sessions given replace config.yaml's exclude for this run (default: config.yaml's "
                "exclude)")
NO_EXCLUDE_HELP = "Leave no session out of this run, whatever config.yaml's exclude lists"


def exclude_options() -> dict[str, Callable[[F], F]]:
    """``--exclude KEY`` (repeatable) and ``--no-exclude``, for ``click_options``' ``others``; ``typed_exclude``
    reads them."""
    return {
        "exclude": click.option("--exclude", multiple=True, metavar="KEY", show_default=False, help=EXCLUDE_HELP),
        "no_exclude": click.option("--no-exclude", is_flag=True, default=False, show_default=False,
                                   help=NO_EXCLUDE_HELP),
    }


def typed_exclude(ctx: click.Context) -> list[str] | None:
    """The sessions to leave out typed for this run: ``--exclude``'s keys, ``[]`` for ``--no-exclude``, or None
    (``config.yaml``'s ``exclude``) when neither was typed. Typing both stops the command."""
    keys = list(ctx.params.get("exclude") or ())
    if ctx.params.get("no_exclude"):
        if keys:
            raise click.UsageError(with_list(
                f"Both --no-exclude and --exclude ({in_sentence(keys, below='for the {n} sessions listed below')}) "
                "were given. --exclude names the sessions to leave out of this run, and --no-exclude leaves none "
                "out: pick one.", keys), ctx=ctx)
        return []
    return keys or None


def command_project(ctx: click.Context, *, required: bool = False):
    """The one project a command runs on, or None outside a project.

    ``--project-file``'s folder, else the project ``--config-file`` belongs to
    (``find_project``: the file's folder, or the project a job settings file
    names), else the working folder when it holds a ``config.yaml``. The project
    gives the command its settings (``command_settings``), its sessions, the
    bookkeeping file it records in, and the default place of its outputs
    (``output_folder``). It is resolved once per command.

    A ``--project-file`` that does not exist stops the command. With
    ``required``, so does finding no project, naming the folder it looked in and
    both ways out (the project folder, ``--project-file``), and a project
    without a ``moseq2-project.yaml`` to read, saying to aggregate its sessions.
    """
    from moseq2_common.bookkeeping import BOOKKEEPING_NAME
    from moseq2_common.project import Project, find_project

    if _PROJECT not in ctx.meta:
        project_file = ctx.params.get("project_file")
        if project_file:
            if not Path(project_file).is_file():
                raise click.ClickException(
                    f"`{_command_name(ctx)}` needs a project's {BOOKKEEPING_NAME}, and {project_file}, given with "
                    "--project-file, does not exist. Check the path, or run the command from the project folder "
                    "without --project-file."
                )
            ctx.meta[_PROJECT] = Project.at(Path(project_file).absolute().parent)
        else:
            ctx.meta[_PROJECT] = find_project(ctx.params.get("config_file"))
    project = ctx.meta[_PROJECT]
    if required and project is None:
        raise click.ClickException(
            f"`{_command_name(ctx)}` works on the sessions a project's {BOOKKEEPING_NAME} lists, and found no "
            f"project: there is no config.yaml in {Path.cwd()}, and no --project-file was given. Run it from the "
            f"project folder, or name the project with `--project-file /path/to/project/{BOOKKEEPING_NAME}`."
        )
    if required and not Path(project.bookkeeping_file).is_file():
        raise click.ClickException(
            f"`{_command_name(ctx)}` works on the sessions a project's {BOOKKEEPING_NAME} lists, and there is no "
            f"{BOOKKEEPING_NAME} in {project.folder} yet, so the project has no sessions. Run "
            f"`moseq2 extract` in {project.folder} (or the notebook's Extract step) to list "
            "its extractions. If the project is another folder, run the command from there, or name it with "
            f"`--project-file /path/to/project/{BOOKKEEPING_NAME}`."
        )
    return project


def output_folder(ctx: click.Context) -> Path:
    """Where a command's outputs go when no path is given: its project's folder, else the folder it runs in."""
    project = command_project(ctx)
    return Path(project.folder) if project is not None else Path.cwd()


class ProjectCommand(click.Command):
    """A command that stops on a project made by MoSeq2 1.5.0 or earlier before it runs.

    Its options are parsed first, so ``--help`` answers anywhere. The folders
    checked are the working folder, the folder of a ``--project-file`` given,
    and the project ``--config-file`` (or the ``config-file`` argument) belongs
    to (``find_project``). Its ``project_argument``s are then settled and filled
    from the project (``fill_project_arguments``), and its help names what each is
    when left out. A step's input check (``moseq2_common.records.StepInputError``)
    prints as a message, not a traceback.
    """

    def format_help_text(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        super().format_help_text(ctx, formatter)
        defaults = project_defaults_help(self)
        if defaults:
            formatter.write_paragraph()
            with formatter.indentation():
                formatter.write_text(defaults)

    def invoke(self, ctx: click.Context) -> Any:
        from moseq2_common.project import OldProjectError, check_not_old, find_project

        folders = [Path.cwd()]
        if ctx.params.get("project_file"):
            folders.append(Path(ctx.params["project_file"]).absolute().parent)
        if ctx.params.get("config_file"):
            project = find_project(ctx.params["config_file"])
            folders.append(project.folder if project is not None
                           else Path(ctx.params["config_file"]).absolute().parent)
        try:
            for folder in folders:
                check_not_old(folder)
        except OldProjectError as error:
            raise click.ClickException(str(error)) from None
        from moseq2_common.records import StepInputError

        try:
            fill_project_arguments(ctx)
            return super().invoke(ctx)
        except StepInputError as error:  # a step's input check: a message, not a traceback
            raise click.ClickException(str(error)) from None


class ProjectGroup(click.Group):
    """A command-line program whose commands are ``ProjectCommand``s."""

    command_class = ProjectCommand


# ---------------------------------------------------------------- the GUI and saving


def _control(cls: type[Options], name: str) -> tuple[dataclasses.Field, Control]:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    if name not in fields:
        raise TypeError(f"{cls.__name__} has no option {name!r}. Its options are: {', '.join(fields)}.")
    control = _spec(fields[name])["control"]
    if control is None:
        raise TypeError(f"{cls.__name__}.{name} declares no GUI control (option(..., control=Control(...))).")
    return fields[name], control


def setting_named(cls: type[Options], name: str) -> str:
    """How a message names ``cls``'s setting ``name``: the label of the control a step's page shows it with, its
    ``config.yaml`` key after it ("Fitting rounds (`model.num_iter`)"), or the key alone for a setting no page
    shows ("`model.nlags`"). ``camera_type`` is keyed at the top level, where ``config.yaml`` holds it."""
    key = name if not cls.SECTION or name == "camera_type" else f"{cls.SECTION}.{name}"
    fields = {f.name: f for f in dataclasses.fields(cls)}
    control = _spec(fields[name])["control"] if name in fields and _KEY in fields[name].metadata else None
    # the label-then-key form is Claude's draft, for John
    return f"{control.label} (`{key}`)" if control is not None else f"`{key}`"


def _hours_label(value) -> str:
    return "1 hour" if value == 1 else f"{value:g} hours"


def gui_fields(cls: type[Options], names: Sequence[str], values: Mapping | None = None) -> list[dict]:
    """The GUI's description of the settings ``names`` of ``cls``, in that order, for ``kit.js``.

    Each is ``{"key", "type", "label", "help"}`` and whichever of ``min``, ``max``, ``step``, ``unit``,
    ``slider``, ``choices`` (``{"value", "label"}`` each), ``placeholder``, ``link`` and ``show_if``
    (``{"key", "value"}``) its ``Control`` sets. ``values`` (as ``to_gui`` gives them) adds a choice for a
    value a choice control does not list, so the control can show it.
    """
    out = []
    for name in names:
        field, control = _control(cls, name)
        entry = {"key": name, "type": control.kind, "label": control.label,
                 "help": control.help or _spec(field)["help"]}
        for key, value in (("min", control.minimum), ("max", control.maximum), ("step", control.step)):
            if value is not None:
                entry[key] = value
        for key, value in (("unit", control.unit), ("placeholder", control.placeholder), ("link", control.link)):
            if value:
                entry[key] = value
        if control.slider:
            entry["slider"] = True
        if control.show_if is not None:
            entry["show_if"] = {"key": control.show_if[0], "value": control.show_if[1]}
        if control.kind in ("choice", "segmented"):
            choices = [{"value": value, "label": label} for value, label in control.choices]
            current = (values or {}).get(name)
            if current is not None and all(choice["value"] != current for choice in choices):
                label = _hours_label(current) if control.shown_as == "hours" else str(current)
                choices.append({"value": current, "label": label})
            entry["choices"] = choices
        out.append(entry)
    return out


def _to_gui(value, shown_as: str):
    if value is None or not shown_as:
        return list(value) if isinstance(value, tuple) else value
    if shown_as == "gigabytes":
        from moseq2_common.computing import gigabytes

        number = gigabytes(value)
        return int(number) if float(number).is_integer() else number
    if shown_as == "hours":
        from moseq2_common.computing import hours

        number = hours(value)
        if number is None:
            return value
        return int(number) if float(number).is_integer() else number
    if shown_as == "percent":
        return value * 100
    if shown_as == "square":
        return value[0] if isinstance(value, (list, tuple)) else value
    raise ValueError(f"No conversion for shown_as={shown_as!r}.")


def _from_gui(value, shown_as: str):
    if value is None or not shown_as:
        return value
    if shown_as == "gigabytes":
        return f"{value:g}GB"
    if shown_as == "hours":
        if isinstance(value, str):
            return value
        whole = int(round(float(value) * 3600))
        return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"
    if shown_as == "percent":
        return value / 100
    if shown_as == "square":
        return (int(value), int(value))
    raise ValueError(f"No conversion for shown_as={shown_as!r}.")


def to_gui(opts: Options, names: Sequence[str]) -> dict:
    """The values of the settings ``names`` of ``opts`` as their GUI controls show them (``Control.shown_as``)."""
    out = {}
    for name in names:
        _, control = _control(type(opts), name)
        out[name] = _to_gui(getattr(opts, name), control.shown_as)
    return out


def _chosen(value, control: Control):
    """The value a ``choice`` or ``segmented`` control sent, as the choice it names holds it.

    A dropdown sends its choice as text (``"2"`` for 2 hours), so a text value is matched back to the declared
    choice it spells, which keeps its own type (``2``). A text no declared choice spells is one the GUI offers
    besides them (the saved value ``gui_fields`` adds, or a step's own list); a control shown in hours reads
    it as that many hours when it is a number. Any other value is kept as sent.
    """
    if not isinstance(value, str):
        return value
    declared = [choice for choice, _ in control.choices]
    if value in declared:
        return value
    for choice in declared:
        if str(choice) == value:
            return choice
    if control.shown_as == "hours":
        try:
            number = float(value)
        except ValueError:
            return value
        if math.isfinite(number):
            return int(number) if number.is_integer() else number
    return value


def from_gui(cls: type[Options], values: Mapping) -> dict:
    """The settings of ``cls`` among ``values`` (as the GUI sends them), converted back to their own form;
    keys ``cls`` does not declare are left out. A choice control's value is first matched back to the choice
    it names (``_chosen``), so a dropdown's ``"2"`` for 2 hours is saved as 2 hours, not as SLURM's 2 minutes."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    out = {}
    for name, value in values.items():
        if name not in fields:
            continue
        control = _spec(fields[name])["control"]
        if control is not None and control.kind in ("choice", "segmented"):
            value = _chosen(value, control)
        value = _from_gui(value, control.shown_as if control is not None else "")
        if _is_tuple_valued(_spec(fields[name])) and value is not None:
            value = _as_tuple(value)
        out[name] = value
    return out


def _yaml_value(value):
    if isinstance(value, tuple):
        return [_yaml_value(v) for v in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def save_settings(project, cls: type[Options], values: Mapping) -> None:
    """Write ``values``, settings of ``cls``, into ``project``'s ``config.yaml``; the rest of the file is kept.

    They go into the class's section: a computing class's into ``computing.<STEP>``, a class whose
    ``SECTION`` is ``""`` and ``camera_type`` at the top level. One-run switches (``setting=False``) are
    never saved; a name ``cls`` does not declare raises ``TypeError``. The file is written through a
    temporary name renamed into place.
    """
    declared = {f.name for f in dataclasses.fields(cls)}
    undeclared = sorted(set(values) - declared)
    if undeclared:
        raise unknown_names(cls.__name__, undeclared)
    saved = {name: _yaml_value(value) for name, value in values.items() if name in setting_fields(cls)}
    if not saved:
        return
    data = read_config(project.config_file)
    if cls.SECTION == "":
        data.update(saved)
    elif cls.SECTION == "computing":
        computing = data.get("computing")
        computing = dict(computing) if isinstance(computing, Mapping) else {}
        block = computing.get(cls.STEP)
        computing[cls.STEP] = {**(dict(block) if isinstance(block, Mapping) else {}), **saved}
        data["computing"] = computing
    else:
        if "camera_type" in saved:
            data["camera_type"] = saved.pop("camera_type")
        section = data.get(cls.SECTION)
        data[cls.SECTION] = {**(dict(section) if isinstance(section, Mapping) else {}), **saved}
    path = Path(project.config_file)
    temporary = path.with_name(f".{path.name}.tmp")
    write_config(data, str(temporary))
    os.replace(temporary, path)
