"""A choice picked in a step's GUI is saved as the value the choice declares.

A setting declared with a ``choice`` control (``moseq2_common.options.Control``)
shows in a step's GUI as a dropdown, which sends the choice picked back to the
kernel as text: "2" for Extract's Time per job of 2 hours. ``from_gui`` matches
that text back to the declared choice it spells, so the setting is saved as
that choice's own value (2 hours, written ``2:00:00``) rather than as the text,
which SLURM reads as 2 minutes. A choice the GUI offers besides the declared
ones (the saved value ``gui_fields`` adds, or Fit model's own times) is read
as that many hours when its control is shown in hours.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest

from moseq2_common.options import Options, _spec, from_gui, gui_fields, to_gui

#: The modules that declare the packages' settings.
MODULES = ("moseq2_common.computing", "moseq2_common.frames", "moseq2_common.slurm", "moseq2_extract.options",
           "moseq2_pca.options", "moseq2_model.options", "moseq2_viz.options")
PACKAGES = {name.split(".")[0] for name in MODULES}


def _classes(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _classes(sub)


def _declared_choices() -> list[tuple[type[Options], str, object]]:
    """Each declared choice of each choice setting the packages declare (a ``choice`` or ``segmented``
    control), once, with the first class that declares the setting."""
    for module in MODULES:
        importlib.import_module(module)
    seen, found = set(), []
    for cls in _classes(Options):
        if cls.__module__.split(".")[0] not in PACKAGES:
            continue
        for field in dataclasses.fields(cls):
            control = _spec(field)["control"]
            if control is not None and control.kind in ("choice", "segmented") and id(field) not in seen:
                seen.add(id(field))
                found.extend((cls, field.name, value) for value, _ in control.choices)
    return found


DECLARED_CHOICES = _declared_choices()


@pytest.mark.parametrize("cls, name, value", DECLARED_CHOICES,
                         ids=[f"{cls.__name__}.{name}={value!r}" for cls, name, value in DECLARED_CHOICES])
def test_a_choice_sent_as_text_is_saved_as_its_declared_value(cls, name, value):
    """For every declared choice of every choice setting: the text a dropdown sends for it saves what the
    declared value saves."""
    assert from_gui(cls, {name: str(value)}) == from_gui(cls, {name: value})


def test_the_choice_settings_whose_values_are_not_text():
    """The choice settings with a declared value that is not text, which a dropdown's text would otherwise
    save wrongly, by the class that declares them."""
    assert {f"{cls.__name__}.{name}" for cls, name, value in DECLARED_CHOICES if not isinstance(value, str)} >= {
        "ExtractComputing.wall_time",
    }


@pytest.mark.parametrize("sent, saved", [("2", "2:00:00"), ("4", "4:00:00"), ("12", "12:00:00"),
                                         ("auto", "auto"), (2, "2:00:00")],
                         ids=["'2'", "'4'", "'12'", "'auto'", "2"])
def test_extracts_time_per_job_is_saved_in_hours(sent, saved):
    """Extract's Time per job: "2 hours" picked in the dropdown (sent as "2") is saved as 2:00:00, not as
    SLURM's 2 minutes; "From each recording's length" stays auto."""
    from moseq2_extract.options import ExtractComputing

    assert from_gui(ExtractComputing, {"wall_time": sent}) == {"wall_time": saved}


@pytest.mark.parametrize("in_config, shown, saved", [("3:00:00", 3, "3:00:00"), ("90", 1.5, "1:30:00")])
def test_a_saved_time_the_choices_lack_is_saved_in_hours_when_picked_again(in_config, shown, saved):
    """A time per job in config.yaml that Extract's choices do not list is added to them (``gui_fields``), in
    hours; picked again in the dropdown (sent as text), it is saved as that many hours."""
    from moseq2_extract.options import ExtractComputing

    values = to_gui(ExtractComputing.resolve({"wall_time": in_config}), ["wall_time"])
    (field,) = gui_fields(ExtractComputing, ["wall_time"], values)

    assert field["choices"][-1]["value"] == shown
    assert from_gui(ExtractComputing, {"wall_time": str(shown)}) == {"wall_time": saved}


@pytest.mark.parametrize("sent, saved", [("2", "2:00:00"), ("6", "6:00:00"), ("48", "48:00:00"),
                                         ("auto", "auto")])
def test_fit_models_times_are_saved_in_hours(sent, saved):
    """Fit model's Time per job lists its own times, which ``FitComputing`` does not declare; each, sent as
    text, is saved as that many hours."""
    from moseq2_model.options import FitComputing

    assert from_gui(FitComputing, {"wall_time": sent}) == {"wall_time": saved}


def test_text_that_is_not_a_choice_is_kept_as_sent():
    """Only a choice control's value is matched: a text box's "12" (a partition's name) stays "12", and a
    choice text that names no number of hours stays as sent."""
    from moseq2_extract.options import ExtractComputing, ProjectOptions

    assert from_gui(ExtractComputing, {"partition": "12", "wall_time": "soon"}) == \
        {"partition": "12", "wall_time": "soon"}
    assert from_gui(ProjectOptions, {"camera_type": "realsense", "animals": "fiber"}) == \
        {"camera_type": "realsense", "animals": "fiber"}
