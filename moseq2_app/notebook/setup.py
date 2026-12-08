"""Step 1, Setup, as a GUI: the installation checks, then the project's own settings.

``setup()`` opens it on the notebook's folder, which need not be a project yet:
Setup is the step that makes it one. "Installation checks" shows
``moseq2_app.checks.installation_checks``, every check a tile and every problem
its explanation and fix. "Project settings" shows the camera, the animals and
the recordings included, each recording with its camera and length
(``moseq2_extract.project.recordings_info``; under a minute, in seconds). The
Animals hint says which head/tail detection extraction will use
(``moseq2_extract.project.head_tail_line``): the one for the animals chosen, the
project's trained classifier in their place, or, for implant animals on an Azure
camera, that there is no version for that camera; the page keeps it up to date
as the camera and animals are changed.

"Syllables from" says where the project's syllables come from: "Learn them from
these recordings", or "A model fitted before", which shows that model's path and
its PCA's (``trained_model``, ``trained_pca``; ``moseq2_common.trained``). Its
PCA's box shows, while empty, where the PCA is found beside the model; a saved
path with no file there is noted under its box.

Save sends the page's settings; those that differ from the saved ones go to
``moseq2_extract.project.set_up``, which also writes ``config.yaml`` when the
folder has none, as ``moseq2 setup`` does. Every GUI open on the project then
reads it again (``_state.changed``), so a recording left out here leaves an open
Extract step's plan at once. Opening the GUI writes nothing.

The settings are declared once, with their controls, in
``moseq2_extract.options.ProjectOptions``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import StepWidget, session_labels, static_text
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError
from moseq2_common.options import from_gui, gui_fields, to_gui
from moseq2_common.trained import TRAINED_MODEL, TRAINED_PCA, normalized, trained

__all__ = ["SetupWidget", "setup"]

#: The settings Setup shows, in order; "Syllables from" (``SYLLABLES_FROM``) shows before the last two.
SETTINGS = ("camera_type", "animals", "exclude", TRAINED_MODEL, TRAINED_PCA)
#: The paths of a model fitted before, which the page shows only while "Syllables from" names one.
TRAINED = (TRAINED_MODEL, TRAINED_PCA)

#: "Syllables from": a choice the page shows, saved as whether ``trained_model`` names a model (W52).
SYLLABLES_FROM = "syllables_from"
LEARN, FITTED_BEFORE = "learn", "trained"
SYLLABLES_FIELD = {
    "key": SYLLABLES_FROM, "type": "choice", "label": "Syllables from",
    "help": "Where the syllables your recordings are labelled with come from.",
    "choices": [{"value": LEARN, "label": "Learn them from these recordings"},
                {"value": FITTED_BEFORE, "label": "A model fitted before"}],
    "trained_hint": "Your recordings get that model's syllables, so they can be compared with the recordings it was "
                    "fitted to. Its PCA is found beside the model unless it was moved.",
}
#: The note under a path Setup names where there is no file, and under an empty Model (Claude's drafts).
NO_FILE = "There's no file at {path}."
NO_MODEL = ("Syllables from says A model fitted before, and Model is empty, so there is no model to label the "
            "recordings with.")
NO_MODEL_FIX = ("type the path of the model.p in the models folder of the project the model was fitted in, or set "
                "Syllables from back to Learn them from these recordings.")

#: What each camera a recording shows is called.
CAMERA_NAMES = {"kinect": "Kinect v2", "azure": "Azure Kinect or Orbbec Femto", "realsense": "RealSense"}

#: The note under "Other" animals (design record).
OTHER_NOTE = "Defaulting to Adult C57 Mice head/tail detection."


def _meta(info) -> str:
    """A recording's camera and length, as its row shows them: "Kinect v2, 12 min", or in seconds when it is under
    a minute ("Kinect v2, 40 s")."""
    parts = []
    if info.camera:
        parts.append(CAMERA_NAMES.get(info.camera, info.camera))
    if info.minutes is not None:
        seconds = round(info.minutes * 60)
        parts.append(f"{seconds} s" if seconds < 60 else f"{info.minutes:.0f} min")
    return ", ".join(parts)


def _detected(cameras: list) -> tuple[str | None, str, str]:
    """The camera the recordings show when they agree (None otherwise), the Camera hint saying what detection
    found, and the note on a camera chosen that detection did not find."""
    found = [camera for camera in cameras if camera]
    if not found:
        return None, "", ""
    counts = {camera: found.count(camera) for camera in dict.fromkeys(found)}
    if len(counts) > 1:
        return None, "Detected: " + ", ".join(f"{CAMERA_NAMES.get(c, c)} in {n}" for c, n in counts.items()) + \
            " recordings.", ""
    (camera,) = counts
    name = CAMERA_NAMES.get(camera, camera)
    where = "in its one recording" if len(found) == 1 else f"in all {len(found)} recordings"
    return camera, f"Detected: {name}, {where}.", f"Detection found {name} {where}."


class SetupWidget(StepWidget):
    """The Setup step's GUI (module docstring)."""

    STEP = "setup"
    PHASE = "extraction"

    checks = traitlets.List().tag(sync=True)
    sections = traitlets.List().tag(sync=True)
    saved = traitlets.Dict().tag(sync=True)
    saved_at = traitlets.Unicode("").tag(sync=True)
    #: Whether the folder holds a project (a ``config.yaml``) yet.
    project_exists = traitlets.Bool(False).tag(sync=True)
    _esm = static_text("kit.js", "setup.js")

    def __init__(self, project=None):
        #: Recordings ``exclude`` lists that are not found in the folder: kept when the page saves its list.
        self._unlisted: list = []
        super().__init__(project)
        self.checks = self._checks()
        self.refresh()

    def has_project(self) -> bool:
        """Setup opens in any folder, a project or not yet: its Save makes the folder one."""
        return True

    @staticmethod
    def _checks() -> list:
        from moseq2_app.checks import installation_checks

        return [dataclasses.asdict(check) for check in installation_checks()]

    # ---- reading the project
    def _read(self) -> None:
        from moseq2_common.options import read_settings
        from moseq2_extract import project as extraction
        from moseq2_extract.options import ANIMALS, ProjectOptions

        exists = Path(self.project.config_file).is_file()
        opts = ProjectOptions.resolve(read_settings(self.project.config_file, ProjectOptions, stage_classes=())
                                      if exists else {})
        recordings = extraction.recordings_info(self.project)
        keys = [info.key for info in recordings]
        saved = to_gui(opts, SETTINGS)
        for key in TRAINED:
            saved[key] = saved[key] or ""
        saved[SYLLABLES_FROM] = FITTED_BEFORE if saved[TRAINED_MODEL] else LEARN
        self._unlisted = [key for key in saved["exclude"] if key not in keys]
        saved["exclude"] = [key for key in saved["exclude"] if key in keys]

        fields = {field["key"]: field for field in gui_fields(ProjectOptions, SETTINGS, saved)}
        detected, camera_hint, camera_note = _detected([info.camera for info in recordings])
        camera = fields["camera_type"]
        if camera_hint:
            camera["hint"] = camera_hint
        if detected:
            for choice in camera["choices"]:
                if choice["value"] not in ("auto", detected):
                    choice["warning"] = camera_note
        animals = fields["animals"]
        detection = extraction.head_tail_detection(self.project)
        animals.update(
            hint=extraction.head_tail_line(self.project),
            hints={value: extraction.detection_line(value) for value, _ in ANIMALS},
            fixed_hint={"trained": extraction.TRAINED_LINE, "setting": extraction.SETTING_LINE}.get(detection.source,
                                                                                                    ""),
            azure_note=extraction.AZURE_NOTE, implants=list(extraction.IMPLANTS),
            detected_camera=extraction.project_camera(self.project.folder) if recordings else None)
        for choice in animals["choices"]:
            if choice["value"] == "other":
                choice["warning"] = OTHER_NOTE
        labels = session_labels(keys)
        fields["exclude"]["items"] = [{"id": info.key, "label": labels[info.key], "meta": _meta(info)}
                                      for info in recordings]
        named = trained(self.project) if exists else None
        if named is not None:
            for key, path in ((TRAINED_MODEL, named.model), (TRAINED_PCA, named.pca)):
                if not Path(path).is_file():
                    fields[key].update(note=NO_FILE.format(path=path), note_warn=True)
        order = [fields[name] for name in SETTINGS if name not in TRAINED]
        self.sections = [{"title": "Project settings",
                          "fields": [*order, dict(SYLLABLES_FIELD), *[fields[name] for name in TRAINED]]}]
        self.saved = saved
        self.project_exists = exists

    # ---- what the page asks
    def _on_save(self, content: Mapping) -> None:
        """Save the page's settings that differ from the saved ones (the whole list of recordings left out, when it
        changed), starting the project when the folder has none; then every GUI open on the project reads it
        again. "Learn them from these recordings" clears the paths of a model fitted before; "A model fitted
        before" saves the paths that changed (``moseq2_common.trained.normalized``) and stops when Model is
        empty."""
        from moseq2_app.notebook import _state
        from moseq2_extract import project as extraction
        from moseq2_extract.options import ProjectOptions

        draft = dict(content.get("draft") or {})
        changed = {key: value for key, value in draft.items()
                   if key in SETTINGS and key not in TRAINED and self.saved.get(key) != value}
        if "exclude" in changed:
            changed["exclude"] = [*changed["exclude"], *self._unlisted]
        self.problem = {}
        settings = from_gui(ProjectOptions, changed)
        settings.update(self._trained_settings(draft))
        extraction.set_up(self.project.folder, settings=settings)
        self.saved_at = time_of_day(datetime.now(), at=True)
        _state.changed(self.project)

    def _trained_settings(self, draft: Mapping) -> dict:
        """The ``trained_model`` and ``trained_pca`` to save from the page's draft: both cleared when it says to learn
        the syllables and a model was named; when it names a model fitted before, the paths that changed, or the
        model's when "Syllables from" changed to it."""
        mode = draft.get(SYLLABLES_FROM, self.saved.get(SYLLABLES_FROM, LEARN))
        if mode != FITTED_BEFORE:
            return {key: None for key in TRAINED} if self.saved.get(TRAINED_MODEL) else {}
        model = str(draft.get(TRAINED_MODEL) or "").strip()
        if not model:
            raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
        values = {key: str(draft.get(key) or "").strip() for key in TRAINED if draft.get(key) != self.saved.get(key)}
        if self.saved.get(SYLLABLES_FROM) != FITTED_BEFORE:
            values[TRAINED_MODEL] = model
        return normalized(self.project, values)

    def _on_recheck(self, _content: Mapping) -> None:
        self.checks = self._checks()


def setup() -> SetupWidget:
    """Open the Setup step: the installation checks, then the project's own settings."""
    return SetupWidget()
