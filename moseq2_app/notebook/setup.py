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
from moseq2_common.errors import INLINE_UP_TO, in_sentence, with_list
from moseq2_common.options import from_gui, gui_fields, to_gui

__all__ = ["SetupWidget", "setup"]

#: The settings Setup shows, in order.
SETTINGS = ("camera_type", "animals", "exclude")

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
        each = [f"{CAMERA_NAMES.get(c, c)} in {n}" for c, n in counts.items()]
        if len(each) > INLINE_UP_TO:
            return None, with_list(f"Detected: the {len(each)} cameras listed below.",
                                   [f"{camera} recordings" for camera in each]), ""
        return None, f"Detected: {in_sentence(each)} recordings.", ""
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
        self.sections = [{"title": "Project settings", "fields": [fields[name] for name in SETTINGS]}]
        self.saved = saved
        self.project_exists = exists

    # ---- what the page asks
    def _on_save(self, content: Mapping) -> None:
        """Save the page's settings that differ from the saved ones (the whole list of recordings left out, when it
        changed), starting the project when the folder has none; then every GUI open on the project reads it
        again."""
        from moseq2_app.notebook import _state
        from moseq2_extract import project as extraction
        from moseq2_extract.options import ProjectOptions

        draft = dict(content.get("draft") or {})
        changed = {key: value for key, value in draft.items() if key in SETTINGS and self.saved.get(key) != value}
        if "exclude" in changed:
            changed["exclude"] = [*changed["exclude"], *self._unlisted]
        self.problem = {}
        extraction.set_up(self.project.folder, settings=from_gui(ProjectOptions, changed))
        self.saved_at = time_of_day(datetime.now(), at=True)
        _state.changed(self.project)

    def _on_recheck(self, _content: Mapping) -> None:
        self.checks = self._checks()


def setup() -> SetupWidget:
    """Open the Setup step: the installation checks, then the project's own settings."""
    return SetupWidget()
