"""Step 1, Setup, as a GUI: the installation checks, then the project's own settings.

``setup()`` opens it on the notebook's folder, which need not be a project yet:
Setup is the step that makes it one. "Installation checks" shows
``moseq2_app.checks.installation_checks``, every check a tile and every problem
its explanation and fix. "Project settings" shows whether the animals wear a
cable or an implant, and the recordings included, each recording with its
camera and length (``moseq2_extract.project.recordings_info``; under a minute,
in seconds).

**Animals** is the person's to set: whether the animals wear a cable or an
implant. Setup reads no recording, so it opens at once; Extract measures the
recordings before it extracts them.

Save sends the page's settings; those that differ from the saved ones (all of
them, for a folder that is not a project yet) go to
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
from moseq2_common.options import from_gui, gui_fields, to_gui
from moseq2_extract.options import CAMERA_NAMES

__all__ = ["SetupWidget", "setup"]

#: The settings Setup shows, in order.
SETTINGS = ("tethered", "exclude")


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
    _esm = static_text("kit.js", "steps.js", "setup.js")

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
        from moseq2_extract.options import ProjectOptions

        exists = Path(self.project.config_file).is_file()
        opts = ProjectOptions.resolve(read_settings(self.project.config_file, ProjectOptions, stage_classes=())
                                      if exists else {})
        recordings = extraction.recordings_info(self.project)
        keys = [info.key for info in recordings]
        saved = to_gui(opts, SETTINGS)
        self._unlisted = [key for key in saved["exclude"] if key not in keys]
        saved["exclude"] = [key for key in saved["exclude"] if key in keys]

        fields = {field["key"]: field for field in gui_fields(ProjectOptions, SETTINGS, saved)}
        labels = session_labels(keys)
        fields["exclude"]["items"] = [{"id": info.key, "label": labels[info.key], "meta": _meta(info)}
                                      for info in recordings]
        self.sections = [{"title": "Project settings", "fields": [fields[name] for name in SETTINGS]}]
        self.saved = saved
        self.project_exists = exists

    # ---- what the page asks
    def _on_save(self, content: Mapping) -> None:
        """Save the page's settings that differ from the saved ones (the whole list of recordings left out, when it
        changed; every setting, when the folder is not a project yet, which starts it); then every GUI open on the
        project reads it again."""
        from moseq2_app.notebook import _state
        from moseq2_extract import project as extraction
        from moseq2_extract.options import ProjectOptions

        draft = dict(content.get("draft") or {})
        if self.project_exists:
            changed = {key: value for key, value in draft.items()
                       if key in SETTINGS and self.saved.get(key) != value}
        else:
            changed = {key: value for key, value in draft.items() if key in SETTINGS}
        if "exclude" in changed:
            changed["exclude"] = [*changed["exclude"], *self._unlisted]
        self.problem = {}
        extraction.set_up(self.project.folder, settings=from_gui(ProjectOptions, changed))
        self.saved_at = time_of_day(datetime.now(), at=True)
        self.refresh()
        _state.changed(self.project, skip=self)

    def _on_recheck(self, _content: Mapping) -> None:
        self.checks = self._checks()


def setup() -> SetupWidget:
    """Open the Setup step: the installation checks, then the project's own settings."""
    return SetupWidget()
