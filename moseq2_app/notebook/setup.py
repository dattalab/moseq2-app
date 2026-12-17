"""Step 1, Setup, as a GUI: the installation checks, then the project's own settings.

``setup()`` opens it on the notebook's folder, which need not be a project yet:
Setup is the step that makes it one. "Installation checks" shows
``moseq2_app.checks.installation_checks``, every check a tile and every problem
its explanation and fix. "Project settings" shows whether the animals wear a
cable or an implant, and the recordings included, each recording with its
camera and length (``moseq2_extract.project.recordings_info``; under a minute,
in seconds).

**Animals** follows what the recordings show. Each included recording's startup
probe is measured the first time Setup sees it, one recording at a time on a
thread of its own while the page stays usable (``measuring`` says how far it
has got), and cached in the project (``moseq2_extract.project.recording_probe``);
then every GUI open on the project reads it again. The probes' suggestion
(``moseq2_extract.project.suggest_cable``) is the setting's default while the
folder is not a project yet, and its message is the note under the setting:
green on the suggested choice, amber on the other
(``CableSuggestion.line``, which says the setting decides), amber on both when
the recordings look mixed (``CableSuggestion.warns``), and the cabled track's
refusal on Cable or implant when recordings show rats. A recording whose probe
failed is measured once (``moseq2_extract.project.probe_failures``): the page
lists it above the settings with the error's message and fix (``failures``),
and the suggestion leaves it out.

Save sends the page's settings; those that differ from the saved ones (all of
them, for a folder that is not a project yet) go to
``moseq2_extract.project.set_up``, which also writes ``config.yaml`` when the
folder has none, as ``moseq2 setup`` does. Every GUI open on the project then
reads it again (``_state.changed``), so a recording left out here leaves an open
Extract step's plan at once. Opening the GUI writes nothing but the probe cache.

The settings are declared once, with their controls, in
``moseq2_extract.options.ProjectOptions``.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import StepWidget, session_labels, static_text
from moseq2_common.clock import time_of_day
from moseq2_common.options import from_gui, gui_fields, to_gui

__all__ = ["SetupWidget", "setup"]

#: The settings Setup shows, in order.
SETTINGS = ("tethered", "exclude")

#: What each camera a recording shows is called.
CAMERA_NAMES = {"kinect": "Kinect v2", "azure": "Azure Kinect or Orbbec Femto", "realsense": "RealSense"}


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


def cable_field(field: dict, suggestion) -> dict:
    """The Animals field with the note ``suggestion`` (a ``CableSuggestion``, or None before any probe) puts under
    each choice (module docstring): its message as the hint, and ``CableSuggestion.line`` as the warning of a
    choice ``CableSuggestion.warns`` of."""
    if suggestion is None:
        return field
    field = {**field, "hint": suggestion.message}
    choices = []
    for choice in field["choices"]:
        tethered = bool(choice["value"])
        if suggestion.warns(tethered):
            choice = {**choice, "warning": suggestion.line(tethered)}
        choices.append(choice)
    field["choices"] = choices
    return field


def _failure(label: str, error) -> dict:
    """A recording whose probe failed with ``error``, as its panel shows it (``failures``)."""
    from moseq2_extract.project import PROBE_FAILED_NOTE, PROBE_FAILED_TITLE

    return {"title": PROBE_FAILED_TITLE.format(key=label), "text": f"{error.headline} {PROBE_FAILED_NOTE}",
            "fix": error.fix or "", "help": error.help_page or "", "items": list(error.items)}


class _Quiet:
    """The reporter the probe measurement runs under: what it would print goes nowhere, since ``measuring``
    shows its progress."""

    def status(self, text: str) -> None:
        pass

    def warning(self, text: str) -> None:
        pass

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        from moseq2_common.report import progress

        return progress(label, total, show=False)

    def stop_requested(self) -> bool:
        return False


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
    #: The probe measurement under way: ``done`` and ``total`` recordings and the ``current`` one's label; empty
    #: when none is.
    measuring = traitlets.Dict().tag(sync=True)
    #: Each included recording whose probe failed, as a problem panel shows it: ``title`` (the recording),
    #: ``text``, ``fix``, ``help`` and ``items``.
    failures = traitlets.List().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "setup.js")

    def __init__(self, project=None):
        #: Recordings ``exclude`` lists that are not found in the folder: kept when the page saves its list.
        self._unlisted: list = []
        #: The recordings whose probe this page asked for, measured or not (one that cannot be is not asked again).
        self._asked: set = set()
        self._measurer: threading.Thread | None = None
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

        included = [(key, path) for key, path in extraction.included_recordings(self.project) if path.is_file()]
        probes = {key: probe for key, path in included
                  if (probe := extraction.cached_probe(self.project, path)) is not None}
        failed = extraction.probe_failures(self.project, recordings=[(k, p) for k, p in included if k not in probes])
        suggestion = extraction.suggest_cable(list(probes.values()))
        if suggestion is not None and not exists:
            saved["tethered"] = suggestion.tethered

        fields = {field["key"]: field for field in gui_fields(ProjectOptions, SETTINGS, saved)}
        fields["tethered"] = cable_field(fields["tethered"], suggestion)
        labels = session_labels(keys)
        fields["exclude"]["items"] = [{"id": info.key, "label": labels[info.key], "meta": _meta(info)}
                                      for info in recordings]
        self.sections = [{"title": "Project settings", "fields": [fields[name] for name in SETTINGS]}]
        self.failures = [_failure(labels.get(key, key), error) for key, error in failed.items()]
        self.saved = saved
        self.project_exists = exists
        self._measure([(key, path) for key, path in included if key not in probes and key not in failed], labels)

    def _measure(self, missing: list, labels: Mapping) -> None:
        """Measure the probes of ``missing`` (session key, path) not asked for before, on a thread of its own, one
        recording at a time; then every GUI open on the project reads it again. Nothing when a measurement is
        under way already: the next reading after it ends asks for the rest."""
        from moseq2_extract.project import JOB_CPUS
        from moseq2_common.computing import available_cores

        missing = [(key, path) for key, path in missing if (key, str(path)) not in self._asked]
        running = self._measurer
        if not missing or (running is not None and running is not threading.current_thread()):
            return
        self._asked.update((key, str(path)) for key, path in missing)
        threads = min(JOB_CPUS, available_cores())

        def work() -> None:
            from moseq2_app.notebook import _state
            from moseq2_extract import project as extraction

            try:
                try:
                    for done, (key, path) in enumerate(missing):
                        self.measuring = {"done": done, "total": len(missing), "current": labels.get(key, key)}
                        extraction.measure_probes(self.project, recordings=[(key, path)], reporter=_Quiet(),
                                                  threads=threads)
                finally:
                    self.measuring = {}
                _state.changed(self.project)  # which starts the next measurement, when one is wanted
            finally:
                if self._measurer is threading.current_thread():
                    self._measurer = None

        self._measurer = threading.Thread(target=work, name="moseq2-setup-probes", daemon=True)
        self._measurer.start()

    def idle(self, timeout: float | None = None) -> bool:
        """Wait until the probe measurement under way ends (or ``timeout`` seconds), and the reading after it;
        whether it has."""
        import time

        deadline = None if timeout is None else time.monotonic() + timeout
        while (thread := self._measurer) is not None:
            thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
            if deadline is not None and time.monotonic() >= deadline:
                break
        return self._measurer is None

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
        _state.changed(self.project)

    def _on_recheck(self, _content: Mapping) -> None:
        self.checks = self._checks()


def setup() -> SetupWidget:
    """Open the Setup step: the installation checks, then the project's own settings."""
    return SetupWidget()
