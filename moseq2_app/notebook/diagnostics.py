"""Step 4, Extraction diagnostics, as a GUI: the recordings that extracted unusually, a clip of each, how every
recording compares, and leaving recordings out.

``diagnostics()`` opens it on the project in the notebook's folder. Opening it
runs ``moseq2_app.diagnostics.check_extractions``, the step ``moseq2
check-extractions`` runs, which compares every extracted recording and saves its
chart, its list and a clip of each recording it flags in the project; while what
it saved is up to date with the extractions and the mouse threshold, opening the
GUI again, or reading the project again after any GUI saves, shows that without
comparing anything. "Recordings to check" shows each flagged recording with why,
in plain sentences, a Watch button that plays its clip and a "Leave out" switch;
"How every recording compares" shows one row per measure with a dot per
recording. When a recording has not finished extracting, the panel says so
instead (W25).

Watch asks for the clip (``{"action": "clip", "id": key}``) and the GUI answers
with its bytes, so the page plays it wherever the notebook server serves files
from. Save (``{"action": "save", "left_out": [...]}``) writes the project's
``exclude``, the list of recordings every step after extraction leaves out, which
Setup's recording checklist shows too; every GUI open on the project then reads
it again (``moseq2_app.notebook._state``). Each recording is named by its
session's folder (``session_labels``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import StepWidget, session_labels, static_text
from moseq2_common.clock import time_of_day
from moseq2_common.project import Project, read_exclude

__all__ = ["DiagnosticsWidget", "diagnostics"]


def _plain(value: float) -> float | None:
    """A number the page can draw; None where there is none (JSON carries no NaN)."""
    return float(value) if value is not None and math.isfinite(value) else None


class DiagnosticsWidget(StepWidget):
    """The Extraction diagnostics step's GUI (module docstring)."""

    STEP = "check-extractions"
    PHASE = "extraction"

    recordings = traitlets.List().tag(sync=True)
    measures = traitlets.List().tag(sync=True)
    left_out = traitlets.List().tag(sync=True)
    saved_at = traitlets.Unicode("").tag(sync=True)
    _esm = static_text("kit.js", "diagnostics.js")

    def __init__(self, project: Project | None = None):
        from moseq2_app.diagnostics import MEASURES

        #: Each flagged recording's clip, by session key.
        self._clips: dict[str, Path] = {}
        super().__init__(project, measures=[dict(m) for m in MEASURES])
        self.refresh()

    def _read(self) -> None:
        from moseq2_app.diagnostics import check_extractions

        self.left_out = read_exclude(self.project)
        try:
            found = check_extractions(self.project, reuse_saved=True)
        except Exception:
            self.recordings, self._clips = [], {}
            raise
        labels = session_labels(list(found.values))
        flagged = {item.key: item for item in found.flagged}
        self._clips = {item.key: item.clip for item in found.flagged if item.clip is not None}
        self.recordings = [{"id": key, "label": labels[key],
                            "reasons": list(flagged[key].reasons) if key in flagged else [],
                            "clip": key in self._clips,
                            "values": {name: _plain(value) for name, value in values.items()}}
                           for key, values in found.values.items()]
        self.problem = {}

    def _on_save(self, content: Mapping) -> None:
        from moseq2_common.options import save_settings
        from moseq2_extract.options import ProjectOptions

        if not self.has_project():
            return
        save_settings(self.project, ProjectOptions, {"exclude": [str(key) for key in content.get("left_out", [])]})
        self.saved_at = time_of_day(datetime.now(), at=True)
        from moseq2_app.notebook import _state

        _state.changed(self.project)

    def _on_clip(self, content: Mapping) -> None:
        key = content.get("id")
        clip = self._clips.get(key)
        if clip is not None and Path(clip).is_file():
            self.send({"clip": key}, buffers=[Path(clip).read_bytes()])
        else:
            self.send({"clip": key, "missing": True})


def diagnostics() -> DiagnosticsWidget:
    """Open Extraction diagnostics: the recordings to check, how every recording compares, leaving some out."""
    return DiagnosticsWidget()
