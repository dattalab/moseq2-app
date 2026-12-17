"""Step 9, Assign groups, as a GUI: each included recording's experimental group.

``assign_groups()`` opens it on the project in the notebook's folder. "Groups"
shows how many recordings are in each group; a filter by name, and a second box
that gives the group typed into it to every recording the filter shows, filling
in their rows as it is typed; then the list of included recordings
(``moseq2_app.groups.recording_groups``), sortable by name or group, each row's
group editable with the groups already used suggested. A recording with no group
is in ``default``. The footer lists the unsaved changes, those to one group
summed in one line (W40), with Revert and Save. Save goes to
``moseq2_app.groups.assign_groups``, the function ``moseq2 assign-groups`` saves
through, and every GUI open on the project then reads it again
(``_state.changed``). Opening the GUI writes nothing.

A recording is shown by its folder (``session_labels``), with its session key as
the row's tooltip. The filter matches the session key, ignoring case, as
``moseq2 assign-groups --matching`` does, so the same text picks the same
recordings in both.

The draft lives here, not in the page: each edit is a message from the page
(``filter``, ``group_shown``, ``set``, ``revert``, ``save``), which changes
``draft``, ``shown`` and the footer's lines, and the page redraws from them;
only the sort order is the page's own. The second box sets every shown
recording's group as it is typed, and emptying it gives them back the groups
they had before it was typed in.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import traitlets

from moseq2_app.groups import (DEFAULT_GROUP, assign_groups as save_groups, contains, group_counts, natural_key,
                               recording_groups, typed_group)
from moseq2_app.notebook._widget import StepWidget, session_labels, static_text
from moseq2_common.clock import time_of_day

__all__ = ["GroupsWidget", "assign_groups", "change_lines"]


def change_lines(saved: Mapping[str, str], draft: Mapping[str, str], labels: Mapping[str, str]) -> list[str]:
    """The footer's lines for the groups in ``draft`` that differ from ``saved`` (W40): one change as
    "{recording}: {old} → {new}", several to one group as "{n} recordings → {group}", by group in natural
    order."""
    by_group: dict[str, list[str]] = {}
    for key, group in draft.items():
        if group != saved.get(key, DEFAULT_GROUP):
            by_group.setdefault(group, []).append(key)
    lines = []
    for group in sorted(by_group, key=natural_key):
        keys = by_group[group]
        if len(keys) == 1:
            lines.append(f"{labels.get(keys[0], keys[0])}: {saved.get(keys[0], DEFAULT_GROUP)} → {group}")
        else:
            lines.append(f"{len(keys)} recordings → {group}")
    return lines


class GroupsWidget(StepWidget):
    """The Assign groups step's GUI (module docstring)."""

    STEP = "assign-groups"
    PHASE = "analysis"

    #: The included recordings, each ``{"id": session key, "label": its folder}``.
    recordings = traitlets.List().tag(sync=True)
    #: The groups saved in ``config.yaml``, by session key.
    groups = traitlets.Dict().tag(sync=True)
    #: The groups as the page shows them, saved or not.
    draft = traitlets.Dict().tag(sync=True)
    filter = traitlets.Unicode("").tag(sync=True)
    #: The session keys the filter shows.
    shown = traitlets.List().tag(sync=True)
    #: Each group in the draft with how many recordings it holds: ``{"group", "count", "default"}``.
    counts = traitlets.List().tag(sync=True)
    #: The footer's title and lines when there are unsaved changes.
    changes_title = traitlets.Unicode("").tag(sync=True)
    changes = traitlets.List().tag(sync=True)
    saved_at = traitlets.Unicode("").tag(sync=True)
    _esm = static_text("kit.js", "groups.js")

    def __init__(self, project=None):
        #: The draft before the second box was typed in, which emptying the box goes back to.
        self._before_box: dict | None = None
        super().__init__(project)
        self.refresh()

    # ---- reading the project
    def _read(self) -> None:
        saved = recording_groups(self.project)
        labels = session_labels(list(saved))
        self.recordings = [{"id": key, "label": labels[key]} for key in saved]
        if saved != self.groups:
            self._before_box = None
            self.groups = saved
            self.draft = dict(saved)
        self.shown = contains(saved, self.filter)
        self._summarize()

    def _summarize(self) -> None:
        """The counts and the footer, from the draft."""
        self.counts = [{"group": group, "count": count, "default": group == DEFAULT_GROUP}
                       for group, count in group_counts(self.draft)]
        labels = {item["id"]: item["label"] for item in self.recordings}
        self.changes = change_lines(self.groups, self.draft, labels)
        changed = sum(1 for key, group in self.draft.items() if group != self.groups.get(key, DEFAULT_GROUP))
        self.changes_title = ("Unsaved: 1 recording's group" if changed == 1
                              else f"Unsaved: {changed} recordings' groups")

    def _set_draft(self, draft: Mapping[str, str]) -> None:
        self.draft = dict(draft)
        self._summarize()

    # ---- what the page asks
    def _on_filter(self, content: Mapping) -> None:
        """Show the recordings whose session key contains the text typed, ignoring case."""
        self._before_box = None
        self.filter = str(content.get("text") or "")
        self.shown = contains([item["id"] for item in self.recordings], self.filter)

    def _on_group_shown(self, content: Mapping) -> None:
        """Give every recording shown the group typed into the second box; an empty box gives them back the groups
        they had before it was typed in."""
        group = str(content.get("group") or "").strip()
        if self._before_box is None:
            self._before_box = dict(self.draft)
        draft = dict(self.draft)
        for key in self.shown:
            draft[key] = group or self._before_box.get(key, DEFAULT_GROUP)
        self._set_draft(draft)

    def _on_set(self, content: Mapping) -> None:
        """Set one recording's group, as typed into its row."""
        key = content.get("id")
        if key not in self.draft:
            return
        self._before_box = None
        self._set_draft({**self.draft, key: typed_group(content.get("group"))})

    def _on_revert(self, _content: Mapping) -> None:
        self._before_box = None
        self._set_draft(self.groups)

    def _on_save(self, _content: Mapping) -> None:
        """Save the groups that differ from the saved ones, and show them saved; then every other GUI open on the
        project reads it again."""
        from moseq2_app.notebook import _state

        changed = {key: group for key, group in self.draft.items()
                   if group != self.groups.get(key, DEFAULT_GROUP)}
        if not changed:
            return
        self.problem = {}
        save_groups(self.project, changed)
        self._before_box = None
        self.saved_at = time_of_day(datetime.now(), at=True)
        self.refresh()
        _state.changed(self.project, skip=self)


def assign_groups() -> GroupsWidget:
    """Open the Assign groups step: each included recording's experimental group."""
    return GroupsWidget()
