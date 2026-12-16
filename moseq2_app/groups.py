"""Each included recording's experimental group: the Assign groups step's project layer.

Groups are a setting, ``config.yaml``'s top-level ``groups``
(``moseq2_common.project``): it maps each recording's session key (its path in
the project) to its group, and a recording it names no group for is in group
``default``. The recordings are those the project includes, Setup's ticked ones
(``moseq2_extract.project.included_recordings``); a left-out recording has no
group to set.

The notebook's Assign groups step (``moseq2_app.notebook.groups``) and ``moseq2
assign-groups`` both read the groups with ``recording_groups`` and save them
with ``assign_groups``. ``matching`` finds the included recordings whose session
key contains some text, ignoring case: ``moseq2 assign-groups --matching`` sets
those, and the GUI's filter shows those (``contains``). Neither function
prompts or reports; a name that is no recording, or a left-out one, stops before
anything is written.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from moseq2_common.bookkeeping import DEFAULT_GROUP
from moseq2_common.errors import INLINE_UP_TO, ExpectedError, in_sentence, with_list
from moseq2_common.project import Project, check_not_old, read_exclude, read_groups, write_groups

__all__ = ["DEFAULT_GROUP", "assign_groups", "contains", "group_counts", "left_out_error", "matching",
           "natural_key", "nothing_matching", "recording_groups", "summary_line", "typed_group"]


def natural_key(text: str) -> list:
    """Sort key putting ``example_2`` before ``example_10``, ignoring case."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", text)]


def recording_groups(project: Project) -> dict[str, str]:
    """Each included recording's group, by session key in natural order: ``config.yaml``'s ``groups``, with
    ``default`` for a recording it names none for. Nothing is written."""
    from moseq2_extract.project import included_recordings

    check_not_old(project.folder)
    saved = read_groups(project)
    keys = sorted((key for key, _ in included_recordings(project)), key=natural_key)
    return {key: saved.get(key, DEFAULT_GROUP) for key in keys}


def contains(keys: Iterable[str], text: str) -> list[str]:
    """The ``keys`` that contain ``text``, ignoring case, in their order."""
    wanted = str(text).casefold()
    return [key for key in keys if wanted in key.casefold()]


def matching(project: Project, text: str) -> list[str]:
    """The session keys of the included recordings whose key contains ``text``, ignoring case."""
    return contains(recording_groups(project), text)


def left_out_error(key: str) -> ExpectedError:
    """A recording named to be given a group that ``exclude`` leaves out (W42)."""
    return ExpectedError(f"{key} is left out of this project, so it isn't fitted or analyzed and has no group.",
                         fix=f"include it again in Setup's recording list (`moseq2 setup --include {key}`) first.")


def nothing_matching(text: str) -> ExpectedError:
    """No included recording's key contains ``text`` (W42)."""
    return ExpectedError(f'No included recording\'s name contains "{text}" (matching ignores case).',
                         fix="list the recordings and their groups with `moseq2 assign-groups`.")


def typed_group(value) -> str:
    """A group as typed: its text without the spaces around it; ``default`` when that leaves nothing."""
    text = "" if value is None else str(value).strip()
    return text or DEFAULT_GROUP


def assign_groups(project: Project, assignments: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """Put each recording ``assignments`` names in its group, and save the groups in ``config.yaml``.

    A recording is named by its session key, or by its path from the working
    folder; a group given as blank text is ``default``. Every name is checked
    before anything is written: one that is no recording of the project stops
    with the recordings it has (W26), and a left-out one stops saying to include
    it again (W42). The groups ``config.yaml`` holds for other recordings, left
    out ones too, stay as they were, and nothing is written when no group
    changes.

    Returns ``{key: (group before, group now)}`` for each recording whose group
    changed, in the order named.
    """
    from moseq2_extract.project import recording_keys

    check_not_old(project.folder)
    names = list(assignments)
    keys = recording_keys(project, names)
    left_out = set(read_exclude(project))
    for key in keys:
        if key in left_out:
            raise left_out_error(key)
    saved = read_groups(project)
    changes = {}
    for name, key in zip(names, keys):
        before, after = saved.get(key, DEFAULT_GROUP), typed_group(assignments[name])
        if after != before:
            changes[key] = (before, after)
        elif key in changes:  # named twice, back to where it was
            del changes[key]
    if changes:
        write_groups(project, {**saved, **{key: after for key, (_, after) in changes.items()}})
    return changes


def group_counts(groups: Mapping[str, str]) -> list[tuple[str, int]]:
    """How many recordings ``groups`` puts in each group, the groups in natural order."""
    return sorted(Counter(groups.values()).items(), key=lambda item: natural_key(item[0]))


def summary_line(groups: Mapping[str, str]) -> str:
    """How many recordings are in how many groups, and in which (W41): "20 recordings in 2 groups: amph 10 and
    sal 10."; more than two groups listed last, one per line ("amph: 10")."""
    counts = group_counts(groups)
    if not counts:
        return "The project includes no recordings, so there are no groups to list."
    n, k = len(groups), len(counts)
    recordings = f"{n} {'recording' if n == 1 else 'recordings'}"
    if k > INLINE_UP_TO:
        return with_list(f"{recordings} in the {k} groups listed below.",
                         [f"{group}: {count}" for group, count in counts])
    return (f"{recordings} in {k} {'group' if k == 1 else 'groups'}: "
            + in_sentence(f"{group} {count}" for group, count in counts) + ".")
