"""Assign groups: say which recordings belong to which condition.

Extraction leaves every recording in group ``default``. Until that changes,
every group comparison in the analysis compares the experiment against
itself, so this step is the one that makes the rest of the project mean
something. The chain runs ``moseq2 assign-groups --matching TEXT GROUP`` once
per condition (the ``grouped`` fixture); the notebook's Assign groups step and
the command are tested in ``tests/pipeline/test_groups_step.py`` and
``tests/commands/test_moseq2_assign_groups_command.py``.
"""

from __future__ import annotations

from test_09_aggregate import entries


def test_the_chain_labels_both_conditions(grouped):
    """The state the rest of the chain runs on."""
    assert {entry["group"] for entry in entries(grouped / "moseq2-project.yaml").values()} == {"saline", "amph"}
