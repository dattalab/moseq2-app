"""``moseq2 assign-groups``: Assign groups, in a project.

With no arguments it lists each included recording, by its session key, and its
group (``moseq2_app.groups.recording_groups``), then how many recordings are in
each group (W41). ``moseq2 assign-groups RECORDING GROUP`` puts one recording in
GROUP; ``moseq2 assign-groups --matching TEXT GROUP`` puts every included
recording whose session key contains TEXT, ignoring case, in GROUP
(``moseq2_app.groups.matching``), and stops when none does (W42). Both save
through ``moseq2_app.groups.assign_groups``, the function the notebook's Assign
groups step saves through, and print one line per recording whose group
changed, then where they were saved.
"""

from __future__ import annotations

import click

from moseq2_app.cli import common_options, project_here, run_step

ORDER = 70

#: The three ways to run the command, for a usage error.
FORMS = ("It takes a recording and its group (`moseq2 assign-groups RECORDING GROUP`), text and a group "
         "(`moseq2 assign-groups --matching TEXT GROUP`), or nothing, to list each recording's group.")


def _usage(names, text) -> str:
    """What a usage error says about the arguments given."""
    given = f"{len(names)} {'argument' if len(names) == 1 else 'arguments'}"
    if names:
        given += f" ({' '.join(names)})"
    if text is not None:
        given = f"--matching {text} and {given}"
    return f"`moseq2 assign-groups` was given {given}. {FORMS}"


def listing_lines(groups) -> list[str]:
    """One line per recording, "{recording}  {group}" with the groups lined up, then how many are in each (W41)."""
    from moseq2_app.groups import summary_line

    width = max((len(key) for key in groups), default=0)
    return [f"{key.ljust(width)}  {group}" for key, group in groups.items()] + [summary_line(groups)]


def _unchanged_line(keys, group) -> str:
    """What a run that changes no group says."""
    if len(keys) == 1:
        return f"Nothing to save: {keys[0]} is already in {group}."
    return f"Nothing to save: all {len(keys)} are already in {group}."


@click.command("assign-groups", short_help="List each recording's experimental group, or set them.")
@click.argument("names", nargs=-1, metavar="[RECORDING GROUP]")
@click.option("--matching", "text", default=None, metavar="TEXT",
              help="Put every included recording whose name contains TEXT, ignoring case, in the group given as the "
                   "one argument.")
@common_options
@click.pass_context
def assign_groups(ctx, names, text, quiet, debug):
    """List each included recording's experimental group, or set them.

    Run it in the project folder. With no arguments, it lists each recording the project includes with its group,
    then how many recordings are in each group. `moseq2 assign-groups RECORDING GROUP` puts one recording in GROUP,
    naming it by its path in the project, as the list shows it. `moseq2 assign-groups --matching TEXT GROUP` puts
    every included recording whose name contains TEXT, ignoring case, in GROUP. A recording given no group is in
    group default. Analysis compares the groups.
    """
    if len(names) != (1 if text is not None else 2 if names else 0):
        raise click.UsageError(_usage(names, text), ctx=ctx)

    def work(reporter):
        from moseq2_app import groups

        project = project_here("assign-groups")
        if not names:
            for line in listing_lines(groups.recording_groups(project)):
                reporter.status(line)
            return None
        if text is None:
            recording, group = names
            assignments = {recording: group}
        else:
            found = groups.matching(project, text)
            if not found:
                raise groups.nothing_matching(text)
            assignments = dict.fromkeys(found, names[0])
        changes = groups.assign_groups(project, assignments)
        for key, (before, after) in changes.items():
            reporter.status(f"{key}: {before} → {after}")
        if changes:
            reporter.status(f"Saved to {project.config_file}.")
        else:
            reporter.status(_unchanged_line(list(assignments), groups.typed_group(names[-1])))
        return changes

    run_step(work, quiet=quiet, debug=debug)


STEPS = (assign_groups,)
STANDALONE = ()
RECORDS = ()
HIDDEN = ()
