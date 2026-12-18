"""``moseq2 assign-groups``: Assign groups, in a project.

With no arguments it lists each included recording, by its session key, and its
group (``moseq2_app.groups.recording_groups``), then how many recordings are in
each group (W41). ``moseq2 assign-groups RECORDING GROUP`` puts one recording in
GROUP; ``moseq2 assign-groups --matching TEXT GROUP`` puts every included
recording whose session key contains TEXT, ignoring case, in GROUP
(``moseq2_app.groups.matching``), and stops when none does (W42).
``moseq2 assign-groups --from-table FILE`` gives each recording the group a
``.csv`` or ``.xlsx`` table gives it, choosing the table's recording and group
columns as the notebook does unless ``--recording-column`` and
``--group-column`` name them (``moseq2_app.groups.table_columns``), and first
says what it matched (``table_summary``). All three save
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
         "(`moseq2 assign-groups --matching TEXT GROUP`), a table of groups (`moseq2 assign-groups --from-table "
         "FILE`), or nothing, to list each recording's group.")


def _usage(names, text, table=None) -> str:
    """What a usage error says about the arguments given."""
    given = f"{len(names)} {'argument' if len(names) == 1 else 'arguments'}"
    if names:
        given += f" ({' '.join(names)})"
    if text is not None:
        given = f"--matching {text} and {given}"
    if table is not None:
        given = f"--from-table {table} and {given}"
    return f"`moseq2 assign-groups` was given {given}. {FORMS}"


def _column_usage(ctx) -> str:
    return ("`moseq2 assign-groups` was given --recording-column, --group-column or --sheet without --from-table. "
            "They say how to read a table of groups: `moseq2 assign-groups --from-table FILE --recording-column NAME "
            "--group-column NAME`.")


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
@click.option("--from-table", "table", default=None, metavar="FILE",
              help="Give each recording the group a table gives it: a .csv or .xlsx file with a header row, one "
                   "column naming the recordings and one giving their groups.")
@click.option("--recording-column", default=None, metavar="NAME",
              help="With --from-table, the column naming the recordings. Without it, the column whose values match "
                   "the most recordings.")
@click.option("--group-column", default=None, metavar="NAME",
              help="With --from-table, the column giving the groups. Without it, the other column of a two-column "
                   "table, or else the first whose name contains \"group\".")
@click.option("--sheet", default=None, metavar="NAME",
              help="With --from-table and an .xlsx file, the sheet to read. Without it, the first.")
@common_options
@click.pass_context
def assign_groups(ctx, names, text, table, recording_column, group_column, sheet, quiet, debug):
    """List each included recording's experimental group, or set them.

    Run it in the project folder. With no arguments, it lists each recording the project includes with its group,
    then how many recordings are in each group. `moseq2 assign-groups RECORDING GROUP` puts one recording in GROUP,
    naming it by its path in the project, as the list shows it. `moseq2 assign-groups --matching TEXT GROUP` puts
    every included recording whose name contains TEXT, ignoring case, in GROUP. `moseq2 assign-groups --from-table
    FILE` gives each recording the group a .csv or .xlsx table gives it: a row names a recording by its name as the
    list shows it, or its path in the project, ignoring case. A recording given no group is in group default.
    Analysis compares the groups.
    """
    if table is not None:
        if names or text is not None:
            raise click.UsageError(_usage(names, text, table), ctx=ctx)
    elif recording_column is not None or group_column is not None or sheet is not None:
        raise click.UsageError(_column_usage(ctx), ctx=ctx)
    elif len(names) != (1 if text is not None else 2 if names else 0):
        raise click.UsageError(_usage(names, text), ctx=ctx)

    def work(reporter):
        from moseq2_app import groups

        project = project_here("assign-groups")
        if not names and text is None and table is None:
            for line in listing_lines(groups.recording_groups(project)):
                reporter.status(line)
            return None
        if table is not None:
            assignments = _from_table(groups, project, reporter)
        elif text is None:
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
        elif table is not None:
            reporter.status("Nothing to save: every recording the table matched is already in the group it gives.")
        else:
            reporter.status(_unchanged_line(list(assignments), groups.typed_group(names[-1])))
        return changes

    def _from_table(groups, project, reporter):
        """The groups the table gives, after saying what it matched; none matched stops with what to do."""
        from moseq2_common.errors import ExpectedError
        from moseq2_common.project import read_exclude

        read = groups.read_table(table, sheet=sheet)
        keys = list(groups.recording_groups(project))
        chosen = groups.table_columns(read, keys)
        recordings, group_of = recording_column or chosen[0], group_column or chosen[1]
        if group_column is None and recordings == group_of:
            group_of = next(column for column in read.columns if column != recordings)
        reporter.status(f"Reading the recordings from column {recordings} and their groups from column "
                        f"{group_of} of {read.name}.")
        match = groups.match_table(read, keys, recordings, group_of, read_exclude(project))
        if not match.groups:
            raise ExpectedError(f"No row of {read.name} gives a group to a recording of this project: no value in "
                                f"its column {recordings} is a recording's name, or every matching row's "
                                f"{group_of} is blank.",
                                fix="name the column that holds the recordings' names with --recording-column, as "
                                    "`moseq2 assign-groups` lists them, and the one holding the groups with "
                                    "--group-column.")
        for line in groups.table_summary(read, match, len(keys)):
            reporter.status(line)
        return match.groups

    run_step(work, quiet=quiet, debug=debug)


STEPS = (assign_groups,)
STANDALONE = ()
RECORDS = ()
HIDDEN = ()
