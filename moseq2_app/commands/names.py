"""``moseq2 name-syllables``: Name syllables, in a project.

It runs ``moseq2_viz.names.name_syllables``, the project layer the notebook's
Name syllables step calls: it computes the syllables' results when the model has
none (a model fitted before Fit model's run computed them), clears the names
given for an earlier fit with ``--clear-old-names``, saves the names an edited
copy of the spreadsheet gives with ``--names FILE``, and writes the exports to
``exports/name-syllables/``. Then it prints the groups of similar syllables,
each syllable with its name, how many syllables have names, and how to name the
rest from the spreadsheet. While names given for an earlier fit are kept, it
warns, and ``--names`` stops before saving any.
"""

from __future__ import annotations

from pathlib import Path

import click

from moseq2_app.cli import common_options, project_here, run_step

ORDER = 65

#: What the command says (Claude's drafts, for John).
CLEARED = "Cleared the names of {n} given for an earlier fit of the model."
NOTHING_TO_CLEAR = "There were no names from an earlier fit to clear."
SAVED = "Saved {n} from {file} to {names}."
UNCHANGED = "Nothing to save: the names in {file} are the ones already saved."
EXPORTED = ("Wrote the spreadsheet of the syllables' numbers, names, groups and statistics to {sheet}; the other "
            "tables are beside it.")
GROUPS = "The {n} syllables, with similar ones grouped together:"
GROUP = "Group {number}: {syllables}"
ALONE = "In no group: {syllables}"
ALL_NAMED = ("All {n} syllables have names. To change them, edit the name column of a copy of {sheet}, then run "
             "`moseq2 name-syllables --names <the copy>`.")
SOME_NAMED = ("{k} of the {n} syllables have names. To name the others, write each one's name in the name column of "
              "a copy of {sheet}, then run `moseq2 name-syllables --names <the copy>`.")
#: Names given for an earlier fit, kept (the warning's fix is ``moseq2_viz.labels.EARLIER_COMMAND_FIX``).
EARLIER_KEPT = "{text} To fix it: {fix}"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _syllables(syllables, names) -> str:
    """Syllables as a line lists them: each number, with its name in brackets when it has one."""
    return ", ".join(f"{s} ({names[s]})" if names.get(s) else str(s) for s in syllables)


def result_lines(project, done) -> list[str]:
    """What the command prints once ``done`` (``moseq2_viz.names.NamingRun``) is."""
    from moseq2_viz.names import spreadsheet_file

    lines = []
    names = done.names.names
    sheet = spreadsheet_file(project)
    if done.exports:
        lines.append(EXPORTED.format(sheet=sheet))
    if done.groups:
        lines.append(GROUPS.format(n=len(done.syllables)))
        for group in done.groups:
            listed = _syllables(group["syllables"], names)
            lines.append(f"  {GROUP.format(number=group['number'], syllables=listed)}" if group["number"] is not None
                         else f"  {ALONE.format(syllables=listed)}")
    k = len([s for s in done.syllables if names.get(s)])
    n = len(done.syllables)
    lines.append(ALL_NAMED.format(n=n, sheet=sheet) if k == n and n else SOME_NAMED.format(k=k, n=n, sheet=sheet))
    return lines


@click.command("name-syllables", short_help="Name the model's syllables, from a spreadsheet of their statistics.")
@click.option("--names", "names_file", default=None, metavar="FILE",
              type=click.Path(dir_okay=False, path_type=Path),
              help="Save the names in FILE, an edited copy of exports/name-syllables/syllables.csv: each row's name "
                   "for the syllable in its syllable column. An empty name clears that syllable's name; syllables "
                   "FILE leaves out keep theirs.")
@click.option("--clear-old-names", is_flag=True, default=False,
              help="Delete the syllable names given for an earlier fit of the model, which no longer fit its "
                   "syllables, before saving new ones.")
@common_options
def name_syllables(names_file, clear_old_names, quiet, debug):
    """Name the model's syllables, with similar syllables grouped together.

    Run it in the project folder, after Fit model. It writes a spreadsheet of the syllables' numbers, names,
    groups and statistics to exports/name-syllables/syllables.csv, computing the statistics, crowd movies and
    groups first when the model has none, and lists the groups. To name syllables, write their names in the name
    column of a copy of the spreadsheet and run it again with `--names <the copy>`. The notebook's Name syllables
    step shows each group's crowd movies to name them by, and saves names to the same file.
    """

    def work(reporter):
        from moseq2_viz import labels, names

        project = project_here("name-syllables")
        done = names.name_syllables(project, names_file=names_file, clear_old_names=bool(clear_old_names))
        if clear_old_names:
            reporter.status(CLEARED.format(n=_count(done.cleared, "syllable")) if done.cleared else NOTHING_TO_CLEAR)
        if done.names_file is not None:
            reporter.status(SAVED.format(n=_count(done.changed, "name"), file=done.names_file,
                                         names=done.names.file) if done.changed
                            else UNCHANGED.format(file=done.names_file))
        if done.names.earlier:
            kept = labels.earlier_error(done.names.file, done.names.earlier)
            reporter.warning(EARLIER_KEPT.format(text=kept.message, fix=kept.command_line_fix))
        for line in result_lines(project, done):
            reporter.status(line)
        return done

    run_step(work, quiet=quiet, debug=debug)


STEPS = (name_syllables,)
