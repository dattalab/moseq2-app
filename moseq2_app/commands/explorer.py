"""``moseq2 syllable-explorer``: the Syllable explorer, in a project.

It runs ``moseq2_viz.explorer.syllable_explorer``, the project layer the
notebook's Syllable explorer calls: it computes the syllables' results when the
model's are missing or unfinished, saves the tags an edited copy of the
spreadsheet gives with ``--tags FILE``, and writes the exports to
``exports/syllable-explorer/``. Then it prints each syllable with its tags, how
many syllables have tags, and how to change them from the spreadsheet.
"""

from __future__ import annotations

from pathlib import Path

import click

from moseq2_app.cli import common_options, project_here, run_step

ORDER = 65

#: What the command says (Claude's drafts, for John).
SAVED = "Saved the tags of {n} from {file} to {tags}."
UNCHANGED = "Nothing to save: the tags in {file} are the ones already saved."
EXPORTED = ("Wrote the spreadsheet of the syllables' numbers, tags, measures and statistics to {sheet}; the other "
            "tables are beside it.")
LISTED = "The {n} syllables and their tags:"
EARLIER_KEPT = ("The tags in {file} were saved for an earlier fit of the model, so each number may now be a different "
                "movement, and the tags drawn from this fit's data are used instead. To keep the old tags, copy "
                "{file} somewhere safe before saving tags for this fit, which replaces them.")
HOW = ("{k} of the {n} syllables have tags. To change them, edit the tags column of a copy of {sheet} (tags "
       "separated by commas), then run `moseq2 syllable-explorer --tags <the copy>`. The notebook's Syllable "
       "explorer shows the syllables on a map, with their crowd movies, to tag them by.")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def result_lines(project, done) -> list[str]:
    """What the command prints once ``done`` (``moseq2_viz.explorer.ExplorerRun``) is."""
    from moseq2_viz.explorer import TAG_JOIN, spreadsheet_file

    lines = []
    tags = done.tags.tags
    sheet = spreadsheet_file(project)
    if done.exports:
        lines.append(EXPORTED.format(sheet=sheet))
    lines.append(LISTED.format(n=len(done.syllables)))
    for s in done.syllables:
        own = tags.get(s, [])
        lines.append(f"  {s}: {TAG_JOIN.join(own)}" if own else f"  {s}")
    k = len([s for s in done.syllables if tags.get(s)])
    lines.append(HOW.format(k=k, n=len(done.syllables), sheet=sheet))
    return lines


@click.command("syllable-explorer", short_help="Tag the model's syllables, from a spreadsheet of their measures.")
@click.option("--tags", "tags_file", default=None, metavar="FILE",
              type=click.Path(dir_okay=False, path_type=Path),
              help="Save the tags in FILE, an edited copy of exports/syllable-explorer/syllables.csv: each row's tags, "
                   "separated by commas, for the syllable in its syllable column. An empty cell clears that "
                   "syllable's tags; syllables FILE leaves out keep theirs.")
@common_options
def syllable_explorer(tags_file, quiet, debug):
    """Tag the model's syllables, from a spreadsheet of their measures and statistics.

    Run it in the project folder, after Fit model. It writes a spreadsheet of the syllables' numbers, tags,
    measures and statistics to exports/syllable-explorer/syllables.csv, computing the syllables' results first
    when the model's are missing, and lists each syllable's tags. The tags start as those drawn from the data. To
    change them, edit the tags column of a copy of the spreadsheet and run it again with `--tags <the copy>`. The
    notebook's Syllable explorer shows the syllables on a map, with their crowd movies, and saves tags to the same
    file.
    """

    def work(reporter):
        from moseq2_viz import explorer

        project = project_here("syllable-explorer")
        done = explorer.syllable_explorer(project, tags_file=tags_file)
        if done.tags_file is not None:
            reporter.status(SAVED.format(n=_count(done.changed, "syllable"), file=done.tags_file,
                                         tags=done.tags.file) if done.changed
                            else UNCHANGED.format(file=done.tags_file))
        if done.tags.earlier:
            reporter.warning(EARLIER_KEPT.format(file=done.tags.file))
        for line in result_lines(project, done):
            reporter.status(line)
        return done

    run_step(work, quiet=quiet, debug=debug)


STEPS = (syllable_explorer,)
