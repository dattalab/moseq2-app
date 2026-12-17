"""``moseq2 check-extractions``: Extraction diagnostics, run in a project.

It runs the step the notebook's Extraction diagnostics GUI runs
(``moseq2_app.diagnostics.check_extractions``): it compares every extracted
recording, names each one that extracted unusually with why as a warning, and
says where it saved the clips, the chart, the list of what it found and the
numbers behind them (its exports). A --mouse-threshold typed as an option is saved
to the project first. Leaving a recording out is a setting of ``moseq2 setup``.
"""

from __future__ import annotations

from pathlib import Path

import click

from moseq2_app.cli import common_options, project_here, run_step, settings_flags, typed_settings
from moseq2_common.bookkeeping import relative_path
from moseq2_common.exports import export_folder
from moseq2_extract.options import DiagnosticsOptions

ORDER = 40

#: The last line when a recording was flagged: how to leave one out.
LEAVE_OUT = "To leave a recording out of every step after extraction, run `moseq2 setup --exclude RECORDING`."


def summary_lines(project, found) -> tuple[list[str], list[str], list[str]]:
    """What ``moseq2 check-extractions`` says about ``found``: the lines before the flagged recordings, one
    warning per flagged recording, and the lines after."""
    from moseq2_app.diagnostics import STEP

    n, total = len(found.flagged), len(found.values)
    if n:
        head = [f"{n} of {total} recordings extracted unusually. Watch each one's clip and decide whether to leave "
                "it out; most turn out fine."]
    else:
        head = [f"Every recording extracted as expected ({total} compared)."]
    warnings = [f"{item.key}: {'; '.join(item.reasons)}."
                + (f" Its clip: {relative_path(project, item.clip)}" if item.clip is not None else "")
                for item in found.flagged]
    png, pdf = (relative_path(project, path) for path in found.figure)
    exports = relative_path(project, export_folder(project, STEP))
    tail = [f"How every recording compares: {png} (and {Path(pdf).suffix}). What was found: "
            f"{relative_path(project, found.flagged_file)}. The numbers behind it, as spreadsheet files: {exports}/."]
    if n:
        tail.append(LEAVE_OUT)
    return head, warnings, tail


@click.command("check-extractions", short_help="Point out the recordings that extracted unusually, to watch "
                                                "before going on.")
@settings_flags(DiagnosticsOptions)
@common_options
@click.pass_context
def check_extractions(ctx, quiet, debug, **_):
    """Point out the recordings that extracted unusually, and say why.

    Run it in the project folder once every recording is extracted. It compares the recordings and names each
    one that stands out from the others or lost frames, then saves a 20-second clip of each, a chart of how
    every recording compares and a list of what it found in the project's _diagnostics folder. A setting typed
    as an option is saved to the project first.
    """
    from moseq2_app import diagnostics

    settings = typed_settings(ctx, (DiagnosticsOptions,))

    def work(reporter):
        project = project_here("check-extractions")
        found = diagnostics.check_extractions(project, settings=settings, reporter=reporter)
        head, warnings, tail = summary_lines(project, found)
        for line in head:
            reporter.status(line)
        for line in warnings:
            reporter.warning(line)
        for line in tail:
            reporter.status(line)
        return found

    run_step(work, quiet=quiet, debug=debug)


STEPS = (check_extractions,)
STANDALONE = ()
RECORDS = ()
HIDDEN = ()
