"""``moseq2 show-status``: where each step of the project in the working folder stands.

It prints one line per step of the pipeline notebook that saves something, in its
order, numbered as the notebook's headers number them
(``moseq2_app.status.step_number``; the Extraction preview, step 2, changes
nothing and has no line): "{n}. {Step}: {status}" (W57), each status what the
step's GUI shows (``moseq2_app.status.project_status``): not run yet, up to
date, out of date and why, waiting for the step before it, or running; for
Setup, Extract and Assign groups, what their GUIs list. ``--json``
prints the same as a list of ``{"step", "state", "text"}``. The lines go to
standard output, since they are what the command is for; nothing is computed
(``moseq2_app.status`` says what reading Fit model's status may write).
"""

from __future__ import annotations

import json

import click

from moseq2_app.cli import common_options, project_here, run_step

ORDER = 85


@click.command("show-status", short_help="Say where each step of the project stands.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print each step's status as JSON instead: a list, in the notebook's order, of {\"step\", "
                   "\"state\", \"text\"}, state being none, current, stale, blocked or running.")
@common_options
def show_status(as_json, quiet, debug):
    """Say where each step of the project stands, one line per step in the order the notebook runs them.

    Run it in the project folder. Each line says what the step's notebook GUI says: not run yet, up to date, out of
    date and why, waiting for the step before it, or how far a run has got. Setup, Extract and
    Assign groups say what they hold: the camera, whether the animals wear a cable and the recordings; how many
    recordings are extracted and still to extract; and the groups. Nothing is computed.
    """
    from moseq2_app.status import STEPS as NAMES, project_status, step_number

    steps = run_step(lambda reporter: project_status(project_here("show-status")), quiet=quiet, debug=debug)
    if as_json:
        click.echo(json.dumps(steps, indent=2, ensure_ascii=False))
        return
    for entry in steps:
        click.echo(f"{step_number(entry['step'])}. {NAMES[entry['step']]}: {entry['text']}")


STEPS = ()
STANDALONE = ()
RECORDS = (show_status,)
HIDDEN = ()
