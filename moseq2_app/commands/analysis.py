"""``moseq2 analyze``: Analysis, in a project.

It runs ``moseq2_viz.project.analyze`` in the project in the working folder,
with the crowd-movie settings typed as options, which are saved to the project
first. It analyzes the project's model for the included recordings, in their
groups, writes everything into the model's analysis folder, skipping what is up
to date, and ends by saying where it all is (W49).

When Fit model is out of date (``moseq2_model.project.status``), it says so and
goes on (W48); the notebook's Analysis step waits for Fit model instead. There is
no ``moseq2 standalone`` form: on files named, the analysis is the file layer,
``moseq2_viz.steps``.
"""

from __future__ import annotations

import click

from moseq2_app.cli import common_options, project_here, run_step, settings_flags, typed_settings
from moseq2_viz.options import CrowdMovieOptions
from moseq2_viz.project import ANALYZE_SETTINGS, MODEL_OUT_OF_DATE, MODEL_OUT_OF_DATE_FIX

ORDER = 80


def model_warning(project) -> str | None:
    """W48 when the project's model is out of date (Fit model's status, ``moseq2_model.project.status``); None
    when it is up to date or there is none."""
    from moseq2_model import project as model

    found = model.status(project)
    if found.state != "stale":
        return None
    reason = found.text.removeprefix("Out of date: ").rstrip(".")
    return f"{MODEL_OUT_OF_DATE.format(reason=reason)} To fix it: {MODEL_OUT_OF_DATE_FIX}"


@click.command("analyze", short_help="Compare the groups: syllable statistics, figures, transitions, crowd movies.")
@settings_flags(CrowdMovieOptions, names=ANALYZE_SETTINGS)
@common_options
@click.pass_context
def analyze(ctx, quiet, debug, **_):
    """Analyze the project's model: what each group's mice did, syllable by syllable.

    Run it in the project folder, after Fit model. For the included recordings the model labels, each in the group
    Assign groups gives it, it writes into the model's analysis folder (models/model): the frame-by-frame table and
    the syllable statistics (moseq_df and stats_df, as .parquet and .csv), each group's transition matrix and
    syllable counts, a crowd movie of each syllable, and figures in plots: the fingerprints, the syllable
    dendrogram, the transition matrices, the share of frames by group, the transition grids, the scalar summary,
    the position heatmaps, the transition graph and the usage plot. It covers the syllables that, most used first,
    label 99% of the frames.

    Each result is computed again only when what it was made from changed: the model, the recordings, their groups
    or its settings. The crowd-movie settings typed as options are saved to the project first.
    """
    settings = typed_settings(ctx, (CrowdMovieOptions,))

    def work(reporter):
        from moseq2_viz import project as analysis

        project = project_here("analyze")
        warning = model_warning(project)
        if warning:
            reporter.warning(warning)
        return analysis.analyze(project, settings=settings, reporter=reporter)

    run_step(work, quiet=quiet, debug=debug)


STEPS = (analyze,)
STANDALONE = ()
HIDDEN = ()
