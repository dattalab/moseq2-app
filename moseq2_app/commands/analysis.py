"""``moseq2 analyze``: Analysis, in a project.

It runs ``moseq2_viz.project.analyze`` in the project in the working folder,
with the crowd-movie settings typed as options, which are saved to the project
first. It analyzes the project's model for the included recordings, in their
groups, writes everything into the model's analysis folder, skipping what is up
to date, and ends by saying where it all is (W49).

When Fit model is out of date or running, it asks whether to go ahead with the
model as it is, as every step does whose earlier step is out of date
(``moseq2_app.cli.decided``); ``--even-if-out-of-date`` answers in advance. There
is no ``moseq2 standalone`` form: on files named, the analysis is the file layer,
``moseq2_viz.steps``.
"""

from __future__ import annotations

import click

from moseq2_app.cli import (common_options, decided, even_if_out_of_date_option, project_here, run_step, settings_flags,
                            typed_settings)
from moseq2_viz.options import CrowdMovieOptions
from moseq2_viz.project import ANALYZE_SETTINGS

ORDER = 80


@click.command("analyze", short_help="Compare the groups: syllable statistics, figures, transitions, crowd movies.")
@settings_flags(CrowdMovieOptions, names=ANALYZE_SETTINGS)
@even_if_out_of_date_option
@common_options
@click.pass_context
def analyze(ctx, even_if_out_of_date, quiet, debug, **_):
    """Analyze the project's model: what each group's mice did, syllable by syllable.

    Run it in the project folder, after Fit model. For the included recordings the model labels, each in the group
    Assign groups gives it, it writes into the model's analysis folder (models/model): the frame-by-frame table and
    the syllable statistics (moseq_df and stats_df, as .parquet and .csv), each group's transition matrix and
    syllable counts, a crowd movie of each syllable, and figures in plots: the fingerprints, the syllable
    dendrogram, the transition matrices, the share of frames by group, the transition grids, the scalar summary,
    the position heatmaps, the transition graph and the usage plot. It covers the syllables that, most used first,
    make up 99% of the times syllables occur.

    Each result is computed again only when what it was made from changed: the model, the recordings, their groups
    or its settings. The crowd-movie settings typed as options are saved to the project first. When Fit model is
    out of date or running, it asks whether to go ahead with the model as it is; without a terminal it stops,
    unless --even-if-out-of-date is given.
    """
    settings = typed_settings(ctx, (CrowdMovieOptions,))

    def work(reporter):
        from moseq2_viz import project as analysis

        project = project_here("analyze")
        return decided(lambda **answers: analysis.analyze(project, settings=settings, reporter=reporter, **answers),
                       command="analyze", even_if_out_of_date=even_if_out_of_date)

    run_step(work, quiet=quiet, debug=debug)


STEPS = (analyze,)
STANDALONE = ()
HIDDEN = ()
