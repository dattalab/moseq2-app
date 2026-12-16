"""``moseq2 fit-model`` and the standalone ``fit-model``, ``apply-model`` and ``count-frames``.

``moseq2 fit-model`` runs Fit model in the project in the working folder
(``moseq2_model.project.fit_model``), the same function with the same settings
the notebook's Fit model step calls, and once the model is saved computes the
syllables' results in the same run (``moseq2_viz.syllable_results.compute``,
which it hands the fit as ``after``). Settings typed as options are saved to the
project before the run, as the notebook saves its own; where it runs is
``config.yaml``'s ``computing.fit-model`` block. On this computer it fits in
this process and returns once the fit has ended; on a SLURM cluster it submits
one job and says how to follow it (W34), and ``moseq2 show-status`` says where
it stands. Run again while the fit is queued or running, it says where the fit
stands instead of starting another (W35); ``--wait`` follows the fit until it ends (``moseq2_model.project.follow``) and
``--stop`` ends it (``moseq2_model.project.stop``, W45). While Scores and
changepoints is out of date it asks whether to go ahead with the scores as they
are, and without a terminal stops naming ``--even-if-out-of-date``
(``moseq2_app.cli.decided``).

``moseq2 standalone fit-model``, ``apply-model`` and ``count-frames`` run the
file layer (``moseq2_model.steps``) on the files named, with one set of settings
(``--config-file``'s ``model`` section, then the options typed), reading and
writing no project file.
"""

from __future__ import annotations

import click

from moseq2_app.cli import (EXIT_EXPECTED, common_options, decided, even_if_out_of_date_option, project_here, run_step,
                            settings_flags, typed_settings)
from moseq2_common import capture
from moseq2_common.errors import ExpectedError
from moseq2_common.options import described_argument, read_settings
from moseq2_model.options import MODEL_STAGE, ApplyOptions, FitComputing, FitOptions, check_targets

ORDER = 60

#: The classes whose settings ``moseq2 fit-model`` takes: the fit's, then where it runs.
FIT_CLASSES = (FitOptions, FitComputing)

#: What ``moseq2 fit-model --wait`` says when Ctrl-C stops it following a cluster fit (W34).
STOPPED_FOLLOWING = "Stopped following; the fit keeps running. Run `moseq2 show-status` to see where it stands."

#: What ``moseq2 fit-model --stop`` says when no fit is queued or running (Claude's draft).
NOTHING_TO_STOP = "No fit is queued or running in this project."


def submitted_line(job_id: str, *, follow: bool = True) -> str:
    """What ``moseq2 fit-model`` says after submitting the fit as job ``job_id`` (W34); with ``follow`` False,
    only that it submitted it (``--wait`` follows it next)."""
    head = f"Submitted the fit as job {job_id}."
    if not follow:
        return head
    return (f"{head} Run `moseq2 show-status` to see where it stands, `moseq2 fit-model --wait` to follow it, "
            "or `moseq2 fit-model --stop` to cancel it.")


def stopped_line(run) -> str:
    """What ``moseq2 fit-model --stop`` says after stopping the fit ``run`` (W45); labelling in its words, and
    stopped while computing the syllables' results, in theirs (Claude's draft)."""
    from moseq2_model.project import what_is_kept, where_it_ended

    runner = f"job {run.job_id}" if run.job_id else f"process {run.pid}"
    what = "labelling" if run.labelling else "the fit"
    return f"Stopped {what} ({runner}) {where_it_ended(run)}; {what_is_kept(run)}."


def interrupted_line(run) -> str:
    """What ``moseq2 fit-model`` says when Ctrl-C stops a fit running in it (W45); labelling in its words, and
    stopped while computing the syllables' results, in theirs (Claude's draft)."""
    from moseq2_model.project import what_is_kept, where_it_ended

    if run is None:
        return "Stopped at the round it was at; the model from before is kept. Run `moseq2 fit-model` to start again."
    again = "finish them" if run.stage or run.finishing else "start again"
    return f"Stopped {where_it_ended(run)}; {what_is_kept(run)}. Run `moseq2 fit-model` to {again}."


# ------------------------------------------------------------------------------- in a project


@click.command("fit-model", short_help="Fit the model that splits the mouse's behavior into syllables.")
@settings_flags(*FIT_CLASSES)
@click.option("--wait", is_flag=True, default=False,
              help="On a cluster, follow the fit until it ends, round by round; with a fit already queued or "
                   "running, follow that one.")
@click.option("--stop", "stop_fit", is_flag=True, default=False,
              help="Stop the project's fit when it is queued or running, instead of fitting; the model from before "
                   "is kept, or, once the fit has saved its model, that model and the syllables' results finished.")
@even_if_out_of_date_option
@common_options
@click.pass_context
def fit_model(ctx, wait, stop_fit, even_if_out_of_date, quiet, debug, **_):
    """Fit the model: the syllables, the short movements behavior is made of, and how they follow each other.

    Run it in the project folder, after Scores and changepoints. It fits the PC scores of every included recording
    and writes models/model.p, with its figures beside it, as the project's model, then computes each syllable's
    statistics and crowd movie and groups similar syllables, into models/model/syllables. Kappa, the setting that
    decides how long syllables last, is adjusted after every round so that syllables last --target-duration seconds
    at the median; by default the median time between the changepoints. Settings typed as options are saved to the
    project first and stay saved when the fit is stopped or fails; they go back as they were only when the fit is
    refused before it starts and the project has a model from before. Where it runs is the project's computing
    settings for fit-model.

    On a cluster the fit is one job, and the command returns once it is submitted. Run `moseq2 show-status` to see
    where the fit stands. When Scores and changepoints is out of date, it asks whether to go ahead with the scores
    as they are; without a terminal it stops, unless --even-if-out-of-date is given. When the model is up to date
    and only the syllables' results are unfinished (a fit stopped while computing them), it computes only them.

    When `moseq2 setup --trained-model` names a model fitted before, it labels every included recording with
    that model into models/model.p instead of fitting one.
    """
    from moseq2_model import project as model
    from moseq2_viz.syllable_results import compute

    settings = typed_settings(ctx, FIT_CLASSES)

    def work(reporter):
        project = project_here("fit-model")
        if stop_fit:
            run = model.stop(project)
            reporter.status(stopped_line(run) if run is not None else NOTHING_TO_STOP)
            return run
        running = model.fit_run(project)
        if not (wait and running is not None and running.live):
            try:
                run = decided(lambda **answers: model.fit_model(project, settings=settings, reporter=reporter,
                                                                after=compute, **answers),
                              command="fit-model", even_if_out_of_date=even_if_out_of_date)
            except KeyboardInterrupt:
                click.echo(interrupted_line(model.fit_run(project)), file=capture.terminal())
                raise click.exceptions.Exit(EXIT_EXPECTED) from None
            if run is None or run.job_id is None:
                return run
            reporter.status(submitted_line(run.job_id, follow=not wait))
            if not wait:
                return run
        try:
            return model.follow(project, reporter=reporter)
        except KeyboardInterrupt:
            click.echo(STOPPED_FOLLOWING, file=capture.terminal())
            raise click.exceptions.Exit(EXIT_EXPECTED) from None

    run_step(work, quiet=quiet, debug=debug)


# ------------------------------------------------------------------------------- on files named


def _resolved(ctx, cls, config_file):
    """``cls`` resolved from ``config_file``'s ``model`` section (nothing when None), with the options typed over
    it."""
    config = read_settings(config_file, cls, stage_classes=MODEL_STAGE) if config_file else {}
    return cls.resolve(config=config, explicit=typed_settings(ctx, (cls,)))


_CONFIG_HELP = ("A settings file in config.yaml's shape; its model section is the settings, under any typed as "
                "options.")

_SCORES = "the PC scores, the .h5 `moseq2 standalone scores-and-changepoints` writes (_pca/pca_scores.h5 in a project)"

#: W29: ``moseq2 standalone fit-model`` with nothing to aim for.
NO_TARGET = ("`moseq2 standalone fit-model` needs a syllable length to aim for, and neither `--target-duration` nor "
             "`--changepoints` was given.")
NO_TARGET_FIX = ("add `--target-duration SECONDS`, or `--changepoints FILE` with the changepoints file `moseq2 "
                 "standalone scores-and-changepoints` wrote, to aim for the median time between its changepoints.")
#: W29 when ``--target-duration median`` was typed without ``--changepoints`` (Claude's draft).
NO_CHANGEPOINTS = ("`--target-duration median` aims for the median time between the changepoints, and no "
                   "`--changepoints` file was given.")


def standalone_target(opts: FitOptions, changepoints_file, *, median: bool = False) -> tuple[float | None, float]:
    """What ``moseq2 standalone fit-model`` aims for, in frames, and the frame rate: ``target_duration`` seconds,
    else the median time between ``changepoints_file``'s changepoints, at that file's frame rate (30 frames a
    second without one); None with ``kappa`` held fixed. W29 when there is nothing to aim for, in its
    ``--target-duration median`` form when ``median`` says that was typed."""
    from moseq2_common.changepoints import read_changepoints

    found = None
    if changepoints_file is not None:
        try:
            found = read_changepoints(changepoints_file)
        except (OSError, KeyError) as error:
            raise ExpectedError(f"{changepoints_file} holds no changepoints that can be read ({error}).",
                                fix="give the changepoints file `moseq2 standalone scores-and-changepoints` "
                                    "wrote.") from None
    fps = (found.frame_rate() if found is not None else None) or 30.0
    if opts.kappa is not None:
        return None, fps
    seconds = opts.target_duration if opts.target_duration is not None else \
        (found.median() if found is not None else None)
    if seconds is None:
        if found is not None:
            raise ExpectedError(f"{changepoints_file} has no two changepoints in any recording, so there is no time "
                                "between them to aim for.", fix=NO_TARGET_FIX)
        raise ExpectedError(NO_CHANGEPOINTS if median else NO_TARGET, fix=NO_TARGET_FIX)
    return float(seconds) * fps, fps


@click.command("fit-model", short_help="Fit the model to the PC scores in a scores file.")
@described_argument("scores_file", type=click.Path(exists=True, dir_okay=False), metavar="SCORES",
                    missing=f"{_SCORES}.")
@click.option("-o", "--output-file", type=click.Path(dir_okay=False), default="model.p", show_default=True,
              help="The model file to write; its record is written beside it.")
@click.option("--changepoints", "changepoints_file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="The changepoints file `moseq2 standalone scores-and-changepoints` wrote: without "
                   "--target-duration, the fit aims for the median time between its changepoints.")
@click.option("--config-file", type=click.Path(exists=True, dir_okay=False), default=None, help=_CONFIG_HELP)
@settings_flags(FitOptions)
@common_options
@click.pass_context
def standalone_fit_model(ctx, scores_file, output_file, changepoints_file, config_file, quiet, debug, **_):
    """Fit the model to every recording in SCORES (the PC scores) and write it to --output-file.

    The fit aims for syllables that last --target-duration seconds at the median, or the median time between the
    changepoints in --changepoints; seconds become frames at the changepoints file's frame rate, or 30 frames a
    second without one. The settings are --config-file's, then the options typed. No project file is read or
    written, every recording is in one group, and the recordings are fitted in the order they were recorded, so
    the same scores and seed give the same model.
    """
    from moseq2_model import steps

    def work(reporter):
        opts = _resolved(ctx, FitOptions, config_file)
        check_targets(opts, f"the `model` section of {config_file}" if config_file else "the options typed")
        median = "target_duration" in typed_settings(ctx, (FitOptions,)) and opts.target_duration is None
        target_frames, fps = standalone_target(opts, changepoints_file, median=median)
        return steps.fit_model(scores_file, output_file, opts, target_frames=target_frames, fps=fps,
                               reporter=reporter)

    run_step(work, quiet=quiet, debug=debug)


@click.command("apply-model", short_help="Label the recordings in a scores file with a model fitted before.")
@described_argument("model_file", type=click.Path(exists=True, dir_okay=False), metavar="MODEL",
                    missing="the fitted model to label with, the .p file `moseq2 fit-model` writes (models/model.p "
                            "in a project) or `moseq2 standalone fit-model` writes.")
@described_argument("scores_file", type=click.Path(exists=True, dir_okay=False), metavar="SCORES",
                    missing=f"{_SCORES}, whose recordings to label.")
@click.option("-o", "--output-file", type=click.Path(dir_okay=False), required=True,
              help="The file to write the labels to, a .p file; its record is written beside it.")
@click.option("--config-file", type=click.Path(exists=True, dir_okay=False), default=None, help=_CONFIG_HELP)
@settings_flags(ApplyOptions)
@common_options
@click.pass_context
def standalone_apply_model(ctx, model_file, scores_file, output_file, config_file, quiet, debug, **_):
    """Label every recording in SCORES (the PC scores) with the syllables of MODEL, and write the labels to
    --output-file.

    The settings are --config-file's, then the options typed. No project file is read or written.
    """
    from moseq2_model import steps

    def work(reporter):
        opts = _resolved(ctx, ApplyOptions, config_file)
        return steps.apply_model(model_file, scores_file, output_file, opts, reporter=reporter)

    run_step(work, quiet=quiet, debug=debug)


@click.command("count-frames", short_help="Count the frames with scores in a scores file.")
@described_argument("scores_file", type=click.Path(exists=True, dir_okay=False), metavar="SCORES",
                    missing=f"{_SCORES}.")
@settings_flags(ApplyOptions, names=("var_name",))
@common_options
@click.pass_context
def count_frames(ctx, scores_file, var_name, quiet, debug, **_):
    """Count the frames of SCORES (the PC scores) that have scores: the frames a fit of every recording in it is
    fitted to."""
    from moseq2_model import steps

    def work(reporter):
        frames = steps.count_frames(scores_file, var_name)
        reporter.status(f"{scores_file} has {frames:,} frames with scores.")
        return frames

    run_step(work, quiet=quiet, debug=debug)


STEPS = (fit_model,)
STANDALONE = (standalone_fit_model, standalone_apply_model, count_frames)
HIDDEN = ()
