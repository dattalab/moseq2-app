"""``moseq2 train-pca``, ``moseq2 scores-and-changepoints``, their ``standalone`` forms, and ``standalone clip-scores``.

``moseq2 train-pca`` and ``moseq2 scores-and-changepoints`` run their step in the
project in the working folder (``moseq2_pca.project.train_pca``,
``scores_and_changepoints``), the same functions with the same settings the
notebook's Train PCA and Scores and changepoints steps call. Settings typed as
options are saved to the project before the run, as the notebook saves its own;
where each step runs is its own ``computing`` block. On this computer the step
runs in this process and the command returns once it has ended; on a SLURM
cluster it submits the step as one job and says how to follow it
(``submitted_line``), and ``moseq2 show-status`` says where it stands. Run again
while the job is queued or running, it says where the job stands instead of
starting another; ``--wait`` follows the job until it ends
(``moseq2_pca.project.follow``) and ``--stop`` cancels it
(``moseq2_pca.project.stop``).

``moseq2 standalone train-pca`` and ``scores-and-changepoints`` run the file
layer (``moseq2_pca.steps``) on this computer, on the extractions named (on the
command line, or listed one per line in ``--files-from``) with one set of
settings (``--config-file``'s, then the options typed), writing the files named
and reading and writing no project file. ``moseq2 standalone clip-scores``
copies a scores file without the first (or last) frames of each recording.

A step that would replace an output it wrote before, without its
``--overwrite-pca-*`` option, asks first when the command runs on a terminal;
without one (a script, a job) it stops saying how to answer (W21,
``moseq2_app.cli.decided``). Each asks the same way whether to go ahead while
the step it runs on is out of date or running (``moseq2 train-pca`` on Extract,
``moseq2 scores-and-changepoints`` on Train PCA), unless
``--even-if-out-of-date`` answers in advance.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import click

from moseq2_app.cli import (EXIT_EXPECTED, common_options, decided, even_if_out_of_date_option, project_here, run_step,
                            settings_flags, typed_settings)
from moseq2_common import capture
from moseq2_common.options import described_argument, read_settings
from moseq2_pca.options import (PCA_STAGE, ApplyPCAOptions, ChangepointsOptions, ClipScoresOptions, ScoresComputing,
                                TrainPCAComputing, TrainPCAOptions)

ORDER = 50

#: The settings each step takes, by the classes declaring them, in their help's order. A setting two classes
#: share takes the first one's flags: the changepoints' ``-d`` is ``--dims``.
TRAIN_CLASSES = (TrainPCAOptions, TrainPCAComputing)
SCORES_CLASSES = (ChangepointsOptions, ApplyPCAOptions, ScoresComputing)


#: How each step is named in what its command says.
TITLES = {"train-pca": "Train PCA", "scores-and-changepoints": "Scores and changepoints"}

#: What ``--wait`` says when Ctrl-C stops it following a step's job (Claude's draft, after W34).
STOPPED_FOLLOWING = "Stopped following; the job keeps running. Run `moseq2 show-status` to see where it stands."

#: What ``--stop`` says when the step has no job queued or running (Claude's draft).
NOTHING_TO_STOP = "{title} has no job queued or running in this project."


def submitted_line(step: str, job_id: str, *, follow: bool = True) -> str:
    """What ``moseq2 <step>`` says after submitting the step as job ``job_id`` (Claude's draft, after W34); with
    ``follow`` False, only that it submitted it (``--wait`` follows it next)."""
    head = f"Submitted {TITLES[step]} as job {job_id}."
    if not follow:
        return head
    return (f"{head} Run `moseq2 show-status` to see where it stands, `moseq2 {step} --wait` to follow it, or "
            f"`moseq2 {step} --stop` to cancel it.")


def _wait_option():
    return click.option("--wait", is_flag=True, default=False,
                        help="On a cluster, follow the job until it ends; with the step's job already queued or "
                             "running, follow that one.")


def _stop_option(kept: str):
    return click.option("--stop", "stop_job", is_flag=True, default=False,
                        help=f"Cancel the step's job when it is queued or running, instead of running the step; "
                             f"{kept}.")


def _in_project(step: str, start, *, flag: str, wait: bool, stop_job: bool, even_if_out_of_date: bool, quiet: bool,
                debug: bool) -> None:
    """Run ``step`` in the project here with ``start(project, reporter, **answers)``, or with ``stop_job`` cancel
    its job, or with ``wait`` follow its job (module docstring)."""
    from moseq2_pca import project as pca

    def work(reporter):
        project = project_here(step)
        if stop_job:
            run = pca.stop(project, step)
            if run is None:
                reporter.status(NOTHING_TO_STOP.format(title=TITLES[step]))
                return None
            reporter.status(pca.state_line(replace(run, state="stopped")))
            return run
        running = pca.pca_run(project, step)
        if not (wait and running is not None and running.live):
            result = decided(lambda **answer: start(project, reporter, **answer), command=step, flag=flag,
                             even_if_out_of_date=even_if_out_of_date)
            if not isinstance(result, pca.PCARun):
                return result
            reporter.status(submitted_line(step, result.job_id, follow=not wait))
            if not wait:
                return result
        try:
            return pca.follow(project, step, reporter=reporter)
        except KeyboardInterrupt:
            click.echo(STOPPED_FOLLOWING, file=capture.terminal())
            raise click.exceptions.Exit(EXIT_EXPECTED) from None

    run_step(work, quiet=quiet, debug=debug)


# ------------------------------------------------------------------------------- in a project


@click.command("train-pca", short_help="Learn the main ways the animal's shape changes, from every included "
                                       "recording.")
@settings_flags(*TRAIN_CLASSES)
@_wait_option()
@_stop_option("the PCA from before is kept")
@even_if_out_of_date_option
@common_options
@click.pass_context
def train_pca(ctx, wait, stop_job, even_if_out_of_date, quiet, debug, **_):
    """Learn the components: the main ways the animal's shape changes from frame to frame.

    Run it in the project folder, after extraction. It reads every included recording's extraction and writes
    the components, with their figures, into the project's _pca folder. Settings typed as options are saved to
    the project first; where it runs is the project's computing settings for train-pca. When Extract is out of
    date or running, it asks whether to go ahead with the extractions as they are; without a terminal it stops,
    unless --even-if-out-of-date is given.

    On a cluster the training is one job, and the command returns once it is submitted. Run `moseq2 show-status`
    to see where it stands.
    """
    from moseq2_pca import project as pca

    settings = typed_settings(ctx, TRAIN_CLASSES)
    _in_project("train-pca", lambda project, reporter, **answer: pca.train_pca(project, settings=settings,
                                                                               reporter=reporter, **answer),
                flag="--overwrite-pca-train true", wait=wait, stop_job=stop_job,
                even_if_out_of_date=even_if_out_of_date, quiet=quiet, debug=debug)


@click.command("scores-and-changepoints", short_help="Describe every frame by the components, and find when the "
                                                     "animal switches movement.")
@settings_flags(*SCORES_CLASSES)
@_wait_option()
@_stop_option("whatever it hadn't finished stays as it was")
@even_if_out_of_date_option
@common_options
@click.pass_context
def scores_and_changepoints(ctx, wait, stop_job, even_if_out_of_date, quiet, debug, **_):
    """Describe every frame by the components Train PCA learned, then find the moments the animal switches from one
    movement to the next.

    Run it in the project folder, after Train PCA. It writes the scores and the changepoints, with their figures,
    into the project's _pca folder. Settings typed as options are saved to the project first; where it runs is the
    project's computing settings for scores-and-changepoints. When Train PCA is out of date, it asks whether to go
    ahead with the components as they are; without a terminal it stops, unless --even-if-out-of-date is given.

    On a cluster the step is one job, and the command returns once it is submitted. Run `moseq2 show-status` to
    see where it stands.
    """
    from moseq2_pca import project as pca

    settings = typed_settings(ctx, SCORES_CLASSES)
    _in_project("scores-and-changepoints",
                lambda project, reporter, **answer: pca.scores_and_changepoints(project, settings=settings,
                                                                                reporter=reporter, **answer),
                flag="--overwrite-pca-apply true", wait=wait, stop_job=stop_job,
                even_if_out_of_date=even_if_out_of_date, quiet=quiet, debug=debug)


# ------------------------------------------------------------------------------- on files named


def _named(ctx, extractions, list_file) -> list[str]:
    """The extractions named on the command line, then those ``list_file`` lists."""
    # imported here: a module of moseq2_app.commands imported first imports the others while it is half-imported
    from moseq2_app.commands.extract import files_from

    named = list(extractions)
    if list_file:
        named.extend(files_from(list_file))
    if not named:
        raise click.UsageError("Name at least one extraction, or a list of them with --files-from.", ctx=ctx)
    return named


def _resolved(ctx, cls, config_file, classes):
    """``cls`` resolved from ``config_file`` (nothing when None), with the options typed over it."""
    stage = () if cls.SECTION == "computing" else PCA_STAGE
    config = read_settings(config_file, cls, stage_classes=stage) if config_file else {}
    names = {f for f in cls.__dataclass_fields__}
    return cls.resolve(config=config, explicit={k: v for k, v in typed_settings(ctx, classes).items() if k in names})


def _extractions(function):
    """The arguments every standalone PCA step takes: the extractions, a list of them, and a settings file."""
    function = click.option(
        "--config-file", type=click.Path(exists=True, dir_okay=False), default=None,
        help="A settings file in config.yaml's shape; its pca section, and the cores in the step's computing "
             "settings, are the settings, under any typed as options.")(function)
    function = click.option(
        "--files-from", "list_file", type=click.Path(exists=True, dir_okay=False), default=None,
        help="A text file listing extractions to read, one path per line; lines starting with # and blank lines "
             "are ignored, and a relative path is relative to the file's folder.")(function)
    return click.argument("extractions", nargs=-1, type=click.Path(exists=True, dir_okay=False),
                          metavar="[EXTRACTION]...")(function)


@click.command("train-pca", short_help="Learn the components from the extractions named.")
@_extractions
@click.option("-o", "--output-file", type=click.Path(dir_okay=False), default="pca.h5", show_default=True,
              help="The components file to write; its figures are written beside it.")
@settings_flags(TrainPCAOptions)
@settings_flags(TrainPCAComputing, names=("cores",))
@common_options
@click.pass_context
def standalone_train_pca(ctx, extractions, list_file, config_file, output_file, quiet, debug, **_):
    """Learn the components from the extractions named (each an extraction's results.h5), in the order named,
    on this computer.

    The settings are --config-file's, then the options typed. No project file is read or written.
    """
    from moseq2_pca import steps

    def work(reporter):
        named = _named(ctx, extractions, list_file)
        opts = _resolved(ctx, TrainPCAOptions, config_file, TRAIN_CLASSES)
        computing = _resolved(ctx, TrainPCAComputing, config_file, TRAIN_CLASSES)
        return decided(lambda **answer: steps.train_pca(named, output_file, opts, computing=computing,
                                                        reporter=reporter, **answer),
                       command="standalone train-pca", flag="--overwrite-pca-train true")

    run_step(work, quiet=quiet, debug=debug)


#: What ``moseq2 standalone scores-and-changepoints`` says without ``--pca-file``.
NO_PCA_FILE = ("Give the components to describe the frames by with --pca-file: the pca.h5 `moseq2 standalone "
               "train-pca` writes. In a project they are _pca/pca.h5, which `moseq2 train-pca` writes, and "
               "`moseq2 scores-and-changepoints` reads them from there.")


@click.command("scores-and-changepoints", short_help="Compute the scores and changepoints of the extractions named.")
@_extractions
@click.option("--pca-file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="The components file train-pca wrote (required).")
@click.option("--scores-file", type=click.Path(dir_okay=False), default="pca_scores.h5", show_default=True,
              help="The scores file to write.")
@click.option("--changepoints-file", type=click.Path(dir_okay=False), default="changepoints.h5", show_default=True,
              help="The changepoints file to write; its figure is written beside it.")
@settings_flags(ChangepointsOptions, ApplyPCAOptions)
@settings_flags(ScoresComputing, names=("cores",))
@common_options
@click.pass_context
def standalone_scores_and_changepoints(ctx, extractions, list_file, config_file, pca_file, scores_file,
                                       changepoints_file, quiet, debug, **_):
    """Describe every frame of the extractions named by the components in --pca-file, then find their changepoints,
    on this computer.

    The settings are --config-file's, then the options typed. No project file is read or written.
    """
    from moseq2_pca import steps

    def work(reporter):
        if pca_file is None:
            raise click.UsageError(NO_PCA_FILE, ctx=ctx)
        named = _named(ctx, extractions, list_file)
        apply_opts = _resolved(ctx, ApplyPCAOptions, config_file, SCORES_CLASSES)
        changepoint_opts = _resolved(ctx, ChangepointsOptions, config_file, SCORES_CLASSES)
        computing = _resolved(ctx, ScoresComputing, config_file, SCORES_CLASSES)
        scores = decided(lambda **answer: steps.apply_pca(named, pca_file, scores_file, apply_opts,
                                                          computing=computing, reporter=reporter, **answer),
                         command="standalone scores-and-changepoints", flag="--overwrite-pca-apply true")
        if scores.scores_file is None:
            return None
        return steps.compute_changepoints(named, pca_file, changepoints_file, changepoint_opts,
                                          scores_file=str(scores.scores_file), computing=computing, reporter=reporter)

    run_step(work, quiet=quiet, debug=debug)


@click.command("clip-scores", short_help="Copy a scores file without the first (or last) frames of each recording.")
@described_argument("scores_file", type=click.Path(exists=True, dir_okay=False), metavar="SCORES_FILE",
                    missing="the scores file to clip: the .h5 `moseq2 scores-and-changepoints` writes "
                            "(_pca/pca_scores.h5 in a project).")
@described_argument("clip_samples", type=int, metavar="FRAMES",
                    missing="the number of frames to clip from the start of each recording's scores (from the end "
                            "with --from-end).")
@settings_flags(ClipScoresOptions)
@common_options
@click.pass_context
def clip_scores(ctx, scores_file, clip_samples, quiet, debug, **_):
    """Copy SCORES_FILE (the scores file scores-and-changepoints wrote) without the first FRAMES frames of each
    recording, or the last with --from-end, as <name>_clip.h5 beside it."""
    from moseq2_pca.helpers.wrappers import clip_scores_wrapper

    opts = ClipScoresOptions.resolve(explicit=typed_settings(ctx, (ClipScoresOptions,)))
    run_step(lambda reporter: clip_scores_wrapper(str(Path(scores_file)), clip_samples, opts.from_end),
             quiet=quiet, debug=debug)


STEPS = (train_pca, scores_and_changepoints)
STANDALONE = (standalone_train_pca, standalone_scores_and_changepoints, clip_scores)
HIDDEN = ()
