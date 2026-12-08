"""The settings of fitting a model and of labelling with one, and where a fit runs, declared once.

One class per computation. Each field carries its default, its command-line
flags, its click type, its one plain-language help text and, for a setting the
Fit model step's GUI shows, its control (``moseq2_common.options.Control``); the
``moseq2`` commands' options, the notebook's GUI and the settings docs are all
made from these. The files a step reads and writes are not settings: they are
its arguments.

``FitOptions`` and ``ApplyOptions`` read ``config.yaml``'s ``model`` section
(``MODEL_STAGE``). A fit aims for a syllable length: ``target_duration``, in
seconds, or, when it is None, the median time between the project's
changepoints, which ``--target-duration median`` and the GUI's choice of the
changepoints' median set (``TargetDuration``, ``MEDIAN``). After every round the
fit multiplies kappa, the setting that decides how long syllables last, by that
length over the labels' median syllable length. A ``kappa`` set holds kappa at
that value for the whole fit instead. Where a fit runs is ``config.yaml``'s
``computing.fit-model`` block (``FitComputing``, ``COMPUTING``);
``FIT_JOB_CPUS`` and ``wall_time_hours`` size a fit's cluster job, and GPUs are
asked for only by a fit on the cluster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import click

from moseq2_common.computing import ComputingOptions
from moseq2_common.errors import ExpectedError
from moseq2_common.options import Control, Options, option

__all__ = ["COMPUTING", "FIT_JOB_CPUS", "MEDIAN", "MODEL_STAGE", "SECONDS_PER_FRAME_ROUND", "ApplyOptions",
           "FitComputing", "FitOptions", "TargetDuration", "check_targets", "wall_time_hours"]

#: What ``--target-duration`` takes, and the GUI's target holds, for the median time between the changepoints:
#: ``target_duration`` None.
MEDIAN = "median"

#: The target syllable lengths a person can set, in seconds.
TARGET_RANGE = (0.1, 2)


class TargetDuration(click.ParamType):
    """``--target-duration``: seconds from ``minimum`` to ``maximum``, or ``median`` (``MEDIAN``) for the median
    time between the changepoints, which is None, the setting's default."""

    name = "seconds"

    def __init__(self, minimum: float, maximum: float):
        self.minimum, self.maximum = minimum, maximum

    def to_info_dict(self) -> dict:
        return {**super().to_info_dict(), "min": self.minimum, "max": self.maximum}

    def __repr__(self) -> str:
        return f"TargetDuration({self.minimum!r}, {self.maximum!r})"

    def convert(self, value, param, ctx):
        if value is None or (isinstance(value, str) and value.strip().lower() == MEDIAN):
            return None
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            # Claude's draft, for John
            self.fail(f"{value!r} is neither a number of seconds nor `median` (the median time between the "
                      "changepoints).", param, ctx)
        return click.FloatRange(self.minimum, self.maximum).convert(seconds, param, ctx)


@dataclass(frozen=True, kw_only=True)
class FitOptions(Options):
    """Fit model: the AR-HMM fitted to the PC scores, and the syllable length it aims for."""

    SECTION = "model"

    # Its control is Fit model's own (``target`` in fit.js): the changepoints' median, or a length set in seconds.
    target_duration: float | None = option(
        None, "--target-duration", type=TargetDuration(*TARGET_RANGE),
        help="The median syllable length the fit aims for, in seconds, or median for the median time between the "
             "changepoints Scores and changepoints found, which is the default.",
        control=Control("target", "Target syllable length", minimum=TARGET_RANGE[0], maximum=TARGET_RANGE[1],
                        step=0.05, unit="seconds",
                        help="The median length you want syllables to have; the fit finds the setting that "
                             "gives it."))
    kappa: float | None = option(
        None, "--kappa", "-k", type=float,
        help="Hold kappa, the setting that decides how long syllables last, at this value for the whole fit, "
             "instead of finding it from the target syllable length. Larger values give longer syllables.")
    num_iter: int = option(
        300, "--num-iter", "-n", type=int,
        help="How many rounds of fitting to run; more settle the model further and take longer.",
        control=Control("number", "Fitting rounds", minimum=10, maximum=2000,
                        help="More rounds settle the model further and take longer."))
    robust: bool = option(
        True, "--robust/--no-robust", is_flag=True,
        help="Fit the robust model, which keeps a few unusual frames from getting syllables of their own.",
        control=Control("toggle", "Tolerate unusual frames",
                        help="Keeps a few odd frames from getting syllables of their own."))
    separate_trans: bool = option(
        False, "--separate-trans", is_flag=True,
        help="Fit each group its own transitions between syllables (the groups config.yaml gives the "
             "recordings).")
    nlags: int = option(3, "--nlags", type=int,
                        help="How many frames back each frame is predicted from.")
    noise_level: float = option(0, "--noise-level", type=float,
                                help="The spread of the random noise added to the scores before fitting; 0 for "
                                     "none.")
    alpha: float = option(5.7, "--alpha", "-a", type=float,
                          help="How evenly the model spreads frames across syllables; rarely changed.")
    gamma: float = option(1e3, "--gamma", "-g", type=float,
                          help="How many syllables the model tends to use; rarely changed.")
    percent_split: int = option(0, "--percent-split", type=int,
                                help="The percentage of each recording's frames, from its end, kept out of the "
                                     "fit to check it against, when no recordings are held out; 0 for none.")
    whiten: str = option("all", "--whiten", "-w", type=str,
                         help="How the scores are whitened before fitting: all (over every recording together), "
                              "each (each recording on its own) or none.")
    npcs: int = option(10, "--npcs", type=int, help="How many of the first components the model is fitted to.")
    max_states: int = option(100, "--max-states", "-m", type=int,
                             help="The most syllables the model can use.")
    save_model: bool = option(True, "--save-model", type=bool,
                              help="Save the model itself in the model file, so it can label other recordings.")
    e_step: bool = option(False, "--e-step", is_flag=True,
                          help="Also save how likely each syllable is at every frame of every recording.")
    var_name: str = option("scores", "--var-name", type=str,
                           help="Where the scores are inside the scores file.")
    nfolds: int = option(5, "--nfolds", type=int,
                         help="Into how many parts the recordings are split when some are held out; one part is "
                              "held out.")
    hold_out_seed: int = option(-1, "--hold-out-seed", type=int,
                                help="The random seed that picks the recordings held out; -1 picks differently "
                                     "each time.")
    hold_out: bool = option(False, "--hold-out", is_flag=True,
                            help="Hold out some recordings (one part of nfolds) to check the fit against.")


@dataclass(frozen=True, kw_only=True)
class ApplyOptions(Options):
    """Labelling recordings with a model fitted before."""

    SECTION = "model"

    var_name: str = option("scores", "--var-name", type=str,
                           help="Where the scores are inside the scores file.")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def check_targets(opts: FitOptions, where: str) -> None:
    """Stop when ``kappa`` or ``target_duration`` holds something other than a positive number: a settings file
    written by hand, or 1.x's ``kappa: scan``. ``where`` names the section that holds them, such as "the `model`
    section of /data/proj/config.yaml" (Claude's drafts)."""
    if opts.kappa is not None and not _number(opts.kappa):
        raise ExpectedError(
            f"`kappa` is {opts.kappa!r} in {where}, and a fit holds kappa at one positive number.",
            fix="delete `kappa` there to have the fit find kappa for the target syllable length, or set it to a "
                "number to hold kappa at it for the whole fit.")
    if opts.target_duration is not None and not _number(opts.target_duration):
        raise ExpectedError(
            f"`target_duration` is {opts.target_duration!r} in {where}, and it is the median syllable length the "
            "fit aims for, in seconds.",
            fix="set it to a number of seconds, such as 0.4, or delete it to aim for the median time between the "
                "changepoints.")


#: The CPU cores a fit's cluster job asks for (Claude's draft).
FIT_JOB_CPUS = 8

#: Seconds one round of fitting takes per frame: the robust model on 719,372 frames took 22 s a round (jax-moseq
#: 0.3.9, float32).
SECONDS_PER_FRAME_ROUND = 22 / 719_372


def wall_time_hours(frames: int, rounds: int) -> int:
    """The time a fit's cluster job asks for when ``wall_time`` is ``auto``: three times what ``frames`` frames
    take for ``rounds`` rounds at ``SECONDS_PER_FRAME_ROUND``, in whole hours, at least one."""
    return max(1, math.ceil(3 * frames * rounds * SECONDS_PER_FRAME_ROUND / 3600))


@dataclass(frozen=True, kw_only=True)
class FitComputing(ComputingOptions):
    """Where Fit model runs: ``config.yaml``'s ``computing.fit-model`` block."""

    STEP = "fit-model"

    gpus: int = option(
        0, "--gpus", type=int,
        help="How many GPUs a fit on the cluster asks its job for (--gres=gpu:N); 0 fits on CPUs. The fit stops "
             "when the job finds none. A fit on this computer asks for none.",
        control=Control("number", "GPUs", minimum=0, maximum=8,
                        help="Fitting is faster on a GPU; a cluster job can ask for one.",
                        show_if=("cluster_type", "slurm")))


#: The classes of the model steps, whose fields config.yaml's ``model`` section may set.
MODEL_STAGE = (FitOptions, ApplyOptions)

#: Where each model step runs, by its ``computing`` block.
COMPUTING = (FitComputing,)
