"""The settings of each PCA step, and where each runs, declared once.

One class per computation (``TrainPCAOptions``, ``ApplyPCAOptions``,
``ChangepointsOptions``, ``ClipScoresOptions``). Each field carries its default,
its command-line flags, its click type, its one plain-language help text and,
for a setting a step's GUI shows, its control (``moseq2_common.options.Control``);
the ``moseq2`` commands' options, the notebook's GUIs and the settings docs are
all made from these. The files a step reads and writes are not settings: they are
its arguments.

The three computations' classes read ``config.yaml``'s ``pca`` section
(``PCA_STAGE``), whose height range and chunk size are PCA's own, apart from
extraction's. Where a step runs is a block of its own under ``config.yaml``'s
``computing`` section (``COMPUTING``): ``computing.train-pca`` for Train PCA and
``computing.scores-and-changepoints`` for Scores and changepoints, which runs
both the scores and the changepoints. ``dask_settings`` turns a block into the
settings dask starts its cluster with.
"""

from __future__ import annotations

from dataclasses import dataclass

import click

from moseq2_common.computing import ComputingOptions, available_cores, hours
from moseq2_common.options import Control, Options, option, with_control


@dataclass(frozen=True, kw_only=True)
class PCAInputOptions(Options):
    """How the extracted frames are read."""

    SECTION = "pca"

    chunk_size: int = option(4000, '--chunk-size', type=int,
                             help="How many frames are read and worked on at a time; fewer use less memory.")
    h5_path: str = option('/frames', '--h5-path', type=str,
                          help="Where the frames are inside each extraction's .h5 file.")
    h5_mask_path: str = option('/frames_mask', '--h5-mask-path', type=str,
                               help="Where the masks of the parts of the mouse hidden from the camera are inside "
                                    "each extraction's .h5 file, for missing-data PCA.")


_DASK_CACHE_HELP = ("The folder dask moves data to when its workers run out of memory (by default, the folder the "
                    "step writes to: _pca in the project folder).")


@dataclass(frozen=True, kw_only=True)
class DaskOptions(Options):
    """How the dask cluster a PCA step runs on is run, wherever it runs (``COMPUTING`` says where)."""

    SECTION = "pca"

    dask_cache_path: str | None = option(None, '--dask-cache-path', '-d', type=click.Path(), help=_DASK_CACHE_HELP)
    dask_port: str = option('8787', '--dask-port', type=str,
                            help="The port of dask's dashboard, a web page that shows the work as it runs.")
    processes: int = option(1, '-p', '--processes', type=int,
                            help="How many dask processes each cluster job runs.")
    timeout: float = option(5, '--timeout', type=float,
                            help="How many minutes to wait for dask's workers to start before going on.")


@dataclass(frozen=True, kw_only=True)
class TrainPCAOptions(PCAInputOptions, DaskOptions):
    """Train PCA: learn the components."""

    gaussfilter_space: tuple = option((1.5, 1), '--gaussfilter-space', type=(float, float),
                                      help="How much each frame is blurred before training, as the width of a "
                                           "Gaussian in pixels across and down.")
    gaussfilter_time: float = option(0, '--gaussfilter-time', type=float,
                                     help="How much each pixel is smoothed over time before training, as the width "
                                          "of a Gaussian in frames; 0 for none.")
    medfilter_space: tuple = option((0,), '--medfilter-space', type=int, multiple=True,
                                    help="The size, in pixels, of a median filter applied to each frame before "
                                         "training; 0 for none.")
    medfilter_time: tuple = option((0,), '--medfilter-time', type=int, multiple=True,
                                   help="The length, in frames, of a median filter applied to each pixel over time "
                                        "before training; 0 for none.")
    missing_data: bool = option(False, '--missing-data', is_flag=True, type=bool,
                                help="Allow for parts of the mouse hidden from the camera by cables or implants, "
                                     "using each extraction's masks (missing-data PCA).",
                                control=Control("toggle", "Allow for a hidden mouse",
                                                help="Turn on if cables or implants hide part of the mouse in many "
                                                     "frames."))
    missing_data_iters: int = option(10, '--missing-data-iters', type=int,
                                     help="How many rounds missing-data PCA takes to fill in the hidden parts.")
    mask_threshold: float = option(-16, '--mask-threshold', type=float,
                                   help="For missing-data PCA: a pixel whose mask value is below this counts as "
                                        "hidden.")
    mask_height_threshold: float = option(5, '--mask-height-threshold', type=float,
                                          help="For missing-data PCA: a pixel counts as hidden only when it is "
                                               "higher than this above the floor, in mm.")
    min_height: int = option(10, '--min-height', type=int,
                             help="Pixels lower than this above the floor, in mm, are set to the floor before "
                                  "training.")
    max_height: int = option(120, '--max-height', type=int,
                             help="Pixels higher than this above the floor, in mm, are set to the floor before "
                                  "training.")
    tailfilter_size: tuple = option((9, 9), '--tailfilter-size', type=(int, int),
                                    help="The size, in pixels across and down, of the filter that takes the tail "
                                         "out of each frame.")
    tailfilter_shape: str = option('ellipse', '--tailfilter-shape', type=str,
                                   help="The shape of the filter that takes the tail out of each frame: ellipse, "
                                        "rect or cross.")
    use_fft: bool = option(False, '--use-fft', type=bool, is_flag=True,
                           help="Train on each frame's 2D Fourier transform instead of the frame itself.")
    train_on_subset: float = option(1, '--train-on-subset', type=float,
                                    help="The share of the frames training uses, from 0.01 to 1; 1 uses them all.",
                                    control=Control("number", "Frames to train on", minimum=1, maximum=100,
                                                    unit="% of frames", shown_as="percent",
                                                    help="Training on a share of the frames is faster for very "
                                                         "large projects."))
    recon_pcs: int = option(10, '--recon-pcs', type=int,
                            help="How many components missing-data PCA fills in the hidden parts with.")
    rank: int = option(25, '--rank', type=int,
                       help="How many components PCA finds: ways the mouse's shape changes from frame to frame. "
                            "Later steps use the first few.",
                       control=Control("number", "Components to compute", minimum=5, maximum=100,
                                       help="How many ways of changing shape PCA finds. Later steps use the first "
                                            "few."))
    local_processes: bool = option(False, '--local-processes', type=bool,
                                   help="On this computer, run each dask worker as a process of its own rather than "
                                        "as a thread.")
    overwrite_pca_train: bool = option(False, '--overwrite-pca-train', type=bool, setting=False,
                                       help="Replace components trained before without asking, for this run.")


@dataclass(frozen=True, kw_only=True)
class ApplyPCAOptions(PCAInputOptions, DaskOptions):
    """The PC scores: each frame described by the components."""

    pca_path: str = option('/components', '--pca-path', type=str,
                           help="Where the components are inside the components file.")
    verbose: bool = option(False, '--verbose', '-v', is_flag=True, setting=False,
                           help="Name each extraction as it is read.")
    overwrite_pca_apply: bool = option(False, '--overwrite-pca-apply', type=bool, setting=False,
                                       help="Replace scores computed before without asking, for this run.")


@dataclass(frozen=True, kw_only=True)
class ChangepointsOptions(PCAInputOptions, DaskOptions):
    """The changepoints: the moments the mouse switches from one movement to the next."""

    pca_path: str = option('/components', '--pca-path', type=str,
                           help="Where the components are inside the components file.")
    neighbors: int = option(1, '--neighbors', type=int,
                            help="How many frames on each side a peak in the rate of change must stand above to "
                                 "count as a switch.")
    threshold: float = option(.5, '--threshold', type=float,
                              help="How big a change counts as a switch: the height a peak in the rate of change "
                                   "must reach. Lower finds more, smaller changes; higher finds fewer, bigger ones.",
                              control=Control("number", "How big a change counts", minimum=0.1, maximum=2, step=0.1,
                                              help="Lower finds more, smaller changes; higher finds fewer, bigger "
                                                   "ones."))
    klags: int = option(6, '-k', '--klags', type=int,
                        help="How many frames apart the frames compared for change are.")
    sigma: float = option(3.5, '-s', '--sigma', type=float,
                          help="Half-width of the smoothing window in frames, rounded down to whole frames. "
                               "The Gaussian inside it has a standard deviation of 1.5 frames. Also sets how "
                               "many frames are trimmed from each end of the changepoint curve (6 x sigma).",
                          control=Control("number", "Smoothing over time", minimum=0, maximum=10, step=0.5,
                                          unit="frames",
                                          help="Smooths the description over this many frames before looking for "
                                               "changes."))
    # -d is --dims here, as click resolved 1.5.0's two uses of it, so --dask-cache-path has no short flag
    dask_cache_path: str | None = option(None, '--dask-cache-path', type=click.Path(), help=_DASK_CACHE_HELP)
    dims: int = option(300, '-d', '--dims', type=int,
                       help="How many random projections of each frame the change finder looks at.",
                       control=Control("number", "Detail used", minimum=10, maximum=600,
                                       unit="random projections",
                                       help="How much of each frame's description the change finder looks at."))
    verbose: bool = option(False, '--verbose', '-v', is_flag=True, setting=False,
                           help="Name each extraction as it is read.")


@dataclass(frozen=True, kw_only=True)
class ClipScoresOptions(Options):
    """``moseq2 standalone clip-scores``."""

    from_end: bool = option(False, '--from-end', type=bool, is_flag=True,
                            help="Clip the frames from the end of each recording's scores instead of its start.")


_WORKERS_HELP = "How many cluster jobs the work is split across."
_PCA_WALL_TIME_HELP = ("How long each cluster job may run before the cluster stops it, as hours:minutes:seconds "
                       "(such as 6:00:00).")


def _pca_wall_time():
    return option("6:00:00", "--wall-time", type=str, help=_PCA_WALL_TIME_HELP,
                  control=Control("number", "Time per job", minimum=1, maximum=72, unit="hours", shown_as="hours",
                                  help="How long each job may run before the cluster stops it.",
                                  show_if=("cluster_type", "slurm")))


def _workers(what: str):
    return option(8, "--nworkers", "-n", type=int, help=_WORKERS_HELP,
                  control=Control("number", "Jobs at once", minimum=1, maximum=64,
                                  help=f"{what} the work across this many cluster jobs.",
                                  show_if=("cluster_type", "slurm")))


def _prefix():
    """``prefix`` as every step declares it (``ComputingOptions``), shown by the PCA steps' GUIs on the cluster."""
    return with_control(ComputingOptions, "prefix",
                        Control("text", "Commands before each job", placeholder="none",
                                show_if=("cluster_type", "slurm")))


@dataclass(frozen=True, kw_only=True)
class TrainPCAComputing(ComputingOptions):
    """Where Train PCA runs: ``config.yaml``'s ``computing.train-pca`` block."""

    STEP = "train-pca"

    nworkers: int = _workers("Training splits")
    memory: str = option(
        "40GB", "--memory", type=str, help="How much memory each cluster job asks for, such as 40GB.",
        control=Control("number", "Memory per job", minimum=2, maximum=512, unit="GB", shown_as="gigabytes",
                        help="How much memory each cluster job asks for.", show_if=("cluster_type", "slurm")))
    wall_time: str = _pca_wall_time()
    prefix: str = _prefix()


@dataclass(frozen=True, kw_only=True)
class ScoresComputing(ComputingOptions):
    """Where Scores and changepoints runs: ``config.yaml``'s ``computing.scores-and-changepoints`` block."""

    STEP = "scores-and-changepoints"

    nworkers: int = _workers("Scores and changepoints split")
    wall_time: str = _pca_wall_time()
    prefix: str = _prefix()


#: The classes of the PCA computations, whose fields config.yaml's ``pca`` section may set.
PCA_STAGE = (TrainPCAOptions, ApplyPCAOptions, ChangepointsOptions)

#: Where each PCA step runs, by its ``computing`` block.
COMPUTING = (TrainPCAComputing, ScoresComputing)


def dask_settings(computing: ComputingOptions) -> dict:
    """The settings dask starts a step's cluster with, from where the step runs (``computing``).

    On this computer, a local cluster of one single-threaded worker per core the step may use (``cores``; every
    core this process may use when it is None). On a SLURM cluster, ``nworkers`` jobs of one core each, in
    ``partition``, each with ``memory`` and ``wall_time`` (the step's default time when it is ``auto``), written
    as SLURM's ``HH:MM:SS``, and running ``prefix`` before its worker.
    """
    if computing.cluster_type == "slurm":
        time = hours(computing.wall_time)
        if time is None:
            time = hours(type(computing)().wall_time)
        seconds = int(round(time * 3600))
        wall_time = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
        settings = {"cluster_type": "slurm", "queue": computing.partition, "nworkers": computing.nworkers,
                    "cores": 1, "memory": computing.memory, "wall_time": wall_time}
        if computing.prefix:
            settings["job_script_prologue"] = [computing.prefix]
        return settings
    return {"cluster_type": "local", "nworkers": computing.cores or available_cores(), "cores": 1, "processes": 1}
