"""The settings of each extraction step, declared once.

One class per step. Each field carries its default, its command-line flags, its
click type, its one plain-language help text and, for a setting a step's GUI
shows, its control (``moseq2_common.options.Control``); the command line, the
GUI and the settings docs are all made from these. The paths a step works on
(the recordings, ``--output-dir``, ``--output-file``) and ``--config-file`` are
not settings: they are the steps' arguments.

- ``CameraOptions``: the camera, ``camera_type``, read from ``config.yaml``'s top
  level. Extraction reads each recording's lens from the recording itself
  (``moseq2_extract.depth.intrinsics``); Setup shows the camera.
- ``CableOptions``: whether the animals wear a cable or an implant,
  ``tethered``, read from ``config.yaml``'s top level by every class that
  inherits it. It picks the extraction's track (``moseq2_extract.depth.run``).
- ``ProjectOptions``: the project's own settings, at ``config.yaml``'s top level
  (``SECTION`` ``""``): the camera, ``tethered``, and which recordings every
  step after extraction leaves out (``exclude``).
- ``ExtractOptions``: the extraction: ``tethered``, the frames it covers
  (``frame_trim``, ``num_frames``) and what happens to a ``.dat`` recording
  afterwards. Everything else extraction needs (the animal's size, the output
  crop, the arena, the background, the heights kept) it measures from each
  recording (``moseq2_extract.depth.probe``). ``threads``, ``compress_threads``
  and ``skip_completed`` are one-run switches: a project's extraction sets the
  threads from where it runs (``ExtractComputing``), and ``moseq2 standalone
  extract`` takes them as flags.
- ``RecordingsOptions``: which files in the project folder are recordings.
- ``DiagnosticsOptions``: the mouse height under which extraction diagnostics
  takes a recording's first frames to hold no mouse.
- ``ExtractComputing``: where extraction runs, ``config.yaml``'s
  ``computing.extract`` block (``moseq2_common.computing``).
- ``ConvertOptions``, ``CopySliceOptions``: the video utilities, which read no
  settings file.

Every class here but the utilities' and the computing block reads
``config.yaml``'s ``extract`` section (``EXTRACT_STAGE``), and the project's
settings it declares from its top level.
"""

from __future__ import annotations

from dataclasses import dataclass

import click

from moseq2_common.computing import ComputingOptions
from moseq2_common.options import Control, Options, option
from moseq2_extract.recordings import DEFAULT_MAX_DEPTH, RECORDING_EXTENSIONS

#: The cameras Setup offers, and what each is called.
CAMERAS = (("auto", "Detect automatically"), ("kinect", "Kinect v2"), ("azure", "Azure Kinect or Orbbec Femto"))

#: Whether the animals wear a cable, as Setup offers it (Claude's draft labels, for John).
CABLES = ((False, "No cable"), (True, "Cable or implant"))


@dataclass(frozen=True, kw_only=True)
class CameraOptions(Options):
    """The camera the recordings were made with, at ``config.yaml``'s top level."""

    SECTION = ""

    camera_type: str = option(
        "auto", "--camera-type", type=click.Choice(["auto", "kinect", "azure", "realsense"]),
        help="The camera the recordings were made with: kinect (a Kinect v2), azure (an Azure Kinect or Orbbec "
             "Femto), realsense, or auto to tell it from each recording. Extraction reads each recording's lens "
             "from the recording itself: an .mkv's calibration, or the camera its frame size belongs to.",
        control=Control("choice", "Camera", choices=CAMERAS, link="Supported cameras and recording formats",
                        help="The depth camera your recordings were made with."),
    )


@dataclass(frozen=True, kw_only=True)
class CableOptions(Options):
    """Whether the animals wear a cable or an implant, at ``config.yaml``'s top level."""

    SECTION = ""

    # the help is Claude's draft, for John
    tethered: bool = option(
        False, "--cable/--no-cable", is_flag=True,
        help="Whether the animals wear a cable or an implant. --cable extracts every recording with the cabled "
             "track, which tells the cable from the animal and repairs the parts of the body it hides; "
             "--no-cable extracts them with the untethered track. Setup suggests one from the recordings.",
        control=Control("choice", "Animals", choices=CABLES, link="Why do you need to know what my animals are?",
                        help="Whether your animals wear a cable or an implant, which decides how they are "
                             "extracted."))


@dataclass(frozen=True, kw_only=True)
class ProjectOptions(CameraOptions, CableOptions):
    """The project's own settings, at ``config.yaml``'s top level."""

    SECTION = ""

    exclude: tuple = option(
        (), "--exclude", type=str, multiple=True,
        help="A recording to leave out of every step after extraction, by its path in the project folder (such as "
             "cohort1/mouse_1/depth.avi); give it once per recording. It adds to the recordings already left out.",
        control=Control("checklist", "Included", link="How a MoSeq2 project is organized",
                        help="Untick a recording to leave it out of every step."))


@dataclass(frozen=True, kw_only=True)
class ExtractOptions(CableOptions):
    """``extract``: which track, which frames, and what happens to a ``.dat`` recording afterwards."""

    SECTION = "extract"

    frame_trim: tuple = option((0, 0), "--frame-trim", type=(int, int),
                               help="How many frames to leave out at the start and at the end of each recording.")
    num_frames: int | None = option(None, "--num-frames", "-n", type=int,
                                    help="Extract only this many frames of each recording; left empty, every frame.")
    threads: int = option(4, "--threads", type=int, setting=False,
                          help="How many threads read the recording and run the networks.")
    skip_completed: bool = option(False, "--skip-completed", is_flag=True, setting=False,
                                  help="Leave a recording whose extraction has finished as it is.")
    compress: bool = option(False, "--compress", type=bool,
                            help="After extracting a .dat recording, save it as an .avi about 8 times smaller.")
    compress_chunk_size: int = option(3000, "--compress-chunk-size", type=int,
                                      help="How many frames are compressed at a time.")
    compress_threads: int = option(3, "--compress-threads", type=int, setting=False,
                                   help="How many threads compress a .dat recording into an .avi.")


@dataclass(frozen=True, kw_only=True)
class RecordingsOptions(Options):
    """Which files in the project folder are recordings."""

    SECTION = "extract"

    extensions: tuple = option(RECORDING_EXTENSIONS, "--extensions", type=str, multiple=True,
                               help="The kinds of recording file to look for, by extension; repeat it for each.")
    max_depth: int = option(DEFAULT_MAX_DEPTH, "--max-depth", type=int,
                            help="How many folders below the project folder to look in for recordings.")


@dataclass(frozen=True, kw_only=True)
class DiagnosticsOptions(Options):
    """Extraction diagnostics' settings."""

    SECTION = "extract"

    mouse_threshold: float = option(
        0, "--mouse-threshold", type=float,
        help="A recording whose first frames average no more than this height, in mm, holds no mouse there.")


#: Where extraction runs, as the Extract step offers it.
_WALL_TIMES = (("auto", "From each recording's length"), (2, "2 hours"), (4, "4 hours"), (12, "12 hours"))


@dataclass(frozen=True, kw_only=True)
class ExtractComputing(ComputingOptions):
    """Where extraction runs: ``config.yaml``'s ``computing.extract`` block."""

    STEP = "extract"

    wall_time: str = option(
        "auto", "--wall-time", type=str,
        help="How long each cluster job may run before the cluster stops it, as hours:minutes:seconds (such as "
             "4:00:00), or auto for a time from its recording's length and track, at least an hour.",
        control=Control("choice", "Time per job", choices=_WALL_TIMES, shown_as="hours",
                        help="How long each cluster job may run before the cluster stops it.",
                        show_if=("cluster_type", "slurm")))


@dataclass(frozen=True, kw_only=True)
class ConvertOptions(Options):
    """``convert-raw-to-avi``."""

    mapping: str = option("DEPTH", "-m", "--mapping", type=str,
                          help="Which of the recording's video streams holds the depth: DEPTH, or the stream's "
                               "number.")
    threads: int = option(8, "-t", "--threads", type=int, help="How many threads compress the video.")
    delete: bool = option(False, "--delete", is_flag=True,
                          help="Delete the .dat recording once its compressed copy has been checked.")
    fps: float = option(30, "--fps", type=float, help="The video's frame rate, in frames per second.")
    chunk_size: int = option(3000, "-b", "--chunk-size", type=int, help="How many frames are copied at a time.")


@dataclass(frozen=True, kw_only=True)
class CopySliceOptions(ConvertOptions):
    """``copy-slice``."""

    copy_slice: tuple = option((0, 1000), "-c", "--copy-slice", type=(int, int),
                               help="The first frame to copy and the frame to stop before.")
    overwrite: bool = option(False, "--overwrite", is_flag=True, setting=False,
                             help="Replace the file to write when it already exists, without asking.")


#: The classes of the extraction steps, whose fields config.yaml's ``extract`` section may set.
EXTRACT_STAGE = (ExtractOptions, RecordingsOptions, DiagnosticsOptions)

#: The computing blocks of the extraction steps, which ``moseq2_extract.steps.generate_config`` writes under
#: ``computing``.
COMPUTING = (ExtractComputing,)
