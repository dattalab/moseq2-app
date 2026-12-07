"""``moseq2 find-roi`` in a project, and ``moseq2 standalone find-roi`` on recordings named.

``moseq2 find-roi RECORDING`` finds one recording's arena and background in the
project in the working folder (``moseq2_extract.project.find_roi``), as
extraction will find them: the settings are ``config.yaml``'s, with the
recording's entry in ``session_config.yaml`` (the arena tool's) over them.
Settings typed as options are saved first, as ``moseq2 extract`` saves its own
(``moseq2_extract.project.save_extract_settings``): arena settings to the
recording's entry, the rest to the project's settings. The images go into the
recording's session folder in ``aggregate_results/``, where its extraction
goes. ``moseq2 standalone find-roi RECORDING ...`` finds the arena of each
recording named (on the command line, or listed one per line in
``--files-from``) with one set of settings (``--config-file``'s, then the
flags), each into ``proc/`` beside it, reading and writing no project file
(``moseq2_extract.steps.find_roi``).
"""

from __future__ import annotations

import click

from moseq2_app.cli import common_options, project_here, run_step, settings_flags, typed_settings
from moseq2_common.errors import ExpectedError
from moseq2_common.options import described_argument, read_settings, setting_fields
from moseq2_common.project import check_not_old
from moseq2_extract.options import EXTRACT_STAGE, RoiOptions

ORDER = 20

#: The settings finding an arena takes, in their declaration order (``RoiOptions``).
ROI_SETTINGS = setting_fields(RoiOptions)

#: What ``moseq2 standalone find-roi`` says to do when ``--output-dir`` is given with several recordings (W22).
W22_FIX = ("leave out --output-dir to write each recording's outputs into proc/ beside it, or find one recording's "
           "arena per command.")


@click.command("find-roi", short_help="Find a recording's arena and background, as extraction will.")
@described_argument(
    "recording", type=click.Path(exists=True),
    missing="the depth recording to find the arena in: a .dat, .avi, .mkv or .tar.gz file, which in a project sits "
            "in its session's folder. Give its path, for example `moseq2 find-roi session_1/depth.avi` from the "
            "project folder.")
@settings_flags(RoiOptions, names=ROI_SETTINGS)
@common_options
@click.pass_context
def find_roi(ctx, recording, quiet, debug, **_):
    """Find the arena and the background of RECORDING, as extraction will, and save their images.

    Run it in the project folder. The settings are the project's, with the recording's own arena settings over
    them. Settings typed as options are saved first: arena settings to the recording, everything else to the
    project's settings. The images go into the recording's folder in the project's aggregate_results, beside
    its extraction.
    """
    from moseq2_extract import project as extraction
    from moseq2_extract.session_config import recording_entry

    typed = typed_settings(ctx, (RoiOptions,))

    def work(reporter):
        project = project_here("find-roi")
        check_not_old(project.folder)
        if typed:
            extraction.save_extract_settings(project, typed, [recording])
        config = read_settings(project.config_file, RoiOptions, stage_classes=EXTRACT_STAGE)
        opts = RoiOptions.resolve(config=config, entry=recording_entry(project, recording), explicit=typed)
        return extraction.find_roi(project, recording, opts, reporter=reporter)

    run_step(work, quiet=quiet, debug=debug)


@click.command("find-roi", short_help="Find the arena of each recording named, into proc/ beside it.")
@click.argument("recordings", nargs=-1, type=click.Path(exists=True), metavar="[RECORDING]...")
@click.option("--files-from", "list_file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="A text file listing recordings, one path per line; lines starting with # and blank lines are "
                   "ignored, and a relative path is relative to the file's folder.")
@click.option("--config-file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="A settings file in config.yaml's shape; its extract section and camera_type are the settings, "
                   "under any typed as options.")
@click.option("--output-dir", type=click.Path(), default=None,
              help="The folder for the images of the one recording named, relative to the recording's folder.")
@settings_flags(RoiOptions, names=("progress_bar", *ROI_SETTINGS))
@common_options
@click.pass_context
def standalone_find_roi(ctx, recordings, list_file, config_file, output_dir, quiet, debug, **_):
    """Find the arena and the background of each recording named, with one set of settings, and save their
    images into proc/ beside it.

    The settings are --config-file's, then the options typed. No project file is read or written.
    """
    # imported here: moseq2_app.cli imports every module of this package as it starts, this one among them
    from moseq2_app.commands.extract import files_from
    from moseq2_extract import steps

    typed = typed_settings(ctx, (RoiOptions,))
    named = list(recordings)

    def work(reporter):
        if list_file:
            named.extend(files_from(list_file))
        if not named:
            raise click.UsageError("Name at least one recording, or a list of them with --files-from.", ctx=ctx)
        if output_dir is not None and len(named) > 1:
            raise ExpectedError(f"`--output-dir` names one recording's output folder, and {len(named)} recordings "
                                "were given.", fix=W22_FIX)
        config = read_settings(config_file, RoiOptions, stage_classes=EXTRACT_STAGE) if config_file else {}
        opts = RoiOptions.resolve(config=config, explicit=typed)
        return [steps.find_roi(recording, output_dir, opts, reporter=reporter) for recording in named]

    run_step(work, quiet=quiet, debug=debug)


STEPS = (find_roi,)
STANDALONE = (standalone_find_roi,)
HIDDEN = ()
