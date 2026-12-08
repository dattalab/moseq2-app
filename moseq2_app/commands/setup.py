"""``moseq2 setup``, ``moseq2 standalone generate-config`` and ``moseq2 standalone download-flip-classifier``.

``moseq2 setup`` is the Setup step in the working folder
(``moseq2_extract.project.set_up``): it writes the folder's ``config.yaml`` when
there is none, making it a project, and saves the project settings typed
(``--camera-type``, ``--animals``; ``--exclude KEY`` leaves a recording out and
``--include KEY`` takes it back, each named by its path in the project;
``--trained-model PATH`` and ``--trained-pca PATH`` name a model fitted before
and its PCA, saved as absolute paths, and ``--trained-model none`` goes back to
learning the syllables from the recordings, ``moseq2_common.trained.normalized``).
Then it prints the recordings found and how many are left out, which head/tail
detection extraction will use, the model fitted before when one is named (a
missing file as a warning), and the installation checks
(``moseq2_app.checks``), a problem as a warning. ``moseq2 standalone generate-config OUTPUT`` writes a
settings file in ``config.yaml``'s shape at OUTPUT, reading no project; ``moseq2
standalone download-flip-classifier OUTPUT_DIR`` downloads the published
head/tail classifier for the animals and camera given into OUTPUT_DIR.
"""

from __future__ import annotations

from pathlib import Path

import click

from moseq2_app.cli import common_options, run_step, settings_flags, typed_settings
from moseq2_common.errors import ExpectedError
from moseq2_common.options import described_argument
from moseq2_extract.options import ANIMALS, ProjectOptions

ORDER = 10


def _left_out_line(found: int, left_out: list[str]) -> str:
    """The line saying how many recordings were found and which are left out."""
    if not left_out:
        return f"Recordings: {found} found, all included."
    return f"Recordings: {found} found, {len(left_out)} left out ({', '.join(left_out)})."


def check_lines(reporter, checks) -> None:
    """Report each installation check: a line per check, then each problem's explanation and fix as a warning."""
    for check in checks:
        reporter.status(f"{check.label}: {check.value}")
    for check in checks:
        if check.status == "good":
            continue
        text = check.title if check.title.endswith((".", "!", "?")) else f"{check.title}."
        if check.explanation:
            text = f"{text} {check.explanation}"
        if check.fix:
            text = f"{text} To fix it: {check.fix}"
        reporter.warning(text)


#: The project settings ``moseq2 setup`` takes, in the order its "Saved" line names them.
SETTINGS = ("camera_type", "animals", "exclude", "trained_model", "trained_pca")


def _problem_text(problem: ExpectedError) -> str:
    return f"{problem} To fix it: {problem.fix}" if problem.fix else str(problem)


def trained_lines(reporter, project) -> None:
    """When Setup names a model fitted before: a line naming it and its PCA (Claude's draft), and a warning for
    each that is not a file (W54 and its model form)."""
    from moseq2_common.trained import missing_model, missing_pca, trained

    named = trained(project)
    if named is None:
        return
    reporter.status(f"Syllables from: the model at {named.model}, with its PCA at {named.pca}. Train PCA uses that "
                    "PCA and Fit model labels the recordings with that model.")
    if not Path(named.model).is_file():
        reporter.warning(_problem_text(missing_model(named.model)))
    if not Path(named.pca).is_file():
        reporter.warning(_problem_text(missing_pca(named.pca, named=named.pca_named)))


@click.command("setup", short_help="Start a project in this folder, or change its camera, animals or recordings.")
@settings_flags(ProjectOptions, names=SETTINGS)
@click.option("--include", "include", multiple=True, type=str,
              help="A recording left out to take back into every step, by its path in the project folder; give it "
                   "once per recording.")
@common_options
@click.pass_context
def setup(ctx, include, quiet, debug, **_):
    """Start a MoSeq2 project in this folder, or change its camera, animals or which recordings it includes.

    Run it in the folder holding your recordings. Without a config.yaml there, it writes one, which makes the
    folder a project; the settings typed as options are saved to it. Then it says which recordings it found,
    which head/tail detection extraction will use, and whether MoSeq2 is installed correctly.

    To label the recordings with a model fitted before instead of fitting one, name it with --trained-model:
    Train PCA then uses its PCA and Fit model labels the recordings, so they get its syllables.
    --trained-model none goes back to learning the syllables from these recordings.
    """
    from moseq2_app.checks import installation_checks
    from moseq2_common.project import Project, read_exclude
    from moseq2_common.trained import TRAINED_MODEL, TRAINED_PCA, normalized
    from moseq2_extract import project as extraction

    typed = typed_settings(ctx, (ProjectOptions,))

    def work(reporter):
        folder = Path.cwd()
        project = Project.at(folder)
        existed = Path(project.config_file).is_file()
        settings = {key: value for key, value in typed.items()
                    if key not in ("exclude", TRAINED_MODEL, TRAINED_PCA)}
        settings.update(normalized(project, {key: typed[key] for key in (TRAINED_MODEL, TRAINED_PCA)
                                             if key in typed}))
        if typed.get("exclude") or include:
            before = read_exclude(project)
            added = extraction.recording_keys(project, [k for k in typed.get("exclude", ()) if k not in before])
            taken_back = set(extraction.recording_keys(project, [k for k in include if k not in before]))
            taken_back |= set(include)
            exclude = [key for key in dict.fromkeys([*before, *added]) if key not in taken_back]
            if exclude != before:
                settings["exclude"] = exclude
        extraction.set_up(folder, settings=settings)
        if not existed:
            reporter.status(f"Started a project in {folder}; its settings are in config.yaml.")
        elif settings:
            names = [name for name in SETTINGS if name in settings]
            reporter.status(f"Saved {', '.join(names)} in {project.config_file}.")
        found = [info.key for info in extraction.recordings_info(project)]
        reporter.status(_left_out_line(len(found), [key for key in read_exclude(project) if key in found]))
        reporter.status(extraction.head_tail_line(project))
        trained_lines(reporter, project)
        check_lines(reporter, installation_checks())

    run_step(work, quiet=quiet, debug=debug)


@click.command("generate-config", short_help="Write a settings file in config.yaml's shape, outside any project.")
@described_argument(
    "output", type=click.Path(dir_okay=False),
    missing="the settings file to write, in config.yaml's shape. Give its path, for example "
            "`moseq2 standalone generate-config settings.yaml`.")
@click.option(
    "--camera-type", default="auto", type=click.Choice(["auto", "kinect", "azure", "k2"]),
    help="The camera the recordings were made with, whose preset settings the file gets: kinect (a Kinect v2; k2 "
         "is the same), or azure (an Azure Kinect or Orbbec Femto). auto takes azure when every recording in the "
         "output file's folder is an .mkv, which only those cameras write, and kinect otherwise.")
@common_options
def generate_config(output, camera_type, quiet, debug):
    """Write a settings file in config.yaml's shape at OUTPUT, every setting at its default with the camera's preset.

    An existing file at OUTPUT is replaced. No project file is read or written; to start a project, run
    `moseq2 setup` in its folder. `moseq2 standalone extract --config-file OUTPUT` reads the file.
    """
    from moseq2_extract import steps

    def work(reporter):
        written = steps.generate_config(output, camera_type, overwrite=True)
        reporter.status(f"Wrote {written}.")

    run_step(work, quiet=quiet, debug=debug)


@click.command("download-flip-classifier",
               short_help="Download the published head/tail classifier for your animals and camera.")
@described_argument(
    "output_dir", type=click.Path(file_okay=False),
    missing="the folder to download the head/tail classifier into. Give its path, for example "
            "`moseq2 standalone download-flip-classifier classifiers --animals c57`.")
@click.option("--animals", default="c57", type=click.Choice([value for value, _ in ANIMALS]),
              help="The animals in the recordings: c57 (adult C57 mice), fiber (large mice with fiber implants), "
                   "inscopix (mice with Inscopix cables) or other (detected as adult C57 mice).")
@click.option("--camera-type", default="kinect", type=click.Choice(["kinect", "azure"]),
              help="The camera the recordings were made with: kinect (a Kinect v2) or azure (an Azure Kinect or "
                   "Orbbec Femto, which has one classifier, for adult C57 mice, whatever the animals).")
@common_options
def download_flip_classifier(output_dir, animals, camera_type, quiet, debug):
    """Download the published head/tail classifier for the animals and camera into OUTPUT_DIR.

    In a project there is no need: extraction downloads the one for the project's animals into the project folder
    the first time it needs it. Pass the file to `moseq2 standalone extract --flip-classifier`.
    """
    from moseq2_extract import project as extraction, steps

    selection = list(steps.FLIP_CLASSIFIERS).index(extraction.published_classifier(camera_type, animals))
    run_step(lambda reporter: steps.download_flip_file(output_dir, selection), quiet=quiet, debug=debug)


STEPS = (setup,)
STANDALONE = (generate_config, download_flip_classifier)
