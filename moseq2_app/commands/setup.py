"""``moseq2 setup`` and ``moseq2 standalone generate-config``.

``moseq2 setup`` is the Setup step in the working folder
(``moseq2_extract.project.set_up``): it writes the folder's ``config.yaml`` when
there is none, making it a project, and saves the project settings typed
(``--cable/--no-cable``; ``--exclude KEY`` leaves a recording
out and ``--include KEY`` takes it back, each named by its path in the project).
A new project given neither ``--cable`` nor ``--no-cable`` takes what its
recordings show, as the notebook's Setup does. Then it prints the recordings
found and how many are left out, each recording whose animal could not be
measured with what to do, what the recordings show about cables and whether the
project's setting agrees (``moseq2_extract.project.cable_suggestion``, which
measures each recording's animal the first time; a warning when the setting is
not the suggestion, when the recordings look mixed, or when Cable or implant
would stop at rat-sized recordings), and the installation check
(``moseq2_app.checks``), a problem as a warning. ``moseq2 standalone
generate-config OUTPUT`` writes a settings file in ``config.yaml``'s shape at
OUTPUT, reading no project.
"""

from __future__ import annotations

from pathlib import Path

import click

from moseq2_app.cli import common_options, run_step, settings_flags, typed_settings
from moseq2_common.errors import in_sentence, with_list
from moseq2_common.options import described_argument
from moseq2_extract.options import ProjectOptions

ORDER = 10


def _left_out_line(found: int, left_out: list[str]) -> str:
    """The line saying how many recordings were found and which are left out."""
    if not left_out:
        return f"Recordings: {found} found, all included."
    return with_list(f"Recordings: {found} found, {len(left_out)} left out ({in_sentence(left_out)}).", left_out)


def check_lines(reporter, checks) -> None:
    """Report each installation check: a line per check, then each problem's explanation and fix as a warning, its
    list last."""
    for check in checks:
        reporter.status(f"{check.label}: {check.value}")
    for check in checks:
        if check.status == "good":
            continue
        text = check.title if check.title.endswith((".", "!", "?")) else f"{check.title}."
        if check.explanation:
            text = f"{text} {check.explanation}"
        reporter.warning(with_list(text, check.items, fix=check.fix))


#: The project settings ``moseq2 setup`` takes, in the order its "Saved" line names them.
SETTINGS = ("tethered", "exclude")

#: The line saying what the recordings show about cables (Claude's draft, for John).
CABLE_LINE = "Animals: {line}"

#: The line starting a project, and the same when its cable setting was taken from what the recordings show
#: (Claude's drafts, for John). ``{flag}`` is ``--cable`` or ``--no-cable``.
STARTED = "Started a project in {folder}; its settings are in config.yaml."
STARTED_FROM_RECORDINGS = ("Started a project in {folder}, set to {flag} from what its recordings show; its "
                           "settings are in config.yaml.")


def _flag(tethered) -> str:
    """The flag that sets ``tethered``."""
    return "--cable" if tethered else "--no-cable"


def _saved_names(settings) -> list[str]:
    """How the "Saved" line names each of ``settings`` saved, in ``SETTINGS`` order: the cable setting with the
    flag saved ("the cable setting (--cable)"), and the recordings left out (Claude's drafts, for John)."""
    names = {"tethered": lambda value: f"the cable setting ({_flag(value)})",
             "exclude": lambda value: "the recordings left out"}
    return [names[name](settings[name]) for name in SETTINGS if name in settings]


def _probe_failed_line(key, error) -> str:
    """The warning about a recording whose animal could not be measured: what was found, what it means, and the
    fix in the command line's words, its list last."""
    from moseq2_extract.project import PROBE_FAILED_NOTE, PROBE_FAILED_TITLE

    return with_list(f"{PROBE_FAILED_TITLE.format(key=key)}. {error.headline} {PROBE_FAILED_NOTE}", error.items,
                     fix=error.command_line_fix or error.fix)


@click.command("setup", short_help="Start a project in this folder, or change its animals or recordings.")
@settings_flags(ProjectOptions, names=SETTINGS)
@click.option("--include", "include", multiple=True, type=str,
              help="A recording left out to take back into every step, by its path in the project folder; give it "
                   "once per recording.")
@common_options
@click.pass_context
def setup(ctx, include, quiet, debug, **_):
    """Start a MoSeq2 project in this folder, or change its animals or which recordings it includes.

    Run it in the folder holding your recordings. Without a config.yaml there, it writes one, which makes the
    folder a project; the settings typed as options are saved to it, and without --cable or --no-cable the
    project follows what its recordings show. Then it says which recordings it found, whether they show a cable
    or an implant and whether --cable/--no-cable agrees, and whether MoSeq2 is installed correctly. The first
    time it sees a recording it measures the animal in it, which takes up to half a minute a recording.
    """
    from moseq2_app.checks import installation_checks
    from moseq2_common.options import read_settings
    from moseq2_common.project import Project, read_exclude
    from moseq2_extract import project as extraction

    typed = typed_settings(ctx, (ProjectOptions,))

    def work(reporter):
        folder = Path.cwd()
        project = Project.at(folder)
        existed = Path(project.config_file).is_file()
        settings = {key: value for key, value in typed.items() if key != "exclude"}
        if typed.get("exclude") or include:
            before = read_exclude(project)
            added = extraction.recording_keys(project, [k for k in typed.get("exclude", ()) if k not in before])
            taken_back = set(extraction.recording_keys(project, [k for k in include if k not in before]))
            taken_back |= set(include)
            exclude = [key for key in dict.fromkeys([*before, *added]) if key not in taken_back]
            if exclude != before:
                settings["exclude"] = exclude
        extraction.set_up(folder, settings=settings, reporter=reporter)
        tethered = ProjectOptions.resolve(read_settings(project.config_file, ProjectOptions,
                                                        stage_classes=())).tethered
        if not existed:
            if "tethered" not in settings and extraction.cable_suggestion(project, measure=False) is not None:
                reporter.status(STARTED_FROM_RECORDINGS.format(folder=folder, flag=_flag(tethered)))
            else:
                reporter.status(STARTED.format(folder=folder))
        elif settings:
            names = _saved_names(settings)
            reporter.status(f"Saved {in_sentence(names)} in {project.config_file}.")
        found = [info.key for info in extraction.recordings_info(project)]
        reporter.status(_left_out_line(len(found), [key for key in read_exclude(project) if key in found]))
        suggestion = extraction.cable_suggestion(project, reporter=reporter)
        for key, error in extraction.probe_failures(project).items():
            reporter.warning(_probe_failed_line(key, error))
        if suggestion is not None:
            say = reporter.warning if suggestion.warns(tethered) else reporter.status
            say(CABLE_LINE.format(line=suggestion.line(tethered, command_line=True)))
        check_lines(reporter, installation_checks())

    run_step(work, quiet=quiet, debug=debug)


@click.command("generate-config", short_help="Write a settings file in config.yaml's shape, outside any project.")
@described_argument(
    "output", type=click.Path(dir_okay=False),
    missing="the settings file to write, in config.yaml's shape. Give its path, for example "
            "`moseq2 standalone generate-config settings.yaml`.")
@common_options
def generate_config(output, quiet, debug):
    """Write a settings file in config.yaml's shape at OUTPUT, every setting at its default.

    An existing file at OUTPUT is replaced. No project file is read or written; to start a project, run
    `moseq2 setup` in its folder. `moseq2 standalone extract --config-file OUTPUT` reads the file.
    """
    from moseq2_extract import steps

    def work(reporter):
        written = steps.generate_config(output, overwrite=True)
        reporter.status(f"Wrote {written}.")

    run_step(work, quiet=quiet, debug=debug)


STEPS = (setup,)
STANDALONE = (generate_config,)
