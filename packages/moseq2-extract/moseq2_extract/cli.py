"""
The ``moseq2-extract`` command: writing a config file, downloading a flip classifier.

Extraction itself is ``moseq2 extract`` in a project and ``moseq2 standalone
extract`` on recordings named, and finding a recording's arena is ``moseq2
find-roi`` and ``moseq2 standalone find-roi`` (``moseq2_app.cli``).
``download-flip-file`` asks which classifier to download
(``moseq2_common.interface.answered``).
"""

import os

import click

from moseq2_common.interface import answered
from moseq2_common.options import ProjectGroup
from moseq2_common.records import print_record_command
from moseq2_extract import project as project_steps


@click.group(cls=ProjectGroup, context_settings={"show_default": True})
@click.version_option()
def cli():
    pass


@cli.command(
    name="download-flip-file",
    help="Downloads Flip-correction model that helps with orienting the mouse during extraction.",
)
@click.argument(
    "config-file",
    type=click.Path(resolve_path=False),
    default="config.yaml",
)
@click.option(
    "--output-dir",
    type=click.Path(),
    default=None,
    show_default=False,
    help="Output directory for downloaded flip file (default: the folder the command runs in)",
)
def download_flip_file(config_file, output_dir):
    if not os.path.isfile(config_file):
        raise click.ClickException(
            f"download-flip-file sets the flip classifier in a project's config.yaml, and there is no "
            f"{os.path.abspath(config_file)}. Run it from the project folder, or name the project's config.yaml "
            "as its argument: `moseq2-extract download-flip-file /path/to/project/config.yaml`. To start a "
            "project here, write its config.yaml first with `moseq2-extract generate-config`."
        )
    answered(project_steps.download_flip_file, config_file, output_dir or os.getcwd(), selection=None)


@cli.command(
    name="generate-config",
    help="Generates a configuration file (config.yaml) that holds editable options for extraction parameters.",
)
@click.option("--output-file", "-o", type=click.Path(), default="config.yaml")
@click.option(
    "--camera-type",
    default="auto",
    type=click.Choice(["auto", "kinect", "azure", "k2"]),
    help="The camera the project's recordings were made with, whose preset settings the file gets: "
    "kinect (a Kinect v2; k2 is the same), or azure (an Azure Kinect or Orbbec Femto). auto takes "
    "azure when every recording in the output file's folder is an .mkv, which only those cameras "
    "write, and kinect otherwise.",
)
def generate_config(output_file, camera_type):

    project_steps.generate_config(output_file, camera_type, overwrite=True)

    print("Successfully generated config file in base directory.")


cli.add_command(print_record_command())


if __name__ == "__main__":
    cli()
