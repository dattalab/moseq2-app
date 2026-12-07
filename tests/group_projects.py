"""Small projects for the Assign groups tests: recordings found by name, never read.

``group_project`` writes a project folder holding a folder per recording named,
each with an empty ``depth.avi`` and a ``metadata.json``, so the recordings are
found as Setup finds them, and its ``config.yaml`` as
``moseq2_extract.steps.generate_config`` writes it, with ``groups`` and
``exclude`` as given. Nothing is extracted: Assign groups reads only which
recordings there are and the settings.
"""

from __future__ import annotations

from pathlib import Path

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config

#: The recordings of a group project, each a folder in it.
RECORDINGS = ("saline_example_1", "saline_example_2", "saline_example_3", "amphetamine_example_1",
              "amphetamine_example_2")


def key(name: str) -> str:
    """The session key of the recording in folder ``name``."""
    return f"{name}/depth.avi"


def group_project(folder: Path, names=RECORDINGS, *, groups=None, exclude=()) -> Project:
    """A project in ``folder`` holding the recordings ``names``; ``groups`` (session key: group) and ``exclude``
    (session keys) are written to its ``config.yaml``."""
    from moseq2_extract.steps import generate_config

    folder = Path(folder)
    for name in names:
        (folder / name).mkdir(parents=True)
        (folder / name / "depth.avi").write_bytes(b"")
        (folder / name / "metadata.json").write_text("{}")
    project = Project.at(folder)
    generate_config(str(project.config_file), "kinect", overwrite=True)
    data = read_yaml(str(project.config_file))
    if groups is not None:
        data["groups"] = dict(groups)
    data["exclude"] = list(exclude)
    write_config(data, str(project.config_file))
    return project
