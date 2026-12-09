"""A recording's own settings, set in the Arena tool, against the project's, set in Extract.

The Arena tool's Save writes into a recording's entry in ``session_config.yaml``
only the settings whose value differs from ``config.yaml``'s, and takes out of
the entry any it holds that equal the project's, so the recording follows the
project for every setting it has no value of its own for. A change made later in
Extract, from its GUI or with ``moseq2 extract`` naming no recording, is saved to
``config.yaml``, reaches every recording without a value of its own for that
setting, and plans them to be redone, naming the setting. Extract says which
recordings keep their own value: beside the setting in the GUI, and in one line
on the command line.

Crop size is the same for every recording. The Arena tool never writes it, and
extraction takes ``config.yaml``'s for every recording; an entry holding another
one anyway is warned about when Extract plans its run, naming the recording, the
value it holds and the project's. So an arena saved in the tool, then a crop
size changed in Extract, never hands Train PCA frames of two sizes (#421).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_common.yaml import read_yaml, write_yaml
from extract_projects import recorded_extraction, small_project
from reporting import CollectingReporter
from widgets import buttons_of, click

TWO = ("saline_example_0", "saline_example_1")
TUNED, OTHER = (f"{name}/depth.avi" for name in TWO)


@pytest.fixture(autouse=True)
def panel_extension():
    import panel as pn

    pn.extension()


@pytest.fixture
def project(tmp_path, raw_sessions):
    """Two recordings, 60 frames each, with the fixture's head/tail classifier."""
    return small_project(tmp_path / "project", raw_sessions, TWO)


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook or a terminal in that folder does."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture
def extracted(monkeypatch):
    """Each recording the Extract step extracts, with the options it is extracted with, instead of extracting."""
    seen = {}

    def extract_recording(project, recording, opts, **kwargs):
        seen[Path(recording).relative_to(project.folder).as_posix()] = opts

    monkeypatch.setattr("moseq2_extract.project.extract_recording", extract_recording)
    return seen


def arena_tool(project):
    from moseq2_app.roi.widget import ArenaMaskWidget

    return ArenaMaskWidget(str(project.folder))


def save(tool, key, **values):
    """In the Arena tool: choose ``key``, set ``values`` on it, and press Save."""
    tool.session_data.path = key
    tool.session_data.set_config_data(key)
    for name, value in values.items():
        setattr(tool.session_data, name, value)
    click(buttons_of(tool.view)["Save session parameters"])


def entries(project):
    path = Path(project.session_config_file)
    return read_yaml(str(path)) if path.exists() else {}


def moseq2(args, cwd):
    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def tuned(project):
    """The Arena tool used on both recordings: the first given its own tallest mouse (90 mm), the second only
    another floor-detection tolerance; then both recorded as extracted with those settings."""
    tool = arena_tool(project)
    save(tool, TUNED, mouse_height=(10, 90))
    save(tool, OTHER, noise_tolerance=40)
    for key in (TUNED, OTHER):
        recorded_extraction(project, key)


# ------------------------------------------------------------------------------- the Arena tool's Save


def test_the_arena_tool_saves_only_what_differs_from_the_project(project):
    tool = arena_tool(project)

    save(tool, TUNED, mouse_height=(10, 90))

    # the tool always marks its floor depth range as set by hand; config.yaml's range is the same, so it is left out
    assert entries(project) == {TUNED: {"manual_set_depth_range": True, "max_height": 90}}


def test_a_value_saved_equal_to_the_projects_is_taken_out_of_the_entry(project):
    from moseq2_extract.session_config import ARENA_TOOL_SETTINGS, extract_settings, recording_options

    tool = arena_tool(project)
    save(tool, TUNED, mouse_height=(10, 90))
    save(tool, TUNED, mouse_height=(10, 120))
    assert entries(project) == {TUNED: {"manual_set_depth_range": True}}

    # an entry holding every setting, as an older build wrote it: Save keeps only the ones that differ
    project_values = recording_options(extract_settings(project.config_file), None).as_dict()
    held = {name: list(value) if isinstance(value, tuple) else value
            for name, value in project_values.items() if name in ARENA_TOOL_SETTINGS}
    write_yaml({OTHER: {**held, "noise_tolerance": 40, "crop_size": [80, 80]}}, str(project.session_config_file))
    save(arena_tool(project), OTHER)
    assert entries(project) == {OTHER: {"manual_set_depth_range": True, "noise_tolerance": 40}}


def test_the_arena_tool_never_writes_a_crop_size(project):
    write_yaml({TUNED: {"crop_size": [100, 100], "max_height": 90}}, str(project.session_config_file))
    tool = arena_tool(project)

    assert "crop_size" not in tool.session_data.param
    # its previews crop as extraction does, to the project's crop size
    assert tuple(tool.recording_config(TUNED)["crop_size"]) == (80, 80)

    save(tool, TUNED)
    save(tool, OTHER, mouse_height=(10, 100))
    assert entries(project) == {TUNED: {"manual_set_depth_range": True, "max_height": 90},
                                OTHER: {"manual_set_depth_range": True, "max_height": 100}}


# ------------------------------------------------------------------------------- a change in Extract


def test_a_change_in_the_extract_gui_reaches_every_recording_without_its_own_value(project, extracted, in_folder):
    from moseq2_app.notebook import extract
    from moseq2_extract import project as extraction

    tuned(project)
    in_folder(project.folder)
    gui = extract()
    assert [(r["id"], r["plan"]) for r in gui.recordings] == [(TUNED, "done"), (OTHER, "done")]

    gui.start({**gui.saved, "max_height": 110})
    run = gui.wait(120)

    assert run["state"] == "finished", gui.problem
    assert read_yaml(str(project.config_file))["extract"]["max_height"] == 110
    assert {key: opts.max_height for key, opts in extracted.items()} == {OTHER: 110}
    assert f"{OTHER}: extracted again, because max_height changed." in [line["text"] for line in gui.lines]
    plans = {p.key: (p.plan, p.reason) for p in extraction.plan(project)}
    assert plans == {TUNED: ("done", ""), OTHER: ("redo", "max_height changed")}


def test_a_change_typed_to_moseq2_extract_reaches_every_recording_without_its_own_value(project, extracted):
    from moseq2_extract import project as extraction

    tuned(project)

    result = moseq2(["extract", "--max-height", "110"], project.folder)

    assert result.exit_code == 0, result.output
    assert read_yaml(str(project.config_file))["extract"]["max_height"] == 110
    assert {key: opts.max_height for key, opts in extracted.items()} == {OTHER: 110}
    assert f"{OTHER}: extracted again, because max_height changed." in result.stderr.splitlines()
    plans = {p.key: (p.plan, p.reason) for p in extraction.plan(project)}
    assert plans == {TUNED: ("done", ""), OTHER: ("redo", "max_height changed")}


# ------------------------------------------------------------------------------- Extract says which keep their own


def _notes(gui):
    more = next(section for section in gui.sections if section["title"] == "More settings")
    return more.get("fold_hint", ""), {field["key"]: (field.get("note", ""), field.get("note_warn", False))
                                       for field in more["fields"]}


def test_the_extract_gui_names_the_recordings_that_keep_their_own_value(project, in_folder):
    from moseq2_app.notebook import extract

    in_folder(project.folder)
    assert _notes(extract()) == ("", {"crop_size": ("", False), "max_height": ("", False),
                                      "use_tracking_model": ("", False)})

    save(arena_tool(project), TUNED, mouse_height=(10, 90))
    hint, notes = _notes(extract())
    assert hint == "Some recordings have their own values"
    assert notes["max_height"] == (
        "saline_example_0 keeps its own value, 90 mm, set in the Arena tool, so this setting doesn't change it. "
        "To have it follow this setting, give it the same value in the Arena tool and save.", False)
    assert notes["crop_size"] == notes["use_tracking_model"] == ("", False)

    save(arena_tool(project), OTHER, mouse_height=(10, 100), tracking_model_flag=True)
    hint, notes = _notes(extract())
    assert notes["max_height"] == (
        "2 recordings keep their own value, set in the Arena tool, so this setting doesn't change them: "
        "saline_example_0 (90 mm), saline_example_1 (100 mm). To have one follow this setting, give it the same "
        "value in the Arena tool and save.", False)
    assert notes["use_tracking_model"][0].startswith("saline_example_1 keeps its own value, on, set in the Arena tool")


def test_moseq2_extract_names_the_recordings_a_typed_setting_does_not_reach(project, extracted):
    tuned(project)

    result = moseq2(["extract", "--max-height", "110"], project.folder)

    assert result.exit_code == 0, result.output
    lines = [line for line in result.stderr.splitlines() if "--max-height" in line]
    assert lines == [f"--max-height 110 doesn't reach {TUNED}, which keeps its own value (90). To give it this one "
                     f"too, run `moseq2 extract --max-height 110 {TUNED}`."]

    # with the recording named, the value reaches it, and the entry no longer holds a value of its own
    result = moseq2(["extract", "--max-height", "110", TUNED], project.folder)
    assert result.exit_code == 0, result.output
    assert "doesn't reach" not in result.stderr
    assert extracted[TUNED].max_height == 110
    assert entries(project)[TUNED] == {"manual_set_depth_range": True}

    # a setting no recording keeps its own value for says nothing
    result = moseq2(["extract", "--min-height", "5"], project.folder)
    assert result.exit_code == 0, result.output
    assert "doesn't reach" not in result.stderr


# ------------------------------------------------------------------------------- crop size, project-wide


CROP_WARNING = (f"{TUNED}'s entry in {{path}} holds a crop size of 100 × 100, but the crop size is the same for "
                f"every recording, so it is extracted at the project's 80 × 80. To fix it, save its arena again in "
                f"the Arena tool, or delete crop_size from that entry.")


def test_an_entry_holding_a_crop_size_is_warned_about_and_the_projects_used(project, extracted, in_folder):
    from moseq2_app.notebook import extract as extract_gui
    from moseq2_extract import project as extraction

    write_yaml({TUNED: {"crop_size": [100, 100], "max_height": 90}}, str(project.session_config_file))
    warning = CROP_WARNING.format(path=project.session_config_file)

    reporter = CollectingReporter()
    extraction.extract(project, reporter=reporter)
    assert reporter.warnings == [warning]
    assert {key: (opts.crop_size, opts.max_height) for key, opts in extracted.items()} == {
        TUNED: ((80, 80), 90), OTHER: ((80, 80), 120)}

    result = moseq2(["extract", TUNED], project.folder)
    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines().count(f"Warning: {warning}") == 1

    in_folder(project.folder)
    _, notes = _notes(extract_gui())
    assert notes["crop_size"] == (
        "saline_example_0 holds its own crop size, 100 pixels, which isn't used: every recording is cropped to "
        "this setting. Open it in the Arena tool and save to clear it.", True)

    # one equal to the project's changes nothing and is not mentioned
    write_yaml({TUNED: {"crop_size": [80, 80]}}, str(project.session_config_file))
    reporter = CollectingReporter()
    extraction.extract(project, recordings=[TUNED], reporter=reporter)
    assert reporter.warnings == []


def test_train_pca_gets_one_frame_size_after_an_arena_save_and_a_crop_change(project, monkeypatch):
    """#421: an arena saved in the tool, then ``moseq2 extract --crop-size`` naming no recording. Extraction is
    real but leaves out head/tail orientation, since the fixture's classifier takes 80 × 80 frames only."""
    from dataclasses import replace

    from moseq2_extract import project as extraction
    from moseq2_pca import project as pca
    from moseq2_pca.helpers import wrappers

    real = extraction.extract_recording
    monkeypatch.setattr(extraction, "extract_recording",
                        lambda project_, recording, opts, **kwargs: real(
                            project_, recording, replace(opts, flip_classifier=None), **kwargs))
    save(arena_tool(project), TUNED, mouse_height=(10, 90))
    result = moseq2(["extract", "--crop-size", "100", "100"], project.folder)
    assert result.exit_code == 0, result.output

    class Checked(Exception):
        pass

    shapes = []
    check = wrappers.check_frame_shapes

    def check_then_stop(h5s, dicts, h5_path="/frames"):
        import h5py

        for h5 in h5s:
            with h5py.File(h5, "r") as f:
                shapes.append(f[h5_path].shape[1:])
        check(h5s, dicts, h5_path)
        raise Checked

    monkeypatch.setattr(wrappers, "check_frame_shapes", check_then_stop)
    with pytest.raises(Checked):
        # extracted without the head/tail classifier config.yaml names, so Extract counts as out of date
        pca.train_pca(project, replace_existing=True, even_if_out_of_date=True)
    assert shapes == [(100, 100), (100, 100)]
