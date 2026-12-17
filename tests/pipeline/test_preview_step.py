"""The notebook's Extraction preview step: ``from moseq2_app.notebook import extraction_preview`` then
``extraction_preview()``.

Running the cell opens the GUI on the project in the notebook's folder and opens its first recording on a
thread of the GUI's own: what the preview found about it, its still (sent as two PNGs), and its timeline, point
by point. Asking for a clip extracts it and sends its three movies (H.264 in pieces) and its frames' traces.
Picking another recording opens that one. A recording the extraction would refuse (timestamps that stop too
early, a rat-sized animal on the cabled track) shows the extraction's own problem. The preview writes nothing
but the startup probes Extract would cache. A message from the page reaches the widget as
``_handle_custom_msg``, the way ipywidgets hands it on.

The recordings are ``extract_projects.walking_recording``'s synthetic animal walking a circle.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

from extract_projects import cache_probe, walking_recording
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config

N_FRAMES = 120
KEYS = ("s0/depth.avi", "s1/depth.avi")


@pytest.fixture
def in_folder():
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture
def sent(monkeypatch):
    """What every preview GUI sends to its page, as (content, buffers)."""
    from moseq2_app.notebook.preview import PreviewWidget

    out = []
    monkeypatch.setattr(PreviewWidget, "send", lambda self, content, buffers=None: out.append((content, buffers)))
    return out


def walking_project(folder: Path, names=("s0", "s1"), *, tethered: bool = False) -> Project:
    from moseq2_extract.project import generate_config

    for name in names:
        walking_recording(folder / name, "avi", N_FRAMES)
    project = Project.at(folder)
    generate_config(str(project.config_file), overwrite=True)
    if tethered:
        data = read_yaml(str(project.config_file))
        data["tethered"] = True
        write_config(data, str(project.config_file))
    return project


def _open(folder, in_folder):
    import moseq2_app.notebook as notebook

    in_folder(folder)
    widget = notebook.extraction_preview()
    assert widget.idle(timeout=300)
    return widget


def _listing(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if not p.name.startswith(".nfs"))


def test_the_first_recording_opens_with_its_still_and_its_timeline(tmp_path, in_folder, sent):
    project = walking_project(tmp_path / "project")

    widget = _open(project.folder, in_folder)

    assert [r["id"] for r in widget.recordings] == list(KEYS)
    assert widget.recording == KEYS[0]
    assert widget.problem == {}
    facts = widget.opened["facts"]
    assert widget.opened["id"] == KEYS[0]
    assert facts["frames"] == N_FRAMES and facts["scale"] == "mice" and facts["tethered"] is False
    assert facts["crop_size_px"] == 80
    assert set(widget.opened["legend"]) == {"flatness_mm", "typical_mm", "within_5mm"}
    stills = {content["kind"]: buffers[0] for content, buffers in sent if "still" in content}
    assert set(stills) == {"background", "flatness"}
    assert all(bytes(data[:8]) == b"\x89PNG\r\n\x1a\n" for data in stills.values())
    timeline = widget.timeline
    assert timeline["id"] == KEYS[0] and timeline["total"] == len(timeline["points"]) >= 1
    assert all(point is not None and point["found"] == 1.0 for point in timeline["points"])
    assert widget.working == {}


def test_a_clip_sends_three_movies_a_browser_plays_and_its_traces(tmp_path, in_folder, sent):
    import av

    project = walking_project(tmp_path / "project", names=("s0",))
    widget = _open(project.folder, in_folder)
    before = _listing(project.folder)

    widget._handle_custom_msg({"action": "clip", "time_s": 1.0}, [])
    assert widget.idle(timeout=300)

    clip = widget.clip
    assert clip["state"] == "ready", clip
    # the recording is shorter than the clip, so the clip starts at its first frame and shows all of it
    assert clip["frame"] == 0 and clip["frames"] == N_FRAMES
    assert set(clip["traces"]) >= {"segmentation_probability", "heading_confidence", "full_arena_pass", "jump_mm"}
    assert all(len(values) == N_FRAMES for values in clip["traces"].values())
    movies = {}
    for content, buffers in sent:
        if "movie" in content and content["clip"] == clip["serial"]:
            movies.setdefault(content["movie"], {})[content["part"]] = bytes(buffers[0])
    assert set(movies) == {"overlay", "unrotated", "final"}
    for kind, parts in movies.items():
        with av.open(io.BytesIO(b"".join(parts[i] for i in sorted(parts)))) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "h264" and stream.codec_context.pix_fmt == "yuv420p", kind
            assert stream.codec_context.width % 2 == 0 and stream.codec_context.height % 2 == 0
            assert sum(1 for _ in container.decode(stream)) == N_FRAMES, kind
    assert _listing(project.folder) == before


def test_a_page_drawn_again_gets_the_still_and_the_movies_again(tmp_path, in_folder, sent):
    project = walking_project(tmp_path / "project", names=("s0",))
    widget = _open(project.folder, in_folder)
    widget._handle_custom_msg({"action": "clip", "time_s": 0.0}, [])
    assert widget.idle(timeout=300)
    sent.clear()

    widget._handle_custom_msg({"action": "media"}, [])

    assert {content["kind"] for content, _ in sent if "still" in content} == {"background", "flatness"}
    assert {content["movie"] for content, _ in sent if "movie" in content} == {"overlay", "unrotated", "final"}


def test_picking_another_recording_opens_it(tmp_path, in_folder, sent):
    project = walking_project(tmp_path / "project")
    widget = _open(project.folder, in_folder)

    widget._handle_custom_msg({"action": "pick", "id": KEYS[1]}, [])
    assert widget.idle(timeout=300)

    assert widget.recording == KEYS[1]
    assert widget.opened["id"] == KEYS[1] and widget.timeline["id"] == KEYS[1]
    assert {content["still"] for content, _ in sent if "still" in content} == set(KEYS)


def test_opening_caches_the_probes_extract_would_and_nothing_else(tmp_path, in_folder, sent):
    from moseq2_extract.project import cached_probe

    project = walking_project(tmp_path / "project")
    before = set(_listing(project.folder))

    _open(project.folder, in_folder)

    added = set(_listing(project.folder)) - before
    assert added and all(path.startswith(".moseq2") for path in added), added
    assert all(cached_probe(project, Path(project.folder) / key) is not None for key in KEYS)


def test_timestamps_that_stop_too_early_show_the_extractions_problem(tmp_path, in_folder, sent):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "depth"))
    from depth_scenes import timestamps_text

    project = walking_project(tmp_path / "project", names=("s0",))
    (Path(project.folder) / "s0" / "depth_ts.txt").write_text(timestamps_text(N_FRAMES - 40))

    widget = _open(project.folder, in_folder)

    assert widget.problem["kind"] == "expected"
    assert "timestamps" in widget.problem["text"] + widget.problem["title"]
    assert widget.opened == {} and widget.timeline == {}


def test_a_rat_sized_animal_on_the_cabled_track_shows_the_refusal(tmp_path, in_folder, sent):
    project = walking_project(tmp_path / "project", names=("s0",), tethered=True)
    cache_probe(project, "s0/depth.avi", grid_scale=0.5)

    widget = _open(project.folder, in_folder)

    assert widget.problem["title"] == "The cable repair is for mice only"
    assert "set Animals to No cable" in widget.problem["fix"]


def test_the_refusal_goes_once_setup_says_no_cable(tmp_path, in_folder, sent):
    from moseq2_app.notebook import _state

    project = walking_project(tmp_path / "project", names=("s0",), tethered=True)
    cache_probe(project, "s0/depth.avi", grid_scale=0.5)
    widget = _open(project.folder, in_folder)
    data = read_yaml(str(project.config_file))
    data["tethered"] = False
    write_config(data, str(project.config_file))

    _state.changed(project)
    assert widget.idle(timeout=300)

    assert widget.problem == {}
    assert widget.opened["facts"]["tethered"] is False


def test_outside_a_project_it_says_so(tmp_path, in_folder, sent):
    import moseq2_app.notebook as notebook

    in_folder(tmp_path)
    widget = notebook.extraction_preview()

    assert "isn't in a MoSeq2 project folder" in widget.problem["title"]
    assert widget.recordings == []


def test_the_pointers_lead_to_three_help_pages():
    from moseq2_app.notebook.preview import POINTERS

    assert [p["key"] for p in POINTERS] == ["early", "segmentation", "flip"]
    for pointer in POINTERS:
        assert pointer["link"].startswith("https://github.com/dattalab/moseq2-app/wiki/How-do-I-")
        assert " " not in pointer["link"] and pointer["link"].endswith("%3F")
