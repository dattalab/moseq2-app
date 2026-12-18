"""The notebook's Extraction preview step: ``from moseq2_app.notebook import extraction_preview`` then
``extraction_preview()``.

Running the cell opens the GUI on the project in the notebook's folder and opens its first recording on a
thread of the GUI's own: what the preview found about it, its still (sent as two PNGs), and its timeline, point
by point. Asking for a clip extracts it and sends its three movies (H.264 in pieces) and its frames' traces.
Picking another recording opens that one. A recording the extraction would refuse (timestamps that stop too
early, a rat-sized animal on the cabled track) shows the extraction's own problem, and one whose animal can't be
measured shows the error measuring it failed with, without measuring it again. The preview writes nothing but
the startup probes Extract would cache. The flatness map greys out the floor within 35 mm of the wall, where an
arena's floor curves up into its wall, and its share within 5 mm of flat is the rest's. A message from the page reaches the widget as
``_handle_custom_msg``, the way ipywidgets hands it on.

The recordings are ``extract_projects.walking_recording``'s synthetic animal walking a circle.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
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
    assert set(widget.opened["legend"]) == {"flatness_mm", "wall_mm", "typical_mm", "within_5mm"}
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


def test_zooming_reads_the_stretch_at_more_points(tmp_path, in_folder, sent, monkeypatch):
    """A stretch the page zooms to is read at more points, kept in time order beside the points read before."""
    from moseq2_extract.depth import run as depth_run

    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 10, True: 10})
    monkeypatch.setattr(depth_run, "TIMELINE_POINTS", {False: (2, 2), True: (2, 2)})
    project = walking_project(tmp_path / "project", names=("s0",))
    widget = _open(project.folder, in_folder)
    assert [p["frame"] for p in widget.timeline["points"]] == [0, 110]
    # the page starts a picked point's clip this long before it
    assert widget.limits["lead"] == 2.0 and widget.limits["seconds"] == 10.0

    widget._handle_custom_msg({"action": "zoom", "from_s": 1.0, "to_s": 3.0}, [])
    assert widget.idle(timeout=300)

    frames = [p["frame"] for p in widget.timeline["points"]]
    assert widget.timeline["total"] == len(frames) == 8
    assert frames == sorted(frames) and frames[0] == 0 and frames[-1] == 110
    assert all(30 <= f <= 80 for f in frames[1:-1])
    # the same stretch again adds nothing
    widget._handle_custom_msg({"action": "zoom", "from_s": 1.0, "to_s": 3.0}, [])
    assert widget.idle(timeout=300) and widget.timeline["total"] == 8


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



def test_a_recording_whose_animal_cannot_be_measured_shows_why_and_is_not_measured_again(tmp_path, in_folder,
                                                                                        sent, monkeypatch):
    from moseq2_extract.depth import run as depth_run
    from moseq2_extract.project import probe_failure

    project = walking_project(tmp_path / "project", names=("s0",))
    (Path(project.folder) / "s0" / "depth.avi").write_bytes(b"not a video")
    first = _open(project.folder, in_folder)
    assert first.problem["kind"] == "expected"
    assert str(Path(project.folder) / "s0" / "depth.avi") in first.problem["title"] + first.problem["text"]

    measured = []
    real = depth_run.measure_probe
    monkeypatch.setattr(depth_run, "measure_probe", lambda recording, **kwargs: measured.append(recording)
                        or real(recording, **kwargs))
    again = _open(project.folder, in_folder)

    assert measured == []
    failed = probe_failure(project, Path(project.folder) / "s0" / "depth.avi")
    assert again.problem["title"] == (failed.title or failed.message)
    assert again.problem["fix"] == failed.fix == first.problem["fix"]
    assert again.opened == {} and again.timeline == {}



def _floor(flatness_of):
    """A stand-in for an opened recording's still: a round arena 40 pixels across at 2 mm a pixel, its floor's
    height above the fitted plane ``flatness_of(distance to the wall in mm, x in pixels)``."""
    from types import SimpleNamespace

    y, x = np.mgrid[:100, :100]
    radius = np.hypot(y - 50, x - 50)
    arena = radius < 40
    dist = np.where(arena, (40 - radius) * 2.0, 0).astype(np.float32)
    flat = np.where(arena, flatness_of(dist, x), np.nan).astype(np.float32)
    return SimpleNamespace(still={"background_mm": np.full((100, 100), 600, np.float32), "arena_mask": arena,
                                  "floor_flatness_mm": flat, "dist_to_wall_mm": dist,
                                  "burnt_in_patch": np.zeros((100, 100), bool)}), arena, dist


def test_the_floors_curve_into_the_wall_is_grey_and_left_out_of_how_flat_it_is():
    """The walkthrough's arenas rise about 24 mm within 25 mm of the wall, which held a level floor to 92% within
    5 mm of flat."""
    import cv2

    from moseq2_app.preview import FLATNESS_WALL_MM, still_images

    previewer, arena, dist = _floor(lambda dist, x: np.where(dist < 25, 24 * (1 - dist / 25), 0.0))
    still = still_images(previewer)

    assert still["legend"]["within_5mm"] == 1.0 and still["legend"]["typical_mm"] == 0.0
    assert still["legend"]["wall_mm"] == FLATNESS_WALL_MM == 35.0
    image = cv2.imdecode(np.frombuffer(still["flatness"], np.uint8), cv2.IMREAD_UNCHANGED)
    ys, xs = np.nonzero(arena)
    big = image.shape[0] // (ys.max() + 1 - ys.min())
    at = lambda y, x: tuple(int(v) for v in image[(y - ys.min()) * big, (x - xs.min()) * big])  # noqa: E731
    assert at(50, 12) == (150, 150, 150, 255), "4 mm from the wall: grey"
    assert at(50, 50)[3] == 255 and at(50, 50)[:3] != (150, 150, 150), "the open floor keeps its colour"


def test_a_tilted_floor_still_shows():
    """A floor sloping 1 mm a pixel across the arena: the open floor's middle is flat, its sides are not."""
    from moseq2_app.preview import still_images

    previewer, _, _ = _floor(lambda dist, x: (x - 50) * 1.0)

    assert 0.1 < still_images(previewer)["legend"]["within_5mm"] < 0.5


def test_outside_a_project_it_says_so(tmp_path, in_folder, sent):
    import moseq2_app.notebook as notebook

    in_folder(tmp_path)
    widget = notebook.extraction_preview()

    assert "isn't in a MoSeq2 project folder" in widget.problem["title"]
    assert widget.recordings == []


def test_the_pointers_lead_to_three_help_pages():
    from moseq2_app.notebook.preview import POINTERS

    assert [p["key"] for p in POINTERS] == ["early", "segmentation", "flip"]
    assert [p["page"] for p in POINTERS] == ["Reporting a problem early in extraction",
                                             "Fine-tuning the segmentation model",
                                             "Fine-tuning the head and tail classifier"]
    for pointer in POINTERS:
        assert pointer["link"] == "https://github.com/dattalab/moseq2-app/wiki/" + pointer["page"].replace(" ", "-")
