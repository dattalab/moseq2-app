"""The extraction preview's project layer: the recordings it offers, each opened as the project's extraction would
run on it, and what it shows, encoded for a page.

The notebook's Extraction preview step (``moseq2_app.notebook.preview``) calls it; nothing here writes to the
project except the startup probe and Stage 1 ``open_previewer`` measures and keeps, as Extract would.

- ``preview_recordings(project)``: the included recordings whose file is there, by session key.
- ``open_previewer(project, key)``: the recording opened for the preview
  (``moseq2_extract.depth.run.Previewer``) with the project's Animals setting, its startup probe and Stage 1 (those
  the project keeps, else measured now and kept, only this recording, with a bar of
  ``moseq2_extract.depth.run.MEASURE_STEPS``), and the project's output crop once Extract has set it, that is once
  every included recording is measured; until then, the recording's own.
- ``recording_facts(previewer)``: what the preview says about the recording before any clip: its length, the
  animal's size class, the share of the probe's frames that showed an animal, whether an animal was burnt into
  the background, and the output crop.
- ``project_facts(project)``: what Extract shows about the project: its output crop and the animals' size class
  over the included recordings' cached probes, and how many recordings' probes failed.
- ``still_images(previewer)``: the still, as two PNGs: the background with the arena outlined, and the floor's
  flatness (the background's height above the fitted floor plane, ``FLATNESS_MM`` either side of 0 at the ends
  of its colours), with the numbers its legend reads out. The floor within ``FLATNESS_WALL_MM`` of the wall,
  where an arena's floor curves up into its wall, is drawn grey and left out of those numbers, so they and the
  colours are the open floor's, where a tilt or a warp shows.
- ``clip_movies(clip)``: the three clips of a ``PreviewClip`` as H.264 MP4s in 4:2:0 with their index first and
  an even width and height, so a browser plays them: the full-frame view, the crop cut around the animal before
  it is turned, and the final crop, the crops enlarged ``CROP_ENLARGED`` times in the extraction movie's colours.
- ``clip_traces(clip)``: the clip's per-frame confidence as lists a page can draw, None where a frame has none.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from moseq2_common.computing import available_cores
from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_common.report import Reporter, reporting

__all__ = ["CROP_ENLARGED", "FLATNESS_MM", "FLATNESS_WALL_MM", "PREVIEW_THREADS", "RecordingNotFound", "clip_movies",
           "clip_traces", "open_previewer", "plain_point", "preview_recordings", "project_facts", "recording_facts",
           "scale_class", "still_images"]

#: The most cores the preview's networks run on.
PREVIEW_THREADS = 4
#: How many times the clips' crops are enlarged.
CROP_ENLARGED = 3
#: The heights above and below the floor plane the flatness map's colours end at, in mm.
FLATNESS_MM = 10.0
#: How far from the wall the flatness map leaves the floor out, in mm: an arena's floor curves up into its wall,
#: rising about 24 mm within 25 mm of it, which is the arena's shape rather than a tilt.
FLATNESS_WALL_MM = 35.0
#: The colour of the floor the flatness map leaves out.
_FLATNESS_LEFT_OUT = (150, 150, 150, 255)
#: The background still's outlines: the arena the extraction found, and the patch where an animal was burnt into
#: the background. Its pixels that hold no depth take the full-frame view's colour (``OVERLAY_NO_DEPTH``).
_ARENA_OUTLINE = (0, 141, 152)
_BURNT_IN_OUTLINE = (250, 178, 25)


class RecordingNotFound(ExpectedError):
    """A recording the preview was asked for that is not one of the project's included recordings."""


def _threads(threads: int | None) -> int:
    return max(1, int(threads)) if threads else max(1, min(PREVIEW_THREADS, available_cores()))


def preview_recordings(project: Project) -> list[tuple[str, Path]]:
    """The included recordings whose file is there, as (session key, path), by key."""
    from moseq2_extract.project import included_recordings

    return [(key, Path(path)) for key, path in included_recordings(project) if Path(path).is_file()]


def _tethered(project: Project) -> bool:
    from moseq2_common.options import read_settings
    from moseq2_extract.options import ProjectOptions

    found = read_settings(project.config_file, ProjectOptions, stage_classes=()) \
        if Path(project.config_file).is_file() else {}
    return bool(ProjectOptions.resolve(found).tethered)


def open_previewer(project: Project, key: str, *, threads: int | None = None, reporter: Reporter | None = None):
    """The included recording ``key`` opened for the preview (module docstring). Raises ``RecordingNotFound`` when
    ``key`` is not an included recording whose file is there; the error its measurement failed with, when it did
    (``moseq2_extract.project.probe_failure``), without measuring it again; and what the extraction raises before
    its first pass: the timestamps' refusal, the cabled track's refusal of a rat-sized animal."""
    from moseq2_common.report import progress
    from moseq2_extract.depth.run import MEASURE_STEPS, Previewer
    from moseq2_extract.project import (MEASURING, cached_probe, measure_recording, pass_label, probe_failure,
                                        project_crop)

    threads = _threads(threads)
    with reporting(reporter):
        recordings = dict(preview_recordings(project))
        if key not in recordings:
            raise RecordingNotFound(
                f"{key} is not one of the recordings this project includes, so it can't be previewed.",
                fix="pick a recording from the list, or include it again in Setup and open the preview again.")
        with progress(pass_label(key, MEASURING), MEASURE_STEPS, unit="steps") as bar:
            probe, stage1 = measure_recording(project, recordings[key], threads=threads, advance=bar.advance)
        crop = None
        if all(cached_probe(project, path) is not None or probe_failure(project, path) is not None
               for path in recordings.values()):
            crop = project_crop(project)
        return Previewer(recordings[key], tethered=_tethered(project), probe=probe, stage1=stage1,
                         pixel_size_mm=crop.pixel_size_mm if crop else None,
                         crop_size_px=crop.crop_size_px if crop else None, threads=threads)


# ------------------------------------------------------------------------------- facts


def scale_class(probe) -> str:
    """``pups``, ``rats`` or ``mice``: the animal's size class as the startup probe measured it."""
    from moseq2_extract.depth.model_contract import GRID_SCALE_MOUSE

    if probe.pup:
        return "pups"
    return "rats" if probe.grid_scale < GRID_SCALE_MOUSE else "mice"


def recording_facts(previewer) -> dict:
    """What the preview says about the recording it opened (module docstring)."""
    probe, output = previewer.probe, previewer.prepared.output
    return {"seconds": round(previewer.duration_s, 3), "frames": previewer.n_frames, "fps": previewer.fps,
            "tethered": previewer.tethered, "scale": scale_class(probe),
            "found_fraction": float(probe.found_fraction), "burn_in": bool(probe.burn_in),
            "pixel_size_mm": float(output.pixel_size_mm), "crop_size_px": int(output.crop_size_px),
            "background_mode": previewer.prepared.stage1.background_mode}


def project_facts(project: Project) -> dict:
    """What Extract shows about ``project`` (module docstring): ``crop`` (``pixel_size_mm``, ``crop_size_px``; None
    while no included recording has a cached probe), ``scales`` (each size class and how many recordings show it)
    and ``measured``/``failed``/``recordings``, how many included recordings have a cached probe, and a kept
    probe failure (``moseq2_extract.project.probe_failure``), of how many."""
    from moseq2_extract.project import cached_probe, probe_failure, project_crop

    recordings = preview_recordings(project)
    probes = {key: probe for key, path in recordings if (probe := cached_probe(project, path)) is not None}
    failed = sum(1 for key, path in recordings if key not in probes and probe_failure(project, path) is not None)
    crop = project_crop(project, probes)
    scales: dict[str, int] = {}
    for probe in probes.values():
        scales[scale_class(probe)] = scales.get(scale_class(probe), 0) + 1
    return {"crop": {"pixel_size_mm": crop.pixel_size_mm, "crop_size_px": crop.crop_size_px} if crop else None,
            "scales": scales, "measured": len(probes), "failed": failed, "recordings": len(recordings)}


# ------------------------------------------------------------------------------- the still


def _png(image: np.ndarray) -> bytes:
    import cv2

    channels = image.shape[2] if image.ndim == 3 else 1
    if channels == 3:
        image = image[:, :, ::-1]
    elif channels == 4:
        image = image[:, :, [2, 1, 0, 3]]
    ok, data = cv2.imencode(".png", np.ascontiguousarray(image))
    if not ok:
        raise RuntimeError("OpenCV could not write the preview's still as a PNG")
    return data.tobytes()


def _outline(image: np.ndarray, mask: np.ndarray, colour, scale: int, thickness: int = 1) -> None:
    import cv2

    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shift = 4
    scaled = [np.round((c.astype(np.float32) + 0.5) * scale * (1 << shift)).astype(np.int32) for c in contours]
    cv2.polylines(image, scaled, True, colour, thickness, cv2.LINE_AA, shift)


def still_images(previewer) -> dict:
    """The preview's still of the recording ``previewer`` opened (module docstring): ``background`` and ``flatness``
    as PNG bytes, and ``legend``: ``flatness_mm`` (where the colours end), ``wall_mm`` (how far from the wall the
    floor is left out, grey), ``typical_mm`` (the middle of the open floor's distance from flat, the median of its
    absolute height) and ``within_5mm`` (the share of the open floor within 5 mm of flat)."""
    import matplotlib

    from moseq2_extract.depth.run import OVERLAY_NO_DEPTH, OVERLAY_SIDE, _arena_box

    still = previewer.still
    background = np.asarray(still["background_mm"], np.float32)
    arena = np.asarray(still["arena_mask"], bool)
    burnt = np.asarray(still["burnt_in_patch"], bool)
    valid = background > 0
    near, far = (np.percentile(background[valid], [2, 98]) if valid.any() else (0.0, 1.0))
    grey = (np.clip((far - background) / max(far - near, 1.0), 0, 1) * 215 + 25).astype(np.uint8)
    image = np.repeat(grey[:, :, None], 3, axis=2)
    image[~valid] = OVERLAY_NO_DEPTH
    scale = 2
    image = np.ascontiguousarray(np.repeat(np.repeat(image, scale, axis=0), scale, axis=1))
    _outline(image, arena, _ARENA_OUTLINE, scale, 2)
    if burnt.any():
        _outline(image, burnt, _BURNT_IN_OUTLINE, scale, 2)

    y0, x0, y1, x1 = _arena_box(arena)
    flat = np.asarray(still["floor_flatness_mm"], np.float32)[y0:y1, x0:x1]
    inside = np.isfinite(flat)
    open_floor = inside & (np.asarray(still["dist_to_wall_mm"], np.float32)[y0:y1, x0:x1] >= FLATNESS_WALL_MM)
    colours = matplotlib.colormaps["RdBu_r"]
    shares = np.clip((np.nan_to_num(flat) + FLATNESS_MM) / (2 * FLATNESS_MM), 0, 1)
    rgba = (colours(shares) * 255).astype(np.uint8)
    rgba[inside & ~open_floor] = _FLATNESS_LEFT_OUT
    rgba[~inside, 3] = 0
    big = max(1, int(round(OVERLAY_SIDE / max(y1 - y0, x1 - x0, 1))))
    rgba = np.ascontiguousarray(np.repeat(np.repeat(rgba, big, axis=0), big, axis=1))
    heights = np.abs(flat[open_floor])
    legend = {"flatness_mm": FLATNESS_MM, "wall_mm": FLATNESS_WALL_MM,
              "typical_mm": float(np.median(heights)) if heights.size else None,
              "within_5mm": float(np.mean(heights <= 5.0)) if heights.size else None}
    return {"background": _png(image), "flatness": _png(rgba), "legend": legend}


# ------------------------------------------------------------------------------- the clips


def _even(n: int) -> int:
    return n + (n % 2)


def _movie(frames: np.ndarray, fps: float, threads: int) -> bytes:
    """``frames``, uint8 ``(n, H, W, 3)``, as an H.264 MP4 (module docstring); padded with black to an even width
    and height."""
    from moseq2_common.video import VideoWriter

    n, h, w = frames.shape[:3]
    height, width = _even(h), _even(w)
    with tempfile.TemporaryDirectory(prefix="moseq2-preview-") as folder:
        path = Path(folder) / "clip.mp4"
        writer = VideoWriter(path, "h264", "yuv420p", (width, height), fps if fps and math.isfinite(fps) else 30,
                             threads)
        writer.stream.codec_context.options = {"preset": "veryfast"}
        canvas = np.zeros((height, width, 3), np.uint8)
        try:
            for frame in frames:
                canvas[:h, :w] = frame
                writer.write(canvas, format="rgb24")
        finally:
            writer.communicate()
        return path.read_bytes()


def _coloured(crops: np.ndarray) -> np.ndarray:
    """Crops of heights in mm in the extraction movie's colours, enlarged ``CROP_ENLARGED`` times."""
    import matplotlib

    from moseq2_extract.depth.output import MOVIE_HEIGHTS_MM

    low, high = MOVIE_HEIGHTS_MM
    colours = (matplotlib.colormaps["jet"](np.arange(256))[:, :3] * 255).astype(np.uint8)
    levels = np.clip((np.asarray(crops, np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    image = colours[levels]
    return np.repeat(np.repeat(image, CROP_ENLARGED, axis=1), CROP_ENLARGED, axis=2)


def clip_movies(clip, *, threads: int = 2) -> dict[str, bytes]:
    """The three clips of ``clip`` (module docstring): ``overlay``, ``unrotated`` and ``final``, MP4 bytes each."""
    return {"overlay": _movie(clip.overlay, clip.fps, threads),
            "unrotated": _movie(_coloured(clip.unrotated), clip.fps, threads),
            "final": _movie(_coloured(clip.final), clip.fps, threads)}


def _plain(values: Sequence) -> list:
    return [float(v) if v is not None and math.isfinite(float(v)) else None for v in np.asarray(values, np.float64)]


def clip_traces(clip) -> dict[str, list]:
    """The clip's per-frame confidence (``PreviewClip.traces``) as lists of numbers, None where a frame has none;
    whether each frame found the animal and searched the whole arena as 1 or 0."""
    return {key: _plain(np.asarray(values, np.float64)) for key, values in clip.traces.items()}


def plain_point(point: Mapping) -> dict:
    """A timeline point (``Previewer.point``) as a page reads it: numbers, None for none."""
    out = {}
    for key, value in point.items():
        if isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            out[key] = int(value)
        elif value is None:
            out[key] = None
        else:
            value = float(value)
            out[key] = value if math.isfinite(value) else None
    return out
