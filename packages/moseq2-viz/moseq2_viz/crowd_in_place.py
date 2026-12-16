"""Crowd movies with each animal rotated in place, and grids of them that play in step (the file layer).

A syllable's crowd movie overlays the bouts of it nearest its median duration,
each animal turned about its own centroid to face right when the syllable
starts, so shared movements line up while animals keep their place in the
arena. Every movie is the same length (``max_dur + 2 * pad`` frames) and the
same size (``ORIENT_SIDE_PX`` square), so several can be tiled into one video
whose tiles play in lockstep (``tile_movies``), which separate videos on a page
do not.

What a movie is drawn from (``CrowdMovieInputs``): for each recording, its
egocentric frames with the per-frame centroid and heading that place them in
the arena (``SessionFrames``, or a reader such as ``ExtractionFrames`` with
``len()`` and ``read(start, stop)``); for each syllable, its bouts; and the
render settings (``CROWD_MOVIE_SETTINGS`` plus the frame rate, crop size and
arena size of the extractions). Movies are H.264, yuv420p, with the index at
the front, as browsers play them (``check_browser_mp4``).

The method and its defaults are the ``moseq-syllable-grouping`` skill's
(``crowd_movies.py``).
"""

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import h5py
import numpy as np

from moseq2_common.frames import clean_frames
from moseq2_common.records import partial_name

__all__ = ["CROWD_MOVIE_SETTINGS", "GRID_MAX_COLS", "ORIENT_MARGIN_PX", "ORIENT_SIDE_PX", "TILE_PX",
           "CrowdMovieInputs", "ExtractionFrames", "SessionFrames", "check_browser_mp4",
           "crowd_matrix_rotated_in_place", "crowd_movie_selection", "grid_shape", "select_crowd_bouts", "tile_movies",
           "top_level_boxes", "write_crowd_movie"]

# The crowd-movie settings of the 1.x notebook (moseq2_app/viz/controller.py). Selection here is the bouts nearest
# the median duration, with ties between equal-length bouts drawn at random (seeded by ``seed``); the caller adds
# fps, crop_size, min_height and max_height, and replaces raw_size with the arena size.
CROWD_MOVIE_SETTINGS = {"max_examples": 20, "pad": 10, "min_dur": 3, "max_dur": 60, "seed": 0, "scale": 1,
                        "raw_size": [512, 424], "cmap": "jet", "gaussfilter_space": [0, 0], "medfilter_space": [0],
                        "legacy_jitter_fix": False, "frame_path": "frames"}
ORIENT_MARGIN_PX = 120  # border added around the arena so an animal rotated near the edge stays in frame
ORIENT_SIDE_PX = 400  # every movie is cut to this square around the occupied area, so tiles share one scale
FACE_RIGHT_DEG = 0  # extra rotation; the extraction's angle already leaves the animal nose-right
TILE_PX = 266  # a tile's side in a grid of movies
GRID_MAX_COLS = 6


@dataclass
class SessionFrames:
    """One recording's egocentric frames and their placement in the arena.

    Fields (n = frames in the recording; arrays may be numpy arrays or h5py datasets)
    ------
    frames : (n, rows, cols) heights
        Egocentric crops, the animal centered and facing right (+x), at the
        crop size in the settings. Divided by settings["scale"] and cast to
        uint8 before drawing, so they are in the units of min_height and max_height.
    centroid_x, centroid_y : (n,) float
        The animal's centroid in arena pixels (x right, y down), the
        crop's center in the arena image. NaN marks frames without one.
    heading : (n,) float, radians
        The rotation that turns the crop into its arena orientation: the
        renderer rotates crop t by heading[t] counter-clockwise as displayed
        (cv2.getRotationMatrix2D's convention, image y pointing down). This is
        the extraction's scalars/angle.
    flips : (n,) bool, optional
        Flip-classifier flags. A flagged crop is turned 180 degrees and its
        heading reduced by pi before drawing. None means no flips.
    """

    frames: object
    centroid_x: object
    centroid_y: object
    heading: object
    flips: object = None

    def __len__(self) -> int:
        return len(self.frames)

    def read(self, start: int, stop: int) -> SessionFrames:
        """Frames start to stop - 1 as numpy arrays."""
        sl = slice(start, stop)
        return SessionFrames(frames=np.asarray(self.frames[sl]), centroid_x=np.asarray(self.centroid_x[sl]),
                             centroid_y=np.asarray(self.centroid_y[sl]), heading=np.asarray(self.heading[sl]),
                             flips=None if self.flips is None else np.asarray(self.flips[sl]))


class ExtractionFrames:
    """One extraction (``.h5``) as a crowd-movie recording, read lazily one clip at a time.

    Frames are the egocentric crops in ``frame_path``; the centroid is scalars/centroid_x and _y (or the _px
    names); the heading scalars/angle; the flips metadata/extraction/flips or metadata/flips when present.
    """

    def __init__(self, path: str | os.PathLike, frame_path: str = "frames"):
        self.path, self.frame_path = str(path), frame_path
        with h5py.File(self.path, "r") as h5:
            self.n_frames = len(h5[frame_path])

    def __len__(self) -> int:
        return self.n_frames

    def read(self, start: int, stop: int) -> SessionFrames:
        idx_slice = slice(start, stop)
        with h5py.File(self.path, "r") as h5:
            names = (("scalars/centroid_x", "scalars/centroid_y") if "centroid_x" in h5["scalars"]
                     else ("scalars/centroid_x_px", "scalars/centroid_y_px"))
            if "metadata/extraction" in h5 and "flips" in h5["metadata/extraction"]:
                flips = h5["metadata/extraction/flips"][idx_slice]
            elif "metadata" in h5 and "flips" in h5["metadata"]:
                flips = h5["metadata/flips"][idx_slice]
            else:
                flips = None
            return SessionFrames(frames=h5[self.frame_path][idx_slice], centroid_x=h5[names[0]][idx_slice],
                                 centroid_y=h5[names[1]][idx_slice], heading=h5["scalars/angle"][idx_slice],
                                 flips=flips)


@dataclass
class CrowdMovieInputs:
    """What ``crowd_matrix_rotated_in_place`` needs.

    sessions : dict[str, SessionFrames or reader]
        Recording key -> frames source. A reader is any object with ``len()``
        (frames in the recording) and ``read(start, stop)`` returning a SessionFrames.
    bouts : dict[int, list[tuple[int, int, str]]]
        Syllable -> its bouts as (start, stop, recording key): the bout's first
        frame and one past its last, in the recording's frame numbering. List
        recordings in a fixed order and bouts in time order within each one,
        so the seeded draw among bouts of equal length is reproducible.
    settings : dict
        CROWD_MOVIE_SETTINGS plus fps, crop_size ([rows, cols]), min_height and
        max_height (display range, frame units), with raw_size ([width, height]
        in pixels) set to the arena size.
    """

    sessions: dict
    bouts: dict
    settings: dict


def select_crowd_bouts(bouts: list, settings: dict) -> list:
    """The bouts nearest the median duration, with ties drawn at random and spread across recordings.

    Which durations are shown, and how many bouts of each, follow moseq2-viz's
    select_median_duration_instances rule (``make_crowd_matrix``): bouts with
    min_dur < duration < max_dur, then the max_examples in the middle of the
    duration-sorted list. Many bouts share each duration, so the rule fixes
    only how many of each length to show. Those are drawn from every eligible
    bout of that length: the bouts are shuffled by a generator seeded with
    settings["seed"] (one per call, used in increasing duration order), then
    taken round-robin by recording in shuffled order, the first bout of each
    recording before any recording's second. The draw is the same on every
    machine. Bouts too close to a recording's end are dropped later, while drawing.

    Returns
    -------
    list of (start, stop, recording key)
        Ordered by duration, then by draw order within a duration.
    """
    n = settings["max_examples"]
    durs = np.array([b[1] - b[0] for b in bouts], dtype=int)
    eligible = np.flatnonzero((durs < settings["max_dur"]) & (durs > settings["min_dur"]))
    shown = np.sort(durs[eligible], kind="stable")
    if len(shown) > n:
        begin = int(len(shown) // 2 - n // 2)
        shown = shown[begin:begin + n]
    rng = np.random.default_rng(settings["seed"])
    use = []
    for d, count in zip(*np.unique(shown, return_counts=True)):
        tied = [bouts[i] for i in eligible[durs[eligible] == d]]
        by_session = {}
        for i in rng.permutation(len(tied)):
            by_session.setdefault(tied[i][2], []).append(tied[i])
        rounds = max(len(v) for v in by_session.values())
        drawn = [v[r] for r in range(rounds) for v in by_session.values() if r < len(v)]
        use.extend(drawn[:count])
    return use


def crowd_movie_selection(bouts: list, settings: dict, n_frames: dict) -> dict:
    """Which bouts a syllable's crowd movie shows: counts and duration range.

    ``n_frames`` maps each recording key to its frame count. all_median_frames is the median over every bout,
    eligible or not; eligible_median_frames is the median over the bouts the movie can show.
    """
    pad, max_dur = settings["pad"], settings["max_dur"]
    durs = np.array([b[1] - b[0] for b in bouts])
    eligible = durs[(durs < max_dur) & (durs > settings["min_dur"])]
    use = select_crowd_bouts(bouts, settings)
    shown = [b for b in use if b[0] - pad >= 0 and b[0] + max_dur + pad < n_frames[b[2]] - 1]
    sd = np.array([b[1] - b[0] for b in shown])
    return {"n_bouts": len(bouts), "all_median_frames": float(np.median(durs)) if len(durs) else np.nan,
            "n_eligible": len(eligible),
            "eligible_median_frames": float(np.median(eligible)) if len(eligible) else np.nan,
            "n_shown": len(shown), "shown_min_frames": int(sd.min()) if len(sd) else np.nan,
            "shown_max_frames": int(sd.max()) if len(sd) else np.nan,
            "n_sessions_shown": len({b[2] for b in shown})}


def crowd_matrix_rotated_in_place(bouts: list, sessions: dict, settings: dict) -> np.ndarray | None:
    """Crowd-movie frames with every animal turned to face right at bout onset, left where it was in the arena.

    moseq2-viz's ``make_crowd_matrix`` with one change: each animal's frames are rotated about its own centroid
    at bout onset, so all face right at onset, keep their place, and then move and turn as they did. Bout
    selection, flip handling, filtering, blending and the dot marking in-bout frames are moseq2-viz's. The arena
    is padded by ORIENT_MARGIN_PX first and the result cut to an ORIENT_SIDE_PX square around the occupied area.

    Parameters
    ----------
    bouts : one syllable's bouts, (start, stop, recording key), as in CrowdMovieInputs.bouts
    sessions : recording key -> frames source, as in CrowdMovieInputs.sessions
    settings : render settings, as in CrowdMovieInputs.settings

    Returns
    -------
    np.ndarray or None
        (frames, side, side) uint8 heights, or None if no bout can be drawn.
    """
    s = settings
    pad, max_dur = s["pad"], s["max_dur"]
    raw_w, raw_h = s["raw_size"]
    crop_size = tuple(s["crop_size"])
    margin = ORIENT_MARGIN_PX
    xc0, yc0 = crop_size[1] // 2, crop_size[0] // 2
    xc = np.arange(-xc0, xc0 + 1, dtype="int16")
    yc = np.arange(-yc0, yc0 + 1, dtype="int16")
    use_bouts = select_crowd_bouts(bouts, s)
    if len(use_bouts) == 0:
        return None
    canvas_h, canvas_w = raw_h + 2 * margin, raw_w + 2 * margin
    crowd = np.zeros((max_dur + pad * 2, canvas_h, canvas_w), dtype="uint8")
    for start, stop, key in use_bouts:
        bout = (start, stop)
        source = sessions[key]
        use_idx = (bout[0] - pad, bout[0] + max_dur + pad)
        if use_idx[0] < 0 or use_idx[1] >= len(source) - 1:
            continue
        clip_src = source.read(*use_idx)
        cx_all = clip_src.centroid_x
        cy_all = clip_src.centroid_y
        angles = np.array(clip_src.heading, dtype=float)
        frames = clean_frames((np.asarray(clip_src.frames) / s["scale"]).astype("uint8"),
                              medfilter_space=s["medfilter_space"], gaussfilter_space=s["gaussfilter_space"])
        if clip_src.flips is not None:
            flips = np.asarray(clip_src.flips)
            angles[np.where(flips == True)] -= np.pi  # noqa: E712
        else:
            flips = np.zeros(angles.shape, dtype="bool")
        angles = np.rad2deg(angles)
        if np.isnan([cx_all[pad], cy_all[pad], angles[pad]]).any():
            continue
        onset_rot = cv2.getRotationMatrix2D((float(cx_all[pad]) + margin, float(cy_all[pad]) + margin),
                                            -angles[pad] + flips[pad] * 180 + FACE_RIGHT_DEG, 1)
        for i in range(len(cx_all)):
            if np.any(np.isnan([cx_all[i], cy_all[i]])):
                continue
            rr = (yc + int(cy_all[i])).astype("int16")
            cc = (xc + int(cx_all[i])).astype("int16")
            # The canvas has a margin of ORIENT_MARGIN_PX (more than half the crop) on every side, so the
            # whole crop fits at its true position whenever the centroid is inside the arena.
            if (rr[0] + margin < 0 or cc[0] + margin < 0 or rr[-1] + margin > canvas_h
                    or cc[-1] + margin > canvas_w):
                continue
            if ((rr[-1] - rr[0]) != crop_size[0]) or ((cc[-1] - cc[0]) != crop_size[1]):
                continue
            clip = frames[i].copy()
            if flips[i] and s["legacy_jitter_fix"]:
                clip = np.fliplr(clip)
            elif flips[i]:
                clip = np.rot90(clip, k=-2)
            clip = cv2.warpAffine(clip.astype("float32"), cv2.getRotationMatrix2D((xc0, yc0), angles[i], 1),
                                  crop_size).astype(frames.dtype)
            if pad <= i <= pad + (bout[1] - bout[0]):
                cv2.circle(clip, (xc0, yc0), 3, (255, 255, 255), -1)
            new = np.zeros((canvas_h, canvas_w), dtype="uint8")
            new[rr[0] + margin:rr[-1] + margin, cc[0] + margin:cc[-1] + margin] = clip
            new = cv2.warpAffine(new, onset_rot, (canvas_w, canvas_h)).astype(new.dtype)
            old = crowd[i]
            new[new < s["min_height"]] = 0
            old[old < s["min_height"]] = 0
            new_nz, old_nz = new > 0, old > 0
            blend = np.logical_and(new_nz, old_nz)
            overwrite = np.logical_and(new_nz, ~old_nz)
            old[blend] = .5 * old[blend] + .5 * new[blend]
            old[overwrite] = new[overwrite]
            crowd[i] = old
    occupied = np.argwhere(np.any(crowd > 0, 0))
    if len(occupied) == 0:
        return None
    (y0, x0), (y1, x1) = occupied.min(0), occupied.max(0) + 1
    half = ORIENT_SIDE_PX // 2
    cy, cx = (y0 + y1) // 2 + half, (x0 + x1) // 2 + half
    padded = np.pad(crowd, ((0, 0), (half, half), (half, half)))
    return padded[:, cy - half:cy + half, cx - half:cx + half]

# ---------------------------------------------------------------- video files


def top_level_boxes(path: str | os.PathLike) -> list[str]:
    """Names of an mp4's top-level boxes in file order, to confirm moov comes before mdat (faststart)."""
    names = []
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            size, name = struct.unpack(">I4s", head)
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
                f.seek(size - 16, 1)
            elif size == 0:
                names.append(name.decode("latin-1"))
                break
            else:
                f.seek(size - 8, 1)
            names.append(name.decode("latin-1"))
    return names


def check_browser_mp4(path: str | os.PathLike, require_faststart: bool = True) -> None:
    """Raise unless ``path`` is H.264 / yuv420p (and moov before mdat), the format browsers play."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        found = f"{stream.codec_context.name},{stream.codec_context.pix_fmt}"
    boxes = top_level_boxes(path)
    ok = found == "h264,yuv420p"
    if require_faststart:
        ok = ok and "moov" in boxes and "mdat" in boxes and boxes.index("moov") < boxes.index("mdat")
    if not ok:
        raise ValueError(f"{path}: codec {found}, boxes {boxes}; expected h264,yuv420p with moov before mdat.")


def write_crowd_movie(mtx: np.ndarray, path: str | os.PathLike, settings: dict) -> Path:
    """Write crowd-movie frames as a browser-ready mp4 (H.264, yuv420p, faststart), colored by the settings' cmap
    from min_height to max_height, through a temporary name renamed into place once it is checked."""
    from moseq2_common.video import write_frames_preview

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_name(path)
    partial.unlink(missing_ok=True)
    try:
        write_frames_preview(str(partial), mtx, fps=settings["fps"], depth_min=settings["min_height"],
                             depth_max=settings["max_height"], cmap=settings["cmap"], progress_bar=False)
        check_browser_mp4(partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
    return path


def grid_shape(n: int) -> tuple[int, int]:
    """Columns and rows for n tiles: near-square, at most GRID_MAX_COLS columns."""
    cols = min(GRID_MAX_COLS, max(1, int(np.ceil(np.sqrt(n)))))
    return cols, int(np.ceil(n / cols))


def _decoded(path: Path) -> tuple[list[np.ndarray], Fraction]:
    """Every frame of the movie at ``path`` as an RGB array, and its frame rate."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or Fraction(30)
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    return frames, Fraction(rate)


def _label(tile: np.ndarray, text: str) -> np.ndarray:
    """``tile`` with ``text`` in its top-left corner, white on a dark box."""
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    (width, height), base = cv2.getTextSize(text, font, scale, thickness)
    shaded = tile[2:2 + height + base + 8, 2:2 + width + 10]
    tile[2:2 + height + base + 8, 2:2 + width + 10] = (shaded * 0.4).astype(np.uint8)
    cv2.putText(tile, text, (7, 6 + height), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return tile


def tile_movies(movies: Sequence[str | os.PathLike], labels: Sequence[str], path: str | os.PathLike, *,
                tile_px: int = TILE_PX) -> Path:
    """One video of ``movies`` tiled in a near-square grid (``grid_shape``), each labelled with its entry of
    ``labels``, so they play in lockstep; written at ``path`` as a browser-ready mp4 (H.264, yuv420p, faststart)
    through a temporary name. The movies share one length and frame rate, as crowd movies do; a shorter one holds
    its last frame."""
    from moseq2_common.video import VideoWriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    decoded = [_decoded(Path(movie)) for movie in movies]
    rate = decoded[0][1] if decoded else Fraction(30)
    length = max((len(frames) for frames, _ in decoded), default=0)
    cols, rows = grid_shape(len(decoded))
    side = tile_px + tile_px % 2
    partial = partial_name(path)
    partial.unlink(missing_ok=True)
    writer = VideoWriter(partial, codec="h264", pix_fmt="yuv420p", frame_size=(cols * side, rows * side), fps=rate,
                         threads=4)
    try:
        for t in range(length):
            canvas = np.zeros((rows * side, cols * side, 3), dtype=np.uint8)
            for i, ((frames, _), text) in enumerate(zip(decoded, labels)):
                if not frames:
                    continue
                tile = cv2.resize(frames[min(t, len(frames) - 1)], (side, side), interpolation=cv2.INTER_AREA)
                r, c = divmod(i, cols)
                canvas[r * side:(r + 1) * side, c * side:(c + 1) * side] = _label(tile, str(text))
            writer.write(canvas, format="rgb24")
        writer.communicate()
        check_browser_mp4(partial)
    except BaseException:
        writer.communicate()
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
    return path
