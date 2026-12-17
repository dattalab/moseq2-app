"""Synthetic depth recordings for the depth extraction's tests, and writers for each file kind.

``Scene`` is what a Kinect v2 (512 by 424, 365.5 px focal length) mounted about 670 mm over a round
arena sees: a floor tilted a few millimetres across the arena; a wall whose lower half of the image
is opaque, sloping up to a rim 150 mm above the floor, and whose upper half is clear acrylic that
returns no depth; a band of the room beyond the opaque wall, 250 mm below the floor, with nothing in
range further out; and a 35 mm block on the floor. The arena is centred on the principal point, so
a point above the floor drops onto it nearer the centre, as through a real lens.

``Scene.frame`` draws animals (``Animal``: an ellipsoid body, optionally rising towards one end) and
extra blobs into a frame with sensor noise and a uniform floor drift. ``rearing_animal`` stands at the
clear wall with its head beyond the 2D arena outline; ``detached_blob`` is a raised patch on the
opaque wall, away from any animal, as a reflection on a glossy wall is.

The writers put frames in a ``.dat`` (with or without ``metadata.json``), an FFV1 ``.avi``, an
Azure-Kinect-like ``.mkv`` (a ``COLOR`` track before a titled ``DEPTH`` track, ``K4A_DEPTH_MODE`` and a
calibration attachment; the depth FFV1, or the raw 16-bit samples an Azure Kinect stores), a ``.tar.gz``
holding a ``depth.dat``, and a timestamp file. ``log_depth_reads`` records how far into a video the
depth reader reads.

``without_fillet`` gives a ``Stage1`` whose crops are measured as the research extraction the saved
references come from measured them: from the height background, with no curved wall foot added back.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 512, 424
FX = 365.5
CX, CY = WIDTH / 2.0, HEIGHT / 2.0


@dataclass(frozen=True)
class Animal:
    """An ellipsoid body at ``(x, y)`` pixels, its long axis at ``angle`` radians, ``height`` mm tall at its
    centre; with ``rise`` mm more at the far end of its long axis (a rear), falling to nothing at the other."""

    x: float
    y: float
    angle: float = 0.0
    half_length: float = 26.0
    half_width: float = 12.0
    height: float = 40.0
    rise: float = 0.0

    def heights(self, rows, cols):
        along = (cols - self.x) * np.cos(self.angle) + (rows - self.y) * np.sin(self.angle)
        across = -(cols - self.x) * np.sin(self.angle) + (rows - self.y) * np.cos(self.angle)
        r2 = (along / self.half_length) ** 2 + (across / self.half_width) ** 2
        body = self.height * np.sqrt(np.clip(1.0 - r2, 0.0, None))
        if self.rise:
            ramp = np.clip((along / self.half_length + 1.0) / 2.0, 0.0, 1.0)
            body = np.where(r2 < 1.0, body + self.rise * ramp, 0.0)
        return body


@dataclass
class Scene:
    floor_depth: float = 670.0
    tilt: tuple = (0.04, -0.03)
    radius: float = 115.0
    wall: float = 12.0
    rim_height: float = 150.0
    room_drop: float = 250.0
    room_band: float = 30.0
    block: tuple = (300.0, 250.0, 10.0, 35.0)
    noise_sd: float = 1.5
    rows: np.ndarray = field(init=False, repr=False)
    cols: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.rows, self.cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)

    @property
    def r(self):
        return np.hypot(self.rows - CY, self.cols - CX)

    def plane(self):
        """The floor plane's depth at every pixel, mm."""
        return self.floor_depth + self.tilt[0] * (self.cols - CX) + self.tilt[1] * (self.rows - CY)

    def arena_mask(self):
        return self.r < self.radius

    def bare(self):
        """The empty arena's depth, mm, 0 where nothing returns depth."""
        plane, r = self.plane(), self.r
        depth = plane.copy()
        opaque = self.rows >= CY
        in_wall = (r >= self.radius) & (r < self.radius + self.wall)
        slope = (r - self.radius) / self.wall
        depth[in_wall & opaque] = (plane - self.rim_height * slope)[in_wall & opaque]
        depth[in_wall & ~opaque] = 0.0
        outside = r >= self.radius + self.wall
        room = outside & opaque & (r < self.radius + self.wall + self.room_band)
        depth[room] = (plane + self.room_drop)[room]
        depth[outside & ~room] = 0.0
        bx, by, br, bh = self.block
        depth[np.hypot(self.rows - by, self.cols - bx) < br] -= bh
        return depth

    def frame(self, animals=(), blobs=(), drift=0.0, rng=None, noise=True):
        """One uint16 frame with ``animals`` on the floor, ``blobs`` (``(mask, depth_mm)``) painted over it,
        and every depth moved ``drift`` mm deeper."""
        rng = np.random.default_rng(0) if rng is None else rng
        depth = self.bare()
        held = depth > 0
        plane = self.plane()
        for animal in animals:
            h = animal.heights(self.rows, self.cols)
            body = h > 0
            depth[body] = (plane - h)[body]
            held |= body
        for mask, value in blobs:
            depth[mask] = value[mask] if np.ndim(value) else value
            held |= mask
        if noise:
            depth = depth + rng.normal(0.0, self.noise_sd, depth.shape)
        depth = depth + drift
        depth[~held] = 0.0
        return np.clip(np.round(depth), 0, 65535).astype(np.uint16)

    def samples(self, n=60, still_fraction=0.0, still_at=(CX, CY), seed=0, drift=0.0):
        """``n`` background sample frames: an animal walking a circle 60 pixels round the centre, or sitting
        still at ``still_at`` (inside that circle) in ``still_fraction`` of them."""
        rng = np.random.default_rng(seed)
        frames = np.empty((n, HEIGHT, WIDTH), dtype=np.uint16)
        n_still = int(round(still_fraction * n))
        for i in range(n):
            if i < n_still:
                animal = Animal(*still_at, angle=0.3)
            else:
                a = 2 * np.pi * i / max(1, n - n_still)
                animal = Animal(CX + 60 * np.cos(a), CY + 60 * np.sin(a), angle=a + np.pi / 2)
            frames[i] = self.frame([animal], drift=drift, rng=rng)
        return frames

    def rearing_animal(self, angle=-np.pi / 2):
        """An animal rearing at the clear wall: its body inside, its head past the 2D outline."""
        centre = self.radius - 16.0
        return Animal(CX + centre * np.cos(angle), CY + centre * np.sin(angle), angle=angle, half_length=26.0,
                      half_width=11.0, height=45.0, rise=95.0)

    def detached_blob(self, angle=np.pi / 2, size=6.0, in_front_mm=40.0):
        """``(mask, depth)``: a raised patch on the opaque wall, ``in_front_mm`` in front of it; its inner edge
        reaches the arena's rim."""
        r_mid = self.radius + self.wall / 2.0
        x, y = CX + r_mid * np.cos(angle), CY + r_mid * np.sin(angle)
        mask = np.hypot(self.rows - y, self.cols - x) < size
        return mask, self.bare() - in_front_mm


def parity_frames():
    """``(scene, frames, walk)``: the synthetic frames the research reference was made from.

    ``frames`` maps a name to ``(frame, drift_mm)``: an animal rearing past the clear wall at a drift of
    0, 30 and 60 mm, one rearing over the opaque wall, a reflection on the wall beside an animal, and
    a 130 mm head on a 70 mm body beside a 130 mm cable. ``walk`` is eight frames of a walking animal
    whose floor drifts, for the drift tracker. Each frame draws its noise from its own seed.
    """
    scene = Scene()
    rear = scene.rearing_animal()
    plane = scene.plane()
    centre = np.hypot(scene.rows - CY, scene.cols - CX)
    cable = np.hypot(scene.rows - CY, scene.cols - (CX + 45)) < 3
    frames = {
        "rear_clear": (scene.frame([rear], rng=np.random.default_rng(11)), 0.0),
        "rear_clear_drift30": (scene.frame([rear], drift=30.0, rng=np.random.default_rng(11)), 30.0),
        "rear_clear_drift60": (scene.frame([rear], drift=60.0, rng=np.random.default_rng(11)), 60.0),
        "rear_opaque": (scene.frame([scene.rearing_animal(angle=np.pi / 2)], rng=np.random.default_rng(12)), 0.0),
        "reflection": (scene.frame([Animal(CX, CY)], blobs=[scene.detached_blob()], rng=np.random.default_rng(13)),
                       0.0),
        "head_and_cable": (scene.frame(blobs=[(centre < 14, plane - 70.0), (centre < 5, plane - 130.0),
                                              (cable, plane - 130.0)], rng=np.random.default_rng(14)), 0.0),
    }
    drifts = [6.0, 6.0, 10.0, 55.0, 10.0, 10.0, -3.0, 10.0]
    walk = [scene.frame([Animal(CX + 3 * k, CY)], drift=d, rng=np.random.default_rng(20 + k))
            for k, d in enumerate(drifts)]
    return scene, frames, walk


#: Where ``tracking_frames`` puts its events, by frame.
TRACKING_EVENTS = {"holes_alternate": (10, 12, 14), "holes_run": (30, 31, 32, 33), "tall_object": (45, 60),
                   "dropped_frame": 50, "leap": 61, "gap": 70, "empty": (80, 85), "length": 120}


def tracking_frames():
    """``(scene, frames, timestamps_ms)``: a 120-frame walk at 30 frames a second that exercises tracking.

    - Frames 0-44: the animal walks a circle 45 pixels round the centre while a flat 20 mm patch sits
      still on the far side (the start must choose the animal); a 5 pixel hole in the animal's depth
      on frames 10, 12 and 14 (filled from the neighbouring frames) and on 30 to 33 (filled from around).
    - Frames 45-59: a small 140 mm object stands 40 pixels from the animal.
    - Frame 50 comes 2 intervals after frame 49 (a dropped frame: no neighbours across it).
    - Frame 61: the animal leaps 45 pixels (beyond the tracking gate).
    - Frame 70 comes 0.8 s after frame 69 (a gap: the full-arena pass and a wide search).
    - Frames 80-84: no animal; from 85 it walks again from elsewhere.
    """
    scene = Scene()
    ev = TRACKING_EVENTS
    hole_frames = set(ev["holes_alternate"]) | set(ev["holes_run"])
    flat = Animal(CX - 70, CY + 45, angle=0.4, half_length=18, half_width=12, height=20)
    tall = None
    frames, times = [], []
    t = 0.0
    x, y, angle = CX + 45, CY, np.pi / 2
    for k in range(ev["length"]):
        if k == ev["dropped_frame"]:
            t += 2000.0 / 30.0
        elif k == ev["gap"]:
            t += 800.0
        elif k:
            t += 1000.0 / 30.0
        times.append(t)
        if k < ev["leap"]:
            a = 0.05 * k
            x, y, angle = CX + 45 * np.cos(a), CY + 45 * np.sin(a), a + np.pi / 2
        elif k == ev["leap"]:
            x -= 45.0
        elif k == ev["gap"]:
            x, y = CX + 20, CY - 50
        elif k == ev["empty"][1]:
            x, y, angle = CX - 40, CY - 10, 0.0
        else:
            x += 1.5
        animals = []
        if not ev["empty"][0] <= k < ev["empty"][1]:
            animals.append(Animal(x, y, angle=angle))
        if k < 45:
            animals.append(flat)
        if ev["tall_object"][0] <= k < ev["tall_object"][1]:
            tall = tall or Animal(x - 40, y + 25, half_length=12, half_width=8, height=140)
            animals.append(tall)
        frame = scene.frame(animals, rng=np.random.default_rng(100 + k))
        if k in hole_frames:
            frame[np.hypot(scene.rows - y, scene.cols - x) < 5] = 0
        frames.append(frame)
    return scene, np.stack(frames), np.array(times)


def intrinsics():
    from moseq2_extract.depth.types import Intrinsics

    return Intrinsics(WIDTH, HEIGHT, FX, FX, CX, CY, "nominal:kinect_v2")


def without_fillet(stage1):
    """``stage1`` with its crops measured from the height background and no curved wall foot added back."""
    from dataclasses import replace

    return replace(stage1, crop_background_mm=stage1.height_background_mm, fillet_mm=np.zeros_like(stage1.fillet_mm))


def write_dat(path, frames, metadata=True, big_endian=False):
    path = Path(path)
    frames = np.asarray(frames, dtype=">u2" if big_endian else "<u2")
    path.write_bytes(frames.tobytes())
    if metadata:
        info = {"DepthResolution": [frames.shape[2], frames.shape[1]], "IsLittleEndian": not big_endian,
                "SubjectName": "mouse", "SessionName": "session"}
        (path.parent / "metadata.json").write_text(json.dumps(info))
    return path


def write_avi(path, frames, fps=30, keyframe_interval=12):
    import av

    frames = np.asarray(frames, dtype=np.uint16)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "gray16le"
        stream.options = {"g": str(keyframe_interval)}
        for frame in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="gray16le")))
        out.mux(stream.encode())
    return Path(path)


def azure_calibration(fx_n=0.4929, fy_n=0.4930, cx_n=0.5162, cy_n=0.5007) -> bytes:
    """An Azure Kinect calibration file whose depth camera has these normalized intrinsics."""
    depth = {"Purpose": "CALIBRATION_CameraPurposeDepth", "SensorWidth": 1024, "SensorHeight": 1024,
             "Intrinsics": {"ModelParameters": [cx_n, cy_n, fx_n, fy_n, 0.1, 0.0]}}
    colour = {"Purpose": "CALIBRATION_CameraPurposePhotoVideo", "SensorWidth": 4096, "SensorHeight": 3072,
              "Intrinsics": {"ModelParameters": [0.5, 0.5, 0.47, 0.63]}}
    return json.dumps({"CalibrationInformation": {"Cameras": [colour, depth]}}).encode()


def write_mkv(path, frames, fps=30, calibration=None, depth_mode="NFOV_UNBINNED", gap_after=None, raw=False):
    """An Azure-Kinect-like ``.mkv``; ``gap_after`` drops one frame's time after that frame, as a dropped frame.

    The depth track is FFV1, or with ``raw`` the raw big-endian 16-bit samples an Azure Kinect stores, one
    frame per packet under the ``b16g`` FourCC. FFmpeg's Matroska muxer writes no FourCC for raw 16-bit grey
    (its bitmap header says plain RGB, which reads back as 15-bit colour), so the header is given ``b16g``
    after writing.
    """
    import struct

    import av

    frames = np.asarray(frames, dtype=np.uint16)
    height, width = frames.shape[1:]
    with av.open(str(path), "w", format="matroska", options={"allow_raw_vfw": "1"} if raw else {}) as out:
        colour = out.add_stream("ffv1", rate=fps)
        colour.width, colour.height, colour.pix_fmt = width, height, "gray"
        colour.metadata["title"] = "COLOR"
        depth = out.add_stream("rawvideo" if raw else "ffv1", rate=fps)
        depth.width, depth.height, depth.pix_fmt = width, height, "gray16be" if raw else "gray16le"
        depth.metadata["title"] = "DEPTH"
        depth.metadata["K4A_DEPTH_MODE"] = depth_mode
        for stream in (colour, depth):
            stream.time_base = Fraction(1, 1000)
        if calibration is not None:
            out.add_attachment("calibration.json", "application/octet-stream", calibration)
        skip = 0
        for i, sample in enumerate(frames):
            pts = round((i + skip) * 1000 / fps)
            if gap_after is not None and i == gap_after:
                skip += 1
            grey = av.VideoFrame.from_ndarray(np.full((height, width), 128, np.uint8), format="gray")
            deep = av.VideoFrame.from_ndarray(sample, format=depth.pix_fmt)
            for frame, stream in ((grey, colour), (deep, depth)):
                frame.pts, frame.time_base = pts, stream.time_base
                out.mux(stream.encode(frame))
        out.mux(colour.encode())
        out.mux(depth.encode())
    if raw:
        data = bytearray(Path(path).read_bytes())
        header = struct.pack("<IiiHHI", 40, width, -height, 1, 16, 0)  # BITMAPINFOHEADER, top-down, no FourCC
        at = data.index(header)
        data[at + 16:at + 20] = b"b16g"
        Path(path).write_bytes(bytes(data))
    return Path(path)


def timestamps_text(n, fps=30.0, start=674717230.0, drop=()):
    """``depth_ts.txt`` contents for ``n`` frames in ms, skipping one interval after each frame in ``drop``."""
    times, t = [], start
    for i in range(n):
        times.append(t)
        t += 1000.0 / fps * (2 if i in drop else 1)
    return "".join(f"{v:.4f} 0\n" for v in times)


def write_tar(path, frames, timestamps=True, metadata=True):
    frames = np.asarray(frames, dtype="<u2")
    members = {"depth.dat": frames.tobytes()}
    if timestamps:
        members["depth_ts.txt"] = timestamps_text(len(frames)).encode()
    if metadata:
        members["metadata.json"] = json.dumps({"DepthResolution": [frames.shape[2], frames.shape[1]],
                                               "IsLittleEndian": True}).encode()
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Path(path)


def log_depth_reads(monkeypatch, *, sampling: bool = True) -> list:
    """The time of every packet the depth reader reads from a video from here on, in the stream's time base: how
    far into the file it read. Without ``sampling``, packets read by ``Recording.sample``, which reads across
    the whole recording by design, are left out."""
    from moseq2_extract.depth import reader

    read, inside_sample = [], [False]
    real_open, real_sample = reader._open, reader.Recording.sample

    class Logged:
        def __init__(self, container):
            self._container = container

        def __getattr__(self, name):
            return getattr(self._container, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._container.__exit__(*exc)

        def demux(self, *streams):
            for packet in self._container.demux(*streams):
                if packet.pts is not None and packet.size and (sampling or not inside_sample[0]):
                    read.append(int(packet.pts))
                yield packet

        def decode(self, *streams):  # as PyAV decodes, through the logged demux
            for packet in self.demux(*streams):
                yield from packet.decode()

    def sample(self, *args, **kwargs):
        inside_sample[0] = True
        try:
            return real_sample(self, *args, **kwargs)
        finally:
            inside_sample[0] = False

    monkeypatch.setattr(reader, "_open", lambda path: Logged(real_open(path)))
    monkeypatch.setattr(reader.Recording, "sample", sample)
    return read


def sample_without_counting(monkeypatch) -> None:
    """``Recording.sample`` reads through a copy of the recording from here on, so it counts nothing on the
    recording itself. A recording as short as these is sampled by reading it whole, which counts its frames before
    any pass; a long one is sampled by seeking, which counts nothing."""
    import dataclasses

    from moseq2_extract.depth import reader

    real = reader.Recording.sample
    monkeypatch.setattr(reader.Recording, "sample", lambda self, *a, **k: real(dataclasses.replace(self), *a, **k))
