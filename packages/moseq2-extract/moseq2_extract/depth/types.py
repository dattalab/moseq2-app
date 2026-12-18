"""The records the depth extraction's stages pass to one another.

Every image is in the recording's own pixel grid, ``(H, W)`` rows by columns, unless its field says
otherwise. Depths and heights are millimeters in float32; coordinates are pixels, ``x`` along a row
and ``y`` down the image.

``Intrinsics`` (``intrinsics.py``): the depth camera's pinhole model.

- ``width``, ``height``: the depth image's size in pixels.
- ``fx``, ``fy``: focal lengths in pixels. A pixel at depth ``z`` mm spans ``z / fx`` mm across and
  ``z / fy`` mm down.
- ``cx``, ``cy``: the principal point in pixels.
- ``source``: where the values came from: ``calibration:<mode>`` when read from the calibration an
  Azure Kinect stores in its ``.mkv``, ``nominal:<camera>`` when taken from the known cameras' table.

``Background`` (``background.py``): the empty arena, from the frames sampled across the recording.

- ``depth_mm``: float32 ``(H, W)``, each pixel's depth with the animal absent: the median of its
  samples where they form one cluster, and the median of the deeper (floor) cluster where the animal
  lingered long enough to form a second. 0 where no sample held a depth.
- ``noise_sd_mm``: the floor's depth noise, one standard deviation, from pixels the animal rarely
  visited; 3.0 when too few pixels qualify.
- ``n_samples``: how many frames it was computed from.
- ``valid_fraction``: float32 ``(H, W)``, the fraction of those frames in which the pixel held a
  depth. An opaque wall holds one in nearly every frame; a transparent or black wall in almost none.

``Arena`` (``geometry.py``): the arena floor, found in the background.

- ``floor_plane_mm``: float32 ``(H, W)``, the fitted floor plane's depth at every pixel,
  ``a * x + b * y + c``, defined inside the arena and out.
- ``plane_coeffs``: ``(a, b, c)``, in mm per pixel, mm per pixel and mm.
- ``mask``: bool ``(H, W)``, the arena floor (the 2D arena mask): the floor plane's pixels in the
  winning flat region, with anything standing on the floor (a novel object) filled in.
- ``segmentation_mask``: bool ``(H, W)``, ``mask`` plus the strip of inner wall within about 12 mm of
  the floor, where an animal rearing against the wall stands.
- ``static_object_mask``: bool ``(H, W)``, background pixels inside the floor (at least 8 mm from
  the wall) that stand more than 15 mm above the floor plane: objects in the arena.
- ``dist_to_wall_mm``: float32 ``(H, W)``, distance from each floor pixel to the nearest pixel
  outside ``mask``, in mm at the floor's depth; 0 outside.
- ``floor_depth_mm``: the median of ``floor_plane_mm`` over ``mask``.
- ``mm_per_px``: the size of one pixel at ``floor_depth_mm``, the geometric mean of its two sides.
- ``tilt_mm_per_m``: how steeply the floor plane slopes, in mm of depth per meter across the floor.
- ``area_cm2``: the floor's area.

``Roi3D`` (``roi3d.py``): what the 3D arena membership test needs, built once per recording. An
animal rearing near the wall projects outside the 2D arena mask in the image; the test keeps a
pixel outside the mask when its 3D point, dropped straight onto the floor plane, lands inside the
arena and it connects through small depth steps to the animal inside.

- ``shape``: ``(H, W)``.
- ``fx``, ``fy``, ``cx``, ``cy``: the intrinsics, as floats.
- ``normal``: ``(nx, ny, nz)``, the floor plane's unit normal in camera coordinates (``nz > 0``),
  and ``plane_offset``: ``d`` in ``n · P = d``, in mm.
- ``mm_per_px``: as ``Arena.mm_per_px``, at least 0.2.
- ``rays_x``, ``rays_y``: float32 ``(H, W)``, ``(x - cx) / fx`` and ``(y - cy) / fy``.
- ``floor_plane_mm``: float32 ``(H, W)``, as ``Arena.floor_plane_mm``.
- ``background_mm``: float32 ``(H, W)``, ``Background.depth_mm`` (the walls included).
- ``background_valid``: bool ``(H, W)``, ``background_mm`` is finite and above 100 mm.
- ``static_wall``: bool ``(H, W)``, an opaque surface: ``background_valid`` and a depth in at least
  35% of the sampled frames.
- ``wall_foot_dist_mm``: float32 ``(H, W)``, for a static wall pixel outside the arena, the signed
  distance to the arena edge of the point where the wall itself drops onto the floor plane; -999
  elsewhere.
- ``arena_mask``: bool ``(H, W)``, ``Arena.mask``.
- ``outer_band``: bool ``(H, W)``, pixels outside the arena within 120 mm of its edge, where a
  rearing animal can project.
- ``signed_dist_mm``: float32 ``(H, W)``, distance to the arena edge in mm, positive inside.
- ``z_lo_mm``, ``z_hi_mm``: float32 ``(H, W)``, on ``outer_band`` the depths a rearing animal's
  pixel can have before drift (between 300 mm and 20 mm above the floor, and at least 20 mm in front
  of an opaque wall); ``1e9`` and ``-1e9`` elsewhere.
- ``z_lo_u16``, ``z_hi_u16``: uint16 ``(H, W)``, the same bounds widened by 45 mm, for a first pass
  on the raw frame without converting it; 65535 and 0 off the band.
- ``band_count``: int32 ``(H + 1, W + 1)``, ``cv2.integral`` of ``outer_band``, so whether a window
  holds any band pixel is four lookups.
- ``band_ys``, ``band_xs``: intp, the band's pixels in row-major order, and ``band_lo_u16``,
  ``band_hi_u16``: their widened bounds, for the first pass over a window much larger than the band.
- ``wall_foreground_mm`` (20): how far in front of an opaque wall a pixel must be.
- ``wall_foot_margin_mm`` (8): how much further inside the arena than the wall's own foot a pixel in
  front of an opaque wall must land.
- ``min_rear_height_mm`` (20), ``max_rear_height_mm`` (300): the heights above the floor considered.
- ``max_step_mm`` (30): the largest depth step between neighbouring pixels of one connected animal.
- ``min_seed_area_mm2`` (150): the smallest animal component inside the arena that can carry
  pixels outside it. The probe replaces it with a value derived from the animal's size.

``ArenaGrid`` (``grid.py``): the fixed grid the segmenter sees, centred on the arena.

- ``size``: grid side in pixels (256).
- ``mm_per_px``: the nominal grid pixel (2.0 mm); ``scale``: the grid scale (1.0 for mice, 0.45 for
  rats); ``effective_mm_per_px``: ``mm_per_px / scale``, the floor distance one grid pixel spans.
- ``raw_to_grid``, ``grid_to_raw``: float32 ``(2, 3)`` affine maps between image and grid pixels.
- ``raw_shape``: ``(H, W)``.
- ``wall_channel``: float32 ``(size, size)``, the segmenter's third input channel: the signed
  distance to the arena edge in grid pixels, times the nominal 2.0 mm, over 40, clipped to
  ``[-0.5, 1.0]``.
- ``arena_size_mm``: ``(width, height)`` of the arena's bounding box at the floor.
- ``fits``: whether the arena fits on the grid (within 4 mm); when it doesn't, the edge of the
  arena falls off the grid at this scale.

``Stage1`` (``stage1.py``): everything per recording that the per-frame stages read.

- ``intrinsics``: ``Intrinsics``.
- ``background``: ``Background``.
- ``arena``: ``Arena``, found in ``background.depth_mm``.
- ``roi3d``: ``Roi3D``, built from ``background.depth_mm``.
- ``background_mode``: ``"quantile"`` or ``"plane_over_burn_in"``.
- ``effective_background_mm``: float32 ``(H, W)``, what heights and the floor drift are measured
  against: ``background.depth_mm``; under ``"plane_over_burn_in"`` the floor plane over
  ``burnt_in_patch`` and the background elsewhere.
- ``height_background_mm``: float32 ``(H, W)``, ``effective_background_mm`` with the floor plane
  filled into pixels inside the arena where the background held no depth.
- ``height_background_valid``: bool ``(H, W)``, where ``height_background_mm`` holds a usable depth
  (above 100 mm).
- ``burnt_in_patch``: bool ``(H, W)``, where the background holds something raised that moved away
  during the recording (some sample frames show the floor there): an animal burnt into the
  background, as opposed to an object standing on the floor. Empty when there is none.
- ``crop_background_mm``: float32 ``(H, W)``, what the animal's crop heights are measured against:
  ``height_background_mm`` with the floor plane on the transparent-wall pixels of the arena's rim
  (within 35 mm of the wall, where ``roi3d.static_wall`` is False). Usable wherever
  ``height_background_valid`` is.
- ``fillet_mm``: float32 ``(H, W)``, the height of the wall's curved foot inside the arena above the
  floor plane, ``floor_plane - height_background``, fading out between 25 and 35 mm from the wall,
  where the crop's heights add it back in front of it; 0 elsewhere (``heights.wall_fillet``).
- ``fillet_ramp_start_mm``: the height measured in front of the curve from which it starts being
  added back, ``max(6, 2 * background.noise_sd_mm)``.

``Heights`` (``heights.py``): one frame's signed heights over a window of the image.

- ``mm``: float32 ``(h, w)``, height above the background, ``(background - depth) + drift``, signed
  and unclipped; for pixels outside the arena that the 3D test accepted, height above the floor
  plane instead. 0 where ``valid`` is 0.
- ``valid``: uint8 ``(h, w)``, 1 where the pixel held a depth, the background held one, and the
  pixel is in the arena or accepted by the 3D test.
- ``y0``, ``x0``: where the window's top left corner sits in the image.
- ``exterior_y``, ``exterior_x``: int32, image coordinates of the pixels the 3D test accepted.
- ``drift_mm``: the floor drift the heights were corrected by.

``Probe`` (filled by the startup probe): the animal's measured size and what follows
from it.

- ``grid_scale``: the segmenter grid scale, 1.0 or 0.45.
- ``pixel_size_mm``: the output crop's pixel, 2.0 or 4.5 mm; ``crop_size_px``: its side (80).
- ``area_mm2``, ``length_mm``, ``width_mm``, ``height_mm``: the animal's median area, length and
  width, and its median 90th-percentile height (``L_med``, ``W_med``, ``H_med``).
- ``length_p95_mm``: the 95th percentile of its length.
- ``height_clip_mm``, ``ceiling_mm``: the height clip and the ceiling above which a small blob is a
  cable or reflection, not animal.
- ``min_area_mm2``, ``max_area_mm2``: the plausible range of a segmented animal's area.
- ``max_reference_area_mm2``, ``max_reference_height_mm``: the tracker's caps on its running
  reference area and height.
- ``min_seed_area_mm2``: the 3D test's smallest seed (``Roi3D.min_seed_area_mm2``).
- ``pup``: whether the animal is pup-sized; ``zoom``: the segmenter's zoom for it (1.0 otherwise).
- ``cable_score``: the fraction of probe frames showing elevated pixels near the animal but outside
  it; ``cable_detected``: whether that flags a cable.
- ``burn_in``: whether the background had the animal burnt in, so that heights are measured against
  the floor plane over ``Stage1.burnt_in_patch``.
- ``n_frames``: probe frames; ``n_found``, ``n_found_rat_scale``: frames with an animal at grid
  scale 1.0 and 0.45.
- ``cable_confidence``: how sure ``cable_detected`` is: ``"high"``, ``"moderate"`` or ``"low"``, or
  ``"not applicable"`` for a rat-scale animal, which is never flagged.
- ``cable_score_85``: the same fraction counting only pixels 85 mm and higher; with ``cable_score``
  it makes ``cable_score_combined``, ``0.65 * cable_score + 0.35 * cable_score_85``.
- ``n_found_zoomed``: frames with an animal in the zoomed probe for pups, 0 when it did not run.
- ``arena_coverage``: the fraction of the arena floor the grid covers at grid scale 1.0.
- ``full_arena_scale``: the grid scale of the full-arena pass: ``grid_scale``, or for a mouse in an
  arena wider than the 1.0 grid, the smaller scale at which the grid covers it.
- ``found_fraction``: the fraction of probe frames in which the probe the measurements came from found
  an animal. The rules accept as little as 0.20, and a low one is worth showing in the preview and
  the diagnostics, since the size was measured on few frames.

``Candidate`` (filled by segmentation, read by tracking and the crops): one blob the segmenter
found, measured at the animal's own depth.

- ``x_px``, ``y_px``: its probability-weighted centroid in the image.
- ``x_mm``, ``y_mm``: the same point in mm from the optical axis, at ``z_mouse_mm``.
- ``z_mouse_mm``: the depth of the animal's body: the floor's depth under the centroid less the
  blob's mean height, at least 150 mm.
- ``area_mm2``, ``length_mm``, ``width_mm``, ``angle_rad``: its area, and the ellipse of its moments
  weighted by probability and by height clipped to 5-40 mm (length and width ``4 * sqrt``
  of the eigenvalues, the long axis's angle in ``(-pi/2, pi/2]`` measured from the image's x axis).
- ``height_mean_mm``, ``height_p90_mm``, ``height_max_mm``: over its valid pixels with a positive
  height at or under the ceiling, clipped to the height clip.
- ``dist_to_wall_mm``: the floor's distance to the arena edge under the centroid.
- ``valid_fraction``: the fraction of its pixels that held a depth.
- ``mean_probability``, ``max_probability``: the segmenter's probability over its pixels.
- ``bbox_px``: ``(x0, y0, x1, y1)``, half-open, the image pixels its grid box covers, plus one.
- ``box``: ``(u0, v0, u1, v1)``, half-open, its box on the segmenter grid it was found on.
- ``mask``: bool ``(v1 - v0, u1 - u0)``, its pixels in ``box``.
- ``grid_to_raw``: ``(ax, tx, ay, ty)``: image ``x = ax * u + tx`` and ``y = ay * v + ty`` for a
  point ``(u, v)`` on that grid.

``FrameResult`` (filled by segmentation and tracking, read by heading): one frame's animal.

- ``index``: the frame's index in the recording.
- ``lost``: no animal was found; the animal's fields then hold their empty values (NaN, zeros,
  None), and only the pass's (``full_arena_pass``, ``drift_mm``, ``n_blobs``, ``pixel_size_mm``,
  ``exterior_y``, ``exterior_x``) are filled.
- ``centroid_px``: ``(x, y)`` of the animal in the image.
- ``mask``: bool, the animal's pixels on ``crop_mm``'s grid.
- ``crop_mm``: float32 ``(C, C)``, heights around the centroid at ``pixel_size_mm``, not rotated,
  0 outside ``mask``. Image ``x`` runs along the crop's columns and ``y`` down its rows.
- ``flip_channels``: float32, the flip crop's raw channels before normalization.
- ``probability``: the segmenter's mean probability over the animal's pixels.
- ``full_arena_pass``: whether this frame ran the full-arena pass.
- ``candidate``: the ``Candidate`` tracking chose.
- ``probability_crop``: float32 ``(C, C)``, the segmenter's probability over ``crop_mm``'s window,
  not masked; under 1e-12 where the pass that found the animal did not reach.
- ``outline_mm``: float32 ``(C, C)``, the heights over ``crop_mm``'s window with no mask
  (``crop.crop_outline``), and ``outline_weight``, float32, the soft outline's weight
  (``crop.outline_weight``): the written frame is their product, warped.
- ``max_probability``: its highest probability over the animal's pixels.
- ``filled``: bool ``(C, C)``, the animal's pixels whose height the hole fill supplied.
- ``filled_fraction``, ``valid_fraction``: the fraction of the animal's pixels (in the image) that
  the hole fill supplied, and that held a depth.
- ``axis_angle_rad``: the animal's long axis, kept within 90 degrees of the previous frame's so it
  does not jump by 180 degrees; no head or tail.
- ``drift_mm``: the floor drift the frame's heights were corrected by.
- ``jump_mm``: how far the animal was from where tracking predicted it; after a reacquisition, from
  its last position (0 for the first frame).
- ``n_blobs``: the blobs the segmenter's pass found, before any was filtered out.
- ``pixel_size_mm``: the crop's pixel.
- ``exterior_y``, ``exterior_x``: int32, the image pixels outside the arena the 3D test accepted in
  the pass's window.
- ``window_px``: ``(x0, y0, x1, y1)``, the image box the local window covered, for a frame the local
  window ran on; None for a full-arena pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["Arena", "ArenaGrid", "Background", "Candidate", "FrameResult", "Heights", "Intrinsics", "Probe",
           "Roi3D", "Stage1"]


@dataclass(frozen=True)
class Intrinsics:
    """The depth camera's pinhole model (module docstring)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    source: str

    def mm_per_px(self, z_mm: float) -> tuple[float, float]:
        """The ``(across, down)`` size of one pixel at depth ``z_mm``, in mm."""
        return float(z_mm) / self.fx, float(z_mm) / self.fy

    def mean_mm_per_px(self, z_mm: float) -> float:
        """The geometric mean of ``mm_per_px(z_mm)``."""
        sx, sy = self.mm_per_px(z_mm)
        return math.sqrt(sx * sy)

    def px_to_mm(self, x_px, y_px, z_mm):
        """Image coordinates at depth ``z_mm`` as millimeters from the optical axis, ``(x_mm, y_mm)``."""
        z = np.asarray(z_mm, dtype=np.float64)
        x_mm = (np.asarray(x_px, dtype=np.float64) - self.cx) * (z / self.fx)
        y_mm = (np.asarray(y_px, dtype=np.float64) - self.cy) * (z / self.fy)
        return x_mm, y_mm


@dataclass(frozen=True)
class Background:
    """The empty arena (module docstring)."""

    depth_mm: np.ndarray
    noise_sd_mm: float
    n_samples: int
    valid_fraction: np.ndarray


@dataclass(frozen=True)
class Arena:
    """The arena floor (module docstring)."""

    floor_plane_mm: np.ndarray
    plane_coeffs: tuple[float, float, float]
    mask: np.ndarray
    segmentation_mask: np.ndarray
    static_object_mask: np.ndarray
    dist_to_wall_mm: np.ndarray
    floor_depth_mm: float
    mm_per_px: float
    tilt_mm_per_m: float
    area_cm2: float


@dataclass(frozen=True)
class Roi3D:
    """The 3D arena membership test's per-recording tables (module docstring)."""

    shape: tuple[int, int]
    fx: float
    fy: float
    cx: float
    cy: float
    normal: tuple[float, float, float]
    plane_offset: float
    mm_per_px: float
    rays_x: np.ndarray
    rays_y: np.ndarray
    floor_plane_mm: np.ndarray
    background_mm: np.ndarray
    background_valid: np.ndarray
    static_wall: np.ndarray
    wall_foot_dist_mm: np.ndarray
    arena_mask: np.ndarray
    outer_band: np.ndarray
    signed_dist_mm: np.ndarray
    z_lo_mm: np.ndarray
    z_hi_mm: np.ndarray
    z_lo_u16: np.ndarray
    z_hi_u16: np.ndarray
    band_count: np.ndarray | None = None
    band_ys: np.ndarray | None = None
    band_xs: np.ndarray | None = None
    band_lo_u16: np.ndarray | None = None
    band_hi_u16: np.ndarray | None = None
    wall_foreground_mm: float = 20.0
    wall_foot_margin_mm: float = 8.0
    min_rear_height_mm: float = 20.0
    max_rear_height_mm: float = 300.0
    max_step_mm: float = 30.0
    min_seed_area_mm2: float = 150.0


@dataclass(frozen=True)
class ArenaGrid:
    """The segmenter's grid over the arena (module docstring)."""

    size: int
    mm_per_px: float
    scale: float
    effective_mm_per_px: float
    raw_to_grid: np.ndarray
    grid_to_raw: np.ndarray
    raw_shape: tuple[int, int]
    wall_channel: np.ndarray
    arena_size_mm: tuple[float, float]
    fits: bool


@dataclass(frozen=True)
class Stage1:
    """Everything per recording that the per-frame stages read (module docstring)."""

    intrinsics: Intrinsics
    background: Background
    arena: Arena
    roi3d: Roi3D
    background_mode: str
    effective_background_mm: np.ndarray
    height_background_mm: np.ndarray
    height_background_valid: np.ndarray
    burnt_in_patch: np.ndarray
    crop_background_mm: np.ndarray
    fillet_mm: np.ndarray
    fillet_ramp_start_mm: float


@dataclass
class Heights:
    """One frame's signed heights over a window of the image (module docstring)."""

    mm: np.ndarray
    valid: np.ndarray
    y0: int
    x0: int
    exterior_y: np.ndarray
    exterior_x: np.ndarray
    drift_mm: float


@dataclass(frozen=True)
class Probe:
    """The animal's measured size and what follows from it (module docstring)."""

    grid_scale: float
    pixel_size_mm: float
    crop_size_px: int
    area_mm2: float
    length_mm: float
    width_mm: float
    height_mm: float
    length_p95_mm: float
    height_clip_mm: float
    ceiling_mm: float
    min_area_mm2: float
    max_area_mm2: float
    max_reference_area_mm2: float
    max_reference_height_mm: float
    min_seed_area_mm2: float
    pup: bool
    zoom: float
    cable_score: float
    cable_detected: bool
    burn_in: bool
    n_frames: int
    n_found: int
    n_found_rat_scale: int
    cable_confidence: str = "moderate"
    n_found_zoomed: int = 0
    arena_coverage: float = 1.0
    full_arena_scale: float = 1.0
    cable_score_85: float = 0.0
    found_fraction: float = 1.0

    @property
    def cable_score_combined(self) -> float:
        """``0.65 * cable_score + 0.35 * cable_score_85``."""
        return 0.65 * self.cable_score + 0.35 * self.cable_score_85


@dataclass
class Candidate:
    """One blob the segmenter found (module docstring)."""

    x_px: float
    y_px: float
    x_mm: float
    y_mm: float
    z_mouse_mm: float
    area_mm2: float
    length_mm: float
    width_mm: float
    angle_rad: float
    height_mean_mm: float
    height_p90_mm: float
    height_max_mm: float
    dist_to_wall_mm: float
    valid_fraction: float
    mean_probability: float
    max_probability: float
    bbox_px: tuple[int, int, int, int]
    box: tuple[int, int, int, int]
    mask: np.ndarray
    grid_to_raw: tuple[float, float, float, float]

    @property
    def elongation(self) -> float:
        """``length_mm / width_mm``, the width at least 1 mm."""
        return self.length_mm / max(self.width_mm, 1.0)


@dataclass
class FrameResult:
    """One frame's animal (module docstring)."""

    index: int
    lost: bool
    centroid_px: tuple[float, float]
    mask: np.ndarray
    crop_mm: np.ndarray
    flip_channels: np.ndarray
    probability: float
    full_arena_pass: bool
    candidate: Candidate | None = None
    probability_crop: np.ndarray | None = None
    max_probability: float = 0.0
    filled: np.ndarray | None = None
    filled_fraction: float = 0.0
    valid_fraction: float = 0.0
    axis_angle_rad: float = math.nan
    drift_mm: float = 0.0
    jump_mm: float = math.nan
    n_blobs: int = 0
    pixel_size_mm: float = 2.0
    exterior_y: np.ndarray | None = None
    exterior_x: np.ndarray | None = None
    window_px: tuple[float, float, float, float] | None = None
    outline_mm: np.ndarray | None = None
    outline_weight: np.ndarray | None = None
