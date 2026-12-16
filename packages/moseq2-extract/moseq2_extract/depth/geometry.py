"""The arena: its floor plane, its outline, the objects in it and each pixel's distance to its wall.

``detect_arena`` works on the background alone (depths between 200 and 3,000 mm):

1. Up to five planes are found one after another by RANSAC (``fit_plane_ransac``), each taking its
   inliers (within 10 mm) out of the pool for the next. A plane steeper than 0.85 mm per pixel is a
   wall and is never fitted.
2. Each plane's inliers, with speckles of about 3 mm closed, split into connected regions. A region
   of at least 300 pixels whose area with holes filled is at least ``MIN_ARENA_AREA_CM2`` is a
   candidate floor, scored for what an arena floor looks like: the ring around it (18 mm wide) sits
   above it (recessed) rather than below it (a tabletop whose edge drops off); it encloses no
   deeper hole (a tabletop around a sunken arena does); it does not run along the image border; it
   is solid and near the centre; it is large and deep; its depth agrees with its plane's (a plane
   bridging two levels does not); its plane is not steep.
3. The floor plane is fitted again by RANSAC (12 mm) on the winner shrunk by 8 mm, so the foot of a
   sloping wall cannot pull it, and the arena is the connected region of the new plane's inliers
   (within ``FLOOR_INLIER_MM``) that overlaps the winner most, its holes filled.

Then ``Arena`` (``types``) is filled in: the floor's depth and pixel size, its tilt and area, the
segmentation mask (the arena plus the inner wall within 12 mm of it that sits no deeper than the
floor), the static objects (more than ``STATIC_OBJECT_MM`` above the floor plane and at least 8 mm
in from the wall), and the distance to the wall. Every random draw comes from one generator seeded
with ``SEED``, so the same background always gives the same arena.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from moseq2_common.records import InputError

from moseq2_extract.depth.types import Arena, Intrinsics

__all__ = ["FLOOR_INLIER_MM", "MIN_ARENA_AREA_CM2", "ArenaNotFoundError", "detect_arena", "disk",
           "fit_plane_ransac", "plane_image"]

FLOOR_INLIER_MM = 25.0
MIN_ARENA_AREA_CM2 = 200.0
STATIC_OBJECT_MM = 15.0
SEED = 17
#: Plausible background depths for the floor search, in mm.
_DEPTH_RANGE = (200.0, 3000.0)
_DISCOVER_INLIER_MM = 10.0
_REFIT_INLIER_MM = 12.0
_MAX_PLANES = 5
_MAX_SLOPE = 0.85
ISSUES = "https://github.com/dattalab/moseq2-app/issues"


class ArenaNotFoundError(InputError):
    """A background in which no arena floor can be found."""


def disk(radius_px: int) -> np.ndarray:
    """An elliptical structuring element of radius ``radius_px`` (at least 1)."""
    r = max(1, int(radius_px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def plane_image(coeffs: tuple[float, float, float], height: int, width: int) -> np.ndarray:
    """float32 ``(height, width)``: ``a * x + b * y + c`` at every pixel."""
    a, b, c = coeffs
    yy, xx = np.mgrid[0:height, 0:width]
    return (a * xx + b * yy + c).astype(np.float32)


def fit_plane_ransac(xs, ys, zs, inlier_mm: float, rng: np.random.Generator, n_iters: int = 350,
                     max_slope: float = _MAX_SLOPE):
    """``(coeffs, inliers)`` of ``z = a x + b y + c`` fitted by RANSAC, or ``(None, all False)``.

    Hypotheses are planes through three points of an 8,000-point subsample (drawn once), skipping
    degenerate triples and planes steeper than ``max_slope``; the one with most subsample points
    within ``inlier_mm`` wins (at least 30), and is refined twice by least squares on all its inliers,
    keeping a refinement only while it stays under ``max_slope``.
    """
    n = len(xs)
    if n < 50:
        return None, np.zeros(n, dtype=bool)
    if n > 8000:
        pick = rng.choice(n, size=8000, replace=False)
        sx, sy, sz = xs[pick], ys[pick], zs[pick]
    else:
        sx, sy, sz = xs, ys, zs
    triples = rng.integers(0, len(sx), size=(n_iters, 3))
    best_count, best = -1, None
    for i0, i1, i2 in triples.tolist():
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 100.0:
            continue
        a = ((z1 - z0) * (y2 - y0) - (z2 - z0) * (y1 - y0)) / det
        b = ((x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)) / det
        if math.hypot(a, b) > max_slope:
            continue
        c = z0 - a * x0 - b * y0
        count = int(np.count_nonzero(np.abs(sz - (a * sx + b * sy + c)) <= inlier_mm))
        if count > best_count:
            best_count, best = count, (float(a), float(b), float(c))
    if best is None or best_count < 30:
        return None, np.zeros(n, dtype=bool)
    a, b, c = best
    for _ in range(2):
        inliers = np.abs(zs - (a * xs + b * ys + c)) <= inlier_mm
        if np.count_nonzero(inliers) < 50:
            break
        design = np.column_stack([xs[inliers], ys[inliers], np.ones(np.count_nonzero(inliers), dtype=np.float64)])
        coef = np.linalg.lstsq(design, zs[inliers], rcond=None)[0]
        if math.hypot(float(coef[0]), float(coef[1])) <= max_slope:
            a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    return (a, b, c), np.abs(zs - (a * xs + b * ys + c)) <= inlier_mm


def _fit(bg, mask, inlier_mm, rng, **kwargs):
    ys, xs = np.nonzero(mask)
    return fit_plane_ransac(xs.astype(np.float64), ys.astype(np.float64), bg[ys, xs].astype(np.float64),
                            inlier_mm, rng, **kwargs)


def _candidates(bg, valid, intrinsics, rng):
    """Every candidate floor region, as a dict with its ``score``; see the module docstring, steps 1 and 2."""
    height, width = bg.shape
    border = np.zeros((height, width), dtype=bool)
    border[:3, :] = border[-3:, :] = border[:, :3] = border[:, -3:] = True
    remaining = valid.copy()
    found = []
    for _ in range(_MAX_PLANES):
        if np.count_nonzero(remaining) < 400:
            break
        coeffs, _ = _fit(bg, remaining, _DISCOVER_INLIER_MM, rng)
        if coeffs is None:
            break
        plane = plane_image(coeffs, height, width)
        inliers = valid & (np.abs(bg - plane) <= _DISCOVER_INLIER_MM)
        remaining &= ~inliers
        med_z = float(np.median(bg[inliers])) if np.any(inliers) else 650.0
        mm_px = intrinsics.mean_mm_per_px(med_z)
        closed = cv2.morphologyEx(inliers.astype(np.uint8), cv2.MORPH_CLOSE,
                                  disk(round(3.0 / max(mm_px, 0.5)))) > 0
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed.astype(np.uint8))
        slope = math.hypot(coeffs[0], coeffs[1])
        ring_r = max(4, int(round(18.0 / max(mm_px, 0.5))))
        for label in range(1, n_labels):
            if int(stats[label, cv2.CC_STAT_AREA]) < 300:
                continue
            region = labels == label
            region_z = float(np.median(bg[region & valid]))
            sx, sy = intrinsics.mm_per_px(region_z)
            filled = ndimage.binary_fill_holes(region)
            filled_px = int(np.count_nonzero(filled))
            area_cm2 = filled_px * sx * sy / 100.0
            if area_cm2 < MIN_ARENA_AREA_CM2:
                continue
            holes = filled & ~region
            deeper_hole = int(np.count_nonzero(holes & valid & (bg > plane + 25.0))) / max(1, filled_px)
            ring = (cv2.dilate(filled.astype(np.uint8), disk(ring_r)) > 0) & ~filled
            ring_valid = ring & valid
            n_ring = int(np.count_nonzero(ring_valid))
            if n_ring > 20:
                recessed = float(np.count_nonzero(ring_valid & (bg < plane - 15.0))) / n_ring
                drop_off = float(np.count_nonzero(ring_valid & (bg > plane + 25.0))) / n_ring
            else:
                # An open arena over a black or empty surround: nothing around it returns depth.
                recessed, drop_off = 0.75, 0.0
            perimeter = filled & ~(cv2.erode(filled.astype(np.uint8), disk(2)) > 0)
            border_touch = float(np.count_nonzero(perimeter & border)) / max(1, int(np.count_nonzero(perimeter)))
            cx, cy = float(centroids[label, 0]), float(centroids[label, 1])
            centre_dist = math.hypot((cx - width / 2.0) / (width / 2.0), (cy - height / 2.0) / (height / 2.0))
            contours, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(contours[0])) if contours else float(filled_px)
            solidity = float(filled_px) / max(1.0, hull)
            mismatch = 1.5 if abs(region_z - med_z) > 40.0 else 0.0
            score = (2.5 * recessed - 4.0 * deeper_hole - 2.0 * drop_off - 1.8 * border_touch + 1.0 * solidity
                     + 0.4 * math.log1p(area_cm2 / 500.0) - 0.6 * centre_dist + 0.0015 * region_z - mismatch
                     - 0.4 * slope)
            found.append({"score": score, "region": region, "filled": filled, "z": region_z})
    return found


def _not_found(recording, bg, valid) -> ArenaNotFoundError:
    low, high = _DEPTH_RANGE
    return ArenaNotFoundError(
        f"No arena floor was found in {recording}: its background has no flat region of at least "
        f"{MIN_ARENA_AREA_CM2:.0f} cm² that looks like a floor. Of the background's {bg.size:,} pixels, "
        f"{int(np.count_nonzero(valid)):,} hold a depth between {low:,.0f} and {high:,.0f} mm.",
        fix=f"check that the camera sees the arena floor from above and that the recording's depth is in "
            f"millimeters. If it does, report the recording at {ISSUES} so the arena detection can be fixed.")


def detect_arena(background_mm: np.ndarray, intrinsics: Intrinsics, recording: str = "the recording") -> Arena:
    """The arena in ``background_mm``; see the module docstring. ``recording`` names it in the error.

    Raises ``ArenaNotFoundError`` when no region qualifies as a floor.
    """
    bg = np.asarray(background_mm, dtype=np.float32)
    height, width = bg.shape
    low, high = _DEPTH_RANGE
    valid = (bg > low) & (bg < high) & np.isfinite(bg)
    rng = np.random.default_rng(SEED)
    found = _candidates(bg, valid, intrinsics, rng)
    if not found:
        raise _not_found(recording, bg, valid)
    best = max(found, key=lambda candidate: candidate["score"])

    mm_px = intrinsics.mean_mm_per_px(best["z"])
    shrunk = cv2.erode(best["region"].astype(np.uint8), disk(round(8.0 / max(mm_px, 0.5)))) > 0
    floor = shrunk & valid if np.count_nonzero(shrunk & valid) >= 300 else best["region"] & valid
    coeffs, _ = _fit(bg, floor, min(_REFIT_INLIER_MM, FLOOR_INLIER_MM), rng, n_iters=250)
    if coeffs is None:
        ys, xs = np.nonzero(floor)
        design = np.column_stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs), dtype=np.float64)])
        fitted = np.linalg.lstsq(design, bg[ys, xs].astype(np.float64), rcond=None)[0]
        coeffs = (float(fitted[0]), float(fitted[1]), float(fitted[2]))
    plane = plane_image(coeffs, height, width)

    inliers = valid & (np.abs(bg - plane) <= FLOOR_INLIER_MM)
    closed = cv2.morphologyEx(inliers.astype(np.uint8), cv2.MORPH_CLOSE, disk(round(3.0 / max(mm_px, 0.5)))) > 0
    n_labels, labels = cv2.connectedComponents(closed.astype(np.uint8))
    overlap = np.bincount(labels[best["region"]], minlength=n_labels)
    overlap[0] = 0
    winner = int(np.argmax(overlap))
    mask = ndimage.binary_fill_holes(labels == winner) if winner > 0 else best["filled"]
    return _arena(bg, plane, coeffs, np.asarray(mask, dtype=bool), intrinsics)


def _arena(bg, plane, coeffs, mask, intrinsics) -> Arena:
    floor_depth = float(np.median(plane[mask]))
    sx, sy = intrinsics.mm_per_px(floor_depth)
    mm_px = math.sqrt(sx * sy)
    a, b, _ = coeffs

    wall = cv2.dilate(mask.astype(np.uint8), disk(max(2, int(round(12.0 / max(mm_px, 0.25)))))) > 0
    inner_wall = wall & ~mask & (bg > 200.0) & (bg <= plane + 25.0)

    inner_floor = cv2.erode(mask.astype(np.uint8), disk(round(8.0 / max(mm_px, 0.25)))) > 0
    if not np.any(inner_floor):
        inner_floor = mask
    static = inner_floor & (bg > 0) & ((plane - bg) > STATIC_OBJECT_MM)

    dist = ndimage.distance_transform_edt(mask).astype(np.float32) * float(mm_px)
    return Arena(floor_plane_mm=plane, plane_coeffs=tuple(coeffs), mask=mask, segmentation_mask=mask | inner_wall,
                 static_object_mask=static, dist_to_wall_mm=dist, floor_depth_mm=floor_depth, mm_per_px=mm_px,
                 tilt_mm_per_m=float(math.hypot(a / sx, b / sy) * 1000.0),
                 area_cm2=float(np.count_nonzero(mask)) * sx * sy / 100.0)
