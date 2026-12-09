"""Crowd movies draw each mouse where it was, near the image edges as well.

``make_crowd_matrix`` draws every example from its extracted crop: the crop is
turned back to the angle the mouse had in the recording (and turned a half
turn first where the flip classifier flagged the frame), a dot marks the
crop's centre during the syllable, and the crop goes on the image centred on
the mouse's centroid. A mouse within half a crop of an image edge has part of
its crop outside the image. That part is cut off where it lies, so the mouse
stays on its centroid and under its dot at every edge.

The session here is synthetic: every crop holds the same mouse, an ellipse
centred on the crop's centre pixel, which is where extraction puts the
centroid. The image is 160 x 120 so that a short centroid track can reach
each edge. ``make_crowd_matrix`` cuts its movie down to the area where mice
were drawn, so in the movie's first frame the mouse is away from the edges,
and the offset at which it appears there places the image inside the movie.
"""

from __future__ import annotations

import cv2
import h5py
import numpy as np

from moseq2_viz.viz import make_crowd_matrix

WIDTH, HEIGHT = 160, 120
CROP = 80
HALF = CROP // 2
MIN_HEIGHT = 10

#: Frames shown before the syllable starts, and the movie's length in syllable frames.
PAD, MAX_DUR = 2, 6
#: The bout, as frame indices in the session.
BOUT = (4, 8)
SESSION_FRAMES = 14
MOVIE_FRAMES = MAX_DUR + 2 * PAD
#: Movie frames that carry the dot: the syllable's frames.
DOT_FRAMES = range(PAD, PAD + BOUT[1] - BOUT[0] + 1)

#: The centroid in the movie's first frame, as (x, y).
AWAY = (WIDTH // 2, HEIGHT // 2)
#: The mouse's angle in the recording, in radians.
TURNED = np.deg2rad(37)
#: Pixels. A flagged crop turned a half turn moves its centre pixel by one
#: pixel in each direction, since an 80-pixel crop has no middle pixel.
TOLERANCE = 2.0


def mouse_crop():
    """An 80 x 80 crop holding an ellipse 29 x 15 pixels centred on pixel (40, 40).

    Heights rise from 30 mm at the tail to 100 mm at the nose, so a turn or a
    flip shows in the pixels; every pixel of the mouse is above ``MIN_HEIGHT``.
    """
    rows, cols = np.mgrid[0:CROP, 0:CROP]
    inside = ((cols - HALF) / 14) ** 2 + ((rows - HALF) / 7) ** 2 <= 1
    heights = 65 + 35 * (cols - HALF) / 14
    return np.where(inside, np.round(heights), 0).astype(np.uint8)


MOUSE = mouse_crop()


def crowd_movie(tmp_path, at, angle=0.0, flipped=False):
    """One bout's crowd movie, with the mouse at ``at`` in every movie frame but the first.

    In the first frame the mouse is at AWAY, unturned. Returns the movie and
    a function giving where a point on the image appears in it, as (row, column).
    """
    first = BOUT[0] - PAD
    centroids = [AWAY if frame == first else at for frame in range(SESSION_FRAMES)]
    angles = [0.0 if frame == first else angle for frame in range(SESSION_FRAMES)]
    flips = [frame != first and flipped for frame in range(SESSION_FRAMES)]
    path = tmp_path / "session.h5"
    with h5py.File(path, "w") as h5:
        h5["frames"] = np.repeat(MOUSE[None], SESSION_FRAMES, axis=0)
        h5["scalars/centroid_x"] = np.array([x for x, _ in centroids], dtype=float)
        h5["scalars/centroid_y"] = np.array([y for _, y in centroids], dtype=float)
        h5["scalars/angle"] = np.array(angles)
        h5["metadata/extraction/flips"] = np.array(flips)

    movie = make_crowd_matrix(
        [(BOUT, "uuid", str(path))], nexamples=1, pad=PAD, max_dur=MAX_DUR,
        raw_size=(WIDTH, HEIGHT), crop_size=(CROP, CROP), min_height=MIN_HEIGHT,
    )
    anchor = center_of(movie[0], mouse=True)
    assert anchor is not None, "no mouse drawn in the first frame, away from the edges"
    offset = np.array(anchor) - AWAY[::-1]
    return movie, lambda x, y: np.array([y, x]) + offset


def center_of(frame, mouse):
    """The centre of mass of the mouse's pixels, or of the dot's, as (row, column); None if none were drawn."""
    rows, cols = np.nonzero((frame > 0) & (frame < 255) if mouse else frame == 255)
    return None if len(rows) == 0 else (rows.mean(), cols.mean())


def assert_on_centroid(movie, where, at):
    """In every frame after the first, the mouse and, during the syllable, its dot lie on the centroid."""
    expected = where(*at)
    for i in range(1, MOVIE_FRAMES):
        for what in ("mouse", "dot") if i in DOT_FRAMES else ("mouse",):
            drawn = center_of(movie[i], mouse=what == "mouse")
            assert drawn is not None, f"frame {i}: no {what} drawn for a centroid at {at}"
            miss = np.hypot(*(np.array(drawn) - expected))
            assert miss <= TOLERANCE, (
                f"frame {i}: the {what} is drawn {miss:.1f} px from its centroid "
                f"(at {np.round(drawn, 1)}, centroid at {np.round(expected, 1)})"
            )


def turned_crop(angle, flipped, dot):
    """MOUSE as a crowd movie draws it: turned a half turn if flagged, turned to ``angle``, dotted during the syllable."""
    crop = np.rot90(MOUSE, k=-2) if flipped else MOUSE.copy()
    degrees = np.rad2deg(angle - np.pi if flipped else angle)
    crop = cv2.warpAffine(crop.astype("float32"), cv2.getRotationMatrix2D((HALF, HALF), degrees, 1),
                          (CROP, CROP)).astype(np.uint8)
    if dot:
        cv2.circle(crop, (HALF, HALF), 3, (255, 255, 255), -1)
    crop[crop < MIN_HEIGHT] = 0
    return crop


def expected_movie(at, angle=0.0, flipped=False, outmovie_size=(300, 300)):
    """The movie ``crowd_movie`` should give: each crop centred on its centroid, cut off at the image.

    Each crop goes whole onto an image with a crop's margin on every side, and
    the image is cut out of that. The movie is then cut down to where mice were
    drawn and padded out to ``outmovie_size``, as ``make_crowd_matrix`` does last.
    """
    canvas = np.zeros((MOVIE_FRAMES, HEIGHT + 2 * CROP, WIDTH + 2 * CROP), np.uint8)
    for i in range(MOVIE_FRAMES):
        (x, y), crop = (AWAY, turned_crop(0.0, False, False)) if i == 0 else (
            at, turned_crop(angle, flipped, i in DOT_FRAMES))
        canvas[i, y + HALF:y + HALF + CROP, x + HALF:x + HALF + CROP] = crop
    image = canvas[:, CROP:CROP + HEIGHT, CROP:CROP + WIDTH]

    drawn = np.argwhere(np.any(image > 0, 0))
    low, high = drawn.min(0), drawn.max(0)
    movie = image[:, low[0]:high[0], low[1]:high[1]]
    row_pad, col_pad = (np.array(outmovie_size) - (high - low)) // 2
    return np.pad(movie, ((0, 0), (row_pad, row_pad), (col_pad, col_pad)))


def assert_drawn_as(movie, expected):
    assert movie.shape == expected.shape, (
        f"the movie is {movie.shape[1:]} pixels, not {expected.shape[1:]}: mice were drawn elsewhere"
    )
    for i in range(MOVIE_FRAMES):
        differ = np.count_nonzero(movie[i] != expected[i])
        assert differ == 0, f"frame {i}: {differ} pixels differ from the crop cut off at the image edge"


def test_a_mouse_near_the_top_edge_is_drawn_on_its_centroid_under_its_dot(tmp_path):
    """Its crop overhangs the top edge by 24 pixels."""
    movie, where = crowd_movie(tmp_path, (80, 16), TURNED)
    assert_on_centroid(movie, where, (80, 16))


def test_a_mouse_near_the_left_edge_is_drawn_on_its_centroid_under_its_dot(tmp_path):
    """Its crop overhangs the left edge by 24 pixels."""
    movie, where = crowd_movie(tmp_path, (16, 60), TURNED)
    assert_on_centroid(movie, where, (16, 60))


def test_a_flagged_mouse_near_the_top_edge_is_drawn_on_its_centroid_under_its_dot(tmp_path):
    """The crop of a frame the flip classifier flagged turns a half turn before it is placed."""
    movie, where = crowd_movie(tmp_path, (80, 16), TURNED, flipped=True)
    assert_on_centroid(movie, where, (80, 16))


def test_a_mouse_cut_by_the_bottom_right_corner_is_drawn_where_it_was(tmp_path):
    """The mouse itself reaches past both edges; the part inside the image is drawn in place."""
    at = (WIDTH - 7, HEIGHT - 5)
    movie, _ = crowd_movie(tmp_path, at, TURNED)
    assert_drawn_as(movie, expected_movie(at, TURNED))


def test_a_mouse_away_from_the_edges_is_drawn_as_its_whole_crop(tmp_path):
    """A crop that lies inside the image is drawn whole, at its centroid."""
    movie, _ = crowd_movie(tmp_path, AWAY, TURNED, flipped=True)
    assert_drawn_as(movie, expected_movie(AWAY, TURNED, flipped=True))
