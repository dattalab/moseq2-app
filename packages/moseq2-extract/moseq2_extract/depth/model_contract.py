"""The constants the trained networks fix: the inputs each was trained on and how its outputs read.

None of these is a setting. Each was fixed when the network was trained, and changing one without
retraining feeds the network something it has never seen. ``check_session`` and
``check_flip_calibration`` compare a loaded network, and the flip network's calibration file,
against them when ``models`` loads it.

**Segmenter** (``s2d_hybrid_121k_multiscale_3d.onnx`` and ``local_hybrid_95k_multiscale_3d.onnx``).
It sees a fixed grid centred on the arena, ``GRID_SIZE`` pixels of ``GRID_MM_PER_PX`` mm, scaled by
the grid scale (``GRID_SCALE_MOUSE`` or ``GRID_SCALE_RAT``), and segments a ``LOCAL_WINDOW`` window of
it around the animal. Three input channels:

- height: ``clip(height_mm, *SEGMENTER_HEIGHT_RANGE_MM) * HEIGHT_CHANNEL_GAIN`` (``1 / 50``), and 0
  where the pixel holds no height;
- validity: 1 where the pixel holds a height;
- wall: ``clip(signed_dist_grid_px * GRID_MM_PER_PX / WALL_CHANNEL_DIVISOR_MM, *WALL_CHANNEL_RANGE)``,
  the distance to the arena edge in grid pixels times the nominal 2.0 mm even at the rat grid
  scale, as training computed it.

A window reaching past the grid's edge is filled with ``OUTSIDE_CANVAS_VALIDITY`` and
``OUTSIDE_CANVAS_WALL``. A grid pixel counts as near or in the arena where its wall channel exceeds
``NEAR_ARENA_WALL``. One output channel of logits; a pixel is animal where its probability reaches
``SEGMENTER_PROBABILITY``.

**Cable refiner** (``tethered_a1_convnext_med_5f_local128.onnx``). A ``CABLE_WINDOW`` window at
``CABLE_MM_PER_PX`` mm, ``CABLE_CHANNELS`` channels: the segmenter's height channel at the frames
``CABLE_FRAME_OFFSETS`` from the current one, then its validity channel at the same offsets, then
the wall channel, padded with ``CABLE_WALL_PAD``. Three outputs: body where
``sigmoid(y0) >= CABLE_BODY_PROBABILITY``, cable where ``sigmoid(y1) >= CABLE_PROBABILITY``, and a
height prior ``max(y2, 0) * CABLE_HEIGHT_PRIOR_SCALE_MM``.

**Flip network** (``stage3_flip_best.onnx``). Five channels in the ``FLIP_CHANNELS`` order (masked
body height, unmasked height, silhouette, wall proximity, height above the floor plane), cropped
around the animal over ``FLIP_FOV_LENGTHS`` times its median length (at least
``FLIP_MIN_LENGTH_MM``), warped to ``FLIP_WARP_SIZE`` pixels and resized to ``FLIP_OUT_SIZE`` with
bilinear interpolation. The raw patch read for the warp reaches
``ceil(crop_mm / mm_per_px * FLIP_HALF_PX_FACTOR) + FLIP_HALF_PX_PAD`` pixels from the centroid.
Normalization: heights over ``max(H_med, FLIP_HEIGHT_FLOOR_MM) * FLIP_HEIGHT_GAIN``, clipped to
``FLIP_BODY_RANGE``, ``FLIP_HEIGHT_RANGE`` and ``FLIP_FLOOR_RANGE``; silhouette thresholded at
``FLIP_MASK_THRESHOLD``; wall ``clip(1 - d_wall / (max(L_med, FLIP_LENGTH_FLOOR_MM) * FLIP_LENGTH_GAIN),
*FLIP_WALL_RANGE)``; the floor channel kept only where the wall channel is at most
``FLIP_FLOOR_MASK_WALL`` or the silhouette is set. One output, a logit, antisymmetric: rotating the
crop by 180 degrees negates it. Its calibration file (``stage3_hmm_calibration.json``) holds the
heading model's constants for this network; its ``vel_weight`` must be 0, since the heading model has
no velocity term.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

__all__ = [
    "CABLE_BODY_PROBABILITY", "CABLE_CHANNELS", "CABLE_FRAME_OFFSETS", "CABLE_HEIGHT_PRIOR_SCALE_MM",
    "CABLE_MM_PER_PX", "CABLE_PROBABILITY", "CABLE_WALL_PAD", "CABLE_WINDOW", "FLIP_BODY_RANGE",
    "FLIP_CALIBRATION", "FLIP_CHANNELS", "FLIP_CHANNEL_ORDER", "FLIP_FLOOR_MASK_WALL", "FLIP_FLOOR_RANGE",
    "FLIP_FOV_LENGTHS", "FLIP_HALF_PX_FACTOR", "FLIP_HALF_PX_PAD", "FLIP_HEIGHT_FLOOR_MM", "FLIP_HEIGHT_GAIN",
    "FLIP_HEIGHT_RANGE", "FLIP_IN_CHANNELS", "FLIP_LENGTH_FLOOR_MM", "FLIP_LENGTH_GAIN", "FLIP_MASK_THRESHOLD",
    "FLIP_MIN_LENGTH_MM", "FLIP_OUT_SIZE", "FLIP_WALL_RANGE", "FLIP_WARP_SIZE", "GRID_MM_PER_PX",
    "GRID_SCALE_MOUSE", "GRID_SCALE_RAT", "GRID_SIZE", "HEIGHT_CHANNEL_GAIN", "LOCAL_WINDOW",
    "NEAR_ARENA_WALL", "OUTSIDE_CANVAS_VALIDITY", "OUTSIDE_CANVAS_WALL", "SEGMENTER_CHANNELS",
    "SEGMENTER_HEIGHT_RANGE_MM", "SEGMENTER_PROBABILITY", "WALL_CHANNEL_DIVISOR_MM", "WALL_CHANNEL_RANGE",
    "ContractMismatch", "check_flip_calibration", "check_session",
]

# Segmenter
GRID_SIZE = 256
GRID_MM_PER_PX = 2.0
GRID_SCALE_MOUSE = 1.0
GRID_SCALE_RAT = 0.45
LOCAL_WINDOW = 96
SEGMENTER_CHANNELS = 3
SEGMENTER_HEIGHT_RANGE_MM = (-20.0, 260.0)
#: ``1 / 50``, as a product: the channel is the height times this, which is not bit-identical to a division.
HEIGHT_CHANNEL_GAIN = 0.02
WALL_CHANNEL_DIVISOR_MM = 40.0
WALL_CHANNEL_RANGE = (-0.5, 1.0)
OUTSIDE_CANVAS_VALIDITY = 1.0
OUTSIDE_CANVAS_WALL = -0.5
NEAR_ARENA_WALL = -0.48
SEGMENTER_PROBABILITY = 0.5

# Cable refiner
CABLE_WINDOW = 128
CABLE_MM_PER_PX = 2.0
CABLE_FRAME_OFFSETS = (-6, -3, 0, 3, 6)
CABLE_CHANNELS = 2 * len(CABLE_FRAME_OFFSETS) + 1
CABLE_WALL_PAD = -0.5
CABLE_BODY_PROBABILITY = 0.50
CABLE_PROBABILITY = 0.45
CABLE_HEIGHT_PRIOR_SCALE_MM = 50.0

# Flip network
FLIP_CHANNELS = "C5_arena"
FLIP_CHANNEL_ORDER = (0, 1, 2, 3, 4)
FLIP_IN_CHANNELS = 5
FLIP_WARP_SIZE = 64
FLIP_OUT_SIZE = 48
FLIP_FOV_LENGTHS = 3.2
FLIP_MIN_LENGTH_MM = 25.0
FLIP_HALF_PX_FACTOR = 0.78
FLIP_HALF_PX_PAD = 10
FLIP_HEIGHT_FLOOR_MM = 12.0
FLIP_HEIGHT_GAIN = 2.0
FLIP_LENGTH_FLOOR_MM = 20.0
FLIP_LENGTH_GAIN = 1.5
FLIP_BODY_RANGE = (0.0, 2.0)
FLIP_HEIGHT_RANGE = (0.0, 2.5)
FLIP_MASK_THRESHOLD = 0.5
FLIP_WALL_RANGE = (0.0, 1.5)
FLIP_FLOOR_RANGE = (-0.25, 2.5)
FLIP_FLOOR_MASK_WALL = 0.98

#: What the flip network's calibration file must say about the network it calibrates.
FLIP_CALIBRATION = {
    "channels": FLIP_CHANNELS,
    "in_ch": FLIP_IN_CHANNELS,
    "out_size": FLIP_OUT_SIZE,
    "mask_floor_arena": True,
    "antisym": True,
    "vel_weight": 0.0,
}

#: Each network's input: (channels, height, width), None where the network accepts any size.
_INPUTS = {
    "segmenter": (SEGMENTER_CHANNELS, None, None),
    "flip": (FLIP_IN_CHANNELS, FLIP_OUT_SIZE, FLIP_OUT_SIZE),
    "cable_refiner": (CABLE_CHANNELS, CABLE_WINDOW, CABLE_WINDOW),
}
#: Each network's output after the batch axis: its channels, or () for one value per crop.
_OUTPUTS = {"segmenter": (1,), "flip": (), "cable_refiner": (3,)}


class ContractMismatch(ValueError):
    """A network or calibration file that does not match the constants above; ``models`` says what to do."""


def _fixed(dim):
    return dim if isinstance(dim, int) else None


def check_session(kind: str, inputs: Sequence, outputs: Sequence) -> None:
    """Check a loaded network's single input and output against what ``kind`` was trained on.

    ``kind`` is ``"segmenter"``, ``"flip"`` or ``"cable_refiner"``; ``inputs`` and ``outputs`` are the
    session's ``get_inputs()`` and ``get_outputs()``, whose ``shape`` lists hold an int for a fixed
    size and a name for a free one. Raises ``ContractMismatch`` naming the difference.
    """
    if len(inputs) != 1 or len(outputs) != 1:
        raise ContractMismatch(f"it has {len(inputs)} inputs and {len(outputs)} outputs, and 1 of each was "
                               "expected")
    shape = list(inputs[0].shape)
    want = _INPUTS[kind]
    if len(shape) != 4 or _fixed(shape[1]) != want[0] or any(
            w is not None and _fixed(s) != w for s, w in zip(shape[2:], want[1:])):
        expected = "x".join("any" if w is None else str(w) for w in want)
        raise ContractMismatch(f"its input has shape {shape}, and a batch of {expected} crops was expected")
    out = list(outputs[0].shape)
    if [_fixed(s) for s in out[1:1 + len(_OUTPUTS[kind])]] != list(_OUTPUTS[kind]) or (
            kind == "flip" and len(out) != 1):
        raise ContractMismatch(f"its output has shape {out}, which is not the output the network was trained "
                               "to give")


def check_flip_calibration(calibration: Mapping, flip_sha256: str) -> None:
    """Check the flip network's calibration file against ``FLIP_CALIBRATION`` and the flip network's SHA-256.

    Raises ``ContractMismatch`` naming the first entry that differs.
    """
    for key, want in FLIP_CALIBRATION.items():
        if calibration.get(key) != want:
            raise ContractMismatch(f"its {key!r} is {calibration.get(key)!r}, and {want!r} was expected")
    if calibration.get("onnx_sha256") != flip_sha256:
        raise ContractMismatch(f"it calibrates the flip network with SHA-256 {calibration.get('onnx_sha256')}, "
                               f"and the flip network installed has {flip_sha256}")
    for key in ("params", "table"):
        if not isinstance(calibration.get(key), Mapping):
            raise ContractMismatch(f"it has no {key!r} section")
