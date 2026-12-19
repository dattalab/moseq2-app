"""What the Syllable explorer measures, from frames and labels: the file layer.

An instance is a run of one syllable in one recording's labels, kept when it is at
least ``MIN_FRAMES`` frames long. Each frame's measures (``frame_measures``) come
from the extraction's scalars and timestamps: speed (the extraction's per-frame
displacement over the time since the frame before), height, length, width, area,
elongation (length over width), distance from the arena's center, the heading as
the camera image shows it (x right, y down, so the extraction's angle with its
sign turned), and the turning (the heading's change over the time since the frame
before, taken the short way round, in degrees per second, positive clockwise as the
image shows it).

Per instance (``instances``): the mean of each measure over its frames, the
least-squares slope per second of the shape and speed measures (``SLOPED``), the
mean turning over its frames after the first (whose turning reaches back into the
instance before), its duration (its frames over the recordings' median frame
rate), and its heading as the mean of the heading's cosine and sine, so 1 and 359
degrees sit together. Per syllable (``syllable_table``): the mean over its
instances, each instance counting once, the median and 95th-percentile duration,
the heading's mean cosine and sine, and how many instances it has.

The map (``maps``) is a t-SNE of the syllables' standardized measures
(``MAP_COLUMNS``) at each of ``PERPLEXITIES`` below the number of syllables, each
turned (and mirrored where that fits better) to line up with the one at
``START_PERPLEXITY``. The tags (``found_tags``) are drawn from the measures: turning
clockwise or counter-clockwise where the instances' mean turning is at least
``TURN_LEAST_DEG_S`` from 0 with its ``TURN_INTERVAL`` interval excluding 0, and the
quarter of syllables at each end of speed, height, the change in height (where its
sign agrees) and elongation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["FRAME_COLUMNS", "MAP_COLUMNS", "MEASURES", "MIN_FRAMES", "NOT_SHOWN", "PERPLEXITIES", "SLOPED",
           "START_PERPLEXITY", "TAG_SHARE", "TURN_INTERVAL", "TURN_LEAST_DEG_S", "embed", "found_tags",
           "frame_measures", "instances", "maps", "syllable_table"]

#: The fewest frames an instance has.
MIN_FRAMES = 4

#: The measures, in the order the chart lists them when nothing decides otherwise: key, label, unit, kind. ``mean``
#: is the mean over the instance's frames, ``slope`` the change per second, ``angle`` circular.
MEASURES = (
    ("speed", "Speed", "mm/s", "mean"),
    ("height", "Height", "mm", "mean"),
    ("length", "Length", "mm", "mean"),
    ("width", "Width", "mm", "mean"),
    ("area", "Area", "mm²", "mean"),
    ("elongation", "Elongation (length / width)", "", "mean"),
    ("angular_velocity", "Turning (clockwise +)", "°/s", "mean"),
    ("distance_to_center", "Distance from the arena's center", "mm", "mean"),
    ("speed_slope", "Change in speed", "mm/s per s", "slope"),
    ("height_slope", "Change in height", "mm/s", "slope"),
    ("length_slope", "Change in length", "mm/s", "slope"),
    ("width_slope", "Change in width", "mm/s", "slope"),
    ("area_slope", "Change in area", "mm²/s", "slope"),
    ("elongation_slope", "Change in elongation", "per s", "slope"),
    ("duration", "Duration", "s", "duration"),
    ("heading", "Heading in the camera image", "°", "angle"),
)
#: The per-frame measures each instance's means come from, as ``frame_measures`` names them.
FRAME_COLUMNS = ("speed", "height", "length", "width", "area", "elongation", "distance_to_center")
#: The measures whose slope each instance has.
SLOPED = ("speed", "height", "length", "width", "area", "elongation")
#: The extraction's scalar each of these measures is.
SCALARS = {"height": "height_ave_mm", "length": "length_mm", "width": "width_mm", "area": "area_mm"}

#: Measures computed for the tags but left out of the map and the chart: elongation and its slope track length and
#: its slope almost exactly (r² 0.94 and 0.96 across the walkthrough model's syllables).
NOT_SHOWN = ("elongation", "elongation_slope")
#: What the map is made from: every measure shown, the duration's median and 95th percentile, and the heading's two
#: parts.
MAP_COLUMNS = tuple(k for k, _, _, kind in MEASURES if kind in ("mean", "slope") and k not in NOT_SHOWN) + (
    "duration", "duration_p95", "heading_cos", "heading_sin")
#: The map's slider: t-SNE perplexities from clumped to spread out, and the one it starts at.
PERPLEXITIES = (2, 3, 4, 5, 6, 8, 10, 15)
START_PERPLEXITY = 3
#: The map's t-SNE seed.
SEED = 0

#: The share of syllables at each end of a measure's range that get its tag.
TAG_SHARE = 0.25
#: Turning: the instances' mean turning must be at least this far from 0, in degrees per second, with its
#: ``TURN_INTERVAL`` interval excluding 0.
TURN_LEAST_DEG_S = 20.0
TURN_INTERVAL = 0.99


def frame_measures(scalars: Mapping[str, np.ndarray], times_s: np.ndarray,
                   distance_to_center: np.ndarray | None = None) -> pd.DataFrame:
    """Each extraction frame's measures (module docstring), from its scalars, its times in seconds and, when the
    extraction has an arena, each frame's distance from the arena's center in mm; a measure whose scalar is missing
    is NaN throughout."""
    n = len(times_s)

    def scalar(name: str) -> np.ndarray:
        values = scalars.get(name)
        return np.asarray(values, dtype=float)[:n] if values is not None else np.full(n, np.nan)

    times_s = np.asarray(times_s, dtype=float)
    dt = np.full(n, np.nan)
    dt[1:] = np.diff(times_s)
    dt[dt <= 0] = np.nan
    heading = -scalar("angle")
    turn = np.full(n, np.nan)
    turn[1:] = (np.diff(heading) + np.pi) % (2 * np.pi) - np.pi
    found = {"t_s": times_s, "speed": scalar("velocity_2d_mm") / dt, "angular_velocity": np.degrees(turn) / dt,
             "heading_cos": np.cos(heading), "heading_sin": np.sin(heading)}
    for key, name in SCALARS.items():
        found[key] = scalar(name)
    width = found["width"]
    found["elongation"] = found["length"] / np.where(width > 0, width, np.nan)
    found["distance_to_center"] = (np.asarray(distance_to_center, dtype=float)[:n] if distance_to_center is not None
                                   else np.full(n, np.nan))
    return pd.DataFrame(found)


def instances(recordings: Sequence[tuple[str, np.ndarray, pd.DataFrame]]) -> pd.DataFrame:
    """One row per instance at least ``MIN_FRAMES`` frames long (module docstring), from ``recordings``: each a
    recording's key, the syllable of each of its frames (below 0 for none), and those frames' measures
    (``frame_measures``, one row per label). Columns: ``syllable``, ``recording``, ``first_frame`` (the instance's
    first frame among the recording's labelled frames), ``frames``, ``duration`` (seconds), each of
    ``FRAME_COLUMNS``, ``angular_velocity``, ``heading_cos``, ``heading_sin`` and the slopes (``<key>_slope``)."""
    parts = []
    for key, labels, measures in recordings:
        labels = np.asarray(labels)
        if not len(labels):
            continue
        frame = measures.reset_index(drop=True).assign(label=labels, recording=key, row=np.arange(len(labels)))
        parts.append(frame)
    columns = ["syllable", "recording", "first_frame", "frames", "duration", *FRAME_COLUMNS, "angular_velocity",
               "heading_cos", "heading_sin", *(f"{key}_slope" for key in SLOPED)]
    if not parts:
        return pd.DataFrame(columns=columns)
    df = pd.concat(parts, ignore_index=True)
    label = df["label"].to_numpy()
    recording = df["recording"].to_numpy()
    start = np.r_[True, (label[1:] != label[:-1]) | (recording[1:] != recording[:-1])]
    df["instance"] = np.cumsum(start) - 1
    df = df[df["label"] >= 0]
    g = df.groupby("instance", sort=True)
    out = g.agg(syllable=("label", "first"), recording=("recording", "first"), first_frame=("row", "first"),
                frames=("label", "size"), t0=("t_s", "first"), t1=("t_s", "last"))
    out = out[out["frames"] >= MIN_FRAMES]
    if out.empty:
        return pd.DataFrame(columns=columns)
    df = df[df["instance"].isin(out.index)]
    g = df.groupby("instance", sort=True)
    fps = (out["frames"] - 1) / (out["t1"] - out["t0"]).where(out["t1"] > out["t0"])
    out["duration"] = out["frames"] / fps.median()
    for key in FRAME_COLUMNS:
        out[key] = g[key].mean()
    first = g.cumcount() == 0
    out["angular_velocity"] = df.loc[~first].groupby("instance")["angular_velocity"].mean()
    out["heading_cos"] = g["heading_cos"].mean()
    out["heading_sin"] = g["heading_sin"].mean()
    for key in SLOPED:
        y = df[key]
        ok = y.notna()
        t = df["t_s"].where(ok)
        tc = t - t.groupby(df["instance"]).transform("mean")
        yc = y - y.groupby(df["instance"]).transform("mean")
        out[f"{key}_slope"] = (tc * yc).groupby(df["instance"]).sum() / (tc * tc).groupby(df["instance"]).sum()
    out["syllable"] = out["syllable"].astype(int)
    return out.reset_index(drop=True).reindex(columns=columns)


def syllable_table(found: pd.DataFrame, syllables: Sequence[int]) -> pd.DataFrame:
    """One row per syllable of ``syllables`` (indexed by its number): the mean of each measure and slope over its
    instances (``found``, ``instances``'s rows), each counting once, the median (``duration``) and 95th-percentile
    (``duration_p95``) duration, the heading's mean cosine and sine, and how many instances it has
    (``instances``)."""
    syllables = [int(s) for s in syllables]
    found = found[found["syllable"].isin(syllables)]
    g = found.groupby("syllable")
    keys = [k for k, _, _, kind in MEASURES if kind in ("mean", "slope")]
    table = g[keys].mean()
    table["duration"] = g["duration"].median()
    table["duration_p95"] = g["duration"].quantile(0.95)
    table["heading_cos"] = g["heading_cos"].mean()
    table["heading_sin"] = g["heading_sin"].mean()
    table["instances"] = g.size()
    table = table.reindex(syllables)
    table["instances"] = table["instances"].fillna(0).astype(int)
    table.index.name = "syllable"
    return table


def embed(table: pd.DataFrame, perplexity: float, seed: int = SEED) -> np.ndarray:
    """t-SNE of the syllables' standardized measures (``MAP_COLUMNS`` of ``table``, a missing value taking its
    column's mean), ``(n, 2)``."""
    from sklearn.manifold import TSNE

    x = table[list(MAP_COLUMNS)].to_numpy(float)
    means = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
    x = np.where(np.isfinite(x), x, np.where(np.isfinite(means), means, 0.0))
    spread = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    return TSNE(n_components=2, perplexity=float(perplexity), init="pca", random_state=seed).fit_transform(x)


def maps(table: pd.DataFrame) -> list[dict]:
    """The map at each of ``PERPLEXITIES`` below the number of syllables less one (one perplexity, half that, when
    none is), each centered and lined up with the one at ``START_PERPLEXITY``: ``{"perplexity", "xy"}``, ``xy``
    one ``[x, y]`` per syllable in ``table``'s order. Empty for fewer than three syllables."""
    from scipy.linalg import orthogonal_procrustes

    n = len(table)
    if n < 3:
        return []
    usable = [p for p in PERPLEXITIES if p < n - 1] or [max(1, (n - 1) // 2)]
    xy = {p: embed(table, p) for p in usable}
    ref = xy[START_PERPLEXITY if START_PERPLEXITY in xy else usable[0]]
    ref = ref - ref.mean(axis=0)
    out = []
    for p in usable:
        a = xy[p] - xy[p].mean(axis=0)
        turn, _ = orthogonal_procrustes(a, ref)
        out.append({"perplexity": p, "xy": [[float(u), float(v)] for u, v in a @ turn]})
    return out


def found_tags(table: pd.DataFrame, found: pd.DataFrame) -> dict[int, list[str]]:
    """The tags drawn from the measures (module docstring) for each syllable of ``table`` (``syllable_table``),
    from its instances in ``found``."""
    from scipy import stats

    out: dict[int, list[str]] = {int(s): [] for s in table.index}
    for s in table.index:
        values = found.loc[found["syllable"] == s, "angular_velocity"].dropna().to_numpy(float)
        if len(values) < 3:
            continue
        mean = values.mean()
        half = stats.t.ppf(0.5 + TURN_INTERVAL / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        if abs(mean) >= TURN_LEAST_DEG_S and abs(mean) > half:
            out[int(s)].append("clockwise" if mean > 0 else "counter-clockwise")

    def ends(key: str, high: str, low: str, need_sign: bool = False) -> None:
        values = table[key]
        lo, hi = values.quantile(TAG_SHARE), values.quantile(1 - TAG_SHARE)
        for s, v in values.items():
            if not np.isfinite(v):
                continue
            if v >= hi and (not need_sign or v > 0):
                out[int(s)].append(high)
            elif v <= lo and (not need_sign or v < 0):
                out[int(s)].append(low)

    ends("speed", "fast", "slow")
    ends("height", "high", "low")
    ends("height_slope", "rising", "lowering", need_sign=True)
    ends("elongation", "elongated", "compact")
    return out
