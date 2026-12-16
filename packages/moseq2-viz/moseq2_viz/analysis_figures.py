"""The figures of Analysis's views, drawn as the notebook's page draws them: the file layer.

Each function takes what ``moseq2_viz.project.views`` gives (the numbers the
page draws) and returns a matplotlib figure, drawn at the page's width in the
page's colors (``moseq2_viz.steps``' ``GROUP_COLORS``, ``NAVY``, ``INK``,
``SOFT`` and ``WASH``); the project layer saves it (``save_figure``).

- ``group_comparison``: how the groups differ in the measure chosen, a row per
  syllable (its number and name), a bar per group to its point estimate with
  its spread as a line through the bar's end, each recording a dot when they
  are shown, and the asterisks of the test at the row's right, with a bracket
  for each pair a post-hoc test finds different.
- ``behavioral_summary``: the same, a panel per recording-wide measure.
- ``transitions``: each group's transitions, the syllables in the order of their
  communities, each community outlined along the diagonal, one color scale for
  every group.
- ``syllables_alike``: the tree of how often the syllables were placed together,
  cut where the groups are cut, over the matrix of how often each pair was, the
  groups outlined.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence

import numpy as np

from moseq2_viz import steps

__all__ = ["behavioral_summary", "group_comparison", "syllables_alike", "transitions"]

#: The markers of each round of the groups' colors: the first six groups circles, the next six squares, and so on.
MARKERS = ("o", "s", "D", "^", "v", "P")

#: What the figures say (Claude's drafts, for John): the spreads' and points' names.
POINT_NAMES = {"mean": "mean", "median": "median"}
SPREAD_NAMES = {"sem": "standard error of the mean", "iqr": "interquartile range",
                "tukey": "1.5 times the interquartile range (Tukey's whiskers)",
                "middle_95": "middle 95% of the recordings"}


def color(i: int) -> str:
    """The ``i``-th group's color (``steps.GROUP_COLORS``, taken again from the start past the last)."""
    return steps.GROUP_COLORS[i % len(steps.GROUP_COLORS)]


def marker(i: int) -> str:
    """The ``i``-th group's marker: the same for every group of one round of the colors."""
    return MARKERS[(i // len(steps.GROUP_COLORS)) % len(MARKERS)]


def _plain(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(steps.SOFT)
    axes.tick_params(colors=steps.SOFT, labelsize=7.5)


def _number(value) -> float:
    return math.nan if value is None else float(value)


def _label(syllable: int, names: Mapping) -> str:
    name = names.get(str(syllable))
    return f"{syllable} {name}" if name else str(syllable)


def _subtitle(drawn: Mapping) -> str:
    settings = drawn["settings"]
    text = f"Bars: each group's {POINT_NAMES[settings['point_estimate']]}; lines: {SPREAD_NAMES[settings['spread']]}"
    if drawn.get("test_name"):
        text += f". Asterisks: {drawn['test_name']}, p-values corrected"
    return text + "."


def _legend(figure, drawn: Mapping) -> None:
    from matplotlib.lines import Line2D

    groups = drawn["groups"]
    handles = [Line2D([], [], color=color(i), marker=marker(i), linestyle="none", markersize=6)
               for i in range(len(groups))]
    figure.legend(handles, [f"{g['name']} ({g['n']} recording{'' if g['n'] == 1 else 's'})" for g in groups],
                  loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=min(len(groups), 4), frameon=False,
                  fontsize=7.5, labelcolor=steps.INK, handletextpad=0.3, columnspacing=1.2)


def _pairs(tests: Sequence[Mapping]) -> list[Mapping]:
    """The pairs a post-hoc test found different, marked with asterisks."""
    return [t for t in tests if t.get("group_a") and t.get("comparison") != "all groups" and t.get("stars")
            and len(tests) > 1]


def _main(tests: Sequence[Mapping]) -> Mapping | None:
    """The test whose asterisks mark the syllable: the comparison of two groups, or the test across all groups."""
    return tests[0] if tests else None


def group_comparison(drawn: Mapping):
    """The group comparison (module docstring)."""
    from matplotlib.figure import Figure

    rows = drawn["comparison"]["rows"]
    groups = drawn["groups"]
    k = max(len(groups), 1)
    show = bool(drawn["settings"].get("show_recordings"))
    lane = 0.8 / k
    top_in, bottom_in = 0.4, 0.8
    height_in = max(2.4, top_in + bottom_in + 0.085 * k * max(len(rows), 1) + 0.1)
    figure = Figure(figsize=(steps.PAGE_WIDTH, height_in), dpi=100, facecolor="white")
    axes = figure.add_axes([0.22, bottom_in / height_in, 0.66, 1 - (top_in + bottom_in) / height_in])
    labels = []
    edge = []
    for r, row in enumerate(rows):
        labels.append(_label(row["syllable"], drawn["names"]))
        for g, entry in enumerate(row["groups"]):
            y = r + (g - (k - 1) / 2) * lane
            point = _number(entry["point"])
            if math.isfinite(point):
                axes.barh(y, point, height=lane * 0.75, color=color(g), linewidth=0)
                low, high = _number(entry["low"]), _number(entry["high"])
                if math.isfinite(low) and math.isfinite(high):
                    axes.plot([low, high], [y, y], color=steps.INK, linewidth=1.1, solid_capstyle="butt")
                    edge += [low, high]
                edge.append(point)
            if show and entry["values"]:
                values = np.array([v for _, v in entry["values"]], dtype=float)
                jitter = (np.linspace(-0.3, 0.3, len(values)) if len(values) > 1 else np.zeros(1)) * lane
                axes.scatter(values, y + jitter, s=9, color=color(g), marker=marker(g), edgecolors="white",
                             linewidths=0.6, zorder=3)
                edge += list(values)
    finite = [v for v in edge if math.isfinite(v)] or [0.0, 1.0]
    low, high = min(0.0, min(finite)), max(0.0, max(finite))
    span = (high - low) or 1.0
    axes.set_xlim(low - 0.02 * span, high + 0.05 * span)
    for r, row in enumerate(rows):
        main = _main(row["tests"])
        if main and main.get("stars"):
            axes.text(1.01, r, main["stars"], transform=axes.get_yaxis_transform(), va="center", ha="left",
                      fontsize=8, color=steps.INK)
        names = [g["name"] for g in groups]
        for p, test in enumerate(_pairs(row["tests"])):
            a, b = names.index(test["group_a"]), names.index(test["group_b"])
            ya, yb = (r + (a - (k - 1) / 2) * lane, r + (b - (k - 1) / 2) * lane)
            x = 1.05 + 0.025 * p
            axes.plot([x, x + 0.008, x + 0.008, x], [ya, ya, yb, yb], transform=axes.get_yaxis_transform(),
                      color=steps.SOFT, linewidth=0.8, clip_on=False)
            axes.text(x + 0.011, (ya + yb) / 2, test["stars"], transform=axes.get_yaxis_transform(), va="center",
                      ha="left", fontsize=6.5, color=steps.INK)
    axes.set_yticks(range(len(rows)), labels, fontsize=7.5)
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.axvline(0, color=steps.SOFT, linewidth=0.8)
    axes.grid(axis="x", color=steps.WASH, linewidth=0.8)
    axes.set_axisbelow(True)
    measure = drawn["comparison"]
    axes.set_xlabel(f"{measure['name']} ({measure['unit']})", fontsize=8, color=steps.SOFT)
    _plain(axes)
    _legend(figure, drawn)
    figure.text(0.01, 0.08 / height_in, _subtitle(drawn), ha="left", va="bottom", fontsize=7, color=steps.SOFT)
    return figure


def behavioral_summary(drawn: Mapping):
    """The behavioral summary (module docstring)."""
    from matplotlib.figure import Figure

    panels = drawn["summary"]
    groups = drawn["groups"]
    show = bool(drawn["settings"].get("show_recordings"))
    columns = 3
    lines = max(1, math.ceil(len(panels) / columns))
    height_in = 0.6 + 2.2 * lines
    figure = Figure(figsize=(steps.PAGE_WIDTH, height_in), dpi=100, facecolor="white")
    grid = figure.add_gridspec(lines, columns, left=0.08, right=0.98, top=1 - 0.75 / height_in,
                               bottom=0.04, hspace=0.75, wspace=0.45)
    names = [g["name"] for g in groups]
    for index, panel in enumerate(panels):
        axes = figure.add_subplot(grid[index // columns, index % columns])
        edge = []
        for g, entry in enumerate(panel["groups"]):
            point = _number(entry["point"])
            if math.isfinite(point):
                axes.bar(g, point, width=0.6, color=color(g), linewidth=0)
                low, high = _number(entry["low"]), _number(entry["high"])
                if math.isfinite(low) and math.isfinite(high):
                    axes.plot([g, g], [low, high], color=steps.INK, linewidth=1.1)
                    edge += [low, high]
                edge.append(point)
            if show and entry["values"]:
                values = np.array([v for _, v in entry["values"]], dtype=float)
                jitter = np.linspace(-0.18, 0.18, len(values)) if len(values) > 1 else np.zeros(1)
                axes.scatter(g + jitter, values, s=9, color=color(g), marker=marker(g), edgecolors="white",
                             linewidths=0.6, zorder=3)
                edge += list(values)
        finite = [v for v in edge if math.isfinite(v)] or [0.0, 1.0]
        low, high = min(0.0, min(finite)), max(0.0, max(finite))
        span = (high - low) or 1.0
        # the narrowest bracket lowest, so a narrower one never sits over a wider one
        pairs = sorted(_pairs(panel["tests"]), key=lambda t: abs(names.index(t["group_b"]) - names.index(t["group_a"])))
        axes.set_ylim(low - (0.05 * span if low < 0 else 0), high + span * (0.12 + 0.1 * len(pairs)))
        main = _main(panel["tests"])
        if main and main.get("stars") and not pairs:
            axes.text(0.5, 0.97, main["stars"], transform=axes.transAxes, ha="center", va="top", fontsize=9,
                      color=steps.INK)
        for p, test in enumerate(pairs):
            a, b = names.index(test["group_a"]), names.index(test["group_b"])
            y = high + span * (0.06 + 0.1 * p)
            axes.plot([a, a, b, b], [y - span * 0.02, y, y, y - span * 0.02], color=steps.SOFT, linewidth=0.8)
            axes.text((a + b) / 2, y, test["stars"], ha="center", va="bottom", fontsize=7, color=steps.INK)
        axes.set_xticks(range(len(groups)), ["" for _ in groups])
        axes.set_xlim(-0.6, len(groups) - 0.4)
        axes.set_title(textwrap.fill(f"{panel['name']} ({panel['unit']})", 34), fontsize=8, color=steps.INK, loc="left")
        axes.grid(axis="y", color=steps.WASH, linewidth=0.8)
        axes.set_axisbelow(True)
        _plain(axes)
    _legend(figure, drawn)
    return figure


def _outline(axes, community: Sequence[int], *, linewidth: float = 1.0) -> None:
    """A square along the diagonal around each run of one community."""
    from matplotlib.patches import Rectangle

    start = 0
    for i in range(1, len(community) + 1):
        if i == len(community) or community[i] != community[start]:
            axes.add_patch(Rectangle((start - 0.5, start - 0.5), i - start, i - start, fill=False,
                                     edgecolor=steps.INK, linewidth=linewidth))
            start = i


def _sequential():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("m2_navy", ["#ffffff", steps.NAVY, "#1d3360"])


def transitions(drawn: Mapping):
    """Each group's transitions (module docstring)."""
    from matplotlib.figure import Figure

    view = drawn["transitions"]
    groups = list(view["groups"])
    order = view["order"]
    n = len(order)
    columns = min(len(groups), 2) or 1
    lines = max(1, math.ceil(len(groups) / columns))
    side = (steps.PAGE_WIDTH - 0.9) / columns
    figure = Figure(figsize=(steps.PAGE_WIDTH, 0.5 + side * lines), dpi=100, facecolor="white")
    axes = figure.subplots(lines, columns, squeeze=False)
    top = max((float(np.nanmax(np.asarray(view["groups"][g]["shares"], dtype=float))) for g in groups
               if n), default=1.0) or 1.0
    image = None
    for index, ax in enumerate(axes.ravel()):
        if index >= len(groups):
            ax.set_visible(False)
            continue
        group = groups[index]
        shares = np.asarray(view["groups"][group]["shares"], dtype=float)
        image = ax.imshow(shares, cmap=_sequential(), vmin=0, vmax=top, interpolation="none")
        _outline(ax, view["community"], linewidth=0.8)
        step = max(1, math.ceil(n / 20))
        ticks = list(range(0, n, step))
        ax.set_xticks(ticks, [str(order[i]) for i in ticks], fontsize=6, rotation=90)
        ax.set_yticks(ticks, [str(order[i]) for i in ticks], fontsize=6)
        ax.set_title(group, fontsize=8.5, color=steps.INK)
        ax.set_xlabel("Next syllable", fontsize=7, color=steps.SOFT)
        ax.set_ylabel("Syllable", fontsize=7, color=steps.SOFT)
        ax.tick_params(colors=steps.SOFT, length=2)
    if image is not None:
        label = ("Share of the syllable's next syllables" if view["how"] == "row" else "Share of all transitions")
        figure.colorbar(image, ax=list(axes.ravel()), shrink=0.7, label=label)
    return figure


def syllables_alike(drawn: Mapping):
    """The syllables that move alike (module docstring)."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    alike = drawn["alike"]
    leaves = alike["leaves"]
    n = max(len(leaves), 1)
    figure = Figure(figsize=(steps.PAGE_WIDTH, steps.PAGE_WIDTH * 0.62 + 2.2), dpi=100, facecolor="white")
    tree = figure.add_axes([0.1, 0.72, 0.85, 0.24])
    for xs, ys in alike["links"]:
        tree.plot([x / 10 - 0.5 for x in xs], ys, color=steps.NAVY, linewidth=1.0, solid_capstyle="butt")
    cut = 1 - float(alike["cut"])
    tree.axhline(cut, color=steps.INK, linewidth=1.0, linestyle=(0, (4, 3)))
    tree.text(n - 0.5, cut, f"  cut: together in {round(100 * float(alike['cut']))}% of runs", va="bottom",
              ha="right", fontsize=7, color=steps.INK)
    tree.set_xlim(-0.5, n - 0.5)
    tree.set_ylim(0, 1.02)
    tree.set_xticks(range(len(leaves)), [str(s) for s in leaves], fontsize=6, rotation=90)
    tree.set_ylabel("Share of runs apart", fontsize=7, color=steps.SOFT)
    _plain(tree)
    matrix = figure.add_axes([0.1, 0.05, 0.85 * 0.62 * 1.0, 0.6])
    together = np.asarray(alike["together"], dtype=float)
    image = matrix.imshow(together, cmap=_sequential(), vmin=0, vmax=1, interpolation="none")
    group_of = alike["group_of"]
    start = 0
    for i in range(1, len(group_of) + 1):
        if i == len(group_of) or group_of[i] != group_of[start]:
            if group_of[start] != "ungrouped" and i - start > 1:
                matrix.add_patch(Rectangle((start - 0.5, start - 0.5), i - start, i - start, fill=False,
                                           edgecolor=steps.INK, linewidth=1.0))
            start = i
    matrix.set_xticks(range(len(leaves)), [str(s) for s in leaves], fontsize=5.5, rotation=90)
    matrix.set_yticks(range(len(leaves)), [str(s) for s in leaves], fontsize=5.5)
    matrix.tick_params(colors=steps.SOFT, length=2)
    figure.colorbar(image, ax=matrix, shrink=0.8, label="Share of runs placed together")
    return figure
