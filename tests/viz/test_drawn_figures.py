"""The fingerprints and the dendrogram: the numbers the page draws, and the figures saved beside them.

The notebook's Analysis step draws "Behavioral summary" (the fingerprints) and
"Syllables that move alike" (the dendrogram) in the page, from the numbers each
part saves beside its figure (``<figure>.json``: ``steps.fingerprint_data``,
``steps.tree_data``). The saved figures are drawn from the same numbers, at the
page's width (780 pixels) with text that reads at that size.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest


def _texts(figure) -> list:
    from matplotlib.text import Text

    return [text for text in figure.findobj(Text) if text.get_text().strip()]


@pytest.fixture
def saved(analyzed):
    from moseq2_viz.project import figure_data

    return {key: figure_data(analyzed.project, key) for key in ("fingerprints", "dendrogram")}


def test_the_numbers_are_saved_beside_each_figure(analyzed, saved):
    from moseq2_viz.project import FIGURES, PLOTS

    for key, data in saved.items():
        stem = analyzed.folder / PLOTS / FIGURES[key]
        assert data == json.loads(stem.with_name(f"{stem.name}.json").read_text(encoding="utf-8")), key
        assert stem.with_name(f"{stem.name}.png").is_file(), key


def test_the_fingerprints_numbers(analyzed, saved):
    """A row per recording, by group and then name; a panel per measure and one of the syllables, each row of
    each panel scaled to run from 0 to 1; each measure's bins between its 1st and 99th percentile."""
    from moseq2_viz.model.fingerprint_classifier import create_fingerprint_dataframe
    from moseq2_viz.steps import FINGERPRINT, FINGERPRINT_PANELS, fingerprint_data

    data = saved["fingerprints"]
    moseq_df = pd.read_parquet(analyzed.folder / "moseq_df.parquet")
    stats_df = pd.read_parquet(analyzed.folder / "stats_df.parquet")
    assert data == json.loads(json.dumps(fingerprint_data(analyzed.folder / "moseq_df.parquet",
                                                          analyzed.folder / "stats_df.parquet")))
    rows = data["rows"]
    assert len(rows) == 20 == moseq_df["uuid"].nunique()
    assert data["groups"] == ["amph", "saline"]
    assert [row["group"] for row in rows] == sorted(row["group"] for row in rows)
    names = moseq_df.groupby("uuid")["SessionName"].first()
    assert all(row["recording"] == names[row["uuid"]] for row in rows)
    assert [panel["key"] for panel in data["panels"]] == [key for key, _, _ in FINGERPRINT_PANELS]
    _, ranges = create_fingerprint_dataframe(moseq_df, stats_df, n_bins=FINGERPRINT["n_bins"],
                                             range_type=FINGERPRINT["range_type"])
    for panel in data["panels"]:
        values = np.array(panel["values"])
        assert values.shape[0] == 20 and values.min() >= 0 and values.max() <= 1, panel["key"]
        np.testing.assert_allclose(values.max(axis=1), 1.0, err_msg=panel["key"])
        if panel["key"] == "MoSeq":
            assert panel["syllables"] == sorted(int(s) for s in stats_df["syllable"].unique())
            assert values.shape[1] == len(panel["syllables"])
        else:
            assert values.shape[1] == FINGERPRINT["n_bins"] - 1
            np.testing.assert_allclose(panel["range"], ranges[panel["key"]].to_numpy())


def test_the_dendrograms_numbers(saved):
    """Every syllable analyzed is a leaf, once; n - 1 joins, each a line down to two branches."""
    data = saved["dendrogram"]
    assert sorted(data["leaves"]) == list(range(47))
    assert data["names"] == {}
    assert len(data["links"]) == 46
    assert all(len(xs) == 4 and len(ys) == 4 and ys[0] <= ys[1] == ys[2] >= ys[3] for xs, ys in data["links"])
    assert data["height"] == pytest.approx(max(ys[1] for _, ys in data["links"]))


def test_the_saved_figures_read_at_the_pages_width(analyzed, saved):
    """Each figure is 780 pixels wide, the page's width, with no text under 8 points; the dendrogram's leaves are
    its syllables in the tree's order."""
    from PIL import Image

    from moseq2_viz import steps
    from moseq2_viz.project import FIGURES, PLOTS

    for key, draw in (("fingerprints", steps._fingerprint_figure), ("dendrogram", steps._tree_figure)):
        with Image.open(analyzed.folder / PLOTS / f"{FIGURES[key]}.png") as image:
            assert image.size[0] == 780, (key, image.size)
        figure = draw(saved[key])
        assert figure.get_size_inches()[0] * figure.dpi == 780
        small = [(text.get_text(), text.get_fontsize()) for text in _texts(figure) if text.get_fontsize() < 8]
        assert small == [], key
    tree = steps._tree_figure(saved["dendrogram"])
    assert [label.get_text() for label in tree.axes[0].get_xticklabels()] == [str(s) for s in
                                                                              saved["dendrogram"]["leaves"]]
    fingerprints = steps._fingerprint_figure(saved["fingerprints"])
    shown = {text.get_text() for text in _texts(fingerprints)}
    assert {"amph", "saline", "Position", "Speed", "Height", "Length", "Syllables"} <= shown
    assert steps.FINGERPRINT_CAPTION in shown


def test_names_lead_the_leaves_cut_when_long():
    from moseq2_viz.steps import _leaf, tree_data

    points = np.array([[0.0], [1.0], [5.0], [5.5]])
    data = tree_data(np.abs(points - points.T), {0: "rear", 3: "x" * 60, 9: "beyond", 1: ""})
    assert data["names"] == {"0": "rear", "3": "x" * 60}
    assert sorted(data["leaves"]) == [0, 1, 2, 3]
    assert len(data["links"]) == 3 and data["height"] == pytest.approx(5.5)
    assert _leaf(0, data["names"]) == "0 rear" and _leaf(1, data["names"]) == "1"
    assert _leaf(3, data["names"]) == "3 " + "x" * 37 + "…"
