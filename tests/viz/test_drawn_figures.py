"""The fingerprints: the numbers the page draws, and the figure saved beside them.

The notebook's Analysis step draws the fingerprints under "Behavioral summary"
in the page, from the numbers their part saves beside its figure
(``<figure>.json``: ``steps.fingerprint_data``), over the syllables every view
shows. The saved figure is drawn from the same numbers, at the page's width
(780 pixels) with text that reads at that size.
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

    return {"fingerprints": figure_data(analyzed.project, "fingerprints")}


def test_the_numbers_are_saved_beside_each_figure(analyzed, saved):
    from moseq2_viz.project import FIGURES, PLOTS

    for key, data in saved.items():
        stem = analyzed.folder / PLOTS / FIGURES[key]
        assert data == json.loads(stem.with_name(f"{stem.name}.json").read_text(encoding="utf-8")), key
        assert stem.with_name(f"{stem.name}.png").is_file(), key


def test_the_fingerprints_numbers(analyzed, saved):
    """A row per recording, by group and then name; a panel per measure and one of the 47 syllables every view
    shows, each row of each panel scaled to run from 0 to 1; each measure's bins between its 1st and 99th
    percentile."""
    from moseq2_viz.model.fingerprint_classifier import create_fingerprint_dataframe
    from moseq2_viz.steps import FINGERPRINT, FINGERPRINT_PANELS, fingerprint_data

    data = saved["fingerprints"]
    moseq_df = pd.read_parquet(analyzed.folder / "moseq_df.parquet")
    stats_df = pd.read_parquet(analyzed.folder / "stats_df.parquet")
    assert data == json.loads(json.dumps(fingerprint_data(analyzed.folder / "moseq_df.parquet",
                                                          analyzed.folder / "stats_df.parquet", max_syllable=47)))
    rows = data["rows"]
    assert len(rows) == 20 == moseq_df["uuid"].nunique()
    assert data["groups"] == ["amph", "saline"]
    assert [row["group"] for row in rows] == sorted(row["group"] for row in rows)
    names = moseq_df.groupby("uuid")["SessionName"].first()
    assert all(row["recording"] == names[row["uuid"]] for row in rows)
    assert [panel["key"] for panel in data["panels"]] == [key for key, _, _ in FINGERPRINT_PANELS]
    _, ranges = create_fingerprint_dataframe(moseq_df, stats_df, n_bins=FINGERPRINT["n_bins"],
                                             range_type=FINGERPRINT["range_type"],
                                             scalars=[key for key, _, _ in FINGERPRINT_PANELS if key != "MoSeq"])
    for panel in data["panels"]:
        values = np.array(panel["values"])
        assert values.shape[0] == 20 and values.min() >= 0 and values.max() <= 1, panel["key"]
        np.testing.assert_allclose(values.max(axis=1), 1.0, err_msg=panel["key"])
        if panel["key"] == "MoSeq":
            assert panel["syllables"] == sorted(int(s) for s in stats_df["syllable"].unique() if s < 47)
            assert panel["syllables"] == list(range(47))
            assert values.shape[1] == len(panel["syllables"])
        else:
            assert values.shape[1] == FINGERPRINT["n_bins"] - 1
            np.testing.assert_allclose(panel["range"], ranges[panel["key"]].to_numpy())


def test_the_saved_figures_read_at_the_pages_width(analyzed, saved):
    """The figure is 780 pixels wide, the page's width, with no text under 8 points."""
    from PIL import Image

    from moseq2_viz import steps
    from moseq2_viz.project import FIGURES, PLOTS

    with Image.open(analyzed.folder / PLOTS / f"{FIGURES['fingerprints']}.png") as image:
        assert image.size[0] == 780, image.size
    fingerprints = steps._fingerprint_figure(saved["fingerprints"])
    assert fingerprints.get_size_inches()[0] * fingerprints.dpi == 780
    small = [(text.get_text(), text.get_fontsize()) for text in _texts(fingerprints) if text.get_fontsize() < 8]
    assert small == []
    shown = {text.get_text() for text in _texts(fingerprints)}
    assert {"amph", "saline", "Position", "Speed", "Height", "Length", "Syllables"} <= shown
    assert steps.FINGERPRINT_CAPTION in shown
