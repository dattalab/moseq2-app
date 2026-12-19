"""The page side of the Syllable explorer's picks (``static/explorer.js``), run under Node.js.

Picks come in two groups of any size, the compared syllables and those they are
compared against, and every picked syllable's crowd movie is asked for. While
"Show syllables with tag" shows only some syllables, a click or a drag picks only
among those, and a button puts every one shown in the compared group, against
all syllables. While one syllable is compared, each pick has a lane of the chart
only while each can have a color of its own; past that, the syllables it is
compared against are pooled into one lane with a tick per syllable.

The tests run the page's own files under Node.js when it is installed and are
skipped when it is not, with the stand-ins for the page and the model of
``test_diagnostics_page`` and a hand-made page of twelve syllables in a row.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from test_diagnostics_page import FAKE_MODEL, FAKE_PAGE, STATIC

#: The map's coordinates, as an SVG element turns a pointer's into them: unchanged.
FAKE_SVG = """
Node.prototype.createSVGPoint = function () {
  return { x: 0, y: 0, matrixTransform() { return { x: this.x, y: this.y }; } };
};
Node.prototype.getScreenCTM = function () { return { inverse() { return null; } }; };
"""

#: Twelve syllables; 0, 3 and 7 are "rising", 7 and 9 "fast", 11 alone "lone".
SYLLABLES = list(range(12))
TAGS = {"0": ["rising"], "3": ["rising"], "7": ["rising", "fast"], "9": ["fast"], "11": ["lone"]}


def _data() -> dict:
    """What ``moseq2_viz.explorer.page`` gives, by hand: one line row, one heading row, one map with the syllables
    in a row across it."""
    ids = [str(s) for s in SYLLABLES]
    bins = [[1.0 if k == s * 5 else 0.0 for k in range(72)] for s in SYLLABLES]
    line = {"key": "speed", "label": "Speed", "kind": "line", "unit": "mm/s", "lo": 0.0, "hi": 12.0,
            "median": 5.5, "centered": False, "log": False,
            "values": {i: float(s) for i, s in zip(ids, SYLLABLES)},
            "pct": {i: (s + 0.5) / 12 for i, s in zip(ids, SYLLABLES)},
            "violins": {i: b for i, b in zip(ids, bins)}}
    heading = {"key": "heading", "label": "Heading", "kind": "angle", "unit": "°", "median": 0.0,
               "values": {i: 30.0 * s for i, s in zip(ids, SYLLABLES)},
               "pct": {i: 0.5 for i in ids}, "strength": {i: 0.5 for i in ids},
               "roses": {i: [1.0] + [0.0] * 23 for i in ids}}
    return {"syllables": [{"id": s, "instances": 100 - s} for s in SYLLABLES], "rows": [line, heading],
            "maps": [{"perplexity": 10, "xy": [[float(s), float(s % 3)] for s in SYLLABLES]}], "map_start": 0,
            "found_tags": TAGS}


def _page(tmp_path, body: str, picked=()):
    """What ``body`` prints as JSON, run after the explorer is drawn (``root`` is its root element, ``model`` its
    model; ``dot(id)`` clicks syllable ``id``'s dot, ``drag()`` drags a box over the whole map, ``state()`` reads
    the groups, the cards and the chart)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    page = (STATIC / "explorer.js").read_text(encoding="utf-8").replace("export default { render };", "")
    traits = {"status": {"state": "current", "text": "4 syllables have tags.", "blocked": False}, "data": _data(),
              "stages": [], "picked": list(picked), "tags": TAGS, "words": {}, "run": {"state": "idle"},
              "lines": [], "problem": {}, "phase": "analysis", "exportable": False}
    script = tmp_path / "check.js"
    script.write_text("\n".join([
        FAKE_PAGE, FAKE_SVG, FAKE_MODEL, (STATIC / "kit.js").read_text(encoding="utf-8"),
        (STATIC / "steps.js").read_text(encoding="utf-8"), page,
        f"const model = fakeModel({json.dumps(traits)});",
        "const el = new Node('div'); el.connected = true; render({ model, el }); const root = el.children[0];",
        "const dot = (id, shiftKey = false) => root.byClass('m2-ex-dot').find((g) => g.textContent === String(id))",
        "  .dispatch('click', { shiftKey, stopPropagation() {} });",
        "const drag = () => { const hit = root.byClass('m2-ex-hit')[0];",
        "  hit.dispatch('pointerdown', { clientX: 0, clientY: 0, pointerId: 1 });",
        "  hit.dispatch('pointermove', { clientX: 470, clientY: 470 });",
        "  hit.dispatch('pointerup', { clientX: 470, clientY: 470 }); };",
        "const tagButton = (t) => root.byClass('m2-ex-tagopt').find((b) => b.children[0].textContent === t);",
        "const state = () => {",
        "  const lines = root.byClass('m2-ex-groupline').map((l) => l.byClass('m2-ex-pickname').map((n) => n.textContent));",
        "  const speed = root.byTag('svg').find((s) => s.attrs['aria-label'] === 'Speed');",
        "  return { picked: model.get('picked'), compared: lines[0] || [], against: lines[1] || [],",
        "    cards: root.byClass('m2-ex-card').length,",
        "    movies: model.sent.filter((m) => m.action === 'movie').map((m) => m.syllable),",
        "    lanes: speed ? speed.byClass('m2-ex-violin').map((p) => p.attrs.style) : [],",
        "    ticks: speed ? speed.byClass('m2-ex-member').length : 0,",
        "    dots: speed ? speed.byClass('m2-ex-value').length : 0,",
        "    buttons: root.byTag('button').map((b) => b.textContent),",
        "    hint: root.byClass('m2-ex-small').map((n) => n.textContent).join(' ') };",
        "};",
        body]), encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_any_number_of_syllables_can_be_picked_one_by_one(tmp_path):
    found = _page(tmp_path, """
      const seen = {};
      for (const id of [0, 1, 2, 3, 4, 5]) dot(id);
      seen.six = state();
      for (const id of [6, 7, 8, 9, 10, 11]) dot(id);
      seen.twelve = state();
      console.log(JSON.stringify(seen));
    """)

    six, twelve = found["six"], found["twelve"]
    # nothing is let go: the first pick is compared against every later one, and each has its movie and card
    assert twelve["picked"] == SYLLABLES
    assert twelve["compared"] == ["Syllable 0"]
    assert twelve["against"] == [f"Syllable {s}" for s in SYLLABLES[1:]]
    assert twelve["cards"] == 12 and sorted(twelve["movies"]) == SYLLABLES
    assert "Up to" not in twelve["hint"]
    # six picks have six colors, so six lanes, each its own color, each with its dot
    assert len(six["lanes"]) == 6 and len(set(six["lanes"])) == 6 and six["dots"] == 6 and six["ticks"] == 0
    # past six, the compared syllable keeps its lane and color and the other eleven are pooled, a tick each
    assert len(twelve["lanes"]) == 2 and twelve["lanes"][0] == six["lanes"][0]
    assert twelve["lanes"][1] != twelve["lanes"][0]
    assert twelve["dots"] == 1 and twelve["ticks"] == 11


def test_a_drag_picks_every_syllable_inside_it(tmp_path):
    found = _page(tmp_path, "drag(); console.log(JSON.stringify(state()));")

    assert found["picked"] == SYLLABLES
    assert found["cards"] == 12


def test_the_tag_filter_limits_picks_to_what_it_shows_and_compares_them_all(tmp_path):
    found = _page(tmp_path, """
      const seen = {};
      seen.unfiltered = state().buttons;
      tagButton("rising").dispatch("click");
      seen.filtered = state().buttons;
      dot(1);              // hidden by the filter: not picked
      dot(3);              // shown: picked
      seen.clicked = state().picked;
      drag();              // the box covers every syllable, but picks only those shown
      seen.dragged = state().picked;
      root.button("Compare the 3 shown")[0].dispatch("click");
      seen.compared = state();
      tagButton("fast").dispatch("click");  // rising or fast: four shown
      seen.wider = state().buttons;
      console.log(JSON.stringify(seen));
    """, picked=[5, 6])

    # with every syllable shown there is nothing to narrow to, so no button
    assert not any(b.startswith("Compare") for b in found["unfiltered"])
    assert "Compare the 3 shown" in found["filtered"] and "Show all" in found["filtered"]
    assert found["clicked"] == [5, 6, 3]
    assert found["dragged"] == [5, 6, 0, 3, 7]
    # the button replaces what was picked with every syllable shown, compared against all syllables
    compared = found["compared"]
    assert compared["picked"] == [0, 3, 7]
    assert compared["compared"] == ["Syllable 0", "Syllable 3", "Syllable 7"] and compared["against"] == []
    assert compared["cards"] == 3
    assert "Compare the 4 shown" in found["wider"]


def test_one_syllable_shown_is_compared_by_its_number(tmp_path):
    found = _page(tmp_path, """
      tagButton("lone").dispatch("click");
      const label = state().buttons.find((b) => b.startsWith("Compare"));
      root.button(label)[0].dispatch("click");
      console.log(JSON.stringify({ label, picked: state().picked }));
    """)

    assert found == {"label": "Compare syllable 11", "picked": [11]}
