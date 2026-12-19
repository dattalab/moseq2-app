"""The page side of Analysis (``static/analysis.js``), run under Node.js.

The page draws what ``moseq2_viz.project.views`` gives, with the controls
``moseq2_app.notebook.analysis.controls`` offers: the comparison settings, then
"How the groups differ" (with one group, "Each syllable" or "Each tag"), the
behavioral summary and the transitions. A choice sends one
``view`` message with the setting's key and value; Python saves it and sends
the views back. Hovering a row shows each group's numbers and its tests.

The tests run the page's own files under Node.js when it is installed and are
skipped when it is not, with the stand-ins for the page and the model of
``test_diagnostics_page`` and a canvas that draws nothing. The views are
computed in Python from a few hand-made recordings.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from test_diagnostics_page import FAKE_MODEL, FAKE_PAGE, STATIC

#: A canvas that draws nothing: the transitions are drawn as images.
FAKE_CANVAS = """
Node.prototype.getContext = function () {
  return { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} };
};
Node.prototype.toDataURL = function () { return "data:image/png;base64,"; };
"""

#: Two groups of three recordings, four syllables; syllable 0 takes far more of the drug group's time.
SHARES = {"drug": [[0.50, 0.20, 0.20, 0.10], [0.55, 0.15, 0.20, 0.10], [0.60, 0.15, 0.15, 0.10]],
          "saline": [[0.20, 0.30, 0.30, 0.20], [0.25, 0.25, 0.30, 0.20], [0.22, 0.28, 0.25, 0.25]]}


def _inputs(groups=("drug", "saline")):
    """``ViewInputs`` for the recordings of ``SHARES``, each in the group ``groups`` gives in turn, with Fit model's
    communities and two tags: "fast" over syllables 0 and 2, "still" over syllable 3."""
    from moseq2_viz.project import ViewInputs

    rows, whole, transitions, tagged, recordings = [], [], [], [], {}
    for g, shares in enumerate(SHARES.values()):
        for r, share in enumerate(shares):
            key = f"{'ab'[g]}{r + 1}"
            group = groups[g % len(groups)]
            recordings.setdefault(group, []).append(key)
            for syllable, value in enumerate(share):
                rows.append({"recording": key, "uuid": key, "syllable": syllable, "group": group,
                             "share_of_frames": value, "bouts": 10 + syllable + r})
            for tag, under in (("fast", [0, 2]), ("still", [3])):
                tagged.append({"recording": key, "uuid": key, "tag": tag, "syllables": " ".join(map(str, under)),
                               "group": group, "share_of_frames": sum(share[s] for s in under),
                               "bouts": 10 + len(under) + r})
            whole.append({"recording": key, "uuid": key, "group": group, "speed_mm_s": 20.0 + 3 * g + r,
                          "height_mm": 30.0 - g + 0.5 * r})
            for a, b in ((0, 2), (2, 0), (1, 3), (3, 1), (0, 1)):
                transitions.append({"recording": key, "uuid": key, "group": group, "from": a, "to": b,
                                    "count": 5 + a + r})
    communities = {"syllables": [0, 1, 2, 3], "counts": np.zeros((4, 4)), "community": np.array([0, 1, 0, 1]),
                   "order": np.array([0, 2, 1, 3])}
    names = sorted(recordings)
    return ViewInputs(project=None, groups=names, recordings={g: recordings[g] for g in names}, syllables=4,
                      tags={0: "rear"}, measures=pd.DataFrame(rows), whole=pd.DataFrame(whole),
                      transitions=pd.DataFrame(transitions), tag_measures=pd.DataFrame(tagged),
                      tag_members={"fast": [0, 2], "still": [3]}, communities=communities)


def _traits(inputs, **chosen) -> dict:
    """The widget's traits for ``inputs`` with the view settings ``chosen``, as Python fills them."""
    from moseq2_app.notebook.analysis import PART_NAMES, VIEW_SETTINGS, controls, fitting
    from moseq2_common.options import to_gui
    from moseq2_viz.options import AnalysisOptions
    from moseq2_viz.project import PARTS, views

    settings = fitting(AnalysisOptions(**chosen), len(inputs.groups))
    return {"status": {"state": "current", "text": "Up to date: 6 recordings in 2 groups.", "blocked": False},
            "parts": [{"key": key, "name": PART_NAMES[key], "state": "current"} for key in PARTS],
            "run": {"state": "idle"}, "lines": [], "problem": {}, "phase": "analysis",
            "views": views(inputs, settings), "controls": controls(settings, len(inputs.groups)),
            "values": to_gui(settings, VIEW_SETTINGS), "figures": {}, "exportable": True}


def _page(tmp_path, traits: dict, body: str):
    """What ``body`` prints as JSON, run after the page is drawn from ``traits`` (``root`` is its root element,
    ``model`` its model, ``toolOf(label)`` the control named ``label``)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    page = (STATIC / "analysis.js").read_text(encoding="utf-8").replace("export default { render };", "")
    script = tmp_path / "check.js"
    script.write_text("\n".join([
        FAKE_PAGE, FAKE_CANVAS, FAKE_MODEL, (STATIC / "kit.js").read_text(encoding="utf-8"),
        (STATIC / "steps.js").read_text(encoding="utf-8"), page,
        f"const model = fakeModel({json.dumps(traits)});",
        "const el = new Node('div'); el.connected = true; render({ model, el }); const root = el.children[0];",
        "const toolOf = (label) => root.byClass('m2-tool')",
        "  .find((n) => n.byClass('m2-tool-label')[0].textContent === label);",
        body]), encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_every_section_is_drawn_from_the_views(tmp_path):
    traits = _traits(_inputs(), test="parametric", correction="bh", show_recordings=True)
    rows = traits["views"]["comparison"]["rows"]
    starred = [row["tests"][0]["stars"] for row in rows if row["tests"][0]["stars"]]
    assert starred, "syllable 0 differs between the groups"

    found = _page(tmp_path, traits, """
      console.log(JSON.stringify({
        titles: root.byClass("m2-section-title").map((n) => n.textContent),
        notes: root.byClass("m2-note").map((n) => n.textContent),
        tools: root.byClass("m2-tool-label").map((n) => n.textContent),
        stars: root.byClass("m2-stars").map((n) => n.textContent),
        leads: root.byClass("m2-section-lead").map((n) => n.textContent),
        rows: root.byTag("tspan").map((n) => n.textContent),
        outlines: root.byClass("m2-outline").length,
      }));
    """)

    assert found["titles"] == ["Computed", "How to compare", "How the groups differ", "Behavioral summary",
                               "Transitions"]
    # no part of the page failed to draw
    assert found["notes"] == []
    assert found["tools"] == ["Point estimate", "Spread estimate", "Show each recording", "Significance test",
                              "Multiple comparisons correction", "Measure", "Compare", "Each cell shows"]
    # each syllable's asterisks, the comparison's first, then the behavioral summary's
    assert found["stars"][:len(starred)] == starred
    assert any("Welch's t-test, corrected with Benjamini-Hochberg over the syllables" in lead
               for lead in found["leads"])
    # syllable 0 is labelled with its name
    assert "0" in found["rows"] and " rear" in found["rows"]
    # each group's transitions has its two communities outlined
    assert found["outlines"] == 2 * 2


def test_a_choice_sends_its_setting_and_value(tmp_path):
    found = _page(tmp_path, _traits(_inputs(), test="parametric"), """
      toolOf("Significance test").byTag("select")[0].dispatch("change", { target: { selectedIndex: 2 } });
      toolOf("Point estimate").button("Median")[0].dispatch("click");
      toolOf("Show each recording").byTag("input")[0].dispatch("change", { target: { checked: true } });
      toolOf("Each cell shows").button(toolOf("Each cell shows").byTag("button")[1].textContent)[0].dispatch("click");
      toolOf("Compare").button("Each tag")[0].dispatch("click");
      console.log(JSON.stringify({ sent: model.sent }));
    """)

    assert found["sent"] == [{"action": "view", "key": "test", "value": "nonparametric"},
                             {"action": "view", "key": "point_estimate", "value": "median"},
                             {"action": "view", "key": "show_recordings", "value": True},
                             {"action": "view", "key": "transitions", "value": "all"},
                             {"action": "view", "key": "compare_by", "value": "tags"}]


def test_hovering_a_row_shows_each_groups_numbers_and_its_test(tmp_path):
    traits = _traits(_inputs(), test="parametric", correction="bh")
    first = traits["views"]["comparison"]["rows"][0]

    found = _page(tmp_path, traits, """
      const chart = root.byTag("svg").find((s) => (s.attrs["aria-label"] || "").endsWith("of each syllable, by group"));
      const hit = chart.byClass("m2-hit")[0];
      hit.dispatch("pointermove", { clientX: 300, clientY: 8 });
      const tip = root.byClass("m2-tip")[0];
      const seen = { hidden: tip.hidden, text: tip.textContent };
      hit.dispatch("pointerleave");
      console.log(JSON.stringify({ shown: seen, after: tip.hidden }));
    """)

    assert found["shown"]["hidden"] is False
    text = found["shown"]["text"]
    assert text.startswith("Syllable 0 rear")
    for group in first["groups"]:
        assert f"{group['group']}: " in text and "3 recordings" in text
    assert "drug vs saline: Welch's t-test" in text
    assert found["after"] is True


def test_compared_by_tag_each_row_is_a_tag_with_its_syllables(tmp_path):
    traits = _traits(_inputs(), test="parametric", correction="bh", compare_by="tags")
    rows = traits["views"]["comparison"]["rows"]
    assert [(row["item"], row["syllables"]) for row in rows] == [("fast", [0, 2]), ("still", [3])]

    found = _page(tmp_path, traits, """
      const chart = root.byTag("svg").find((s) => (s.attrs["aria-label"] || "").endsWith("of each tag, by group"));
      const hit = chart.byClass("m2-hit")[0];
      hit.dispatch("pointermove", { clientX: 300, clientY: 8 });
      console.log(JSON.stringify({
        rows: chart.byTag("tspan").map((n) => n.textContent),
        leads: root.byClass("m2-section-lead").map((n) => n.textContent),
        tip: root.byClass("m2-tip")[0].textContent,
        notes: root.byClass("m2-note").map((n) => n.textContent),
      }));
    """)

    assert found["notes"] == []
    assert found["rows"] == ["fast", " 0, 2", "still", " 3"]
    assert any("in each tag, every syllable under the tag counted as the tag" in lead
               and "corrected with Benjamini-Hochberg over the tags" in lead for lead in found["leads"])
    assert found["tip"].startswith("Tag fast · syllables 0 and 2")


def test_with_no_tags_the_tag_comparison_says_why(tmp_path):
    from moseq2_viz.project import NO_TAGS

    inputs = _inputs()
    inputs.tag_measures, inputs.tag_members, inputs.notes = inputs.tag_measures.iloc[0:0], {}, {"tags": NO_TAGS}
    found = _page(tmp_path, _traits(inputs, compare_by="tags"), """
      console.log(JSON.stringify({
        leads: root.byClass("m2-section-lead").map((n) => n.textContent),
        tools: root.byClass("m2-tool-label").map((n) => n.textContent),
        notes: root.byClass("m2-note").map((n) => n.textContent),
      }));
    """)

    assert found["notes"] == []
    assert NO_TAGS in found["leads"]
    assert "Compare" in found["tools"]


def test_with_one_group_the_recordings_are_summarized_and_nothing_is_tested(tmp_path):
    found = _page(tmp_path, _traits(_inputs(groups=("all",)), test="parametric"), """
      console.log(JSON.stringify({
        titles: root.byClass("m2-section-title").map((n) => n.textContent),
        tools: root.byClass("m2-tool-label").map((n) => n.textContent),
        stars: root.byClass("m2-stars").length,
        notes: root.byClass("m2-note").map((n) => n.textContent),
      }));
    """)

    assert found["notes"] == []
    assert found["titles"] == ["Computed", "How to compare", "Each syllable", "Behavioral summary", "Transitions"]
    assert "Significance test" not in found["tools"] and "Multiple comparisons correction" not in found["tools"]
    assert found["stars"] == 0


def test_before_the_analysis_has_run_only_the_parts_show(tmp_path):
    traits = {**_traits(_inputs()), "views": {}, "controls": {}, "values": {}}
    traits["parts"] = [{**part, "state": "none"} for part in traits["parts"]]
    traits["status"] = {"state": "none", "text": "Not run yet.", "blocked": False}

    found = _page(tmp_path, traits, """
      console.log(JSON.stringify({
        titles: root.byClass("m2-section-title").map((n) => n.textContent),
        buttons: root.byTag("button").map((n) => n.textContent),
      }));
    """)

    assert "How to compare" not in found["titles"]
    assert "Analyze" in found["buttons"]


def test_a_run_elsewhere_holds_the_button_and_is_asked_after_until_it_ends(tmp_path):
    traits = _traits(_inputs())
    traits["status"] = {"state": "running", "text": "Running: started 3:17 am on the command line.",
                        "blocked": False, "elsewhere": True, "made": True}

    found = _page(tmp_path, traits, """
      const button = () => root.button("Compute again")[0];
      const held = "disabled" in button().attrs;
      intervals.forEach((f) => f());
      const asked = model.sent.filter((m) => m.action === "poll").length;
      model.set("status", { state: "current", text: "Up to date.", blocked: false, elsewhere: false, made: true });
      intervals.forEach((f) => f());
      console.log(JSON.stringify({ held, asked, after: model.sent.filter((m) => m.action === "poll").length,
                                   free: !("disabled" in button().attrs) }));
    """)

    assert found == {"held": True, "asked": 1, "after": 1, "free": True}
