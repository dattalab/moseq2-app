"""The page side of the Extraction preview (``static/preview.js``), run under Node.js.

The timeline's points are the targets. Hovering marks the nearest point, at any distance, and reads out its time
and its value in each lane; a click picks the nearest point, which stays marked, and the clip it asks for starts
``limits.lead`` seconds before the point's stretch. Dragging across a stretch zooms the timeline to it and asks
Python to read that stretch at more points; "Whole recording" goes back. While a clip is made the page says only
how many seconds it extracts, and the "What to do" lead says only what to do.

The stand-ins for the page and the model are ``test_diagnostics_page``'s.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "moseq2_app" / "notebook" / "static"


def _stand_ins():
    spec = importlib.util.spec_from_file_location("_diagnostics_page", Path(__file__).with_name("test_diagnostics_page.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FAKE_PAGE, module.FAKE_MODEL


#: A two-minute recording at 30 frames a second with three points of 60 frames, at 0, 50 and 100 s.
SETUP = """
const point = (time_s, segmentation) => ({ frame: time_s * 30, time_s, frames: 60, found: 1, segmentation,
                                           heading: 0.9, jump_mm: 12, whole_arena: 0 });
const model = fakeModel({
  phase: "extraction", problem: {}, recordings: [{ id: "r1", label: "first", meta: "2 min" }], recording: "r1",
  opened: { id: "r1", facts: { seconds: 120, fps: 30, tethered: false, scale: "mice", found_fraction: 1,
                               crop_size_px: 80, pixel_size_mm: 2, burn_in: false }, legend: {} },
  warnings: [], working: {}, pointers: [],
  timeline: { id: "r1", tethered: false, total: 3, points: [point(0, 0.95), point(50, 0.3), point(100, 0.9)] },
  clip: {}, limits: { seconds: 10, lead: 2, issues: "https://example.invalid" },
});
const el = new Node("div");
el.connected = true;
const page = render({ model, el });
const hit = () => el.byClass("m2-tl-hit")[0];
// the drawing's x of a moment, as laneChart maps it: the chart is 760 units wide, the plot from 150 to 744
const X = (t, t0 = 0, span = 120) => 150 + ((t - t0) / span) * 594;
const press = (x0, x1 = x0) => {
  hit().dispatch("pointerdown", { clientX: x0, pointerId: 1 });
  hit().dispatch("pointermove", { clientX: x1 });
  hit().dispatch("pointerup", { clientX: x1 });
};
const readout = () => el.byClass("m2-tl-readout")[0].textContent;
const buttonText = () => el.byClass("m2-choose")[0].byTag("button")[0].textContent;
"""


def _node(tmp_path, body: str):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    fake_page, fake_model = _stand_ins()
    page = (STATIC / "preview.js").read_text(encoding="utf-8").replace("export default { render };", "")
    script = tmp_path / "check.js"
    script.write_text("\n".join([fake_page, fake_model, (STATIC / "kit.js").read_text(encoding="utf-8"), page,
                                 SETUP, body]), encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_hovering_reads_the_nearest_point_and_a_click_picks_it(tmp_path):
    found = _node(tmp_path, """
      const before = readout();
      // nearer the point at 50 s (its middle at 51 s) than either other, though far from it
      hit().dispatch("pointermove", { clientX: X(35) });
      const hovered = readout();
      const hoverDots = el.byClass("m2-hover-dot").length;
      press(X(40));
      // once the pointer leaves, the readout holds the picked point
      hit().dispatch("pointerleave");
      const picked = { readout: readout(), dots: el.byClass("m2-picked-dot").length, button: buttonText(),
                       hint: el.byClass("m2-choose-hint")[0].textContent };
      el.byClass("m2-choose")[0].byTag("button")[0].dispatch("click");
      console.log(JSON.stringify({ before, hovered, hoverDots, picked, sent: model.sent }));
    """)

    assert found["before"].startswith("Hover over the timeline")
    assert found["hovered"] == ("0:51 · Finding the animal 30% · Telling head from tail 90% · Jumps 12 mm · "
                                "Whole-arena searches 0%")
    assert found["hoverDots"] == 4
    assert found["picked"]["readout"].startswith("Picked: 0:51")
    assert found["picked"]["dots"] == 4
    # the clip starts 2 s before the point's stretch
    assert found["picked"]["button"] == "Preview 10 seconds from 0:48"
    assert found["picked"]["hint"] == "Around the point at 0:50."
    assert {"action": "clip", "time_s": 48} in found["sent"]


def test_a_point_near_the_start_or_end_keeps_the_clip_inside_the_recording(tmp_path):
    found = _node(tmp_path, """
      press(X(0));
      const first = buttonText();
      press(X(119));
      console.log(JSON.stringify({ first, last: buttonText() }));
    """)

    assert found == {"first": "Preview 10 seconds from 0:00", "last": "Preview 10 seconds from 1:38"}


def test_dragging_zooms_to_a_stretch_and_asks_for_more_points(tmp_path):
    found = _node(tmp_path, """
      press(X(30), X(70));
      const zoomed = { tools: el.byClass("m2-tl-zoom")[0].textContent, dots: el.byClass("m2-lane-dot").length };
      const asked = model.sent.find((m) => m.action === "zoom");
      // points read in the stretch arrive and are drawn
      model.set("timeline", { ...model.get("timeline"), total: 4,
                              points: [...model.get("timeline").points, point(60, 0.5)] });
      const more = el.byClass("m2-lane-dot").length;
      // a click while zoomed still picks the nearest point
      press(X(59, 30, 40));
      const button = buttonText();
      el.button("Whole recording")[0].dispatch("click");
      console.log(JSON.stringify({ zoomed, asked, more, button, after: el.byClass("m2-tl-zoom").length,
                                   allDots: el.byClass("m2-lane-dot").length }));
    """)

    assert found["zoomed"]["tools"].startswith("Showing 0:30 to 1:10")
    assert found["asked"]["from_s"] == pytest.approx(30) and found["asked"]["to_s"] == pytest.approx(70)
    # one point in the stretch, a dot in each of the four lanes; then two
    assert found["zoomed"]["dots"] == 4 and found["more"] == 8
    assert found["button"] == "Preview 10 seconds from 0:58"
    assert found["after"] == 0 and found["allDots"] == 16


def test_a_short_drag_zooms_to_the_least_stretch(tmp_path):
    found = _node(tmp_path, """
      press(X(50), X(52));
      press(X(50), X(50) + 3);  // a click, not a drag
      console.log(JSON.stringify(model.sent.filter((m) => m.action === "zoom")));
    """)

    assert len(found) == 1
    assert found[0]["to_s"] - found[0]["from_s"] == pytest.approx(20)


def test_the_clip_and_what_to_do_say_only_what_matters(tmp_path):
    found = _node(tmp_path, """
      model.set("pointers", [{ key: "segmentation", title: "t", text: "x", page: "p", link: "l" }]);
      model.set("clip", { serial: 1, id: "r1", state: "making", start_s: 48 });
      console.log(JSON.stringify({ making: el.byClass("m2-clip-making")[0].textContent,
                                   lead: el.byClass("m2-pointers")[0].byClass("m2-section-lead")[0].textContent }));
    """)

    assert found["making"] == "Extracting 10 seconds"
    assert found["lead"] == "If a clip looks wrong, find what looks wrong below."
