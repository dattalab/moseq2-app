"""The page side of Extraction diagnostics (``static/diagnostics.js``) and its switch (``sidedControl`` in
``static/kit.js``), run under Node.js.

The timeline draws a picked recording's measure at every frame. A 20-minute
recording at 30 fps is 36,000 frames, more than the chart has pixel columns, so
each column holds its frames' lowest and highest value: one odd frame still
shows at any zoom. Dragging marks a stretch of at most 30 seconds, clicking the
10 seconds around a moment; the strip of the whole recording under it moves and
stretches the window it shows. A picked recording keeps its colour while it
stays picked. The page asks Python for what it lacks (a series, the clips of a
stretch) and draws what comes back.

The tests run the page's own files under Node.js when it is installed and are
skipped when it is not. A small stand-in for the page (``FAKE_PAGE``) gives them
the few parts of the DOM they use, and a stand-in model (``FAKE_MODEL``) the
widget's traits and messages.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "moseq2_app" / "notebook" / "static"

#: Elements with children, text, attributes, listeners and a size; SVG elements alike.
FAKE_PAGE = """
class Node {
  constructor(tag) {
    Object.assign(this, { tag, children: [], attrs: {}, listeners: {}, style: {}, className: "", dataset: {},
                          disabled: false, text: "", value: "", checked: false, hidden: false, parent: null });
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === "class") this.className = String(v);
    if (k === "disabled") this.disabled = true;
    if (k === "value") this.value = String(v);
    if (k === "checked") this.checked = true;
  }
  getAttribute(k) { return this.attrs[k]; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(kind, f) { (this.listeners[kind] ||= []).push(f); }
  dispatch(kind, event = {}) { for (const f of this.listeners[kind] || []) f({ target: this, ...event }); }
  // as the DOM does, anything that isn't a node (an array, null) is appended as its text
  append(...nodes) {
    for (let n of nodes) {
      if (!(n instanceof Node)) n = text(String(n));
      if (n.parent) n.parent.children = n.parent.children.filter((c) => c !== n);
      n.parent = this;
      this.children.push(n);
    }
  }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parent = null;
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((n) => n !== this);
    this.parent = null;
  }
  get isConnected() { let n = this; while (n.parent) n = n.parent; return !!n.connected; }
  get textContent() { return this.tag === "#text" ? this.text : this.children.map((n) => n.textContent).join(""); }
  set textContent(t) {
    if (this.tag === "#text") { this.text = String(t); return; }
    this.children = [];
    if (t !== "") this.append(text(t));
  }
  getBoundingClientRect() {
    const box = (this.attrs.viewBox || "0 0 760 250").split(" ").map(Number);
    return { left: 0, top: 0, width: box[2], height: box[3] };
  }
  setPointerCapture() {}
  scrollIntoView() {}
  getContext() { return null; }  // a canvas that can't measure text, so names' widths are estimated
  play() { return Promise.resolve(); }
  pause() {}
  all(test) { return [...(test(this) ? [this] : []), ...this.children.flatMap((n) => n.all(test))]; }
  querySelector(css) { return this.byClass(css.slice(1))[0] || null; }
  byClass(name) { return this.all((n) => String(n.className).split(" ").includes(name)); }
  byTag(tag) { return this.all((n) => n.tag === tag); }
  button(label) { return this.all((n) => n.tag === "button" && n.textContent === label); }
}
const text = (t) => { const n = new Node("#text"); n.text = String(t); return n; };
globalThis.Node = Node;
globalThis.document = { createElement: (tag) => new Node(tag), createElementNS: (_, tag) => new Node(tag),
                        createTextNode: text, body: new Node("body") };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.setTimeout = () => 0;
// a page's repeating timers are kept, not run: a test runs them by hand (``intervals``)
const intervals = [];
globalThis.setInterval = (f) => intervals.push(f);
globalThis.clearInterval = () => {};
const urls = [];
URL.createObjectURL = (blob) => { urls.push(blob); return `blob:${urls.length}`; };
URL.revokeObjectURL = () => {};
"""

#: The widget's model: traits, a change event per trait set, and the messages the page sends.
FAKE_MODEL = """
function fakeModel(traits) {
  const listeners = {}, sent = [];
  const fire = (kind, ...args) => { for (const f of listeners[kind] || []) f(...args); };
  return {
    sent,
    get: (k) => traits[k],
    set: (k, v) => { traits[k] = v; fire(`change:${k}`); },
    save_changes: () => {},
    send: (msg) => sent.push(msg),
    on: (kind, f) => { (listeners[kind] ||= []).push(f); },
    off: (kind, f) => { listeners[kind] = (listeners[kind] || []).filter((g) => g !== f); },
    receive: (msg, buffers) => fire("msg:custom", msg, buffers),
  };
}
"""


def _node(tmp_path, body: str):
    """What ``body``, run after the stand-ins, ``kit.js`` and ``diagnostics.js`` under Node.js, printed as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    page = (STATIC / "diagnostics.js").read_text(encoding="utf-8").replace("export default { render };", "")
    script = tmp_path / "check.js"
    script.write_text("\n".join([FAKE_PAGE, FAKE_MODEL, (STATIC / "kit.js").read_text(encoding="utf-8"), page, body]),
                      encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_times_and_values_read_as_a_person_reads_them(tmp_path):
    found = _node(tmp_path, """
      console.log(JSON.stringify({
        clock: [clockText(65), clockText(3725), clockText(5.34, true), clockText(0)],
        values: [valueText(1812.99), valueText(68.27), valueText(2.345), valueText(NaN), valueText(null)],
        ticks: niceTicks(0, 10, 5),
        odd: niceTicks(1422.6, 2238.4, 5),
        labels: [tickTexts([0, 20, 40, 60]), tickTexts([0, 0.5, 1, 1.5]), tickTexts([0.02, 0.04]), tickTexts([5])],
        times: timeTicks(0, 1200),
        short: timeTicks(5, 15),
      }));
    """)

    assert found["clock"] == ["1:05", "1:02:05", "0:05.3", "0:00"]
    assert found["values"] == ["1813", "68.3", "2.35", "no value", "no value"]
    assert found["ticks"] == [0, 2, 4, 6, 8, 10]
    assert found["odd"] == [1600, 1800, 2000, 2200]
    assert found["labels"] == [["0", "20", "40", "60"], ["0.0", "0.5", "1.0", "1.5"], ["0.02", "0.04"], ["5.00"]]
    assert found["times"] == {"ticks": [0, 300, 600, 900, 1200], "step": 300}
    assert found["short"] == {"ticks": [6, 8, 10, 12, 14], "step": 2}


def test_a_long_recording_keeps_every_odd_frame_at_any_zoom(tmp_path):
    """20 minutes at 30 fps on 686 columns: each column its frames' lowest and highest, so a single frame's spike
    still shows; a stretch of frames with no value breaks the line; zoomed in to 10 seconds, every frame is a
    point of its own."""
    found = _node(tmp_path, """
      const values = new Float32Array(36000).fill(1);
      values[18000] = 999;
      for (let i = 30000; i < 30300; i++) values[i] = NaN;
      const whole = traceShape(values, 30, 0, 1200, 686);
      const zoomed = traceShape(values, 30, 595, 605, 686);
      const points = whole.flat();
      console.log(JSON.stringify({
        runs: whole.length,
        most: Math.max(...points.map((p) => p[1])),
        spikeAt: points.find((p) => p[1] === 999)[0],
        within: points.every((p) => p[0] >= 0 && p[0] <= 686),
        pointsPerColumn: points.length / 686,
        zoomedPoints: zoomed.flat().length,
        zoomedSpike: zoomed.flat().find((p) => p[1] === 999)[0],
        range: valueRange([whole], [0.5, 1.5]),
        none: valueRange([], null),
      }));
    """)

    assert found["runs"] == 2
    assert found["most"] == 999
    assert found["spikeAt"] == pytest.approx(343, abs=1)  # the middle of 1200 s on 686 columns
    assert found["within"] and found["pointsPerColumn"] <= 2
    assert found["zoomedPoints"] == 301 and found["zoomedSpike"] == pytest.approx(343, abs=0.1)
    assert found["range"] == pytest.approx([0.5 - 998.5 / 20, 999 + 998.5 / 20])
    assert found["none"] == [0, 1]


def test_stretches_and_windows_stay_inside_the_recording(tmp_path):
    found = _node(tmp_path, """
      console.log(JSON.stringify({
        drag: [dragStretch(10, 50, 30, 100), dragStretch(50, 10, 30, 100), dragStretch(5, 2, 30, 100),
               dragStretch(90, 130, 30, 100)],
        click: [clickStretch(1, 10, 100), clickStretch(99, 10, 100), clickStretch(50, 10, 100), clickStretch(5, 10, 6)],
        window: [movedWindow([10, 20], "move", 85, 100, 2), movedWindow([10, 20], "move", -30, 100, 2),
                 movedWindow([10, 20], "start", 15, 100, 2), movedWindow([10, 20], "end", -15, 100, 2)],
        slots: [pickSlots({}, ["a", "b"], 4), pickSlots({ a: 0, b: 1 }, ["b", "c"], 4),
                pickSlots({ a: 0, b: 1, c: 2 }, ["c", "a", "d"], 4)],
      }));
    """)

    assert found["drag"] == [[10, 40], [20, 50], [2, 5], [90, 100]]
    assert found["click"] == [[0, 10], [90, 100], [45, 55], [0, 6]]
    assert found["window"] == [[90, 100], [0, 10], [18, 20], [10, 12]]
    assert found["slots"] == [{"a": 0, "b": 1}, {"b": 1, "c": 0}, {"c": 2, "a": 0, "d": 1}]


def test_the_switch_names_both_sides(tmp_path):
    """The switch between keeping a recording and leaving it out: both sides named, the chosen one strongest."""
    found = _node(tmp_path, """
      const changed = [];
      const off = sidedControl({ label: "Leave a out", off_label: "Keep recording", on_label: "Leave out" }, false,
                               (v) => changed.push(v));
      const on = control({ type: "sided", label: "x", off_label: "Keep recording", on_label: "Leave out" }, true,
                         () => {});
      const box = off.byTag("input")[0];
      box.checked = true;
      box.dispatch("change");
      console.log(JSON.stringify({ text: off.textContent, offClass: off.className, onClass: on.className,
                                   label: box.attrs["aria-label"], role: box.attrs.role, changed }));
    """)

    assert found["text"] == "Keep recordingLeave out"
    assert found["offClass"] == "m2-sided" and found["onClass"] == "m2-sided on"
    assert found["label"] == "Leave a out" and found["role"] == "switch"
    assert found["changed"] == [True]


def test_the_dashboard_follows_recordings_and_asks_for_what_it_lacks(tmp_path):
    """Opened on a flagged recording followed, the page asks for its series and draws it; a click on the timeline
    marks the 10 seconds around it and asks for that stretch's clips, which play once their pieces have come;
    following another recording asks for its series and clip; the switch is a change to save; a third recording is
    refused while two are followed at most."""
    found = _node(tmp_path, """
      const MEASURES = [{ key: "area_mm", label: "Mouse area", unit: "mm²" },
                        { key: "height_ave_mm", label: "Mouse height", unit: "mm" }];
      const recordings = [
        { id: "r1", label: "first", reasons: ["Looks taller than in the other recordings"], movie: true,
          values: { area_mm: 1800, height_ave_mm: 40 } },
        { id: "r2", label: "second", reasons: [], movie: true, values: { area_mm: 1700, height_ave_mm: 28 } },
        { id: "r3", label: "third", reasons: [], movie: false, values: { area_mm: 1750, height_ave_mm: 29 } },
      ];
      const model = fakeModel({
        phase: "extraction", problem: {}, exportable: true, recordings, left_out: [], saved_at: "",
        measures: MEASURES,
        frame_measures: MEASURES,
        picked: ["r1"], measure: "height_ave_mm", span: [],
        limits: { picked: 2, longest: 30, clicked: 10, shown: 20 },
      });
      const el = new Node("div");
      el.connected = true;
      render({ model, el });
      const out = {};
      out.opened = el.textContent;
      out.askedFirst = model.sent.slice();

      const series = new Float32Array(600).map((_, i) => 30 + (i % 7));
      model.receive({ series: "r1", measure: "height_ave_mm", fps: 30, frames: 600, band: [25, 35] },
                    [new DataView(series.buffer)]);
      out.traces = el.byClass("m2-tl-trace").length;
      out.band = el.byClass("m2-tl-band").length;
      out.window = el.byClass("m2-tl-window-text")[0].textContent;

      const hit = el.byClass("m2-tl-hit")[0];
      const x = 60 + (10 / 20) * (760 - 60 - 14);  // 10 s into a 20 s recording
      hit.dispatch("pointerdown", { clientX: x, pointerId: 1 });
      hit.dispatch("pointerup", { clientX: x, pointerId: 1 });
      out.span = model.get("span");
      out.askedClips = model.sent[model.sent.length - 1];
      out.making = el.textContent.includes("Making the clip…");
      out.heading = el.byClass("m2-clips")[0].children[0].textContent;

      model.receive({ clip: "r1", start: 5, end: 15, part: 0, parts: 2 }, [new DataView(new ArrayBuffer(4))]);
      out.videosAfterOnePiece = el.byTag("video").length;
      model.receive({ clip: "r1", start: 5, end: 15, part: 1, parts: 2 }, [new DataView(new ArrayBuffer(4))]);
      out.videos = el.byTag("video").length;
      out.blobParts = urls.length;

      const follow = el.all((n) => n.tag === "select" && n.attrs["aria-label"] === "Follow another recording")[0];
      follow.value = "r2";
      follow.dispatch("change");
      out.picked = model.get("picked");
      out.askedSecond = model.sent.slice(-2);
      out.chips = el.byClass("m2-pick").map((n) => n.textContent);

      const again = el.all((n) => n.tag === "select" && n.attrs["aria-label"] === "Follow another recording")[0];
      again.value = "r3";
      again.dispatch("change");
      out.capped = model.get("picked");
      out.capNote = el.textContent.includes("You can follow up to 2 recordings at once.");

      const card = el.byClass("m2-card")[0];
      out.cardButtons = card.byTag("button").map((n) => n.textContent);
      const box = card.byTag("input")[0];
      box.checked = true;
      box.dispatch("change");
      out.footer = el.byClass("m2-footer")[0].textContent;

      el.byClass("m2-pick-remove")[0].dispatch("click");
      out.afterRemove = model.get("picked");
      console.log(JSON.stringify(out));
    """)

    assert "Where to start looking" in found["opened"]
    assert ("It's worth looking over a handful of extractions. This one had the most extreme values of the 3, so "
            "it's a good place to start; most turn out fine.") in found["opened"]
    assert "Looks taller than in the other recordings" in found["opened"]
    assert "Keep recordingLeave out" in found["opened"] and "Show extraction" in found["opened"]
    assert "How every recording compares" in found["opened"] and "Export" in found["opened"]
    assert "Frame by frame" in found["opened"] and "Reading the measures…" in found["opened"]
    assert found["askedFirst"] == [{"action": "series", "id": "r1", "measure": "height_ave_mm"}]
    assert found["traces"] == 1 and found["band"] == 1
    assert found["window"] == "Showing the whole 0:20"
    assert found["span"] == [5, 15]
    assert found["askedClips"] == {"action": "clips", "start": 5, "end": 15, "ids": ["r1"]}
    assert found["making"] and found["heading"] == "Watch 0:05.0 to 0:15.0"
    assert found["videosAfterOnePiece"] == 0 and found["videos"] == 1 and found["blobParts"] == 1
    assert found["picked"] == ["r1", "r2"]
    assert found["askedSecond"] == [{"action": "series", "id": "r2", "measure": "height_ave_mm"},
                                    {"action": "clips", "start": 5, "end": 15, "ids": ["r2"]}]
    assert found["chips"] == ["firstworth a look×", "second×"]
    assert found["capped"] == ["r1", "r2"] and found["capNote"]
    assert found["cardButtons"] == ["Hide extraction"]
    assert "Left out: first" in found["footer"]
    assert found["afterRemove"] == ["r2"]


def test_hovering_a_dot_shows_its_value_and_unit_not_markup(tmp_path):
    """The tooltip of a dot reads the recording's name, what a click does, and its value with its unit, and "worth
    a look" for a flagged one; nothing in it is an element turned to text ("[object …]") or a "null"."""
    found = _node(tmp_path, """
      const MEASURES = [{ key: "area_mm", label: "Mouse area", unit: "mm²" }];
      const recordings = [
        { id: "r1", label: "first", reasons: ["Looks bigger than in the other recordings"], movie: false,
          values: { area_mm: 1800 } },
        { id: "r2", label: "second", reasons: [], movie: false, values: { area_mm: 1000 } },
      ];
      const model = fakeModel({
        phase: "extraction", problem: {}, exportable: false, recordings, left_out: [], saved_at: "",
        measures: MEASURES, frame_measures: MEASURES, picked: [], measure: "area_mm", span: [],
        limits: { picked: 2, longest: 30, clicked: 10, shown: 20 },
      });
      const el = new Node("div");
      el.connected = true;
      render({ model, el });
      const strip = el.byTag("svg").find((s) => s.byClass("m2-hit").length);
      const hit = strip.byClass("m2-hit")[0];
      const dots = strip.byClass("m2-dot-flag").concat(strip.byClass("m2-dot"));
      const tips = [];
      for (const dot of dots) {
        hit.dispatch("pointermove", { clientX: Number(dot.attrs.cx), clientY: 0 });
        tips.push(el.byClass("m2-tip")[0].textContent);
      }
      console.log(JSON.stringify({ tips }));
    """)

    assert len(found["tips"]) == 2
    flagged, other = found["tips"]
    assert "first" in flagged and "worth a look" in flagged and "mm²" in flagged
    assert "second" in other and "mm²" in other and "worth a look" not in other
    for tip in found["tips"]:
        assert "[object" not in tip and "null" not in tip, tip
