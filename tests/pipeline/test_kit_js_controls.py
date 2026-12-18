"""The page side of shared controls in ``static/kit.js``, run under Node.js.

Setup's recording list (``checklistControl``): "Include all shown" and "Leave
out all shown" act on the recordings the filter shows, every recording when
there is no filter, and the bar says how many are shown. Rows are selected as a
file manager selects files (``pickRows``): click, Ctrl-click, Shift-click and
Ctrl+Shift-click, Ctrl-A and Esc; with rows selected the two buttons act on
those. The Export button
(``exportButton``): drawn only while the step has exports, it asks Python for
them, joins the pieces that come back in order, downloads them as one file under
the name Python gave, and says when there was nothing to export. A message
that ends with a list, written as Python's ``with_list`` writes it, shows its
text and then the list in a box, one item per line (walkthrough note N11).

The tests run ``kit.js`` under Node.js when it is installed and are skipped
when it is not. A small stand-in for the page (``FAKE_PAGE``) gives ``kit.js``
the few parts of the DOM these controls use.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[2] / "moseq2_app" / "notebook" / "static" / "kit.js"

#: Elements with children, text, attributes, listeners and clicks; a link clicked with ``download`` is recorded in
#: ``downloads`` with the Blob behind its address.
FAKE_PAGE = """
class Node {
  constructor(tag) { Object.assign(this, { tag, children: [], attrs: {}, listeners: {}, style: {}, className: "",
                                           disabled: false, text: "", value: "" }); }
  setAttribute(k, v) {
    this.attrs[k] = v;
    if (k === "disabled") this.disabled = true;
    if (k === "value") this.value = v;
  }
  addEventListener(kind, f) { (this.listeners[kind] ||= []).push(f); }
  dispatch(kind) { for (const f of this.listeners[kind] || []) f({ target: this }); }
  click() {
    if (this.disabled) return;
    if (this.tag === "a" && "download" in this.attrs) {
      downloads.push({ name: this.attrs.download, blob: blobs[this.attrs.href] });
    }
    this.dispatch("click");
  }
  append(...nodes) { for (const n of nodes) { n.parent = this; this.children.push(n); } }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((n) => n !== this); }
  get textContent() { return this.tag === "#text" ? this.text : this.children.map((n) => n.textContent).join(""); }
  set textContent(t) {
    if (this.tag === "#text") { this.text = String(t); return; }
    this.children = [];
    if (t !== "") this.append(text(t));
  }
  all(test) { return [...(test(this) ? [this] : []), ...this.children.flatMap((n) => n.all(test))]; }
  button(label) { return this.all((n) => n.tag === "button" && n.textContent === label)[0]; }
  byClass(name) { return this.all((n) => n.className.split(" ").includes(name)); }
}
const text = (t) => { const n = new Node("#text"); n.text = String(t); return n; };
const downloads = [], blobs = {};
globalThis.Node = Node;
globalThis.document = { createElement: (tag) => new Node(tag), createTextNode: text, body: new Node("body") };
globalThis.requestAnimationFrame = () => 0;
globalThis.setTimeout = () => 0;
URL.createObjectURL = (blob) => { const url = `blob:${Object.keys(blobs).length}`; blobs[url] = blob; return url; };
URL.revokeObjectURL = () => {};
"""


def _node(tmp_path, body: str):
    """What ``body``, run after ``kit.js`` and the stand-in page under Node.js, printed as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "check.js"
    script.write_text(FAKE_PAGE + "\n" + KIT.read_text(encoding="utf-8") + "\n" + body, encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_checklist_buttons_act_on_the_recordings_the_filter_shows(tmp_path):
    seen = _node(tmp_path, """
const field = { key: "included", label: "Included", items: ["amphetamine_example_0", "amphetamine_example_1",
  "saline_example_0", "saline_example_1"].map((name) => ({ id: name, label: name, meta: "Kinect v2, 20 s" })) };
const changes = [];
const checklist = checklistControl(field, [], (left) => changes.push(left));
const search = checklist.all((n) => n.tag === "input" && n.attrs.type === "search")[0];
const include = checklist.button("Include all shown"), leave = checklist.button("Leave out all shown");
const bar = () => ({ count: checklist.byClass("m2-count-text")[0].textContent,
                     shown: checklist.byClass("m2-shown-text")[0].textContent,
                     rows: checklist.byClass("m2-check").length, off: checklist.byClass("off").length,
                     include: !include.disabled, leave: !leave.disabled });
const steps = [["opened", bar()]];
search.value = "saline"; search.dispatch("input"); steps.push(["filtered", bar()]);
leave.click(); steps.push(["left out the shown", bar()]);
search.value = ""; search.dispatch("input"); steps.push(["filter cleared", bar()]);
include.click(); steps.push(["included all", bar()]);
leave.click(); steps.push(["left out all", bar()]);
console.log(JSON.stringify({ steps: Object.fromEntries(steps), changes,
                             buttons: checklist.all((n) => n.tag === "button").map((n) => n.textContent) }));
""")

    steps = seen["steps"]
    assert seen["buttons"] == ["Include all shown", "Leave out all shown"], "the one-way 'Include all' is gone"
    assert steps["opened"] == {"count": "4 of 4 included", "shown": "All 4 shown", "rows": 4, "off": 0,
                               "include": False, "leave": True}
    assert steps["filtered"] == {"count": "4 of 4 included", "shown": "2 of 4 shown", "rows": 2, "off": 0,
                                 "include": False, "leave": True}
    assert steps["left out the shown"] == {"count": "2 of 4 included", "shown": "2 of 4 shown", "rows": 2, "off": 2,
                                           "include": True, "leave": False}
    assert steps["filter cleared"] == {"count": "2 of 4 included", "shown": "All 4 shown", "rows": 4, "off": 2,
                                       "include": True, "leave": True}
    assert steps["included all"]["count"] == "4 of 4 included"
    assert steps["left out all"] == {"count": "0 of 4 included", "shown": "All 4 shown", "rows": 4, "off": 4,
                                     "include": True, "leave": False}
    assert [sorted(change) for change in seen["changes"]] == [
        ["saline_example_0", "saline_example_1"], [],
        ["amphetamine_example_0", "amphetamine_example_1", "saline_example_0", "saline_example_1"]]


def test_rows_are_selected_as_a_file_manager_selects_files(tmp_path):
    seen = _node(tmp_path, """
const order = ["a", "b", "c", "d", "e", "f"];
const ids = (sel) => [...sel.ids].sort();
let sel = noSelection();
const out = {};
sel = pickRows(sel, "b", order); out.click = ids(sel);
sel = pickRows(sel, "e", order, { shift: true }); out.shift = ids(sel);
sel = pickRows(sel, "c", order, { ctrl: true }); out.ctrlOff = ids(sel);
sel = pickRows(sel, "a", order); out.clickAgain = ids(sel);
sel = pickRows(sel, "b", order, { shift: true }); out.range = ids(sel);
sel = pickRows(sel, "d", order, { ctrl: true }); out.ctrlOn = ids(sel);
sel = pickRows(sel, "f", order, { ctrl: true, shift: true }); out.ctrlShift = ids(sel);
out.sortedRange = ids(pickRows({ ids: new Set(), anchor: "a" }, "c", ["c", "f", "a"], { shift: true }));
out.ctrlA = ids(keyRows(sel, ["a", "b"], { ctrlKey: true, key: "a" }));
out.esc = ids(keyRows(sel, order, { key: "Escape" }));
out.other = keyRows(sel, order, { key: "x" });
out.hidden = ids(shownRows({ ids: new Set(["a", "e"]), anchor: "e" }, ["a", "b"]));

const field = { key: "picked", label: "Included", items: order.map((id) => ({ id, label: `rec_${id}` })) };
const changes = [];
const checklist = checklistControl(field, [], (left) => changes.push(left));
const rowOf = (id) => checklist.all((n) => n.attrs["data-id"] === id)[0];
const click = (id, mods = {}) => { for (const f of rowOf(id).listeners.click) f({ target: rowOf(id), ...mods }); };
click("b"); click("d", { shiftKey: true });
out.rowsSelected = checklist.byClass("selected").map((n) => n.attrs["data-id"]);
out.selectedText = checklist.byClass("m2-selected-text")[0].textContent;
out.buttons = checklist.all((n) => n.tag === "button").map((n) => n.textContent);
checklist.button("Leave out selected").click();
out.leftOut = changes.map((c) => [...c].sort());
const list = checklist.byClass("m2-checklist")[0];
for (const f of list.listeners.keydown) f({ key: "Escape", preventDefault() {} });
out.afterEsc = checklist.all((n) => n.tag === "button").map((n) => n.textContent);
console.log(JSON.stringify(out));
""")

    assert seen["click"] == ["b"]
    assert seen["shift"] == ["b", "c", "d", "e"], "Shift-click selects from the last row clicked"
    assert seen["ctrlOff"] == ["b", "d", "e"], "Ctrl-click takes a selected row out"
    assert seen["clickAgain"] == ["a"], "a plain click selects that row alone"
    assert seen["range"] == ["a", "b"]
    assert seen["ctrlOn"] == ["a", "b", "d"], "Ctrl-click adds a row"
    assert seen["ctrlShift"] == ["a", "b", "d", "e", "f"], "Ctrl+Shift-click adds the range from the last Ctrl-click"
    assert seen["sortedRange"] == ["a", "c", "f"], "a range runs in the order the rows are shown"
    assert seen["ctrlA"] == ["a", "b"] and seen["esc"] == [] and seen["other"] is None
    assert seen["hidden"] == ["a"], "a row the filter hides leaves the selection"
    assert seen["rowsSelected"] == ["b", "c", "d"]
    assert seen["selectedText"] == "3 selected"
    assert seen["buttons"] == ["Include selected", "Leave out selected"]
    assert seen["leftOut"] == [["b", "c", "d"]], "the button acts on the selected rows only"
    assert seen["afterEsc"] == ["Include all shown", "Leave out all shown"], "with none selected, on every row shown"


def test_the_export_button_downloads_the_pieces_joined_in_order(tmp_path):
    seen = _node(tmp_path, """
(async () => {
  const traits = { exportable: false };
  const handlers = [], sent = [];
  const model = { get: (k) => traits[k], send: (msg) => sent.push(msg),
                  on: (name, f) => { if (name === "msg:custom") handlers.push(f); },
                  off: (name, f) => { const i = handlers.indexOf(f); if (i >= 0) handlers.splice(i, 1); } };
  const reply = (msg, bytes) => [...handlers].forEach((f) => f(msg, bytes ? [new Uint8Array(bytes)] : []));
  const label = (wrap) => {
    const button = wrap.byClass("m2-export")[0];
    const note = wrap.byClass("m2-export-note")[0];
    return { button: button.textContent, enabled: !button.disabled, note: note.textContent };
  };
  const out = { hidden: exportButton(model) };

  traits.exportable = true;
  const wrap = exportButton(model);
  out.shown = label(wrap);
  wrap.byClass("m2-export")[0].click();
  out.asked = sent.map(({ action }) => action);
  out.busy = label(wrap);
  const redrawn = exportButton(model);  // the GUI repaints while the export is on its way
  out.redrawn = label(redrawn);
  const id = sent[0].id;
  reply({ export: "another", name: "x.zip", part: 0, parts: 1 }, [9]);
  reply({ export: id, name: "demo-train-pca.zip", part: 1, parts: 2 }, [4, 5]);
  out.halfway = { downloads: downloads.length, button: label(redrawn).button };
  reply({ export: id, name: "demo-train-pca.zip", part: 0, parts: 2 }, [1, 2, 3]);
  out.downloads = await Promise.all(downloads.map(async ({ name, blob }) =>
    ({ name, type: blob.type, bytes: [...new Uint8Array(await blob.arrayBuffer())] })));
  out.done = label(redrawn);
  out.listening = handlers.length;

  redrawn.byClass("m2-export")[0].click();
  reply({ export: sent[1].id, missing: true });
  out.missing = label(redrawn);
  redrawn.byClass("m2-export")[0].click();
  reply({ export: sent[2].id, failed: true });
  out.failed = label(redrawn);
  out.listeningAtEnd = handlers.length;
  console.log(JSON.stringify(out));
})();
""")

    assert seen["hidden"] is None, "no Export button while the step has nothing exported"
    assert seen["shown"] == {"button": "Export", "enabled": True, "note": ""}
    assert seen["asked"] == ["export"]
    busy = {"button": "Preparing the export…", "enabled": False, "note": ""}
    assert seen["busy"] == busy
    assert seen["redrawn"] == busy, "a repaint while the export is on its way keeps saying so"
    assert seen["halfway"] == {"downloads": 0, "button": "Preparing the export…"}, "nothing until the last piece"
    assert seen["downloads"] == [{"name": "demo-train-pca.zip", "type": "application/zip", "bytes": [1, 2, 3, 4, 5]}]
    assert seen["done"] == {"button": "Export", "enabled": True, "note": ""}
    assert seen["missing"] == {"button": "Export", "enabled": True, "note": "Nothing to export yet."}
    assert seen["failed"] == {"button": "Export", "enabled": True, "note": ""}, "the problem panel says why"
    assert seen["listening"] == seen["listeningAtEnd"] == 0, "each press stops listening once answered"


def test_a_message_shows_its_text_then_its_list_in_a_box(tmp_path):
    seen = _node(tmp_path, r"""
const parts = (n) => ({ cls: n.className, text: n.byClass("m2-message")[0].children[0].textContent,
  list: n.byClass("m2-detail-list").map((box) => box.children.map((c) => [c.className, c.textContent])) });
console.log(JSON.stringify({
  inSentence: [inSentence(["a"]), inSentence(["a", "b"]), inSentence(["a", "b", "c"], "the {n} sessions listed below")],
  withList: [withList("Left out: a and b.", ["a", "b"]), withList("Left out: the 3 listed below.", ["a", "b", "c"])],
  one: parts(noteChip("Out of date: the 3 recordings listed below were extracted again.\n  a\n  b\n  c", true)),
  several: parts(noteChip("Out of date: x.\n  First list:\n    a\n    b\n    c\n  Second list:\n    d\n    e\n    f")),
  none: parts(noteChip("Up to date.")),
}));
""")

    assert seen["inSentence"] == ["a", "a and b", "the 3 sessions listed below"]
    assert seen["withList"] == ["Left out: a and b.", "Left out: the 3 listed below.\n  a\n  b\n  c"]
    assert seen["one"] == {"cls": "m2-note warn",
                           "text": "Out of date: the 3 recordings listed below were extracted again.",
                           "list": [[["", "a"], ["", "b"], ["", "c"]]]}
    under = "m2-list-under"
    assert seen["several"] == {"cls": "m2-note", "text": "Out of date: x.",
                               "list": [[["", "First list:"], [under, "a"], [under, "b"], [under, "c"],
                                         ["", "Second list:"], [under, "d"], [under, "e"], [under, "f"]]]}
    assert seen["none"] == {"cls": "m2-note", "text": "Up to date.", "list": []}
