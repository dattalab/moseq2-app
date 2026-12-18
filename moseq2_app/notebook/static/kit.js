// Shared controls for every step's GUI. Each takes a setting's declaration (sent from
// Python) and its current value, and calls onChange with the new value. A step's own
// module (setup.js and the like) is appended after this file and exports `render`.

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === undefined || c === null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

// A link to a help page. The pages don't exist yet, so the link has no target.
function docLink(title, lead = "") {
  return h("span", {}, lead, h("a", { class: "m2-doc", title: "Help page, to be written" }, title));
}

// A settings row: label and help on the left, the control on the right, with the field's
// note (`note`, a warning when `note_warn`) under it.
function row(field, control) {
  return h("div", { class: "m2-row" },
    h("div", {},
      h("div", { class: "m2-row-label" }, field.label),
      field.help ? h("div", { class: "m2-row-help" }, field.help) : null,
      field.link ? h("div", { class: "m2-row-help" }, docLink(field.link)) : null),
    h("div", {}, control, field.note ? h("div", {}, noteChip(field.note, field.note_warn)) : null));
}

// One choice from a list: a dropdown, with an optional hint underneath. The browser holds an option's
// value as text, so a pick is handed on as its choice's own value (2 hours is 2, not "2"), and the
// option shown is the one whose value reads the same as the current one.
function choiceControl(field, value, onChange) {
  const isCurrent = (c) => String(c.value) === String(value);
  const select = h("select", { class: "m2-select", "aria-label": field.label,
    onchange: (e) => onChange(field.choices[e.target.selectedIndex].value) },
    field.choices.map((c) => h("option", { value: c.value, selected: isCurrent(c) }, c.label)));
  const chosen = field.choices.find(isCurrent);
  const warn = chosen && chosen.warning;
  const hint = warn || field.hint;
  return h("div", {}, select, hint ? h("div", {}, noteChip(hint, warn)) : null);
}

// ---- Selecting rows of a list as a file manager selects files

// A list's selection: `ids`, the rows selected, and `anchor`, the row a Shift-click's range starts from.
function noSelection() {
  return { ids: new Set(), anchor: null };
}

// The selection after a click on row `id`, the rows shown in `order` (as the list shows them, sorted and
// filtered). A click selects that row alone; Ctrl-click (Cmd-click on a Mac) adds it or takes it out;
// Shift-click selects every row shown from the last row clicked to this one; Ctrl+Shift-click adds that range.
function pickRows(sel, id, order, { ctrl = false, shift = false } = {}) {
  const from = order.indexOf(sel.anchor), to = order.indexOf(id);
  if (shift && from >= 0 && to >= 0) {
    const range = order.slice(Math.min(from, to), Math.max(from, to) + 1);
    return { ids: new Set(ctrl ? [...sel.ids, ...range] : range), anchor: sel.anchor };
  }
  if (ctrl) {
    const ids = new Set(sel.ids);
    if (ids.has(id)) ids.delete(id); else ids.add(id);
    return { ids, anchor: id };
  }
  return { ids: new Set([id]), anchor: id };
}

// `pickRows` for a click event.
function clickRows(sel, id, order, event) {
  return pickRows(sel, id, order, { ctrl: event.ctrlKey || event.metaKey, shift: event.shiftKey });
}

// The selection after a key pressed in the list: Ctrl-A (Cmd-A) selects every row shown, Esc clears it; null
// for any other key, which the list leaves to the page.
function keyRows(sel, order, event) {
  if ((event.ctrlKey || event.metaKey) && String(event.key).toLowerCase() === "a") {
    return { ids: new Set(order), anchor: sel.anchor };
  }
  if (event.key === "Escape") return noSelection();
  return null;
}

// The selection kept to the rows shown: a filter that hides a selected row takes it out of the selection, so
// the bar's actions never reach a row the person can't see.
function shownRows(sel, order) {
  const shown = new Set(order);
  return { ids: new Set([...sel.ids].filter((id) => shown.has(id))), anchor: shown.has(sel.anchor) ? sel.anchor : null };
}

// What a list's bar says about its selection (Claude's draft, for John): how many are selected, or how to select.
function selectionText(n) {
  if (n) return `${n} selected`;
  const mac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || "");
  return `Click to select a row; ${mac ? "⌘" : "Ctrl"}-click or Shift-click to select several`;
}

// Items to include or leave out: a filterable checklist, ticked means included.
// `value` is the list of item ids left out. Each row's checkbox includes or leaves out that row; clicking the
// rest of a row selects it (`pickRows`), and the bar's two buttons include or leave out the selected rows, or
// every row the filter shows when none is selected.
const UI = {};  // per-control view state (filter text, scroll, selection) that survives a repaint

function checklistControl(field, value, onChange) {
  const off = new Set(value);
  const items = field.items;
  const wrap = h("div", {});
  const ui = UI[field.key] || (UI[field.key] = { filter: "", scroll: 0, sel: noSelection(), focused: false });
  const visible = () => items.filter((it) => it.label.toLowerCase().includes(ui.filter));
  const order = () => visible().map((it) => it.id);
  const selected = () => shownRows(ui.sel, order()).ids;
  // what the buttons act on: the selected rows, or every row shown when none is selected
  const targets = () => { const sel = selected(); return sel.size ? visible().filter((it) => sel.has(it.id)) : visible(); };

  const countText = h("span", { class: "m2-count-text" });
  const meterFill = h("span", {});
  const count = h("div", { class: "m2-count" }, countText, h("div", { class: "m2-meter" }, meterFill));
  const shownText = h("span", { class: "m2-shown-text", "aria-live": "polite" });
  const selectedText = h("span", { class: "m2-selected-text", "aria-live": "polite" });
  const select = (sel) => { ui.sel = sel; paint(); };
  const list = h("div", { class: "m2-checklist", role: "listbox", "aria-multiselectable": "true",
    "aria-label": field.label, tabindex: "0",
    onscroll: (e) => { ui.scroll = e.target.scrollTop; },
    onfocus: () => { ui.focused = true; }, onblur: () => { ui.focused = false; },
    onkeydown: (e) => {
      const sel = keyRows(ui.sel, order(), e);
      if (sel) { e.preventDefault(); select(sel); }
    } });
  const setTargets = (included) => {
    for (const it of targets()) if (included) off.delete(it.id); else off.add(it.id);
    paint();
    onChange([...off]);
  };
  const includeButton = h("button", { class: "m2-button quiet", type: "button", onclick: () => setTargets(true) });
  const leaveButton = h("button", { class: "m2-button quiet", type: "button", onclick: () => setTargets(false) });

  function paint() {
    const shownItems = visible();
    const sel = selected();
    countText.textContent = `${items.length - off.size} of ${items.length} included`;
    meterFill.style.width = `${100 * (items.length - off.size) / items.length}%`;
    shownText.textContent = shownItems.length === items.length
      ? `All ${items.length} shown` : `${shownItems.length} of ${items.length} shown`;
    selectedText.textContent = selectionText(sel.size);
    includeButton.textContent = sel.size ? "Include selected" : "Include all shown";
    leaveButton.textContent = sel.size ? "Leave out selected" : "Leave out all shown";
    includeButton.disabled = !targets().some((it) => off.has(it.id));
    leaveButton.disabled = !targets().some((it) => !off.has(it.id));
    list.replaceChildren(...shownItems
      .map((it) => {
        const included = !off.has(it.id);
        const box = h("input", { class: "m2-box", type: "checkbox", checked: included,
          "aria-label": `Include ${it.label}`,
          onchange: (e) => {
            if (e.target.checked) off.delete(it.id); else off.add(it.id);
            onChange([...off]);
          } });
        const classes = ["m2-check", included ? "" : "off", sel.has(it.id) ? "selected" : ""].filter(Boolean);
        return h("div", { class: classes.join(" "), role: "option", "aria-selected": sel.has(it.id) ? "true" : "false",
          "data-id": it.id,
          onclick: (e) => { if (e.target !== box) select(clickRows(ui.sel, it.id, order(), e)); } },
          box,
          h("span", { class: "m2-check-name" }, it.label),
          included ? h("span", {}) : h("span", { class: "m2-tag" }, "left out"),
          h("span", { class: "m2-check-meta" }, it.meta || ""));
      }));
  }

  const search = h("input", { class: "m2-input", type: "search", placeholder: "Filter by name",
    value: ui.filter, "aria-label": `Filter ${field.label.toLowerCase()}`,
    oninput: (e) => { ui.filter = e.target.value.toLowerCase(); paint(); } });

  paint();
  wrap.append(h("div", { class: "m2-checklist-bar" }, count, search, shownText, includeButton, leaveButton),
    h("div", { class: "m2-selection-line" }, selectedText), list);
  requestAnimationFrame(() => {
    list.scrollTop = ui.scroll;
    if (ui.focused && list.focus) list.focus();
  });
  return wrap;
}

// A few choices side by side, one of them on.
function segmentedControl(field, value, onChange) {
  return h("div", { class: "m2-segmented", role: "radiogroup", "aria-label": field.label },
    field.choices.map((c) => h("button", { type: "button", role: "radio",
      class: c.value === value ? "m2-segment on" : "m2-segment", "aria-checked": c.value === value ? "true" : "false",
      onclick: () => onChange(c.value) }, c.label)));
}

// A number, with its unit, and a slider when the field asks for one.
function numberControl(field, value, onChange) {
  const set = (v) => {
    const n = Math.min(field.max ?? Infinity, Math.max(field.min ?? -Infinity, Number(v)));
    if (!Number.isNaN(n)) onChange(n);
  };
  const box = h("input", { class: "m2-input m2-number", type: "number", value, min: field.min, max: field.max,
    step: field.step || 1, "aria-label": field.label, onchange: (e) => set(e.target.value) });
  const slider = field.slider ? h("input", { class: "m2-slider", type: "range", value, min: field.min, max: field.max,
    step: field.step || 1, "aria-label": field.label, onchange: (e) => set(e.target.value) }) : null;
  return h("div", {},
    h("div", { class: "m2-number-row" }, slider, box, field.unit ? h("span", { class: "m2-unit" }, field.unit) : null),
    field.hint ? h("div", {}, noteChip(field.hint)) : null);
}

// Free text, saved when the person leaves the box.
function textControl(field, value, onChange) {
  return h("input", { class: "m2-input m2-text", type: "text", value: value ?? "", placeholder: field.placeholder || "",
    "aria-label": field.label, onchange: (e) => onChange(e.target.value.trim()) });
}

// On or off.
function toggleControl(field, value, onChange) {
  return h("label", { class: "m2-toggle" },
    h("input", { type: "checkbox", role: "switch", checked: !!value, "aria-label": field.label,
      onchange: (e) => onChange(e.target.checked) }),
    h("span", { class: "m2-toggle-track", "aria-hidden": "true" }),
    h("span", {}, value ? (field.on_label || "On") : (field.off_label || "Off")));
}

// One of two things, both named, one on each side of a switch: the switch is on when the right-hand one
// (`on_label`) is chosen, and the side chosen reads strongest.
function sidedControl(field, value, onChange) {
  return h("label", { class: value ? "m2-sided on" : "m2-sided" },
    h("span", { class: "m2-sided-off" }, field.off_label || "Off"),
    h("input", { type: "checkbox", role: "switch", checked: !!value, "aria-label": field.label,
      onchange: (e) => onChange(e.target.checked) }),
    h("span", { class: "m2-toggle-track", "aria-hidden": "true" }),
    h("span", { class: "m2-sided-on" }, field.on_label || "On"));
}

const CONTROLS = { choice: choiceControl, checklist: checklistControl, segmented: segmentedControl,
  number: numberControl, toggle: toggleControl, sided: sidedControl, text: textControl };

// Whether a field shows, given the other settings: `show_if` names a setting and the value it needs.
function shown(field, values) {
  return !field.show_if || values[field.show_if.key] === field.show_if.value;
}

function control(field, value, onChange) {
  const make = CONTROLS[field.type];
  if (!make) return h("span", { class: "m2-note warn" }, `No control for setting type "${field.type}".`);
  return make(field, value, onChange);
}

// The installation readouts: all checks always shown, one tile each (a status symbol, then
// label above value). Each problem's explanation and fix are always shown below the tiles.
const STATUS = {
  good: { cls: "good", symbol: "✓" },
  warning: { cls: "warn", symbol: "!" },
  critical: { cls: "crit", symbol: "✕" },
};

function statusStrip(checks, onRecheck) {
  const tiles = h("div", { class: "m2-tiles" }, checks.map((c) => {
    const s = STATUS[c.status] || STATUS.warning;
    return h("div", { class: `m2-tile ${s.cls}` },
      h("span", { class: "m2-symbol", "aria-hidden": "true" }, s.symbol),
      h("span", { class: "m2-tile-label" }, c.label),
      h("span", { class: "m2-tile-value" }, c.value));
  }));
  const problems = checks.filter((c) => c.status !== "good").map((c) => {
    const s = STATUS[c.status] || STATUS.warning;
    return h("div", { class: `m2-detail ${s.cls}` },
      h("div", { class: "m2-detail-title" }, c.title),
      c.explanation ? h("div", {}, c.explanation) : null,
      c.fix ? h("div", { class: "m2-detail-fix" }, h("b", {}, "To fix it: "), c.fix) : null,
      c.help ? h("div", { class: "m2-detail-fix" }, docLink(c.help, "For complete setup instructions, see "), ".") : null,
      listBox(c.items || []));
  });
  return h("div", {},
    h("div", { class: "m2-status" },
      h("div", { class: "m2-status-head" },
        h("div", { class: "m2-section-title" }, "Installation checks"),
        h("button", { class: "m2-recheck", type: "button", onclick: onRecheck }, "↻ Check again")),
      tiles),
    problems);
}

// The footer: what is unsaved, and Revert and Save.
function footer({ changes, savedAt, onRevert, onSave, title }) {
  const dirty = changes.length > 0;
  const text = dirty
    ? h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" }, title || (changes.length === 1 ? "1 unsaved change" : `${changes.length} unsaved changes`)),
        h("ul", {}, changes.map((c) => h("li", {}, ...messageParts(c)))))
    : h("div", { class: "m2-footer-text m2-saved" },
        savedAt ? [h("b", {}, "✓ "), `Saved ${savedAt}.`] : "No unsaved changes.");
  return h("div", { class: dirty ? "m2-footer dirty" : "m2-footer" }, text,
    h("div", { class: "m2-buttons" },
      h("button", { class: "m2-button", type: "button", disabled: !dirty, onclick: onRevert }, "Revert"),
      h("button", { class: "m2-button primary", type: "button", disabled: !dirty, onclick: onSave }, "Save")));
}

// ---- A list in a message goes last, one item per line (Python's `moseq2_common.errors`).

// Up to this many things a message names in its sentence; more go last, one per line (`INLINE_UP_TO`).
const INLINE_UP_TO = 2;

// How a sentence names `items`: "a", "a and b", or `below` with {n} filled in ("the 3 listed below").
function inSentence(items, below = "the {n} listed below") {
  const names = items.map(String);
  return names.length > INLINE_UP_TO ? below.replace("{n}", names.length) : names.join(" and ");
}

// A message as one text, as Python's `with_list` writes it: `text`, then more than two `items`, one per
// line, each set off by two spaces.
function withList(text, items) {
  return items.length > INLINE_UP_TO ? [text, ...items.map((item) => `  ${item}`)].join("\n") : text;
}

// A list's items in a box, one per line (scrolling past a few); an item set off by two spaces sits under the
// heading line above it ("First list:", when a message names several lists).
function listBox(items) {
  return items.length ? h("div", { class: "m2-detail-list" }, items.map((item) => item.startsWith("  ")
    ? h("div", { class: "m2-list-under" }, item.slice(2)) : h("div", {}, item))) : null;
}

// A message's text and the list it ends with, from one text as Python writes it (`with_list`): its lines that
// start with two spaces are the list, in a box (`listBox`); the rest is the text, which keeps its line breaks.
// Both, for the caller to place: the text first, the box (null without a list) under it.
function messageParts(text) {
  const lines = String(text ?? "").split("\n");
  const head = lines.filter((line) => !line.startsWith("  ")).join("\n");
  return [head, listBox(lines.filter((line) => line.startsWith("  ")).map((line) => line.slice(2)))];
}

// A message as one block: its text, then its list in a box (`messageParts`).
function messageBlock(text) {
  return h("div", { class: "m2-message" }, ...messageParts(text));
}

// A short note under a control or in a step's warnings, an amber one when `warn`, its list in a box.
function noteChip(text, warn = false) {
  return h("div", { class: warn ? "m2-note warn" : "m2-note" }, messageBlock(text));
}

// A problem: what happened, the fix, and a help page, then the list its message refers to (`items`),
// one per line. Its text keeps its line breaks. An expected problem has an amber edge; a bug (kind
// "bug") a red one, with what a bug report needs folded underneath.
function problemPanel(problem, extraClass = "") {
  if (!problem || !problem.title) return null;
  const bug = problem.kind === "bug";
  const items = problem.items || [];
  return h("div", { class: `m2-detail ${bug ? "crit" : "warn"} ${extraClass}`.trim(), role: "alert" },
    h("div", { class: "m2-detail-title" }, problem.title),
    problem.text ? h("div", { class: "m2-detail-text" }, problem.text) : null,
    problem.fix ? h("div", { class: "m2-detail-fix" }, h("b", {}, "To fix it: "), problem.fix) : null,
    problem.help ? h("div", { class: "m2-detail-fix" }, docLink(problem.help)) : null,
    listBox(items),
    bug && problem.details ? h("details", { class: "m2-fold m2-bug" },
      h("summary", {}, "Details for a bug report"),
      h("pre", { class: "m2-pre" }, problem.details)) : null);
}

// ---- A run followed live: when the page last heard from it, how long it has left, a list that keeps its place.

// "Last updated" and the time the page last heard how a run stands (Python's `run.checked`), for the top of a
// live table; nothing before the first.
function lastUpdated(time) {
  return time ? h("span", { class: "m2-updated" }, updatedText(time)) : null;
}

function updatedText(time) {
  return `Last updated ${time}`;
}

// Repaint a GUI (`paint`) when its run changes, except when all that moved is when the page last heard from it:
// then only the "Last updated" under `root` changes, so a setting being typed in or a list open is not rebuilt
// every few seconds. A GUI that gives `patch` has it update its rows in place when all that moved besides is how
// far its rows have counted (each item's `done` and `step_times`), so a list being scrolled or a button being
// clicked is not rebuilt under the pointer while a run counts.
function onRunChange(model, root, paint, patch = null) {
  const rest = () => { const { checked, ...others } = model.get("run"); return JSON.stringify(others); };
  const shape = () => {
    const { checked, items, ...others } = model.get("run");
    const kept = Object.fromEntries(Object.entries(items || {}).map(([key, item]) => {
      const { done, step_times, ...state } = item;
      return [key, state];
    }));
    return JSON.stringify({ ...others, items: kept });
  };
  let before = rest(), beforeShape = shape();
  model.on("change:run", () => {
    const now = rest(), nowShape = shape();
    if (now !== before) {
      const counted = patch && nowShape === beforeShape;
      before = now;
      beforeShape = nowShape;
      if (counted) patch(model.get("run"));
      else paint();
    }
    const text = updatedText(model.get("run").checked);
    root.querySelectorAll(".m2-updated").forEach((el) => { el.textContent = text; });
  });
}

// ---- Asking after a run, and saying when the notebook stops answering.

// How long, in milliseconds, the page waits for an answer before it says it has lost contact with the notebook.
const LOST_AFTER = 10000;

// A time of day as the notebook writes one: "12:43 pm".
function clockText(ms) {
  const d = new Date(ms);
  const hours = d.getHours() % 12 || 12, minutes = String(d.getMinutes()).padStart(2, "0");
  return `${hours}:${minutes} ${d.getHours() < 12 ? "am" : "pm"}`;
}

// Whether the notebook is answering: `asked(t)` when the page asks, `answered(t)` when an answer comes, and
// `lostSince(t)` the time of the last answer once the page has asked for `LOST_AFTER` without one (null while
// answers come, and while it has not asked).
function contactWatch(start) {
  let last = start, asking = false;
  return {
    asked(t) { if (!asking) { asking = true; last = Math.max(last, t); } },
    answered(t) { last = t; },
    idle(t) { asking = false; last = t; },
    lostSince(t) { return asking && t - last > LOST_AFTER ? last : null; },
  };
}

// What the page says once the notebook stops answering while it shows `run` going on (Claude's drafts, for John).
function lostText(since, run) {
  const lead = `Lost contact with the notebook at ${clockText(since)}.`;
  return run && run.where === "the cluster"
    ? `${lead} The job goes on without it; reload the page and run this cell again to see where it stands.`
    : `${lead} The run goes on while the notebook's kernel does; reload the page and run this cell again to see where it stands.`;
}

// Ask the notebook where a run stands (`{action: "poll"}`) every `every` milliseconds while `asking()`; Python
// answers every ask (`{pong: true}`). Once the asks have gone unanswered for `LOST_AFTER`, a line above `root`
// says so and the rest is dimmed, until an answer comes. Returns the function that stops asking.
function pollWhile(model, el, root, every, asking) {
  const banner = h("div", { class: "m2 m2-lost", role: "alert" });
  banner.hidden = true;
  el.prepend(banner);
  const watch = contactWatch(Date.now());
  const show = (since) => {
    banner.hidden = since === null;
    banner.textContent = since === null ? "" : lostText(since, model.get("run"));
    root.classList.toggle("m2-stale", since !== null);
  };
  const onMessage = (msg) => {
    if (!msg || !msg.pong) return;
    watch.answered(Date.now());
    show(null);
  };
  model.on("msg:custom", onMessage);
  const timer = setInterval(() => {
    const now = Date.now();
    if (!asking()) { watch.idle(now); show(null); return; }
    watch.asked(now);
    model.send({ action: "poll" });
    show(watch.lostSince(now));
  }, every);
  return () => { clearInterval(timer); model.off("msg:custom", onMessage); banner.remove(); };
}

// How many seconds a counted run has left: the steps still to do at the pace of those done so far, the time since
// the counting began over the steps done since; null until three steps are done. `item.step_times` holds
// [seconds, steps done] marks, the first when the counting began (moseq2_common.report.mark_step), and the last
// the latest step.
function timeLeft(item) {
  const marks = item && item.step_times;
  if (!marks || marks.length < 2 || item.total === null || item.total === undefined) return null;
  const [began, steps0] = marks[0], [latest, steps] = marks[marks.length - 1];
  if (steps - steps0 < 3 || latest <= began) return null;
  return ((latest - began) / (steps - steps0)) * Math.max(0, item.total - item.done);
}

// The time a counted run has left, in words: "About 3 min left", "About 1 h 20 min left", "Less than a minute
// left", or "Estimating time left" until three steps are done.
function timeLeftText(item) {
  const left = timeLeft(item);
  if (left === null) return "Estimating time left";
  if (left < 60) return "Less than a minute left";
  const minutes = Math.round(left / 60);
  if (minutes < 60) return `About ${minutes} min left`;
  const hours = Math.floor(minutes / 60), rest = minutes % 60;
  return rest ? `About ${hours} h ${rest} min left` : `About ${hours} h left`;
}

// A scroll box that keeps its place when the page rebuilds it: `const keep = scrollKeeper()` once per GUI, then
// `keep(box)` on each new box as it is built; the new box opens where the one before was scrolled to.
function scrollKeeper() {
  let top = 0;
  return (box) => {
    box.addEventListener("scroll", () => { top = box.scrollTop; });
    queueMicrotask(() => { box.scrollTop = top; });
    return box;
  };
}

// The step's Export button: the numbers behind everything the step shows, as spreadsheet files in
// one zip, downloaded. Drawn only while the step has exports (`exportable`); a step's own script
// places it, `exportButton(model)` in its paint. Pressing it asks Python for them (`{action:
// "export", id}`); they arrive in pieces (`{export: id, name, part, parts}`, each with its bytes) and
// download once the last has come. `missing` means there was nothing to export; `failed` that
// zipping failed, which the problem panel explains.
const EXPORTING = new WeakMap();  // per model: whether an export is on its way, and the button drawn now

function exportButton(model) {
  if (!model.get("exportable")) return null;
  const state = EXPORTING.get(model) || { busy: false, note: "" };
  EXPORTING.set(model, state);
  state.button = h("button", { class: "m2-button m2-export", type: "button", disabled: state.busy,
    title: "Download the numbers behind everything this step shows, as spreadsheet files (CSV) in one zip file.",
    onclick: () => ask() }, state.busy ? "Preparing the export…" : "Export");
  state.noteEl = h("span", { class: "m2-export-note" }, state.note);

  function show() {
    state.button.textContent = state.busy ? "Preparing the export…" : "Export";
    state.button.disabled = state.busy;
    state.noteEl.textContent = state.note;
  }

  function ask() {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const parts = [];
    let received = 0;
    const done = (note) => {
      model.off("msg:custom", onMessage);
      Object.assign(state, { busy: false, note });
      show();
    };
    function onMessage(msg, buffers) {
      if (!msg || msg.export !== id) return;
      if (msg.missing) { done("Nothing to export yet."); return; }
      if (msg.failed) { done(""); return; }
      parts[msg.part] = buffers[0];
      received += 1;
      if (received < msg.parts) return;
      const url = URL.createObjectURL(new Blob(parts, { type: "application/zip" }));
      const link = h("a", { href: url, download: msg.name, style: "display: none" });
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      done("");
    }
    Object.assign(state, { busy: true, note: "" });
    show();
    model.on("msg:custom", onMessage);
    model.send({ action: "export", id });
  }

  return h("span", { class: "m2-export-wrap" }, state.button, state.noteEl);
}
