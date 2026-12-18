// Step 4, Extraction diagnostics. Top to bottom: where to start looking, the recordings with the most extreme
// values (why, Show extraction,
// and apart from it a switch between keeping each and leaving it out); how every recording compares, a dot per
// recording on each measure, where clicking dots picks the recordings to follow; the picked recordings' per-frame
// measure on one timeline that zooms and pans, over the band most frames of every recording fall in; two-panel
// clips of a stretch marked on it, playing in step; the unsaved-changes footer.
//
// State from Python (moseq2_app/notebook/diagnostics.py): `recordings` (each with its reasons, whether it has an
// extraction movie, and its means), `measures` (the comparison's rows), `frame_measures` (the timeline's menu),
// `left_out`, `saved_at`, `problem`, `exportable`, `limits`, and three settings the page and Python share:
// `picked` (the recordings followed), `measure` (the timeline's) and `span` ([start, end] seconds into each
// recording, the stretch whose clips are shown, or empty). The page asks for the series and clips it lacks
// (`{action: "series", id, measure}`, `{action: "clips", start, end, ids}`); they arrive as bytes.

// The picked recordings' colours: four that stay apart in every pairing, for every kind of colour vision, on
// Jupyter's light and dark backgrounds (checked with the dataviz skill's validate_palette.js, all pairs). A
// recording keeps its colour while it stays picked.
const PICK_COLORS = ["#3987e5", "#d95926", "#199e70", "#d14fbd"];
const SVG_NS = "http://www.w3.org/2000/svg";
// The timeline's drawing area and its strip of the whole recording, in their own units (they scale to the page).
const TL = { W: 760, H: 250, L: 60, R: 14, T: 14, B: 34, STRIP: 50 };
// The shortest window the timeline zooms to, in seconds.
const NARROWEST = 2;

function svgEl(tag, attrs = {}, text) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

// ---- Pure helpers: numbers, times, shapes and stretches.

// Seconds as a clock reads them: "4:05" or "1:02:05"; with `tenths`, "4:05.3".
function clockText(seconds, tenths = false) {
  const sign = seconds < 0 ? "-" : "";
  const s = tenths ? Math.round(Math.abs(seconds) * 10) / 10 : Math.round(Math.abs(seconds));
  const hours = Math.floor(s / 3600), minutes = Math.floor((s - 3600 * hours) / 60), rest = s - 3600 * hours - 60 * minutes;
  const secs = tenths ? rest.toFixed(1).padStart(4, "0") : String(rest).padStart(2, "0");
  return hours ? `${sign}${hours}:${String(minutes).padStart(2, "0")}:${secs}` : `${sign}${minutes}:${secs}`;
}

// A value as the page shows it: whole above 100, one decimal above 10, two below; "no value" for none.
function valueText(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "no value";
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : v.toFixed(2);
}

// Axis labels for evenly spaced round values: every label with as many decimals as the spacing needs.
function tickTexts(ticks) {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 0;
  const decimals = step > 0 ? Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9))) : 2;
  return ticks.map((v) => v.toFixed(decimals));
}

// A mark that follows the pointer or the playback: at x, or hidden when x is null.
function placeAt(el, x, attrs = ["x1", "x2"]) {
  if (x === null) { el.setAttribute("visibility", "hidden"); return; }
  for (const a of attrs) el.setAttribute(a, x);
  el.removeAttribute("visibility");
}

// About `count` round values (1, 2 or 5 times a power of ten) from lo to hi.
function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count, power = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999);
  const ticks = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12)));
  }
  return ticks;
}

// Time ticks from t0 to t1 seconds, at a step a clock reads well, at most about `count` of them.
const TIME_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];
function timeTicks(t0, t1, count = 7) {
  const step = TIME_STEPS.find((s) => (t1 - t0) / s <= count) || TIME_STEPS[TIME_STEPS.length - 1];
  const ticks = [];
  for (let v = Math.ceil(t0 / step - 1e-9) * step; v <= t1 + 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return { ticks, step };
}

// A trace's shape over the seconds t0 to t1, drawn across `columns` pixel columns: runs of [x, value] points, x
// from 0 to `columns`, broken where frames have no value. When the window holds more frames than columns, each
// column holds the lowest and the highest value of its frames, so one odd frame still shows at any zoom;
// otherwise each frame is a point.
function traceShape(values, fps, t0, t1, columns) {
  const n = values.length, span = t1 - t0;
  const runs = [];
  let run = [];
  const end = () => { if (run.length) runs.push(run); run = []; };
  if (!(span > 0) || !n) return runs;
  const first = Math.max(0, Math.floor(t0 * fps)), last = Math.min(n - 1, Math.ceil(t1 * fps));
  if (last - first + 1 > columns) {
    for (let c = 0; c < columns; c++) {
      const a = Math.max(first, Math.floor((t0 + (span * c) / columns) * fps));
      const b = Math.min(last + 1, Math.max(a + 1, Math.floor((t0 + (span * (c + 1)) / columns) * fps)));
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < b; i++) {
        const v = values[i];
        if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
      if (lo === Infinity) { end(); continue; }
      const x = c + 0.5;
      if (lo === hi) run.push([x, lo]);
      else if (c % 2) run.push([x, lo], [x, hi]);
      else run.push([x, hi], [x, lo]);
    }
  } else {
    for (let i = first; i <= last; i++) {
      const v = values[i];
      if (v === v) run.push([((i / fps - t0) / span) * columns, v]);
      else end();
    }
  }
  end();
  return runs;
}

// The values the timeline's axis spans: every point of `shapes` (lists of runs) and the band, padded by a twentieth
// on each side; [0, 1] when there is nothing to draw.
function valueRange(shapes, band) {
  let lo = Infinity, hi = -Infinity;
  for (const runs of shapes) for (const run of runs) for (const [, v] of run) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (band) { lo = Math.min(lo, band[0]); hi = Math.max(hi, band[1]); }
  if (lo === Infinity) return [0, 1];
  if (hi === lo) { const pad = Math.abs(lo) * 0.05 || 1; return [lo - pad, hi + pad]; }
  const pad = (hi - lo) / 20;
  return [lo - pad, hi + pad];
}

// The stretch a drag from `anchor` to `t` seconds marks: at most `longest` seconds, from the anchor towards the
// pointer, inside 0 to `total`.
function dragStretch(anchor, t, longest, total) {
  const lo = Math.max(0, Math.min(anchor, t)), hi = Math.min(total, Math.max(anchor, t));
  if (hi - lo <= longest) return [lo, hi];
  return t >= anchor ? [lo, Math.min(total, lo + longest)] : [Math.max(0, hi - longest), hi];
}

// The stretch a click at `t` seconds marks: `seconds` around it, moved to lie inside 0 to `total`.
function clickStretch(t, seconds, total) {
  const length = Math.min(seconds, total);
  const start = Math.min(Math.max(0, t - length / 2), total - length);
  return [start, start + length];
}

// The window the strip of the whole recording leaves after a drag of `dt` seconds: moved whole ("move"), or one
// edge moved ("start", "end"); inside 0 to `total` and at least `least` seconds long.
function movedWindow(window, mode, dt, total, least) {
  let [a, b] = window;
  if (mode === "move") {
    const length = b - a;
    a = Math.min(Math.max(0, a + dt), total - length);
    b = a + length;
  } else if (mode === "start") {
    a = Math.min(Math.max(0, a + dt), b - least);
  } else if (mode === "end") {
    b = Math.max(Math.min(total, b + dt), a + least);
  }
  return [a, b];
}

// Each picked recording's colour slot: kept from `slots` while it stays picked, the lowest free one for a recording
// newly picked.
function pickSlots(slots, picked, count) {
  const kept = {};
  for (const id of picked) if (id in slots && slots[id] < count) kept[id] = slots[id];
  for (const id of picked) {
    if (id in kept) continue;
    const used = new Set(Object.values(kept));
    let slot = 0;
    while (used.has(slot)) slot += 1;
    kept[id] = slot;
  }
  return kept;
}

// The values of a series' bytes as they arrive (a DataView or an ArrayBuffer), copied so they line up for a
// Float32Array.
function floats(buffer) {
  if (!buffer) return new Float32Array(0);
  const bytes = buffer.buffer ? buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength) : buffer.slice(0);
  return new Float32Array(bytes);
}

// ---- The GUI.

function render({ model, el }) {
  const limits = model.get("limits");
  let draft = [...model.get("left_out")];
  let slots = pickSlots({}, model.get("picked"), limits.picked);
  const series = {};   // `${id}\n${measure}`: { values, fps } once it has come, "asked" while on its way
  const bands = {};    // measure: [low, high] of every recording's frames, or null when none has a value
  const clips = {};    // id: { start, end, state: "making" | "ready" | "missing" | "failed", url, text, parts }
  const videos = {};   // id: its <video>, kept while its clip stays the same so playback carries on
  let view = null;     // [t0, t1] seconds the timeline shows; null for the whole of the longest picked recording
  let capNote = false; // whether to say no more recordings can be picked
  let scrollToClips = false;
  const play = { playing: true, rate: 1, position: 0, frame: null, ui: null };
  const tl = { box: h("div", { class: "m2-timeline" }), X: null, t0: 0, t1: 1, total: 0, drag: null };
  const root = h("div", { class: `m2 m2-diagnostics phase-${model.get("phase")}` });
  const tip = h("div", { class: "m2-tip", role: "status", hidden: true });
  el.append(root);

  const recordings = () => model.get("recordings");
  const byId = (id) => recordings().find((r) => r.id === id);
  const labelOf = (id) => (byId(id) || { label: id }).label;
  const measureOf = (key) => model.get("frame_measures").find((m) => m.key === key) || model.get("frame_measures")[0];
  const spanSet = () => model.get("span").length === 2;
  function picks() {
    const measure = model.get("measure");
    return model.get("picked").filter((id) => byId(id)).map((id) => {
      const data = series[`${id}\n${measure}`];
      return { id, label: labelOf(id), color: PICK_COLORS[slots[id] % PICK_COLORS.length],
        data: data && data !== "asked" ? data : null, flagged: byId(id).reasons.length > 0 };
    });
  }

  // ---- what the page and Python share
  function setPicked(ids) { model.set("picked", ids); model.save_changes(); }
  function setSpan(span) { model.set("span", span.map((t) => Math.round(t * 1000) / 1000)); model.save_changes(); }
  function togglePick(id) {
    const picked = model.get("picked");
    if (picked.includes(id)) { capNote = false; setPicked(picked.filter((x) => x !== id)); return; }
    if (picked.length >= limits.picked) { capNote = true; paint(); return; }
    capNote = false;
    setPicked([...picked, id]);
  }

  function askSeries() {
    const measure = model.get("measure");
    for (const id of model.get("picked")) {
      const key = `${id}\n${measure}`;
      if (series[key] === undefined && byId(id)) {
        series[key] = "asked";
        model.send({ action: "series", id, measure });
      }
    }
  }

  function dropClip(id) {
    const c = clips[id];
    if (c && c.url) URL.revokeObjectURL(c.url);
    delete clips[id];
    delete videos[id];
  }

  function askClips() {
    const span = model.get("span"), picked = model.get("picked");
    for (const id of Object.keys(clips)) {
      if (!picked.includes(id) || span.length !== 2 || clips[id].start !== span[0] || clips[id].end !== span[1]) dropClip(id);
    }
    if (span.length !== 2) return;
    const wanted = picked.filter((id) => byId(id) && byId(id).movie && !clips[id]);
    for (const id of wanted) clips[id] = { start: span[0], end: span[1], state: "making", parts: [] };
    if (wanted.length) model.send({ action: "clips", start: span[0], end: span[1], ids: wanted });
  }

  function onMessage(msg, buffers) {
    if (!msg) return;
    if (msg.series !== undefined) {
      series[`${msg.series}\n${msg.measure}`] = msg.missing ? { values: new Float32Array(0), fps: 30 }
        : { values: floats(buffers && buffers[0]), fps: msg.fps };
      if ("band" in msg) bands[msg.measure] = msg.band;
      drawTimeline();
      return;
    }
    if (msg.clip === undefined) return;
    const c = clips[msg.clip];
    if (!c || c.start !== msg.start || c.end !== msg.end) return;  // a clip no longer wanted
    if (msg.missing) c.state = "missing";
    else if (msg.failed) Object.assign(c, { state: "failed", text: msg.text });
    else {
      c.parts[msg.part] = buffers[0];
      if (c.parts.filter(Boolean).length < msg.parts) return;
      Object.assign(c, { url: URL.createObjectURL(new Blob(c.parts, { type: "video/mp4" })), parts: [], state: "ready" });
    }
    paint();
  }

  // ---- the tooltip, for the dots and the timeline: values lead, names follow
  function showTip(event, rows, heading) {
    tip.replaceChildren(...[
      heading ? h("div", { class: "m2-tip-head" }, heading) : null,
      ...rows.map((r) => h("div", { class: "m2-tip-row" },
        r.color ? h("span", { class: "m2-tip-key", style: `border-top-color: ${r.color}` }) : null,
        h("span", { class: "m2-tip-value" }, r.value),
        h("span", { class: "m2-tip-name" }, r.name))),
    ].filter(Boolean));
    tip.hidden = false;
    const box = root.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    const width = tip.offsetWidth || 200;
    tip.style.left = `${Math.max(4, Math.min(x + 14, box.width - width - 4))}px`;
    tip.style.top = `${y + 16}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ---- Where to start looking
  const showing = (id) => model.get("picked").includes(id) && spanSet();

  function keepSwitch(r) {
    return sidedControl({ label: `Leave ${r.label} out`, off_label: "Keep recording", on_label: "Leave out" },
      draft.includes(r.id),
      (out) => { draft = out ? [...draft, r.id] : draft.filter((x) => x !== r.id); paint(); });
  }

  function showButton(r) {
    const on = showing(r.id);
    return h("button", { class: "m2-button quiet m2-show", type: "button", "aria-expanded": on ? "true" : "false",
      onclick: () => {
        if (on) { togglePick(r.id); return; }
        if (!model.get("picked").includes(r.id) && model.get("picked").length >= limits.picked) {
          capNote = true;
          paint();
          return;
        }
        scrollToClips = true;
        model.send({ action: "show", id: r.id });
      } }, on ? "Hide extraction" : "Show extraction");
  }

  function flaggedCard(r) {
    return h("div", { class: draft.includes(r.id) ? "m2-card off" : "m2-card" },
      h("div", { class: "m2-card-head" }, h("span", { class: "m2-card-name" }, r.label), keepSwitch(r)),
      h("div", { class: "m2-summary" }, r.reasons.map((why) => h("span", { class: "m2-chip redo" }, why))),
      r.movie ? h("div", { class: "m2-card-actions" }, showButton(r)) : null);
  }

  function flaggedSection() {
    const all = recordings(), list = all.filter((r) => r.reasons.length);
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Where to start looking"),
      h("div", { class: "m2-section-lead" }, list.length > 1
        ? `It's worth looking over a handful of extractions. These ${list.length} had the most extreme values of `
          + `the ${all.length}, so they're a good place to start; most turn out fine.`
        : list.length
          ? `It's worth looking over a handful of extractions. This one had the most extreme values of the `
            + `${all.length}, so it's a good place to start; most turn out fine.`
          : "No recording's values were far from the others'. It's still worth looking over a few extractions."),
      list.map(flaggedCard));
  }

  // ---- How every recording compares: a dot per recording on each measure; clicking a dot picks it
  // The width of a recording's name as the strip draws it (bold 11px in the page's font), in the strip's units.
  let nameMeasure;
  const nameWidth = (text) => {
    if (nameMeasure === undefined) {
      nameMeasure = document.createElement("canvas").getContext("2d");
      if (nameMeasure) nameMeasure.font = `700 11px ${getComputedStyle(el).fontFamily || "sans-serif"}`;
    }
    return nameMeasure ? nameMeasure.measureText(text).width : 7 * text.length;
  };

  // Where each name goes above the dots: the row nearest them on which it clears every name already there by
  // NAME_GAP, with a new row once none has room; names go in order of their dots.
  const NAME_GAP = 12, NAME_ROW = 14;
  function nameRows(named, value, x, W) {
    const rows = [], placed = [];
    for (const r of [...named].sort((a, b) => value(a) - value(b))) {
      const cx = x(value(r)), half = nameWidth(r.label) / 2;
      const tx = Math.min(Math.max(cx, half), W - half);
      let row = rows.findIndex((spans) => spans.every(([a, b]) => tx + half + NAME_GAP <= a || tx - half - NAME_GAP >= b));
      if (row < 0) { rows.push([]); row = rows.length - 1; }
      rows[row].push([tx - half, tx + half]);
      placed.push({ r, cx, tx, row });
    }
    return { placed, rows: Math.max(rows.length, 2) };
  }

  function dotStrip(measure, flagged) {
    const W = 640, padL = 10, padR = 10;
    const picked = model.get("picked");
    const placed = recordings().filter((r) => typeof r.values[measure.key] === "number");
    const vals = placed.map((r) => r.values[measure.key]);
    const lo = vals.length ? Math.min(...vals) : 0, hi = vals.length ? Math.max(...vals) : 0;
    const x = (v) => padL + ((v - lo) / (hi - lo || 1)) * (W - padL - padR);
    // The names of the flagged and picked recordings above their dots, on as many rows as keep them apart.
    const names = nameRows(placed.filter((r) => flagged.has(r.id) || picked.includes(r.id)),
      (r) => r.values[measure.key], x, W);
    const extra = (names.rows - 2) * NAME_ROW, H = 74 + extra, y = 48 + extra;
    const s = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "m2-strip", role: "img",
      "aria-label": `${measure.label} for every recording` });
    s.append(svgEl("line", { x1: padL, x2: W - padR, y1: y, y2: y, class: "m2-strip-axis" }));
    if (!vals.length) return s;
    s.append(svgEl("text", { x: padL, y: H - 2, class: "m2-strip-tick" }, `${valueText(lo)} ${measure.unit}`),
      svgEl("text", { x: W - padR, y: H - 2, class: "m2-strip-tick", "text-anchor": "end" }, `${valueText(hi)} ${measure.unit}`));
    const rank = (r) => (picked.includes(r.id) ? 2 : flagged.has(r.id) ? 1 : 0);
    for (const r of [...placed].sort((a, b) => rank(a) - rank(b))) {
      const cx = x(r.values[measure.key]);
      if (picked.includes(r.id)) {
        if (flagged.has(r.id)) s.append(svgEl("circle", { cx, cy: y, r: 9.5, class: "m2-dot-flag-ring" }));
        s.append(svgEl("circle", { cx, cy: y, r: 6.5, class: "m2-dot-pick", style: `fill: ${PICK_COLORS[slots[r.id] % PICK_COLORS.length]}` }));
      } else {
        s.append(svgEl("circle", { cx, cy: y, r: flagged.has(r.id) ? 6 : 4.5, class: flagged.has(r.id) ? "m2-dot-flag" : "m2-dot" }));
      }
    }
    // Every leader before any name, and each name haloed, so a leader running up past a lower name to its own
    // stops at that name's letters rather than crossing them.
    for (const { r, cx, row } of names.placed) {
      s.append(svgEl("line", { x1: cx, x2: cx, y1: y - 19 - NAME_ROW * row, y2: y - 8, class: "m2-strip-leader",
        style: picked.includes(r.id) ? `stroke: ${PICK_COLORS[slots[r.id] % PICK_COLORS.length]}` : null }));
    }
    for (const { r, tx, row } of names.placed) {
      s.append(svgEl("text", { x: tx, y: y - 22 - NAME_ROW * row, class: "m2-strip-name m2-halo",
        "text-anchor": "middle" }, r.label));
    }
    // The pointer finds the nearest dot, within about 14 px, and lifts it; a click picks it or lets it go.
    const ring = svgEl("circle", { cx: 0, cy: y, r: 9, class: "m2-dot-ring", visibility: "hidden" });
    const hit = svgEl("rect", { x: 0, y: 0, width: W, height: H, class: "m2-hit" });
    s.append(ring, hit);
    const nearest = (event) => {
      const box = s.getBoundingClientRect();
      const px = ((event.clientX - box.left) / (box.width || W)) * W;
      let best = null, gap = 14 * (W / (box.width || W));
      for (const r of placed) {
        const d = Math.abs(x(r.values[measure.key]) - px);
        if (d < gap || (d === gap && best && rank(r) > rank(best))) { best = r; gap = d; }
      }
      return best;
    };
    hit.addEventListener("pointermove", (event) => {
      const r = nearest(event);
      if (!r) { placeAt(ring, null); hit.style.cursor = "default"; hideTip(); return; }
      placeAt(ring, x(r.values[measure.key]), ["cx"]);
      hit.style.cursor = "pointer";
      const state = picked.includes(r.id) ? "Click to stop following it" : "Click to follow it frame by frame";
      showTip(event, [{ value: `${valueText(r.values[measure.key])} ${measure.unit}`,
        name: flagged.has(r.id) ? "worth a look" : "" }], [h("b", {}, r.label), h("span", { class: "m2-tip-name" }, ` · ${state}`)]);
    });
    hit.addEventListener("pointerleave", () => { placeAt(ring, null); hideTip(); });
    hit.addEventListener("click", (event) => { const r = nearest(event); if (r) { hideTip(); togglePick(r.id); } });
    return s;
  }

  function overviewSection() {
    const flagged = new Set(recordings().filter((r) => r.reasons.length).map((r) => r.id));
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-head" },
        h("div", { class: "m2-section-title" }, "How every recording compares"), exportButton(model)),
      h("div", { class: "m2-section-lead" },
        "One dot per recording: the ones worth a look in amber (ringed in amber once followed), followed ones in their colour "
        + `on the timeline below. Click any dot to follow that recording frame by frame (up to ${limits.picked} at `
        + "once); hover a dot to see which it is."),
      model.get("measures").map((m) => h("div", { class: "m2-strip-row" },
        h("div", { class: "m2-row-label" }, m.label), dotStrip(m, flagged))));
  }

  // ---- Frame by frame: the picked recordings' measure on one timeline
  function chip(p) {
    return h("span", { class: "m2-pick" },
      h("span", { class: "m2-pick-key", style: `border-top-color: ${p.color}` }),
      h("span", {}, p.label),
      p.flagged ? h("span", { class: "m2-tag" }, "worth a look") : null,
      h("button", { class: "m2-pick-remove", type: "button", "aria-label": `Stop following ${p.label}`,
        title: "Stop following it", onclick: () => togglePick(p.id) }, "×"));
  }

  function followPicker() {
    const picked = model.get("picked");
    const others = recordings().filter((r) => !picked.includes(r.id));
    return h("select", { class: "m2-select m2-select-small", "aria-label": "Follow another recording",
      disabled: !others.length,
      onchange: (e) => { if (e.target.value) togglePick(e.target.value); } },
      h("option", { value: "" }, "Follow another recording…"),
      others.map((r) => h("option", { value: r.id }, r.reasons.length ? `${r.label} (worth a look)` : r.label)));
  }

  function timelineSection() {
    const all = model.get("frame_measures"), measure = measureOf(model.get("measure"));
    const ps = picks();
    const select = h("select", { class: "m2-select m2-select-small", "aria-label": "Measure",
      onchange: (e) => { model.set("measure", all[e.target.selectedIndex].key); model.save_changes(); } },
      all.map((m) => h("option", { value: m.key, selected: m.key === measure.key }, `${m.label} (${m.unit})`)));
    drawTimeline();
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Frame by frame"),
      h("div", { class: "m2-section-lead" }, ps.length
        ? "Each followed recording's measure at every frame, over the band most frames of every recording fall in, "
          + "so a stretch that looks wrong stands out."
        : "Follow a recording, by clicking its dot above or choosing it here, to see its measures at every frame."),
      h("div", { class: "m2-timeline-bar" }, h("span", { class: "m2-field-label" }, "Measure"), select, followPicker()),
      capNote ? h("div", {}, h("span", { class: "m2-note warn" },
        `You can follow up to ${limits.picked} recordings at once. Stop following one (× beside its name) to pick `
        + "another.")) : null,
      ps.length ? h("div", { class: "m2-legend m2-picked" }, ps.map(chip),
        h("span", { class: "m2-band-item" }, h("span", { class: "m2-band-key" }), "Middle 90% of every recording's frames"))
        : null,
      ps.length ? tl.box : null,
      ps.length ? h("div", { class: "m2-tl-hint" },
        `Drag across the timeline to watch that stretch (up to ${limits.longest} s), or click it for the `
        + `${limits.clicked} s around a moment. Drag across the strip under it to zoom in, and drag its window to move `
        + "along.") : null);
  }

  // The timeline: the chart of the window shown, the strip of the whole recording under it, and the window's
  // tools. Drawn again whole when what it shows changes; a move of the window redraws only `drawWindow`'s part.
  function drawTimeline() {
    const ps = picks(), loaded = ps.filter((p) => p.data && p.data.values.length);
    const total = Math.max(0, ...loaded.map((p) => p.data.values.length / p.data.fps));
    Object.assign(tl, { total, ps, loaded });
    if (!ps.length) { tl.box.replaceChildren(); return; }
    if (!loaded.length || !(total > 0)) {
      tl.box.replaceChildren(h("div", { class: "m2-placeholder" }, h("span", { class: "m2-spinner" }), " Reading the measures…"));
      return;
    }
    if (view && (view[1] - view[0] >= total || view[0] >= total)) view = null;
    tl.chartBox = h("div", { class: "m2-tl-chart-box" });
    tl.windowText = h("span", { class: "m2-tl-window-text" });
    tl.wholeButton = h("button", { class: "m2-button quiet", type: "button",
      onclick: () => { view = null; drawWindow(); } }, "Show the whole recording");
    tl.box.replaceChildren(tl.chartBox, wholeStrip(loaded, total), h("div", { class: "m2-tl-tools" }, tl.windowText, tl.wholeButton));
    drawWindow();
  }

  function drawWindow() {
    const { ps, loaded, total } = tl;
    const [t0, t1] = view ? [view[0], Math.min(view[1], total)] : [0, total];
    Object.assign(tl, { t0, t1 });
    const measure = measureOf(model.get("measure"));
    const { W, H, L, R, T, B } = TL;
    const plotW = W - L - R, plotH = H - T - B;
    const shapes = loaded.map((p) => ({ p, runs: traceShape(p.data.values, p.data.fps, t0, t1, plotW) }));
    const band = bands[measure.key];
    const [y0, y1] = valueRange(shapes.map((x) => x.runs), band);
    const X = (t) => L + ((t - t0) / (t1 - t0)) * plotW;
    const Y = (v) => T + plotH - ((v - y0) / (y1 - y0)) * plotH;
    tl.X = X;
    const chart = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "m2-tl-chart", role: "img",
      "aria-label": `${measure.label} at every frame of ${ps.map((p) => p.label).join(", ")}` });
    const yTicks = niceTicks(y0, y1, 5), yTexts = tickTexts(yTicks);
    yTicks.forEach((v, i) => {
      if (v < y0 || v > y1) return;
      chart.append(svgEl("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "m2-grid" }),
        svgEl("text", { x: L - 8, y: Y(v) + 4, class: "m2-tick", "text-anchor": "end" }, yTexts[i]));
    });
    chart.append(svgEl("text", { x: L - 8, y: T - 3, class: "m2-tick m2-tl-unit", "text-anchor": "end" }, measure.unit));
    if (band) {
      const top = Math.max(T, Y(band[1])), bottom = Math.min(T + plotH, Y(band[0]));
      if (bottom > top) chart.append(svgEl("rect", { x: L, y: top, width: plotW, height: bottom - top, class: "m2-tl-band" }));
    }
    const { ticks, step } = timeTicks(t0, t1);
    chart.append(svgEl("line", { x1: L, x2: W - R, y1: T + plotH, y2: T + plotH, class: "m2-tl-axis" }));
    for (const t of ticks) {
      chart.append(svgEl("line", { x1: X(t), x2: X(t), y1: T + plotH, y2: T + plotH + 4, class: "m2-tl-axis" }),
        svgEl("text", { x: X(t), y: T + plotH + 16, class: "m2-tick", "text-anchor": "middle" }, clockText(t, step < 1)));
    }
    chart.append(svgEl("text", { x: W - R, y: H - 2, class: "m2-tick", "text-anchor": "end" }, "time into each recording"));
    for (const { p, runs } of shapes) {
      const d = runs.map((run) => run.map(([x, v], i) => `${i ? "L" : "M"}${(L + x).toFixed(1)},${Y(v).toFixed(1)}`).join("")).join("");
      const dense = runs.some((run) => run.length > plotW);
      chart.append(svgEl("path", { d, class: dense ? "m2-tl-trace dense" : "m2-tl-trace", style: `stroke: ${p.color}` }));
    }
    const spanBox = svgEl("rect", { x: 0, y: T, width: 0, height: plotH, class: "m2-tl-span" });
    const playhead = svgEl("line", { x1: L, x2: L, y1: T, y2: T + plotH, class: "m2-tl-playhead", visibility: "hidden" });
    const cross = svgEl("line", { x1: L, x2: L, y1: T, y2: T + plotH, class: "m2-tl-cross", visibility: "hidden" });
    const hit = svgEl("rect", { x: L, y: T, width: plotW, height: plotH, class: "m2-tl-hit" });
    chart.append(spanBox, playhead, cross, hit);
    Object.assign(tl, { spanBox, playhead, cross });
    drawSpan(spanSet() ? model.get("span") : null);
    drawPlayhead();

    const timeAt = (event) => {
      const box = chart.getBoundingClientRect();
      const px = ((event.clientX - box.left) / (box.width || W)) * W;
      return Math.min(t1, Math.max(t0, t0 + ((px - L) / plotW) * (t1 - t0)));
    };
    hit.addEventListener("pointerdown", (event) => {
      hit.setPointerCapture(event.pointerId);
      tl.drag = { anchor: timeAt(event), x: event.clientX, moved: false };
    });
    hit.addEventListener("pointermove", (event) => {
      const t = timeAt(event);
      placeAt(cross, X(t));
      showTip(event, ps.map((p) => {
        const v = p.data ? p.data.values[Math.round(t * p.data.fps)] : undefined;
        return { color: p.color, value: v === undefined ? "no value" : `${valueText(v)} ${measure.unit}`, name: p.label };
      }), clockText(t, true));
      if (tl.drag) {
        tl.drag.moved = tl.drag.moved || Math.abs(event.clientX - tl.drag.x) > 4;
        if (tl.drag.moved) drawSpan(dragStretch(tl.drag.anchor, t, limits.longest, total));
      }
    });
    hit.addEventListener("pointerleave", () => { placeAt(cross, null); hideTip(); });
    hit.addEventListener("pointerup", (event) => {
      if (!tl.drag) return;
      const t = timeAt(event), drag = tl.drag;
      tl.drag = null;
      const span = drag.moved ? dragStretch(drag.anchor, t, limits.longest, total) : clickStretch(t, limits.clicked, total);
      if (span[1] - span[0] < 1 / 30) { drawSpan(spanSet() ? model.get("span") : null); return; }
      setSpan(span);
    });
    tl.chartBox.replaceChildren(chart);
    if (tl.stripWindow) tl.stripWindow(t0, t1);
    const fine = t1 - t0 < 60;
    tl.windowText.textContent = view ? `Showing ${clockText(t0, fine)} to ${clockText(t1, fine)} of ${clockText(total)}`
      : `Showing the whole ${clockText(total)}`;
    tl.wholeButton.disabled = !view;
  }

  // The strip of the whole recording under the timeline: each trace thin, and the window the timeline shows,
  // which a drag moves, stretches from an edge, or draws anew; a double click shows the whole recording again.
  function wholeStrip(ps, total) {
    const { W, L, R, STRIP } = TL;
    const plotW = W - L - R, top = 4, height = STRIP - 8;
    const s = svgEl("svg", { viewBox: `0 0 ${W} ${STRIP}`, class: "m2-tl-strip", role: "img",
      "aria-label": "The whole recording, with the stretch the timeline shows" });
    s.append(svgEl("rect", { x: L, y: top, width: plotW, height, class: "m2-tl-strip-back" }));
    const shapes = ps.map((p) => ({ p, runs: traceShape(p.data.values, p.data.fps, 0, total, plotW) }));
    const [y0, y1] = valueRange(shapes.map((x) => x.runs), null);
    const Y = (v) => top + height - ((v - y0) / (y1 - y0)) * height;
    for (const { p, runs } of shapes) {
      const d = runs.map((run) => run.map(([x, v], i) => `${i ? "L" : "M"}${(L + x).toFixed(1)},${Y(v).toFixed(1)}`).join("")).join("");
      s.append(svgEl("path", { d, class: "m2-tl-strip-trace", style: `stroke: ${p.color}` }));
    }
    const X = (t) => L + (t / total) * plotW;
    const before = svgEl("rect", { y: top, height, class: "m2-tl-outside" });
    const after = svgEl("rect", { y: top, height, class: "m2-tl-outside" });
    const box = svgEl("rect", { y: top, height, class: "m2-tl-window" });
    const handles = [0, 1].map(() => svgEl("rect", { y: top + height / 2 - 8, width: 4, height: 16, rx: 2, class: "m2-tl-handle" }));
    s.append(before, after, box, ...handles);
    tl.stripWindow = (a, b) => {
      before.setAttribute("x", L);
      before.setAttribute("width", Math.max(0, X(a) - L));
      after.setAttribute("x", X(b));
      after.setAttribute("width", Math.max(0, L + plotW - X(b)));
      box.setAttribute("x", X(a));
      box.setAttribute("width", Math.max(2, X(b) - X(a)));
      handles[0].setAttribute("x", X(a) - 2);
      handles[1].setAttribute("x", X(b) - 2);
    };
    const hit = svgEl("rect", { x: L - 6, y: 0, width: plotW + 12, height: STRIP, class: "m2-tl-strip-hit" });
    s.append(hit);
    const pxAt = (event) => {
      const r = s.getBoundingClientRect();
      return ((event.clientX - r.left) / (r.width || W)) * W;
    };
    const tAt = (px) => Math.min(total, Math.max(0, ((px - L) / plotW) * total));
    let drag = null;
    hit.addEventListener("pointermove", (event) => {
      if (!drag) {
        const px = pxAt(event), [wa, wb] = view || [0, total];
        hit.style.cursor = view && (Math.abs(px - X(wa)) < 7 || Math.abs(px - X(wb)) < 7) ? "ew-resize"
          : view && px > X(wa) && px < X(wb) ? "grab" : "crosshair";
        return;
      }
      const t = tAt(pxAt(event));
      if (drag.mode === "new") {
        const lo = Math.min(drag.anchor, t), hi = Math.max(drag.anchor, t);
        view = hi - lo >= NARROWEST ? [lo, hi] : drag.window;
      } else {
        view = movedWindow(drag.window, drag.mode, t - drag.anchor, total, NARROWEST);
      }
      drawWindow();
    });
    hit.addEventListener("pointerdown", (event) => {
      const px = pxAt(event), window = view || [0, total];
      const mode = !view ? "new" : Math.abs(px - X(window[0])) < 7 ? "start" : Math.abs(px - X(window[1])) < 7 ? "end"
        : px > X(window[0]) && px < X(window[1]) ? "move" : "new";
      drag = { mode, anchor: tAt(px), window };
      hit.setPointerCapture(event.pointerId);
    });
    const end = () => { drag = null; if (view && view[1] - view[0] >= total) { view = null; drawWindow(); } };
    hit.addEventListener("pointerup", end);
    hit.addEventListener("pointercancel", end);
    hit.addEventListener("dblclick", () => { view = null; drawWindow(); });
    return s;
  }

  function drawSpan(span) {
    if (!tl.spanBox || !tl.X) return;
    if (!span) { tl.spanBox.setAttribute("width", 0); return; }
    const a = Math.max(tl.t0, span[0]), b = Math.min(tl.t1, span[1]);
    tl.spanBox.setAttribute("x", tl.X(a));
    tl.spanBox.setAttribute("width", Math.max(0, tl.X(b) - tl.X(a)));
  }

  function drawPlayhead() {
    if (!tl.playhead || !tl.X) return;
    const span = model.get("span");
    const t = span.length === 2 ? span[0] + play.position : null;
    placeAt(tl.playhead, t !== null && t >= tl.t0 && t <= tl.t1 && readyVideos().length ? tl.X(t) : null);
  }

  // ---- Watching a stretch: one clip per followed recording, playing in step under one set of controls
  function readyVideos() {
    return model.get("picked").map((id) => videos[id]).filter((v) => v && v.isConnected && v.readyState >= 1);
  }

  function tick() {
    play.frame = null;
    const vs = readyVideos();
    if (play.playing && vs.length) {
      play.position = vs[0].currentTime;
      for (const v of vs.slice(1)) {
        if (Math.abs(v.currentTime - play.position) > 0.1 && play.position < (v.duration || Infinity)) v.currentTime = play.position;
      }
    }
    showPlayback();
    if (play.playing && vs.length) play.frame = requestAnimationFrame(tick);
  }

  function setPlaying(on) {
    play.playing = on;
    for (const v of readyVideos()) {
      if (on) { v.playbackRate = play.rate; v.play().catch(() => {}); } else v.pause();
    }
    if (on && play.frame === null) play.frame = requestAnimationFrame(tick);
    showPlayback();
  }

  function seek(t) {
    play.position = t;
    for (const v of readyVideos()) v.currentTime = Math.min(t, v.duration || t);
    showPlayback();
  }

  function playText() {
    const span = model.get("span");
    if (span.length !== 2) return "";
    return `${clockText(span[0] + play.position, true)} into each recording (${clockText(play.position, true)} of `
      + `${clockText(span[1] - span[0], true)})`;
  }

  function showPlayback() {
    const ui = play.ui;
    if (ui && ui.button.isConnected) {
      ui.button.textContent = play.playing ? "Pause" : "Play";
      ui.button.className = play.playing ? "m2-button m2-play playing" : "m2-button m2-play";
      ui.scrub.value = play.position;
      ui.time.textContent = playText();
    }
    drawPlayhead();
  }

  function videoFor(id, url, name) {
    let v = videos[id];
    if (!v || v.dataset.url !== url) {
      v = h("video", { class: "m2-clip-video", src: url, loop: true, playsinline: true, preload: "auto",
        "aria-label": `The extraction of ${name}` });
      v.muted = true;
      v.dataset.url = url;
      v.addEventListener("loadedmetadata", () => {
        v.currentTime = Math.min(play.position, v.duration || 0);
        v.playbackRate = play.rate;
        if (play.playing) {
          v.play().catch(() => {});
          if (play.frame === null) play.frame = requestAnimationFrame(tick);
        }
      });
      videos[id] = v;
    }
    return v;
  }

  function clipCard(p) {
    const r = byId(p.id), c = clips[p.id];
    let body;
    if (!r.movie || (c && c.state === "missing")) {
      body = h("div", { class: "m2-clip-wait" }, "This recording has no extraction movie, so there is nothing to show.");
    } else if (!c || c.state === "making") {
      body = h("div", { class: "m2-clip-wait" }, h("span", { class: "m2-spinner" }), "Making the clip…");
    } else if (c.state === "failed") {
      body = h("div", { class: "m2-clip-wait warn" }, c.text);
    } else {
      body = videoFor(p.id, c.url, p.label);
    }
    return h("div", { class: draft.includes(p.id) ? "m2-clip off" : "m2-clip" },
      h("div", { class: "m2-clip-head" },
        h("span", { class: "m2-pick-key", style: `border-top-color: ${p.color}` }),
        h("span", { class: "m2-card-name" }, p.label),
        p.flagged ? h("span", { class: "m2-tag" }, "worth a look") : null),
      body,
      h("div", { class: "m2-clip-foot" },
        h("button", { class: "m2-button quiet", type: "button", "aria-expanded": "true",
          onclick: () => togglePick(p.id) }, "Hide extraction"),
        keepSwitch(r)));
  }

  function clipsSection() {
    const span = model.get("span"), ps = picks();
    if (span.length !== 2 || !ps.length) return null;
    const length = span[1] - span[0];
    const button = h("button", { class: "m2-button m2-play", type: "button", onclick: () => setPlaying(!play.playing) },
      play.playing ? "Pause" : "Play");
    const scrub = h("input", { class: "m2-slider m2-scrub", type: "range", min: 0, max: length.toFixed(3),
      step: 0.01, value: play.position, "aria-label": "Where the clips are in the stretch",
      oninput: (e) => seek(Number(e.target.value)) });
    const time = h("span", { class: "m2-play-time" }, playText());
    play.ui = { button, scrub, time };
    const speed = segmentedControl({ label: "Speed", choices: [{ value: 0.25, label: "¼×" }, { value: 0.5, label: "½×" },
      { value: 1, label: "1×" }] }, play.rate, (rate) => {
      play.rate = rate;
      for (const v of readyVideos()) v.playbackRate = rate;
      paint();
    });
    return h("div", { class: "m2-section m2-clips" },
      h("div", { class: "m2-section-title" },
        `Watch ${clockText(span[0], true)} to ${clockText(span[1], true)}`),
      h("div", { class: "m2-section-lead" },
        "The same stretch of each followed recording, playing in step. On the left, the arena as extraction saw "
        + "it, coloured by height; on the right, the animal it found, enlarged and turned to face the same way in "
        + "every frame, as the steps after extraction see it."),
      h("div", { class: "m2-playbar" }, button, scrub, time, speed),
      h("div", { class: "m2-clip-grid" }, ps.map(clipCard)));
  }

  // ---- The page
  function paint() {
    const problem = problemPanel(model.get("problem"));
    if (!recordings().length) {
      root.replaceChildren(...[problem].filter(Boolean));
      return;
    }
    const saved = model.get("left_out");
    const changes = [
      ...draft.filter((x) => !saved.includes(x)).map((x) => `Left out: ${labelOf(x)}`),
      ...saved.filter((x) => !draft.includes(x)).map((x) => `Kept again: ${labelOf(x)}`),
    ];
    hideTip();
    root.replaceChildren(...[
      problem,
      flaggedSection(),
      overviewSection(),
      timelineSection(),
      clipsSection(),
      footer({
        changes,
        savedAt: model.get("saved_at"),
        onRevert: () => { draft = [...model.get("left_out")]; paint(); },
        onSave: () => model.send({ action: "save", left_out: draft }),
      }),
      tip].filter(Boolean));
    if (scrollToClips && spanSet()) {
      scrollToClips = false;
      const box = root.querySelector(".m2-clips");
      if (box && box.scrollIntoView) box.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function forget() {
    for (const id of Object.keys(clips)) dropClip(id);
    for (const key of Object.keys(series)) delete series[key];
    for (const key of Object.keys(bands)) delete bands[key];
  }

  model.on("msg:custom", onMessage);
  model.on("change:left_out", () => { draft = [...model.get("left_out")]; paint(); });
  model.on("change:saved_at", paint);
  model.on("change:problem", paint);
  model.on("change:exportable", paint);
  model.on("change:recordings", () => { forget(); askSeries(); askClips(); paint(); });
  model.on("change:picked", () => {
    slots = pickSlots(slots, model.get("picked"), limits.picked);
    if (model.get("picked").length < limits.picked) capNote = false;
    askSeries();
    askClips();
    paint();
  });
  model.on("change:measure", () => { askSeries(); paint(); });
  model.on("change:span", () => {
    Object.assign(play, { position: 0, playing: true });
    askClips();
    paint();
  });
  askSeries();
  askClips();
  paint();
  return () => {
    model.off("msg:custom", onMessage);
    if (play.frame !== null) cancelAnimationFrame(play.frame);
    forget();
    root.remove();
  };
}

export default { render };
