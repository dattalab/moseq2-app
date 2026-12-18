// Step 2, Extraction preview. Top to bottom: the recording to look at, what the preview found about it and its
// still (the background with the arena outlined, how flat the empty floor is); the timeline, a trace per measure
// of how sure extraction was across the recording at points spread across it, where hovering reads the nearest
// point, a click picks it and dragging across a stretch zooms to it; ten seconds around the picked point as three
// clips playing in step over a chart of their frames; what to do about what the clips show.
//
// State from Python (moseq2_app/notebook/preview.py): `recordings`, `recording` (the one shown), `opened` (its
// facts and the flatness legend), `warnings`, `timeline` (its points, in time order, null until read), `clip`,
// `working`, `pointers`, `limits` and `problem`. The page sends `{action: "pick", id}`, `{action: "clip",
// time_s}`, `{action: "zoom", from_s, to_s}` (read that stretch of the timeline at more points) and
// `{action: "media"}` (send the still and the clip's movies again); the still and the movies arrive as bytes.

const SVG = "http://www.w3.org/2000/svg";
// The timeline's and the clip chart's drawing area, in their own units (they scale to the page).
const CH = { W: 760, L: 150, R: 16, T: 6, LANE: 46, GAP: 12, AXIS: 26 };
// How far, in drawing units, a press must move before it is a drag that zooms rather than a click that picks.
const DRAG = 4;
// The shortest stretch the timeline zooms to, in seconds.
const ZOOM_LEAST_S = 20;
// The certainty below which the head and tail call is unsure (`moseq2_extract.depth.qc.LOW_CONFIDENCE`), dashed on
// both certainty lanes as the caption says, and the jump at which the tracker stops trusting its speed
// (`moseq2_extract.depth.track.MIN_GATE_MM`).
const UNSURE = 0.6;
const JUMP_MM = 45;

// The traces, by track: what each point or frame gives, how it is drawn, and what it is called (Claude's drafts).
const SHARE = { max: 1, ticks: [0, 0.5, 1], text: (v) => `${Math.round(v * 100)}%` };
const LANES = {
  point: (tethered) => [
    { key: "segmentation", label: "Finding the animal", ...SHARE, ref: UNSURE,
      tip: "how sure the segmenter was it found the animal" },
    { key: "heading", label: "Telling head from tail", ...SHARE, ref: UNSURE, tip: "how sure the heading model was" },
    { key: "jump_mm", label: "Jumps", max: "auto", least: 60, ref: JUMP_MM, text: (v) => `${Math.round(v)} mm`,
      tip: "the largest step the animal took from one frame to the next" },
    tethered
      ? { key: "cable", label: "Cable over the body", ...SHARE, tip: "how much of the body the cable covered" }
      : { key: "whole_arena", label: "Whole-arena searches", ...SHARE,
          tip: "how often the tracker searched the whole arena rather than near the animal: once every 120 frames "
            + "as a routine check, and more when it lost the animal or was unsure of it" },
  ],
  frame: (tethered) => [
    { key: "segmentation_probability", label: "Finding the animal", ...SHARE, ref: UNSURE },
    { key: "heading_confidence", label: "Telling head from tail", ...SHARE, ref: UNSURE },
    { key: "jump_mm", label: "Jumps", max: "auto", least: 60, ref: JUMP_MM, text: (v) => `${Math.round(v)} mm` },
    tethered
      ? { key: "cable_cleaned_fraction", label: "Cable over the body", ...SHARE }
      : { key: "full_arena_pass", label: "Whole-arena searches", ...SHARE, ticksOnly: true },
  ],
};

const SCALES = { mice: "mouse", rats: "rat", pups: "pup" };

function svgEl(tag, attrs = {}, text) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

// Seconds as a clock reads them: "4:05" or "1:02:05"; with `tenths`, "4:05.3".
function clockText(seconds, tenths = false) {
  const s = tenths ? Math.round(Math.max(0, seconds) * 10) / 10 : Math.round(Math.max(0, seconds));
  const hours = Math.floor(s / 3600), minutes = Math.floor((s - 3600 * hours) / 60), rest = s - 3600 * hours - 60 * minutes;
  const secs = tenths ? rest.toFixed(1).padStart(4, "0") : String(rest).padStart(2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${secs}` : `${minutes}:${secs}`;
}

function lengthText(seconds) {
  return seconds >= 90 ? `${Math.round(seconds / 60)} minutes` : `${Math.round(seconds)} seconds`;
}

// Evenly spaced round times across [0, total] for an axis; with `t0`, round times across [t0, t0 + total],
// given less `t0`.
function timeTicks(total, count = 7, t0 = 0) {
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
  const step = steps.find((s) => total / s <= count) || 7200;
  const out = [];
  for (let t = Math.ceil(t0 / step - 1e-9) * step; t <= t0 + total + 1e-9; t += step) out.push(t - t0);
  return out;
}

// A chart of lanes stacked over one time axis: `lanes` (each its rows of [t, value] and its declaration),
// `total` seconds across, `t0` the time the axis starts at; with `round`, the axis marks round times rather
// than round steps from `t0`. Returns the svg, its time-to-x map, each lane's value-to-y map, its height and
// where its axis sits.
function laneChart(lanes, total, t0, label, round = false) {
  const H = CH.T + lanes.length * (CH.LANE + CH.GAP) + CH.AXIS;
  const svg = svgEl("svg", { viewBox: `0 0 ${CH.W} ${H}`, class: "m2-lanes", role: "img", "aria-label": label });
  const X = (t) => CH.L + ((t - t0) / Math.max(total, 1e-6)) * (CH.W - CH.L - CH.R);
  const Ys = [];
  lanes.forEach(({ lane, rows }, i) => {
    const top = CH.T + i * (CH.LANE + CH.GAP), bottom = top + CH.LANE;
    const values = rows.map((r) => r[1]).filter((v) => v !== null && v !== undefined);
    const max = lane.max === "auto" ? Math.max(lane.least || 1, ...values, lane.ref || 0) : lane.max;
    const Y = (v) => bottom - (Math.min(v, max) / max) * CH.LANE;
    Ys.push(Y);
    svg.append(svgEl("rect", { x: CH.L, y: top, width: CH.W - CH.L - CH.R, height: CH.LANE, class: "m2-lane-back" }));
    svg.append(svgEl("text", { x: CH.L - 10, y: top + CH.LANE / 2 - 2, class: "m2-lane-label", "text-anchor": "end" }, lane.label));
    const shown = lane.text || ((v) => v.toFixed(2));
    svg.append(svgEl("text", { x: CH.L - 10, y: top + CH.LANE / 2 + 13, class: "m2-lane-scale", "text-anchor": "end" },
      `0 to ${shown(max)}`));
    if (lane.ref !== undefined && lane.ref <= max) {
      svg.append(svgEl("line", { x1: CH.L, x2: CH.W - CH.R, y1: Y(lane.ref), y2: Y(lane.ref), class: "m2-ref" }));
    }
    if (lane.ticksOnly) {
      for (const [t, v] of rows) if (v) svg.append(svgEl("line", { x1: X(t), x2: X(t), y1: top + 6, y2: bottom - 6, class: "m2-lane-tick" }));
      return;
    }
    let path = "", pen = false;
    for (const [t, v] of rows) {
      if (v === null || v === undefined) { pen = false; continue; }
      path += `${pen ? "L" : "M"}${X(t).toFixed(1)},${Y(v).toFixed(1)}`;
      pen = true;
    }
    if (path) svg.append(svgEl("path", { d: path, class: "m2-lane-line" }));
    if (rows.length <= 160) {
      for (const [t, v] of rows) if (v !== null && v !== undefined) svg.append(svgEl("circle", { cx: X(t), cy: Y(v), r: 2.6, class: "m2-lane-dot" }));
    }
  });
  const axisY = CH.T + lanes.length * (CH.LANE + CH.GAP) - CH.GAP + 4;
  svg.append(svgEl("line", { x1: CH.L, x2: CH.W - CH.R, y1: axisY, y2: axisY, class: "m2-tl-axis" }));
  for (const t of timeTicks(total, 7, round ? t0 : 0)) {
    svg.append(svgEl("text", { x: X(t0 + t), y: axisY + 16, class: "m2-tick", "text-anchor": "middle" }, clockText(t0 + t)));
  }
  return { svg, X, Ys, H, axisY };
}

function render({ model, el }) {
  const limits = model.get("limits");
  const stills = {};   // recording id: { background, flatness } as object URLs
  const movies = {};   // clip serial: { kind: { parts, url } }
  const videos = {};   // kind: its <video>, kept while its clip stays the same so playback carries on
  let picked = null;   // the timeline point picked, by its start in seconds
  let zoom = null;     // the stretch the timeline is zoomed to, { t0, t1 } in seconds; null for the whole recording
  let hovered = null;  // the timeline point under the pointer, by its start in seconds
  let holding = false; // a press on the timeline is under way: drawing again waits until it ends
  let held = false;    // something changed while it was
  let chosenFor = null;
  const play = { playing: true, rate: 1, position: 0, frame: null, ui: null, head: null, X: null };
  const root = h("div", { class: `m2 m2-preview phase-${model.get("phase")}` });
  el.append(root);

  const recording = () => model.get("recording");
  const opened = () => { const o = model.get("opened"); return o && o.id === recording() ? o : null; };
  const timeline = () => { const t = model.get("timeline"); return t && t.id === recording() ? t : null; };
  const clip = () => { const c = model.get("clip"); return c && c.id === recording() ? c : null; };

  function onMessage(msg, buffers) {
    if (!msg) return;
    if (msg.still !== undefined) {
      const s = stills[msg.still] || (stills[msg.still] = {});
      if (s[msg.kind]) URL.revokeObjectURL(s[msg.kind]);
      s[msg.kind] = URL.createObjectURL(new Blob([buffers[0]], { type: "image/png" }));
      paint();
      return;
    }
    if (msg.movie !== undefined) {
      for (const serial of Object.keys(movies)) if (Number(serial) !== msg.clip) dropMovies(serial);
      const m = (movies[msg.clip] || (movies[msg.clip] = {}));
      const one = m[msg.movie] || (m[msg.movie] = { parts: [], url: null });
      if (one.url) return;
      one.parts[msg.part] = buffers[0];
      if (one.parts.filter(Boolean).length < msg.parts) return;
      one.url = URL.createObjectURL(new Blob(one.parts, { type: "video/mp4" }));
      one.parts = [];
      paint();
    }
  }

  function dropMovies(serial) {
    for (const one of Object.values(movies[serial] || {})) if (one.url) URL.revokeObjectURL(one.url);
    delete movies[serial];
  }

  // ---- working: one line saying what is being done
  // Opening a recording counts the steps of measuring it: its frames read, then its background and arena, then its
  // animal (Claude's drafts, for John).
  function openingText(w) {
    if (!w.total) return "Opening the recording…";
    const frames = w.total - 2;
    if (w.done < frames) return `Opening the recording: reading ${w.done} of ${frames} frames from across it…`;
    if (w.done < frames + 1) return "Opening the recording: finding the floor and the arena…";
    if (w.done < w.total) return "Opening the recording: measuring the animal…";
    return "Opening the recording: almost ready…";
  }

  function workingLine() {
    const w = model.get("working") || {};
    if (!w.what) return null;
    let text;
    if (w.what === "opening") text = w.text || openingText(w);
    else if (w.what === "timeline") text = `Reading the timeline: ${w.done} of ${w.total} points. You can keep using the notebook.`;
    else if (w.text === "encoding") text = "Making the clips…";
    else text = w.total ? `Extracting the clip: ${w.done} of ${w.total} frames.` : "Extracting the clip…";
    return h("div", { class: "m2-progress-line" }, h("span", { class: "m2-spinner", "aria-hidden": "true" }), text);
  }

  // ---- the recording, what was found about it and its still
  function factsLine(f) {
    const parts = [`${lengthText(f.seconds)} at ${Math.round(f.fps)} frames a second`,
      f.tethered ? "extracted as wearing a cable or implant" : "extracted as wearing no cable",
      `${SCALES[f.scale] || f.scale}-sized animal`,
      `an animal in ${Math.round(f.found_fraction * 100)}% of the frames sampled`,
      `cut to ${f.crop_size_px} pixels at ${f.pixel_size_mm.toFixed(2)} mm a pixel`];
    return h("div", { class: "m2-facts" }, parts.join(" · "));
  }

  function stillFigure(o) {
    const s = stills[o.id] || {};
    const legend = o.legend || {};
    const flat = legend.within_5mm !== null && legend.within_5mm !== undefined
      ? `Within 5 mm of flat over ${Math.round(legend.within_5mm * 100)}% of the open floor.` : "";
    const wait = (text) => h("div", { class: "m2-still-wait" }, text);
    return h("div", { class: "m2-stills" },
      h("figure", { class: "m2-still" },
        s.background ? h("img", { src: s.background, alt: "The background extraction measures heights from, with the arena it found outlined" }) : wait("…"),
        h("figcaption", {}, h("b", {}, "The empty arena. "), "The background heights are measured from, with the arena extraction found outlined in teal; magenta where the camera recorded no depth.")),
      h("figure", { class: "m2-still" },
        s.flatness ? h("img", { src: s.flatness, alt: "How far the empty floor sits above or below a flat plane" }) : wait("…"),
        h("figcaption", {}, h("b", {}, "How flat the floor is. "), `White is flat; red is raised and blue is lower, up to ${legend.flatness_mm || 10} mm. `
          + `Grey is the floor within ${legend.wall_mm || 35} mm of the wall, where it curves up into the wall; it is left out. ${flat}`),
        h("div", { class: "m2-colorbar" },
          h("span", {}, `−${legend.flatness_mm || 10} mm`), h("span", { class: "m2-colorbar-ramp" }), h("span", {}, `+${legend.flatness_mm || 10} mm`))));
  }

  function recordingSection() {
    const recordings = model.get("recordings");
    if (!recordings.length) return null;
    const o = opened();
    const select = h("select", { class: "m2-select", "aria-label": "Recording",
      onchange: (e) => model.send({ action: "pick", id: recordings[e.target.selectedIndex].id }) },
      recordings.map((r) => h("option", { value: r.id, selected: r.id === recording() }, r.meta ? `${r.label} (${r.meta})` : r.label)));
    const notes = [];
    if (o && o.facts.burn_in) {
      notes.push(noteChip("An animal sat still long enough to show in the background. Extraction measures heights "
        + "from the floor there instead, outlined in amber in the still."));
    }
    for (const w of model.get("warnings")) notes.push(noteChip(w, true));
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Recording"),
      h("div", { class: "m2-row m2-row-wide" },
        h("div", {}, h("div", { class: "m2-row-label" }, "Recording to preview"),
          h("div", { class: "m2-row-help" }, "Extracted here as Extract would, with this project's settings. Nothing is saved.")),
        h("div", {}, select)),
      o ? factsLine(o.facts) : null,
      notes.length ? h("div", { class: "m2-notes" }, notes) : null,
      o ? stillFigure(o) : null);
  }

  // ---- the timeline
  // Where a clip around point `p` starts: `limits.lead` seconds before the point's stretch, inside the recording
  // (`_make_clip` in moseq2_app/notebook/preview.py moves a start too near the end back the same way).
  function clipStart(p, total) {
    return Math.max(0, Math.min(Math.max(0, total - limits.seconds), p.time_s - limits.lead));
  }

  function timelineSection() {
    const t = timeline(), o = opened();
    if (!t || !o) return null;
    if (chosenFor !== recording()) { picked = null; zoom = null; chosenFor = recording(); }
    const total = o.facts.seconds;
    const fps = o.facts.fps;
    const stretch = (p) => p.frames / fps;
    const mid = (p) => p.time_s + stretch(p) / 2;
    const all = t.points.filter(Boolean).sort((a, b) => a.time_s - b.time_s);
    const t0 = zoom ? zoom.t0 : 0, t1 = zoom ? zoom.t1 : total;
    const points = all.filter((p) => mid(p) >= t0 && mid(p) <= t1);
    const pick = all.find((p) => p.time_s === picked) || null;
    // the clip shown, when nothing is picked on this page (drawn again, say)
    const shown = clip();
    const chosen = pick ? clipStart(pick, total) : (shown && shown.start_s != null ? shown.start_s : null);
    const declared = LANES.point(t.tethered);
    const lanes = declared.map((lane) => ({ lane, rows: points.map((p) => [mid(p), p[lane.key]]) }));
    const chart = laneChart(lanes, t1 - t0, t0, "How sure extraction was across the recording", true);
    const { svg, X, Ys, axisY } = chart;
    const inside = (time) => time >= t0 && time <= t1;
    if (chosen !== null && inside(chosen)) {
      const end = Math.min(t1, chosen + limits.seconds);
      svg.append(svgEl("rect", { x: X(chosen), y: CH.T, width: Math.max(1, X(end) - X(chosen)), height: axisY - CH.T,
        class: "m2-tl-clip" }));
      svg.append(svgEl("line", { x1: X(chosen), x2: X(chosen), y1: CH.T, y2: axisY, class: "m2-chosen" }));
    }
    const dots = (p, cls, r) => declared.map((lane, i) => {
      const v = p[lane.key];
      if (v === null || v === undefined || lane.ticksOnly) return null;
      return svgEl("circle", { cx: X(mid(p)), cy: Ys[i](v), r, class: cls });
    }).filter(Boolean);
    if (pick && inside(mid(pick))) svg.append(...dots(pick, "m2-picked-dot", 4.5));
    const hover = svgEl("g", { visibility: "hidden" });
    svg.append(hover);
    const select = svgEl("rect", { y: CH.T, height: axisY - CH.T, class: "m2-tl-select", visibility: "hidden" });
    svg.append(select);

    const readoutText = (p) => [`${clockText(mid(p))}`, ...declared.map((lane) => {
      const v = p[lane.key];
      return `${lane.label} ${v === null || v === undefined ? "none" : (lane.text || ((x) => x.toFixed(2)))(v)}`;
    })].join(" · ");
    const idle = "Hover over the timeline to read a point; click to pick it. Drag across a stretch to zoom in.";
    const readout = h("div", { class: `m2-tl-readout${pick ? "" : " idle"}` }, pick ? `Picked: ${readoutText(pick)}` : idle);
    const showHover = (p) => {
      hovered = p ? p.time_s : null;
      if (!p) { hover.setAttribute("visibility", "hidden"); return; }
      hover.replaceChildren(svgEl("line", { x1: X(mid(p)), x2: X(mid(p)), y1: CH.T, y2: axisY, class: "m2-hover-line" }),
        ...dots(p, "m2-hover-dot", 5));
      hover.setAttribute("visibility", "visible");
    };
    const showReadout = (p) => {
      if (p) { readout.textContent = readoutText(p); readout.className = "m2-tl-readout"; }
      else if (pick) { readout.textContent = `Picked: ${readoutText(pick)}`; readout.className = "m2-tl-readout"; }
      else { readout.textContent = idle; readout.className = "m2-tl-readout idle"; }
    };

    const toX = (event) => {
      const box = svg.getBoundingClientRect();
      return ((event.clientX - box.left) / box.width) * CH.W;
    };
    const toTime = (x) => t0 + ((Math.min(Math.max(x, CH.L), CH.W - CH.R) - CH.L) / (CH.W - CH.L - CH.R)) * (t1 - t0);
    // every click takes the nearest point: between points nothing was measured
    const nearest = (x) => points.map((p) => [Math.abs(X(mid(p)) - x), p]).sort((a, b) => a[0] - b[0])[0]?.[1] || null;
    const zoomTo = (a, b) => {
      let lo = Math.max(0, Math.min(a, b)), hi = Math.min(total, Math.max(a, b));
      const least = Math.min(total, ZOOM_LEAST_S);
      if (hi - lo < least) { const c = (lo + hi) / 2; lo = Math.max(0, Math.min(total - least, c - least / 2)); hi = lo + least; }
      zoom = lo <= 0 && hi >= total ? null : { t0: lo, t1: hi };
      if (zoom) model.send({ action: "zoom", from_s: lo, to_s: hi });
      paint();
    };

    let press = null;
    const hit = svgEl("rect", { x: CH.L, y: CH.T, width: CH.W - CH.L - CH.R, height: axisY - CH.T, class: "m2-tl-hit" });
    hit.addEventListener("pointerdown", (event) => {
      press = { x: toX(event), id: event.pointerId };
      holding = true;
      hit.setPointerCapture(event.pointerId);
    });
    hit.addEventListener("pointermove", (event) => {
      const x = toX(event);
      if (press && Math.abs(x - press.x) >= DRAG) {
        const a = Math.max(CH.L, Math.min(press.x, x)), b = Math.min(CH.W - CH.R, Math.max(press.x, x));
        select.setAttribute("x", a);
        select.setAttribute("width", b - a);
        select.setAttribute("visibility", "visible");
        hover.setAttribute("visibility", "hidden");
        return;
      }
      const p = nearest(x);
      if (!p) return;
      showHover(p);
      showReadout(p);
    });
    hit.addEventListener("pointerleave", () => {
      if (press) return;
      showHover(null);
      showReadout(null);
    });
    const release = () => {
      press = null;
      holding = false;
      select.setAttribute("visibility", "hidden");
    };
    hit.addEventListener("pointerup", (event) => {
      if (!press) return;
      const from = press.x, x = toX(event);
      release();
      if (Math.abs(x - from) >= DRAG) { zoomTo(toTime(from), toTime(x)); return; }
      const p = nearest(x);
      if (p) picked = p.time_s;
      paint();
    });
    hit.addEventListener("pointercancel", () => { release(); if (held) paint(); });
    svg.append(hit);
    const still = points.find((p) => p.time_s === hovered);
    if (still) { showHover(still); showReadout(still); }

    const seconds = limits.seconds;
    const button = h("button", { class: "m2-button primary", type: "button", disabled: chosen === null || !pick,
      onclick: () => pick && model.send({ action: "clip", time_s: clipStart(pick, total) }) },
      pick ? `Preview ${seconds} seconds from ${clockText(chosen)}` : `Preview ${seconds} seconds`);
    const span = t1 - t0;
    const pan = (by) => zoomTo(Math.max(0, Math.min(total - span, t0 + by)), Math.max(0, Math.min(total - span, t0 + by)) + span);
    const zoomTools = zoom ? h("span", { class: "m2-tl-zoom" },
      `Showing ${clockText(t0)} to ${clockText(t1)}`,
      h("button", { class: "m2-button quiet", type: "button", disabled: t0 <= 0, onclick: () => pan(-span / 2) }, "◀ Earlier"),
      h("button", { class: "m2-button quiet", type: "button", disabled: t1 >= total, onclick: () => pan(span / 2) }, "Later ▶"),
      h("button", { class: "m2-button quiet", type: "button", onclick: () => { zoom = null; paint(); } }, "Whole recording"))
      : null;
    const read = all.length, length = Math.round(stretch(all[0] || { frames: 0 }) * 10) / 10;
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Where to look"),
      h("div", { class: "m2-section-lead" },
        `At points spread across the recording, a few seconds are extracted, and each trace shows how sure extraction was there. `
        + `Dips, and jumps above the dashed line, are where problems are likely. Click a point to pick it, `
        + `then preview ${seconds} seconds around it. Drag across a stretch to zoom in; it is read at more points.`),
      h("div", { class: "m2-timeline" }, svg),
      readout,
      h("div", { class: "m2-tl-tools" },
        h("span", {}, read < t.total ? `${read} of ${t.total} points read` : `${t.total} points, each ${length} seconds`),
        zoomTools,
        h("span", {}, "Dashed: unsure below 60%, a jump above 45 mm.")),
      h("div", { class: "m2-choose" }, button,
        pick ? h("span", { class: "m2-choose-hint" }, `Around the point at ${clockText(pick.time_s)}.`)
          : h("span", { class: "m2-choose-hint" }, "Click a point on the timeline first.")));
  }

  // ---- the clip: three views playing in step over a chart of their frames
  function readyVideos() {
    return Object.values(videos).filter((v) => v.isConnected && v.readyState >= 1);
  }

  function tick() {
    play.frame = null;
    const vs = readyVideos();
    if (play.playing && vs.length) {
      play.position = vs[0].currentTime;
      for (const v of vs.slice(1)) if (Math.abs(v.currentTime - play.position) > 0.08) v.currentTime = play.position;
    }
    showPlayback();
    if (play.playing && vs.length) play.frame = requestAnimationFrame(tick);
  }

  function setPlaying(on) {
    play.playing = on;
    for (const v of readyVideos()) { if (on) { v.playbackRate = play.rate; v.play().catch(() => {}); } else v.pause(); }
    if (on && play.frame === null) play.frame = requestAnimationFrame(tick);
    showPlayback();
  }

  function seek(t) {
    play.position = t;
    for (const v of readyVideos()) v.currentTime = Math.min(t, v.duration || t);
    showPlayback();
  }

  function showPlayback() {
    const c = clip();
    const ui = play.ui;
    if (ui && ui.button.isConnected && c) {
      ui.button.textContent = play.playing ? "Pause" : "Play";
      ui.button.className = play.playing ? "m2-button m2-play playing" : "m2-button m2-play";
      ui.scrub.value = play.position;
      ui.time.textContent = `${clockText(c.start_s + play.position, true)} into the recording`;
    }
    if (play.head && play.head.isConnected && c && play.X) {
      const x = play.X(c.start_s + play.position);
      play.head.setAttribute("x1", x);
      play.head.setAttribute("x2", x);
    }
  }

  function videoFor(kind, url, label) {
    let v = videos[kind];
    if (!v || v.dataset.url !== url) {
      v = h("video", { class: `m2-preview-video ${kind}`, src: url, loop: true, playsinline: true, preload: "auto", "aria-label": label });
      v.muted = true;
      v.dataset.url = url;
      v.addEventListener("loadedmetadata", () => {
        v.currentTime = Math.min(play.position, v.duration || 0);
        v.playbackRate = play.rate;
        if (play.playing) { v.play().catch(() => {}); if (play.frame === null) play.frame = requestAnimationFrame(tick); }
      });
      videos[kind] = v;
    }
    return v;
  }

  function view(kind, title, text, legend) {
    const c = clip();
    const one = c && movies[c.serial] && movies[c.serial][kind];
    return h("figure", { class: `m2-view ${kind}` },
      h("div", { class: "m2-view-title" }, title),
      one && one.url ? videoFor(kind, one.url, title) : h("div", { class: "m2-clip-wait" }, h("span", { class: "m2-spinner" })),
      h("figcaption", {}, text),
      legend || null);
  }

  function overlayLegend(tethered) {
    const key = (cls, text) => h("span", { class: "m2-key" }, h("span", { class: `m2-key-mark ${cls}` }), text);
    return h("div", { class: "m2-legend m2-view-legend" },
      key("arena", "The arena"),
      tethered ? null : key("whole", "Searching the whole arena"),
      tethered ? null : key("window", "Where the tracker looked"),
      key("animal", "The animal and its centre"),
      key("nodepth", "No depth"),
      h("span", { class: "m2-key" }, h("span", { class: "m2-key-ramp" }), "Height, 0 to 100 mm"));
  }

  function clipSection() {
    const c = clip();
    if (!c) return null;
    const title = `${limits.seconds} seconds from ${clockText(c.start_s)}`;
    if (c.state === "making") {
      return h("div", { class: "m2-section m2-clips" }, h("div", { class: "m2-section-title" }, title),
        h("div", { class: "m2-clip-wait m2-clip-making" }, h("span", { class: "m2-spinner" }),
          `Extracting ${limits.seconds} seconds`));
    }
    if (c.state === "failed") {
      return h("div", { class: "m2-section m2-clips" }, h("div", { class: "m2-section-title" }, title),
        h("div", { class: "m2-clip-wait warn" }, c.text));
    }
    const button = h("button", { class: "m2-button m2-play", type: "button", onclick: () => setPlaying(!play.playing) }, play.playing ? "Pause" : "Play");
    const scrub = h("input", { class: "m2-slider m2-scrub", type: "range", min: 0, max: c.seconds.toFixed(3), step: 0.01,
      value: play.position, "aria-label": "Where the clips are", oninput: (e) => seek(Number(e.target.value)) });
    const time = h("span", { class: "m2-play-time" }, "");
    play.ui = { button, scrub, time };
    const speed = segmentedControl({ label: "Speed", choices: [{ value: 0.25, label: "¼×" }, { value: 0.5, label: "½×" },
      { value: 1, label: "1×" }] }, play.rate, (rate) => { play.rate = rate; for (const v of readyVideos()) v.playbackRate = rate; paint(); });
    const rows = (key) => c.traces[key].map((v, i) => [c.start_s + i / c.fps, v]);
    const lanes = LANES.frame(c.tethered).map((lane) => ({ lane, rows: rows(lane.key) }));
    const chart = laneChart(lanes, c.seconds, c.start_s, "How sure extraction was on each frame of the clip");
    play.X = chart.X;
    play.head = svgEl("line", { y1: CH.T, y2: chart.axisY, class: "m2-tl-playhead" });
    chart.svg.append(play.head);
    const hit = svgEl("rect", { x: CH.L, y: CH.T, width: CH.W - CH.L - CH.R, height: chart.axisY - CH.T, class: "m2-tl-hit" });
    hit.addEventListener("click", (event) => {
      const box = chart.svg.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width) * CH.W;
      seek(Math.max(0, Math.min(c.seconds, ((x - CH.L) / (CH.W - CH.L - CH.R)) * c.seconds)));
    });
    chart.svg.append(hit);
    const section = h("div", { class: "m2-section m2-clips" },
      h("div", { class: "m2-section-title" }, title),
      h("div", { class: "m2-playbar" }, button, scrub, time, speed),
      h("div", { class: "m2-views" },
        view("overlay", "The whole frame", "Heights over the arena, with what extraction found drawn over them.", overlayLegend(c.tethered)),
        h("div", { class: "m2-views-side" },
          view("unrotated", "Centred on the animal", "Cut around the animal, before it is turned."),
          view("final", "The final crop", "Turned to face right and smoothed: what the steps after extraction use."))),
      h("div", { class: "m2-timeline" }, chart.svg));
    showPlayback();
    return section;
  }

  // ---- what to do
  function pointersSection() {
    const pointers = model.get("pointers");
    return h("div", { class: "m2-section m2-pointers" },
      h("div", { class: "m2-section-title" }, "What to do"),
      h("div", { class: "m2-section-lead" }, "If a clip looks wrong, find what looks wrong below."),
      pointers.map((p) => h("div", { class: "m2-pointer" },
        h("div", { class: "m2-pointer-title" }, p.title),
        h("div", { class: "m2-pointer-text" }, p.text),
        h("div", { class: "m2-pointer-links" },
          p.key === "early" ? [h("a", { class: "m2-doc", href: limits.issues, target: "_blank", rel: "noopener" }, "Tell us on GitHub"), " · "] : null,
          h("a", { class: "m2-doc", href: p.link, target: "_blank", rel: "noopener" }, p.page)))));
  }

  function paint() {
    if (holding) { held = true; return; }
    held = false;
    const problem = problemPanel(model.get("problem"));
    root.replaceChildren(...[problem, workingLine(), recordingSection(), timelineSection(), clipSection(),
      model.get("recordings").length ? pointersSection() : null].filter(Boolean));
  }

  model.on("msg:custom", onMessage);
  model.on("change:clip", () => {
    const c = clip();
    if (!c || c.state !== "ready") { for (const k of Object.keys(videos)) delete videos[k]; }
    Object.assign(play, { position: 0, playing: true });
    paint();
  });
  for (const name of ["recordings", "recording", "opened", "warnings", "timeline", "working", "problem"]) {
    model.on(`change:${name}`, () => paint());
  }
  model.send({ action: "media" });
  paint();
  return () => {
    model.off("msg:custom", onMessage);
    if (play.frame !== null) cancelAnimationFrame(play.frame);
    for (const s of Object.values(stills)) for (const url of Object.values(s)) URL.revokeObjectURL(url);
    for (const serial of Object.keys(movies)) dropMovies(serial);
    root.remove();
  };
}

export default { render };
