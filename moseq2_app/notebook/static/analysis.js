// Step 9, Analysis: what is computed (a row for each part, the crowd movies with a bar while they render),
// then the dashboard: the syllables (name each one, watch its crowd movie once it is ready), how the groups
// differ, how syllables follow each other in each group, the recordings' fingerprints and the syllables as a
// tree, each drawn from the numbers the analysis saved beside its figure. While Fit model hasn't been run the
// step waits, saying so, and shows nothing else; while it is out of date or running, the step shows what it
// computed before and its button asks first whether to go ahead. State from Python:
// `status`, `parts`, `run`, `lines`, `problem`, `results`, `names`, `labeler`, `decision`, `movies` and
// `figures`. The page sends `start`, `stop`, `go_ahead`, `cancel`, `name` (as a name is typed), `movie` (the
// movie's bytes come back), `clear_names` and `not_now`.

// Each group's colour in "How the groups differ" and the fingerprints, in order (the prototype's two first),
// cycled past six; the saved figures use the same (moseq2_viz.steps.GROUP_COLORS).
const GROUP_COLORS = ["#3987e5", "#d95926", "#2aa654", "#9b5fd0", "#00a0ce", "#c69214"];

// The page's navy as red, green and blue, for the fingerprints' cells (--m2-navy).
const NAVY_RGB = [82, 121, 193];

// The spinner of a part being computed: a full ring that shows on a light or a dark page, the phase's colour
// turning on it.
const SPINNER = "width: 16px; height: 16px; flex: 0 0 16px; box-sizing: border-box; border-width: 2.5px; "
  + "border-color: var(--m2-rule-strong); border-top-color: var(--m2-phase)";

// How long, in milliseconds, after the last key a name is saved.
const SAVE_AFTER = 600;

// What each part's row says, by its state: as last read (`current`, `stale`, `none`) or in a run.
const PART_TEXT = { current: "up to date", done: "up to date", stale: "out of date", none: "not computed yet",
  waiting: "waiting", running: "computing", stopped: "stopped", failed: "not finished" };

const FIGURE_SECTIONS = [
  { key: "fingerprints", title: "Behavioral summary", draw: (d) => fingerprintChart(d),
    lead: "One row per recording, grouped: how each measure of the mouse's movement was spread, beside how often it used each syllable." },
  { key: "dendrogram", title: "Syllables that move alike", draw: (d) => treeChart(d),
    lead: "Syllables joined lower down the tree move more alike." },
];

// What the fingerprints' colours mean (Claude's draft; the saved figure says the same,
// moseq2_viz.steps.FINGERPRINT_CAPTION).
const FINGERPRINT_CAPTION = "A stronger blue is more often, for that recording (each row is scaled on its own).";

// The Syllables table's columns with a name box, wide enough that no heading wraps.
const LABELER_COLUMNS = "grid-template-columns: 70px 1fr 90px 120px 110px";

// The Syllables table's lead: how its rows are ordered, and what Usage is (Claude's draft, for John).
const USAGE_LEAD = "The most used first. Usage is how often a syllable occurs, as a share of all the syllables performed.";

const RUN_LABELS = { first: "Analyze", again: "Compute again", stale: "Compute again",
  note: "Every result is also saved as tables and figures in the model's folder." };

function section(title, lead, ...body) {
  // each section after the syllables sits in its own container, so it draws the rule above itself
  return h("div", { class: "m2-section", style: "border-top: 1px solid var(--m2-rule)" },
    h("div", { class: "m2-section-title" }, title),
    lead ? h("div", { class: "m2-section-lead" }, lead) : null, body);
}

function recordings(n) {
  return `${n} recording${n === 1 ? "" : "s"}`;
}

// A round step for an axis: 1, 2, 2.5 or 5 times a power of ten, dividing `span` into at most `most` steps
// (the saved figures' rule, moseq2_viz.steps._nice_step).
function niceStep(span, most) {
  if (!(span > 0)) return 1;
  const power = Math.pow(10, Math.floor(Math.log10(span / most)));
  for (const m of [1, 2, 2.5, 5, 10]) if (span / (m * power) <= most + 1e-9) return m * power;
  return 10 * power;
}

// An axis from 0: its ticks at round values, the last at or above `max`.
function niceScale(max, most) {
  const step = niceStep(max, most);
  const n = Math.max(1, Math.ceil(max / step - 1e-9));
  const ticks = [];
  for (let i = 0; i <= n; i += 1) ticks.push(Number((i * step).toFixed(10)));
  return { ticks, top: ticks[ticks.length - 1] };
}

// The round values between `low` and `high`, about `most` of them.
function innerTicks(low, high, most) {
  if (!(high > low)) return [];
  const step = niceStep(high - low, most);
  const ticks = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + 1e-9; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

// A number as an axis says it: no trailing zeros, no rounding noise.
function tickText(v) {
  return String(Number(v.toFixed(6)));
}

function percentText(v) {
  return `${tickText(v * 100)}%`;
}

// `text` cut to `most` characters.
function cut(text, most) {
  return text.length <= most ? text : `${text.slice(0, most - 1)}…`;
}

// A part's mark: a tick when up to date, a spinner while computed, "!" when out of date or cut short, and an
// empty ring when not computed yet.
function partSymbol(state) {
  if (state === "running") return h("span", { class: "m2-spinner", "aria-hidden": "true", style: SPINNER });
  if (state === "current" || state === "done") return h("span", { class: `m2-symbol-inline ${STATUS.good.cls}` }, STATUS.good.symbol);
  if (state === "stale" || state === "stopped" || state === "failed") {
    return h("span", { class: `m2-symbol-inline ${STATUS.warning.cls}` }, STATUS.warning.symbol);
  }
  return h("span", { "aria-hidden": "true", style: "display: inline-block; box-sizing: border-box; width: 16px; height: 16px; "
    + "margin-left: 1px; border-radius: 999px; border: 1.5px solid var(--m2-rule-strong)" });
}

function partRow(part, item) {
  const state = item ? item.state : part.state;
  const counting = part.key === "crowd_movies" && state === "running" && item.total;
  const percent = counting ? Math.min(100, Math.round((100 * (item.done || 0)) / item.total)) : 0;
  return h("div", { class: "m2-job", style: "grid-template-columns: 20px 330px 1fr" },
    partSymbol(state),
    h("span", { class: "m2-job-name", style: "white-space: nowrap; overflow: hidden; text-overflow: ellipsis" }, part.name),
    h("span", { class: "m2-check-meta" }, counting ? `rendering, ${item.done || 0} of ${item.total}` : PART_TEXT[state] || ""),
    counting ? h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0,
      "aria-valuemax": 100, "aria-label": part.name }, h("span", { style: `width: ${percent}%` })) : null);
}

// "Computed": the step's status, or, while it runs, how many parts are done; then each part's row.
function computed(status, parts, run) {
  const running = run.state === "running";
  const items = running ? run.items || {} : {};
  const done = Object.values(items).filter((i) => i.state === "done").length;
  const s = status.state === "current" ? STATUS.good : STATUS.warning;
  return h("div", { class: "m2-status" },
    h("div", { class: "m2-status-head" }, h("div", { class: "m2-section-title" }, "Computed")),
    running
      ? h("div", { class: "m2-status-line", style: "display: flex; align-items: center; gap: 10px" },
        h("span", { class: "m2-spinner", "aria-hidden": "true", style: SPINNER }),
        `Analyzing on ${run.where}: ${done} of ${Object.keys(items).length} parts done. You can keep using the notebook.`)
      : h("div", { class: "m2-status-line" }, h("span", { class: `m2-symbol-inline ${s.cls}` }, s.symbol), status.text),
    run.state === "stopped" ? h("div", { class: "m2-status-note" }, `Stopped at ${run.finished_at}. The parts done are kept.`) : null,
    parts.length ? h("div", { class: "m2-joblist" }, parts.map((p) => partRow(p, running ? items[p.key] : null))) : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings", style: "padding: 0 18px" }, seen.map((t) => h("span", { class: "m2-note warn" }, t)));
}

// The share of frames of the `k` most used syllables in each group: bars side by side, a whisker for the
// standard error.
function groupBars(r, k) {
  const W = 640, H = 210, L = 40, R = 8, T = 12, B = 30;
  const g = r.groups;
  const shown = r.syllables.slice(0, k);
  const color = (j) => GROUP_COLORS[j % GROUP_COLORS.length];
  const max = Math.max(...g.flatMap((x) => shown.map((_, i) => r.usage[x].mean[i] + r.usage[x].sem[i]))) || 1;
  const { ticks, top } = niceScale(max, 5);
  const slot = (W - L - R) / shown.length;
  const bw = (slot - 6) / g.length;
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const svg = svgRoot(W, H, "Share of frames for each syllable, by group");
  for (const v of ticks) {
    svgNode(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "m2-grid" });
    svgNode(svg, "text", { x: L - 6, y: y(v) + 4, class: "m2-tick", "text-anchor": "end" }, percentText(v));
  }
  shown.forEach((s, i) => {
    g.forEach((grp, j) => {
      const m = r.usage[grp].mean[i], e = r.usage[grp].sem[i];
      const x0 = L + i * slot + 3 + j * bw;
      const rect = svgNode(svg, "rect", { x: x0, y: y(m), width: Math.max(bw - 1, 1), height: H - B - y(m), rx: 2,
        style: `fill: ${color(j)}` });
      svgNode(rect, "title", {}, `Syllable ${s}, ${grp}: ${(m * 100).toFixed(1)}% of frames`);
      svgNode(svg, "line", { x1: x0 + bw / 2, x2: x0 + bw / 2, y1: y(m + e), y2: y(Math.max(m - e, 0)), class: "m2-whisker" });
    });
    svgNode(svg, "text", { x: L + i * slot + slot / 2, y: H - 12, class: "m2-tick", "text-anchor": "middle" }, String(s));
  });
  return h("div", {}, svg, h("div", { class: "m2-legend" },
    g.map((grp, j) => h("span", {}, h("span", { class: "m2-swatch", style: `background: ${color(j)}` }),
      `${grp} (${recordings(r.usage[grp].n)})`)),
    h("span", {}, "Bars: share of frames; lines: standard error. Syllables are numbered along the bottom.")));
}

// How often one syllable follows another, in one group: a stronger blue is more often.
function transitionGrid(r, grp) {
  const M = r.transitions[grp];
  const S = r.transition_syllables;
  const n = S.length, c = 24, pad = 26;
  const svg = svgRoot(pad + n * c + 4, pad + n * c + 4, `How often one syllable follows another in ${grp}`);
  svg.setAttribute("class", "m2-chart m2-heat");
  const max = Math.max(...M.flat()) || 1;
  S.forEach((s, i) => {
    svgNode(svg, "text", { x: pad - 4, y: pad + i * c + c / 2 + 4, class: "m2-tick", "text-anchor": "end" }, String(s));
    svgNode(svg, "text", { x: pad + i * c + c / 2, y: pad - 6, class: "m2-tick", "text-anchor": "middle" }, String(s));
    S.forEach((t, j) => {
      const rect = svgNode(svg, "rect", { x: pad + j * c, y: pad + i * c, width: c - 2, height: c - 2, rx: 2,
        class: "m2-heat-cell", style: `fill-opacity: ${0.06 + 0.94 * (M[i][j] / max)}` });
      svgNode(rect, "title", {}, `${s} then ${t}: ${(M[i][j] * 100).toFixed(0)}% of the time`);
    });
  });
  return h("figure", { class: "m2-heat-fig" }, svg, h("figcaption", {}, grp));
}

// One run of rows in one group, for each group in turn: {group, first, count}.
function groupBlocks(rows) {
  const blocks = [];
  rows.forEach((row, i) => {
    const last = blocks[blocks.length - 1];
    if (last && last.group === row.group) last.count += 1;
    else blocks.push({ group: row.group, first: i, count: 1 });
  });
  return blocks;
}

// One panel's cells for one group's rows, as an image: a pixel per cell, the page's navy as strong as the value.
function heatImage(values, first, count) {
  const columns = values[0] ? values[0].length : 0;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(columns, 1);
  canvas.height = Math.max(count, 1);
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(canvas.width, canvas.height);
  for (let r = 0; r < count; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const at = 4 * (r * canvas.width + c);
      pixels.data.set([...NAVY_RGB, Math.round(255 * Math.max(0, Math.min(1, values[first + r][c])))], at);
    }
  }
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}

// The fingerprints (moseq2_viz.steps.fingerprint_data): a heat map per measure, a row per recording, the groups
// apart and named on the left in their colours, a stronger blue where the recording spends more of its time.
function fingerprintChart(d) {
  const rows = d.rows, panels = d.panels, groups = d.groups;
  const W = 780, L = 118, GAP = 10, T = 22, AXIS = 38, BETWEEN = 4;
  const rowH = Math.max(3, Math.min(16, 240 / Math.max(rows.length, 1)));
  const blocks = groupBlocks(rows);
  const top = (b) => T + blocks[b].first * rowH + b * BETWEEN;
  const plotH = rows.length * rowH + (blocks.length - 1) * BETWEEN;
  const H = T + plotH + AXIS;
  const pw = (W - L - GAP * (panels.length - 1)) / panels.length;
  const color = (g) => GROUP_COLORS[Math.max(groups.indexOf(g), 0) % GROUP_COLORS.length];
  const svg = svgRoot(W, H, "Each recording's fingerprint: how each measure of its movement was spread, and how often it used each syllable");
  svg.setAttribute("style", "max-width: 100%");
  panels.forEach((panel, k) => {
    const px = L + k * (pw + GAP);
    svgNode(svg, "text", { x: px + pw / 2, y: T - 8, class: "m2-chart-label", "text-anchor": "middle" }, panel.title);
    blocks.forEach((block, b) => {
      svgNode(svg, "rect", { x: px, y: top(b), width: pw, height: block.count * rowH, style: "fill: var(--m2-wash)" });
      svgNode(svg, "image", { x: px, y: top(b), width: pw, height: block.count * rowH, preserveAspectRatio: "none",
        href: heatImage(panel.values, block.first, block.count), style: "image-rendering: pixelated" });
    });
    const base = T + plotH;
    const columns = panel.values[0] ? panel.values[0].length : 0;
    let ticks = [];
    if (panel.range) {
      const [low, high] = panel.range;
      ticks = innerTicks(low, high, 4).map((v) => [px + ((v - low) / (high - low)) * pw, tickText(v)]);
    } else if (panel.syllables && panel.syllables.length) {
      const s = panel.syllables;
      const step = Math.max(1, Math.ceil(niceStep(Math.max(s[s.length - 1] - s[0], 1), 4)));
      ticks = s.map((v, i) => [v, i]).filter(([v]) => v % step === 0)
        .map(([v, i]) => [px + ((i + 0.5) / Math.max(columns, 1)) * pw, String(v)]);
    }
    // a measure's ticks right at a panel's edge would run into the next panel; each syllable's sits on its column
    for (const [x, text] of ticks.filter(([x]) => !panel.range || (x >= px + 4 && x <= px + pw - 4))) {
      svgNode(svg, "line", { x1: x, x2: x, y1: base, y2: base + 4, class: "m2-grid" });
      svgNode(svg, "text", { x, y: base + 15, class: "m2-tick", "text-anchor": "middle" }, text);
    }
    svgNode(svg, "text", { x: px + pw / 2, y: base + 31, class: "m2-tick", "text-anchor": "middle" }, panel.axis);
  });
  blocks.forEach((block, b) => {
    const mid = top(b) + (block.count * rowH) / 2;
    svgNode(svg, "rect", { x: L - 8, y: top(b), width: 3, height: block.count * rowH, rx: 1, style: `fill: ${color(block.group)}` });
    const label = svgNode(svg, "text", { x: L - 14, y: mid + 4, class: "m2-chart-label", "text-anchor": "end" }, cut(block.group, 14));
    svgNode(label, "title", {}, block.group);
  });
  rows.forEach((row, i) => {
    const b = blocks.findIndex((block) => i >= block.first && i < block.first + block.count);
    const hit = svgNode(svg, "rect", { x: L, y: top(b) + (i - blocks[b].first) * rowH, width: W - L, height: rowH,
      style: "fill: transparent" });
    svgNode(hit, "title", {}, `${row.recording} (${row.group})`);
  });
  const counts = Object.fromEntries(groups.map((g) => [g, rows.filter((row) => row.group === g).length]));
  return h("div", {}, svg, h("div", { class: "m2-legend" },
    groups.map((g) => h("span", {}, h("span", { class: "m2-swatch", style: `background: ${color(g)}` }),
      `${g} (${recordings(counts[g])})`)),
    h("span", {}, FINGERPRINT_CAPTION)));
}

// A leaf of the tree: the syllable's number, then its name when it has one.
function leafText(s, names) {
  const name = names[String(s)];
  return name ? `${s} ${name}` : String(s);
}

// The syllables as a tree (moseq2_viz.steps.tree_data): joined lower down when they move more alike, each leaf a
// syllable, side by side while the numbers fit and turned upright otherwise.
function treeChart(d) {
  const leaves = d.leaves, names = d.names || {};
  const n = Math.max(leaves.length, 1);
  const W = 780, L = 44, R = 8, T = 10, PH = 200;
  const slot = (W - L - R) / n;
  const labels = leaves.map((s) => leafText(s, names));
  const upright = !Object.keys(names).length && slot >= 18;
  const longest = Math.min(22, Math.max(1, ...labels.map((text) => text.length)));
  const B = upright ? 26 : longest * 6.4 + 16;
  const H = T + PH + B;
  const { ticks, top } = niceScale(d.height || 1, 4);
  const x = (v) => L + (v / (10 * n)) * (W - L - R);  // leaf i at 10 i + 5, as scipy places it
  const y = (v) => T + (1 - v / top) * PH;
  const svg = svgRoot(W, H, "The syllables as a tree, joined lower down when they move more alike");
  svg.setAttribute("style", "max-width: 100%");
  for (const v of ticks) {
    svgNode(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "m2-grid" });
    svgNode(svg, "text", { x: L - 6, y: y(v) + 4, class: "m2-tick", "text-anchor": "end" }, tickText(v));
  }
  svgNode(svg, "text", { x: 12, y: T + PH / 2, class: "m2-tick", "text-anchor": "middle",
    transform: `rotate(-90 12 ${T + PH / 2})` }, "Distance");
  for (const [xs, ys] of d.links) {
    svgNode(svg, "polyline", { points: xs.map((v, k) => `${x(v)},${y(ys[k])}`).join(" "), class: "m2-line",
      style: "stroke-width: 1.5" });
  }
  labels.forEach((text, i) => {
    const cx = L + (i + 0.5) * slot, base = T + PH;
    const label = upright
      ? svgNode(svg, "text", { x: cx, y: base + 16, class: "m2-tick", "text-anchor": "middle" }, text)
      : svgNode(svg, "text", { x: cx + 4, y: base + 8, class: "m2-tick", "text-anchor": "end",
        transform: `rotate(-90 ${cx + 4} ${base + 8})` }, cut(text, 22));
    svgNode(label, "title", {}, names[String(leaves[i])] ? `Syllable ${text}` : `Syllable ${leaves[i]}`);
  });
  return svg;
}

// Running: where, that it runs inside the notebook, and Stop. Otherwise the run footer.
function analysisFooter(status, parts, run, onStart, onStop, onAnswer) {
  if (run.state === "running") {
    return h("div", { class: "m2-footer dirty" },
      h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" }, `Analyzing on ${run.where}`),
        "This runs inside this notebook: closing the notebook or restarting its kernel stops it, and the parts done are kept."),
      h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop")));
  }
  // waiting for Fit model with no part computed yet: the button still names the first run
  const none = status.state === "blocked" && parts.every((p) => p.state === "none");
  return runFooter(none ? { ...status, state: "none" } : status, run, RUN_LABELS, onStart, onAnswer);
}

function render({ model, el }) {
  const root = h("div", { class: `m2 phase-${model.get("phase") || "analysis"}` });
  // Each part of the page repaints on its own, so a name being typed and a movie playing carry on through a run.
  const head = h("div", {}), table = h("div", {}), charts = h("div", {}), figures = h("div", {}), foot = h("div", {});
  root.append(head, table, charts, figures, foot);
  el.append(root);

  const boxes = new Map();     // each syllable's name box, kept across repaints so typing carries on
  const pending = new Map();   // each name typed and not yet saved, by syllable: its timer
  const cells = new Map();     // each syllable's crowd movie cell in the table
  const slots = new Map();     // each syllable's place for its movie, under its row
  const clips = new Map();     // each movie asked for, as a URL to play; "" when there is none to watch
  const videos = new Map();    // each movie's <video>, kept across repaints so playback carries on
  const watching = new Set();
  let scroll = 0;              // the syllables list's scroll position, kept across repaints
  let lastRun = model.get("run").state;

  const focused = () => (el.getRootNode().activeElement || document.activeElement);

  function forget(s) {
    if (clips.get(s)) URL.revokeObjectURL(clips.get(s));
    clips.delete(s);
    videos.delete(s);
    watching.delete(s);
  }

  // ---- names
  function save(s) {
    clearTimeout(pending.get(s));
    pending.delete(s);
    const box = boxes.get(s);
    if (box) model.send({ action: "name", syllable: s, name: box.value.trim() });
  }

  function later(s) {
    clearTimeout(pending.get(s));
    pending.set(s, setTimeout(() => save(s), SAVE_AFTER));
  }

  function nameBox(s) {
    let box = boxes.get(s);
    if (!box) {
      box = h("input", { class: "m2-input m2-text", type: "text", placeholder: "name it", "aria-label": `Name of syllable ${s}`,
        oninput: () => later(s), onchange: () => save(s) });
      boxes.set(s, box);
    }
    return box;
  }

  // A saved name reaches each box not being typed in.
  function fillNames() {
    const names = model.get("names");
    const active = focused();
    for (const [s, box] of boxes) if (!pending.has(s) && box !== active) box.value = names[String(s)] || "";
  }

  // ---- crowd movies
  function rendering() {
    const run = model.get("run");
    const item = (run.items || {}).crowd_movies;
    return run.state === "running" && !!item && (item.state === "waiting" || item.state === "running");
  }

  function movieOf(s) {
    const url = clips.get(s);
    if (url === "") return h("span", { class: "m2-note warn" }, "This crowd movie can't be found; Compute again renders it again.");
    if (!videos.has(s)) {
      const v = h("video", { class: "m2-video", src: url, controls: true, autoplay: true, loop: true, playsinline: true,
        style: "width: 320px", "aria-label": `Crowd movie of syllable ${s}` });
      v.muted = true;
      videos.set(s, v);
    }
    return videos.get(s);
  }

  function paintMovie(s) {
    const cell = cells.get(s), slot = slots.get(s);
    if (!cell) return;
    const ready = model.get("movies").includes(s);
    const shown = ready && watching.has(s);
    cell.replaceChildren(ready
      ? h("button", { class: "m2-button quiet", type: "button", "aria-expanded": shown ? "true" : "false",
        onclick: () => watch(s) }, shown ? "Hide" : "Watch")
      : h("span", { class: "m2-check-meta" }, rendering() ? "rendering…" : "not rendered"));
    const there = shown && clips.has(s);
    slot.replaceChildren(...(there ? [movieOf(s)] : []));
    slot.style.display = there ? "" : "none";
  }

  function paintMovies() {
    for (const s of cells.keys()) paintMovie(s);
  }

  function watch(s) {
    if (watching.has(s)) {
      watching.delete(s);
    } else {
      watching.add(s);
      if (!clips.has(s)) model.send({ action: "movie", syllable: s });
    }
    paintMovie(s);
  }

  // ---- the parts of the page
  function paintHead() {
    root.className = `m2 phase-${model.get("phase") || "analysis"}`;
    const status = model.get("status");
    const run = model.get("run");
    head.replaceChildren(...[
      problemPanel(model.get("problem")),
      !status.state ? null : status.blocked ? statusBand(status) : computed(status, model.get("parts"), run),
      status.blocked ? null : runWarnings(run, model.get("lines")),
    ].filter(Boolean));
  }

  function paintTable() {
    const r = model.get("results");
    cells.clear();
    slots.clear();
    if (!r.syllables || !r.syllables.length) {
      table.replaceChildren();
      return;
    }
    const active = focused();
    const typing = [...boxes.values()].includes(active) ? [active, active.selectionStart, active.selectionEnd] : null;
    const labeler = model.get("labeler");
    const columns = labeler ? LABELER_COLUMNS : "grid-template-columns: 70px 110px 120px 1fr";
    const headings = labeler ? ["Syllable", "Name", "Usage", "Median length", "Crowd movie"]
      : ["Syllable", "Usage", "Median length", "Crowd movie"];
    const rows = r.syllables.map((s, i) => {
      const cell = h("span", {});
      const slot = h("div", { style: "grid-column: 1 / -1; display: none" });
      cells.set(s, cell);
      slots.set(s, slot);
      return h("div", { class: "m2-syll-row", style: columns },
        h("span", { class: "m2-syll-num" }, String(s)),
        labeler ? nameBox(s) : null,
        h("span", {}, `${(r.occurrences[i] * 100).toFixed(1)}%`),
        h("span", {}, `${r.durations[i].toFixed(2)} s`),
        cell, slot);
    });
    const plan = h("div", { class: "m2-plan", onscroll: (e) => { scroll = e.target.scrollTop; } },
      h("div", { class: "m2-syll-row m2-plan-head", style: columns },
        headings.map((t) => h("span", { class: "m2-sort", style: "white-space: nowrap" }, t))),
      rows);
    const decision = model.get("decision");
    table.replaceChildren(h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Syllables"),
      decision && decision.title ? h("div", { class: "m2-detail warn", role: "alert", style: "margin: 0 0 12px 0" },
        h("div", { class: "m2-detail-title" }, decision.title),
        h("div", {}, decision.text),
        h("div", { class: "m2-buttons", style: "margin-top: 10px" }, decision.choices.map((c, i) => h("button", {
          class: i === 0 ? "m2-button primary" : "m2-button", type: "button",
          onclick: () => model.send({ action: c.action }) }, c.label)))) : null,
      h("div", { class: "m2-section-lead" }, labeler
        ? `${USAGE_LEAD} Name each one as you watch its crowd movie; names are saved as you type.`
        : USAGE_LEAD),
      plan));
    plan.scrollTop = scroll;
    fillNames();
    paintMovies();
    if (typing && typing[0].isConnected) {
      typing[0].focus({ preventScroll: true });
      typing[0].setSelectionRange(typing[1], typing[2]);
    }
  }

  function paintCharts() {
    const r = model.get("results");
    if (!r.syllables || !r.syllables.length) {
      charts.replaceChildren();
      return;
    }
    const k = Math.min(r.group_chart || r.syllables.length, r.syllables.length);
    const t = r.transition_syllables.length;
    charts.replaceChildren(...[
      r.groups.length > 1 ? section("How the groups differ",
        `How much of the time each group spends in each syllable, for the ${k} most used.`, groupBars(r, k)) : null,
      t ? section("Transitions",
        `How often each syllable (row) is followed by each other syllable (column), for the ${t} most used; a stronger blue is more often.`,
        h("div", { class: "m2-heat-row" }, r.groups.map((g) => transitionGrid(r, g)))) : null,
    ].filter(Boolean));
  }

  function paintFigures() {
    const shown = model.get("figures");
    figures.replaceChildren(...FIGURE_SECTIONS.filter((f) => shown[f.key]).map((f) => {
      let drawn = null;
      try {
        drawn = f.draw(shown[f.key]);
      } catch (error) {
        // Claude's draft
        drawn = h("span", { class: "m2-note warn" }, `This chart couldn't be drawn here (${error.message}). Its figure is saved in the plots folder of the model's folder.`);
      }
      return section(f.title, f.lead, drawn);
    }));
  }

  function paintFoot() {
    const status = model.get("status");
    if (!status.state || status.blocked) {
      foot.replaceChildren();
      return;
    }
    foot.replaceChildren(analysisFooter(status, model.get("parts"), model.get("run"),
      () => model.send({ action: "start", settings: {} }), () => model.send({ action: "stop" }),
      (action) => model.send({ action })));
  }

  function onRun() {
    const state = model.get("run").state;
    // a run renders the movies again: those asked for before are let go
    if (state === "running" && lastRun !== "running") for (const s of [...clips.keys()]) forget(s);
    lastRun = state;
    paintHead();
    paintFoot();
    paintMovies();
  }

  function onMovies() {
    const ready = model.get("movies");
    for (const s of [...clips.keys()]) if (!ready.includes(s)) forget(s);
    paintMovies();
  }

  function onMessage(msg, buffers) {
    if (!msg || msg.movie === undefined) return;
    const s = msg.movie;
    if (clips.get(s)) URL.revokeObjectURL(clips.get(s));
    videos.delete(s);
    clips.set(s, !msg.missing && buffers && buffers.length
      ? URL.createObjectURL(new Blob([buffers[0]], { type: "video/mp4" })) : "");
    paintMovie(s);
  }

  model.on("msg:custom", onMessage);
  for (const name of ["status", "parts", "lines", "problem", "phase"]) model.on(`change:${name}`, paintHead);
  model.on("change:status", paintFoot);
  model.on("change:parts", paintFoot);
  model.on("change:run", onRun);
  model.on("change:results", () => { paintTable(); paintCharts(); });
  model.on("change:labeler", paintTable);
  model.on("change:decision", paintTable);
  model.on("change:names", fillNames);
  model.on("change:movies", onMovies);
  model.on("change:figures", paintFigures);
  paintHead();
  paintTable();
  paintCharts();
  paintFigures();
  paintFoot();
  return () => {
    model.off("msg:custom", onMessage);
    for (const s of [...pending.keys()]) save(s);
    for (const s of [...clips.keys()]) forget(s);
    root.remove();
  };
}

export default { render };
