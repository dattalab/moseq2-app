// Step 10, Analysis: what is computed (a row for each part), then how the groups compare, every syllable labelled
// with its name from the Name syllables step: the comparison settings with the Export button, how the groups
// differ syllable by syllable in the measure chosen, the behavioral summary, each group's transitions in the order
// of the communities, and the syllables that move alike. Every mark gives its numbers on hover. While Fit model
// hasn't been run the step waits, saying so, and shows nothing else; while it is out of date or running, the step
// shows what it computed before and its button asks first whether to go ahead. State from Python: `status`,
// `parts`, `run`, `lines`, `problem`, `views` (moseq2_viz.project.views), `controls`, `values`, `figures` and
// `exportable`. The page sends `start`, `stop`, `go_ahead`, `cancel`, `export` and `view` (`key`, `value`: a view
// setting chosen), and draws the views again as Python sends them back; while the status shows a run of Analysis
// going on elsewhere (`status.elsewhere`, the command line's), it sends `poll` every 3 seconds until that run ends.

// Each group's colour, in the groups' order; the seventh group takes the first colour again with another marker,
// and so on. The saved figures use the same (moseq2_viz.steps.GROUP_COLORS, moseq2_viz.analysis_figures.MARKERS).
const GROUP_COLORS = ["#3987e5", "#d95926", "#199e70", "#d14fbd", "#b08a00", "#6c5bd6"];
const MARKS = ["circle", "square", "diamond", "triangle", "down", "plus"];

// The page's navy as red, green and blue, for the heat maps' cells (--m2-navy).
const NAVY_RGB = [82, 121, 193];

// The spinner of a part being computed: a full ring that shows on a light or a dark page, the phase's colour
// turning on it.
const SPINNER = "width: 16px; height: 16px; flex: 0 0 16px; box-sizing: border-box; border-width: 2.5px; "
  + "border-color: var(--m2-rule-strong); border-top-color: var(--m2-phase)";

// What each part's row says, by its state: as last read (`current`, `stale`, `none`) or in a run.
const PART_TEXT = { current: "up to date", done: "up to date", stale: "out of date", none: "not computed yet",
  waiting: "waiting", running: "computing", stopped: "stopped", failed: "not finished" };

const RUN_LABELS = { first: "Analyze", again: "Compute again", stale: "Compute again",
  note: "Every result is also saved as tables and figures in the model's folder." };

// The comparison settings, in the order the page shows them.
const COMPARISON = ["point_estimate", "spread", "show_recordings", "test", "post_hoc", "correction"];

// What the leads call each choice (Claude's drafts, for John).
const POINT_NAMES = { mean: "mean", median: "median" };
const SPREAD_NAMES = { sem: "standard error of the mean", iqr: "interquartile range",
  tukey: "1.5 times the interquartile range (Tukey's whiskers)", middle_95: "middle 95% of the recordings" };
const CORRECTION_NAMES = { bh: "Benjamini-Hochberg", holm: "Holm", none: "no correction" };
const POST_HOC_NAMES = { welch: "Welch's t-test", tukey: "Tukey's HSD", dunn: "Dunn's test" };

// What the fingerprints' colours mean (Claude's draft; the saved figure says the same,
// moseq2_viz.steps.FINGERPRINT_CAPTION).
const FINGERPRINT_CAPTION = "A stronger blue is more often, for that recording (each row is scaled on its own).";

// ---- numbers as the page says them

function recordings(n) {
  return `${n} recording${n === 1 ? "" : "s"}`;
}

// A value with about three significant figures, no rounding noise; a dash for none.
function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a === 0) return "0";
  return String(Number(v.toPrecision(2)));
}

// A value with its unit: "3.2% of frames", "0.41 s".
function withUnit(v, unit) {
  if (!unit) return fmt(v);
  return unit.startsWith("%") ? `${fmt(v)}${unit}` : `${fmt(v)} ${unit}`;
}

function pText(p) {
  if (p === null || p === undefined) return "not tested";
  if (p < 0.001) return p.toExponential(1);
  return p.toFixed(3);
}

function percent(v) {
  return `${fmt(100 * v)}%`;
}

// A round step for an axis: 1, 2, 2.5 or 5 times a power of ten, dividing `span` into at most `most` steps
// (the saved figures' rule, moseq2_viz.steps._nice_step).
function niceStep(span, most) {
  if (!(span > 0)) return 1;
  const power = Math.pow(10, Math.floor(Math.log10(span / most)));
  for (const m of [1, 2, 2.5, 5, 10]) if (span / (m * power) <= most + 1e-9) return m * power;
  return 10 * power;
}

// An axis over `low` to `high` (each widened to take in 0): its round ticks, the first at or below and the last at
// or above.
function niceRange(low, high, most) {
  const lo = Math.min(0, low), hi = Math.max(0, high);
  const step = niceStep(hi - lo || 1, most);
  const first = Math.floor(lo / step + 1e-9) * step;
  const last = Math.max(Math.ceil(hi / step - 1e-9) * step, first + step);
  const ticks = [];
  for (let v = first; v <= last + step / 2; v += step) ticks.push(Number(v.toFixed(10)));
  return { ticks, low: ticks[0], high: ticks[ticks.length - 1] };
}

// The round values between `low` and `high`, about `most` of them.
function innerTicks(low, high, most) {
  if (!(high > low)) return [];
  const step = niceStep(high - low, most);
  const ticks = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + 1e-9; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

function tickText(v) {
  return String(Number(v.toFixed(6)));
}

// `text` cut to `most` characters.
function cut(text, most) {
  return text.length <= most ? text : `${text.slice(0, most - 1)}…`;
}

// A syllable as the page names it: its number, then its name when it has one.
function syllableText(s, names) {
  const name = names[String(s)];
  return name ? `${s} ${name}` : String(s);
}

// ---- marks

const colorOf = (i) => GROUP_COLORS[i % GROUP_COLORS.length];
const markOf = (i) => MARKS[Math.floor(i / GROUP_COLORS.length) % MARKS.length];

const SHAPES = {
  diamond: [[0, -1.3], [1.3, 0], [0, 1.3], [-1.3, 0]],
  triangle: [[0, -1.3], [1.2, 1], [-1.2, 1]],
  down: [[0, 1.3], [1.2, -1], [-1.2, -1]],
  plus: [[-0.4, -1.2], [0.4, -1.2], [0.4, -0.4], [1.2, -0.4], [1.2, 0.4], [0.4, 0.4], [0.4, 1.2], [-0.4, 1.2],
    [-0.4, 0.4], [-1.2, 0.4], [-1.2, -0.4], [-0.4, -0.4]],
};

// The `i`-th group's marker at (x, y), radius `r`, in its colour with a ring of the page's surface.
function marker(svg, i, x, y, r) {
  const style = `fill: ${colorOf(i)}`;
  const kind = markOf(i);
  if (kind === "circle") return svgNode(svg, "circle", { cx: x, cy: y, r, class: "m2-mark-dot", style });
  if (kind === "square") {
    return svgNode(svg, "rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, class: "m2-mark-dot", style });
  }
  return svgNode(svg, "polygon", { points: SHAPES[kind].map(([a, b]) => `${x + a * r},${y + b * r}`).join(" "),
    class: "m2-mark-dot", style });
}

// A group's key in a legend or a tooltip: its marker in its colour.
function groupKey(i) {
  const svg = svgNode(null, "svg", { viewBox: "0 0 12 12", width: 12, height: 12, "aria-hidden": "true",
    style: "vertical-align: -1px; margin-right: 6px" });
  marker(svg, i, 6, 6, 4.5);
  return svg;
}

function groupLegend(groups, extra) {
  return h("div", { class: "m2-legend" },
    groups.map((g, i) => h("span", {}, groupKey(i), `${g.name} (${recordings(g.n)})`)),
    extra ? h("span", {}, extra) : null);
}

// The pointer's place in an SVG's own units.
function svgPoint(svg, event, W, H) {
  const box = svg.getBoundingClientRect();
  return [((event.clientX - box.left) * W) / (box.width || W), ((event.clientY - box.top) * H) / (box.height || H)];
}

// A matrix's cells as an image: a pixel per cell, the page's navy as strong as the value over `top`.
function matrixImage(values, top) {
  const n = values.length, m = n ? values[0].length : 0;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(m, 1);
  canvas.height = Math.max(n, 1);
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(canvas.width, canvas.height);
  for (let r = 0; r < n; r += 1) {
    for (let c = 0; c < m; c += 1) {
      const v = values[r][c] === null ? 0 : values[r][c] / (top || 1);
      pixels.data.set([...NAVY_RGB, Math.round(255 * Math.max(0, Math.min(1, v)))], 4 * (r * canvas.width + c));
    }
  }
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}

// The runs of one value in `labels`, each as [first, length].
function runs(labels) {
  const found = [];
  labels.forEach((label, i) => {
    const last = found[found.length - 1];
    if (last && labels[last[0]] === label) last[1] += 1;
    else found.push([i, 1]);
  });
  return found;
}

// A square heat map of `values` (rows and columns in `order`), `size` pixels a side, a square outlined along the
// diagonal around each run in `outline` (`skip` is a run left without one), the syllables named along the left and,
// further apart so that numbers side by side don't run together, along the top; `tip(i, j)` gives the tooltip of
// the cell under the pointer.
function heatMap({ values, order, top, size, outline, skip, label, tip, onTip, onLeave }) {
  const n = order.length;
  const pad = n > 30 ? 26 : 30;
  const W = pad + size + 4;
  const cell = size / Math.max(n, 1);
  const svg = svgRoot(W, W, label);
  svg.setAttribute("style", `width: ${W}px; max-width: 100%; height: auto`);
  svgNode(svg, "rect", { x: pad, y: pad, width: size, height: size, style: "fill: var(--m2-wash)" });
  svgNode(svg, "image", { x: pad, y: pad, width: size, height: size, preserveAspectRatio: "none",
    href: matrixImage(values, top), style: "image-rendering: pixelated" });
  for (const [first, length] of runs(outline)) {
    if (length < 2 || outline[first] === skip) continue;
    svgNode(svg, "rect", { x: pad + first * cell, y: pad + first * cell, width: length * cell, height: length * cell,
      class: "m2-outline" });
  }
  const every = Math.max(1, Math.ceil(n / 24));
  const wide = 7 * String(Math.max(0, ...order)).length + 8;  // a column's number and a gap, in pixels
  const across = every * Math.ceil(wide / (every * cell));
  order.forEach((s, i) => {
    if (i % every === 0) {
      svgNode(svg, "text", { x: pad - 4, y: pad + (i + 0.5) * cell + 3.5, class: "m2-tick", "text-anchor": "end" }, String(s));
    }
    if (i % across === 0) {
      svgNode(svg, "text", { x: pad + (i + 0.5) * cell, y: pad - 6, class: "m2-tick", "text-anchor": "middle" }, String(s));
    }
  });
  const hit = svgNode(svg, "rect", { x: pad, y: pad, width: size, height: size, class: "m2-hit" });
  hit.addEventListener("pointermove", (event) => {
    const [x, y] = svgPoint(svg, event, W, W);
    const i = Math.floor((y - pad) / cell), j = Math.floor((x - pad) / cell);
    if (i < 0 || j < 0 || i >= n || j >= n) { onLeave(); return; }
    const [rows, heading] = tip(i, j);
    onTip(event, rows, heading);
  });
  hit.addEventListener("pointerleave", onLeave);
  return svg;
}

// A colour scale from none to `top`, for the heat maps.
function scaleLegend(top, words) {
  return h("div", { class: "m2-legend" }, h("span", {}, "0", h("span", { class: "m2-scale", "aria-hidden": "true" }), top),
    words ? h("span", {}, words) : null);
}

// ---- "Computed"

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
  return h("div", { class: "m2-job", style: "grid-template-columns: 20px 330px 1fr" },
    partSymbol(state),
    h("span", { class: "m2-job-name", style: "white-space: nowrap; overflow: hidden; text-overflow: ellipsis" }, part.name),
    h("span", { class: "m2-check-meta" }, PART_TEXT[state] || ""));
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
      : h("div", { class: "m2-status-line" }, h("span", { class: `m2-symbol-inline ${s.cls}` }, s.symbol),
        ...messageParts(status.text)),
    run.state === "stopped" ? h("div", { class: "m2-status-note" }, `Stopped at ${run.finished_at}. The parts done are kept.`) : null,
    parts.length ? h("div", { class: "m2-joblist" }, parts.map((p) => partRow(p, running ? items[p.key] : null))) : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings", style: "padding: 0 18px" }, seen.map((t) => noteChip(t, true)));
}

// ---- the tests behind the asterisks

// The test whose asterisks mark a syllable or measure: the comparison of two groups, or the test across all.
const mainTest = (tests) => (tests && tests.length ? tests[0] : null);

// The pairs a post-hoc test compared, with more than two groups.
const pairTests = (tests) => (tests || []).filter((t) => t.group_a && t.comparison !== "all groups" && tests.length > 1);

// A test's lines in a tooltip: its p-value corrected and its asterisks, then the test and its own p-value.
function testRows(tests) {
  return (tests || []).map((t) => {
    if (t.p === null) return { value: "not tested", name: `${t.comparison}: ${t.note || t.test}` };
    const raw = t.p_within !== null && t.p_within !== undefined && t.p_within !== t.p
      ? `p ${pText(t.p)}, ${pText(t.p_within)} over the pairs` : `p ${pText(t.p)}`;
    return { value: `${pText(t.p_corrected)}${t.stars ? ` ${t.stars}` : ""}`,
      name: `${t.comparison}: ${t.test} (${raw})` };
  });
}

// ---- "How the groups differ"

// The comparison of the measure chosen, a row per syllable: a bar per group to its point estimate, a line for its
// spread, each recording a marker when they are shown, the asterisks at the row's right with a bracket for each
// pair a post-hoc test found different. Returns the axis (drawn above the rows' scroll box) and the rows.
function comparisonChart(v, tips) {
  const rows = v.comparison.rows, groups = v.groups, names = v.names, unit = v.comparison.unit;
  const k = Math.max(groups.length, 1);
  const show = !!v.settings.show_recordings;
  const pairsShown = k > 2;
  const W = 760, L = 190, R = pairsShown ? 110 : 46, lane = k > 3 ? 7 : 9, rowH = k * lane + 10, AX = 34;
  const seen = [];
  for (const row of rows) {
    for (const g of row.groups) {
      for (const value of [g.point, g.low, g.high]) if (value !== null) seen.push(value);
      if (show) for (const [, value] of g.values) seen.push(value);
    }
  }
  const scale = niceRange(seen.length ? Math.min(...seen) : 0, seen.length ? Math.max(...seen) : 1, 6);
  const x = (value) => L + ((value - scale.low) / (scale.high - scale.low)) * (W - L - R);
  const axis = svgRoot(W, AX, `${v.comparison.name} (${unit})`);
  axis.setAttribute("class", "m2-chart m2-wide");
  svgNode(axis, "text", { x: L, y: 12, class: "m2-tick", "text-anchor": "start" }, `${v.comparison.name} (${unit})`);
  for (const t of scale.ticks) {
    svgNode(axis, "text", { x: x(t), y: AX - 6, class: "m2-tick", "text-anchor": "middle" }, tickText(t));
  }
  const H = rows.length * rowH + 4;
  const svg = svgRoot(W, H, `${v.comparison.name} of each syllable, by group`);
  svg.setAttribute("class", "m2-chart m2-wide");
  for (const t of scale.ticks) svgNode(svg, "line", { x1: x(t), x2: x(t), y1: 0, y2: H, class: "m2-grid" });
  svgNode(svg, "line", { x1: x(0), x2: x(0), y1: 0, y2: H, class: "m2-zero" });
  const groupNames = groups.map((g) => g.name);
  rows.forEach((row, r) => {
    const top = r * rowH + 2;
    const back = svgNode(svg, "rect", { x: 0, y: top, width: W, height: rowH, style: "fill: transparent" });
    const label = svgNode(svg, "text", { x: L - 10, y: top + rowH / 2 + 4, class: "m2-tick", "text-anchor": "end",
      style: "fill: var(--m2-ink)" });
    svgNode(label, "tspan", { "font-weight": 700 }, String(row.syllable));
    if (names[String(row.syllable)]) svgNode(label, "tspan", {}, ` ${cut(names[String(row.syllable)], 24)}`);
    const centre = (j) => top + 5 + j * lane + lane / 2;
    const dots = [];
    row.groups.forEach((g, j) => {
      const cy = centre(j);
      if (g.point !== null) {
        svgNode(svg, "rect", { x: Math.min(x(0), x(g.point)), y: cy - (lane - 2) / 2, width: Math.max(Math.abs(x(g.point) - x(0)), 1),
          height: lane - 2, rx: 1.5, style: `fill: ${colorOf(j)}` });
      }
      if (g.low !== null && g.high !== null) {
        svgNode(svg, "line", { x1: x(g.low), x2: x(g.high), y1: cy, y2: cy, class: "m2-spread" });
      }
      if (show) {
        g.values.forEach(([recording, value], m) => {
          const dy = g.values.length > 1 ? ((m % 3) - 1) * Math.min(2.2, lane / 4) : 0;
          marker(svg, j, x(value), cy + dy, 2.6);
          dots.push({ x: x(value), y: cy + dy, recording, value, j });
        });
      }
    });
    const main = mainTest(row.tests);
    if (main && main.stars) {
      svgNode(svg, "text", { x: W - R + 8, y: top + rowH / 2 + 4, class: "m2-stars" }, main.stars);
    }
    if (pairsShown) {
      pairTests(row.tests).filter((t) => t.stars).forEach((t, p) => {
        const a = groupNames.indexOf(t.group_a), b = groupNames.indexOf(t.group_b);
        const bx = W - R + 36 + p * 22;
        svgNode(svg, "path", { d: `M${bx} ${centre(a)}h4V${centre(b)}h-4`, class: "m2-bracket" });
        svgNode(svg, "text", { x: bx + 6, y: (centre(a) + centre(b)) / 2 + 3, class: "m2-stars", style: "font-size: 9px" }, t.stars);
      });
    }
    const hit = svgNode(svg, "rect", { x: 0, y: top, width: W, height: rowH, class: "m2-hit" });
    hit.addEventListener("pointerenter", () => { back.style.fill = "var(--m2-navy-tint)"; });
    hit.addEventListener("pointermove", (event) => {
      const [px, py] = svgPoint(svg, event, W, H);
      const near = dots.filter((d) => Math.abs(d.x - px) < 6 && Math.abs(d.y - py) < 6)
        .sort((d, e) => Math.abs(d.x - px) - Math.abs(e.x - px))[0];
      const heading = [h("b", {}, `Syllable ${syllableText(row.syllable, names)}`)];
      if (near) {
        tips.show(event, [{ color: colorOf(near.j), value: withUnit(near.value, unit), name: `${near.recording} (${groupNames[near.j]})` }], heading);
        return;
      }
      tips.show(event, [
        ...row.groups.map((g, j) => ({ color: colorOf(j), value: withUnit(g.point, unit),
          name: `${g.group}: ${g.low === null ? "" : `${fmt(g.low)} to ${fmt(g.high)}, `}${recordings(g.n)}` })),
        ...testRows(row.tests),
      ], heading);
    });
    hit.addEventListener("pointerleave", () => { back.style.fill = "transparent"; tips.hide(); });
  });
  return { axis, svg };
}

// ---- "Behavioral summary"

// One recording-wide measure: a bar per group to its point estimate, a line for its spread, each recording a marker
// when they are shown, the asterisks over the bars (a bracket for each pair a post-hoc test found different).
function summaryPanel(panel, v, tips) {
  const groups = v.groups, k = Math.max(groups.length, 1), show = !!v.settings.show_recordings;
  const W = 240, H = 160, L = 44, R = 6, B = 8;
  const names = groups.map((g) => g.name);
  const span = (t) => Math.abs(names.indexOf(t.group_b) - names.indexOf(t.group_a));
  // the widest bracket on top, so a narrower one never sits over a wider one
  const pairs = pairTests(panel.tests).filter((t) => t.stars).sort((d, e) => span(e) - span(d));
  const main = mainTest(panel.tests);
  const T = 18 + 14 * Math.max(pairs.length, main && main.stars ? 1 : 0);
  const seen = [];
  for (const g of panel.groups) {
    for (const value of [g.point, g.low, g.high]) if (value !== null) seen.push(value);
    if (show) for (const [, value] of g.values) seen.push(value);
  }
  const scale = niceRange(seen.length ? Math.min(...seen) : 0, seen.length ? Math.max(...seen) : 1, 4);
  const y = (value) => T + (1 - (value - scale.low) / (scale.high - scale.low)) * (H - T - B);
  const slot = (W - L - R) / k;
  const cx = (j) => L + (j + 0.5) * slot;
  const svg = svgRoot(W, H, `${panel.name} by group`);
  svg.setAttribute("style", "width: 100%; max-width: 280px; height: auto");
  for (const t of scale.ticks) {
    svgNode(svg, "line", { x1: L, x2: W - R, y1: y(t), y2: y(t), class: "m2-grid" });
    svgNode(svg, "text", { x: L - 6, y: y(t) + 4, class: "m2-tick", "text-anchor": "end" }, tickText(t));
  }
  svgNode(svg, "line", { x1: L, x2: W - R, y1: y(0), y2: y(0), class: "m2-zero" });
  const bw = Math.min(28, slot * 0.6);
  panel.groups.forEach((g, j) => {
    if (g.point !== null) {
      svgNode(svg, "rect", { x: cx(j) - bw / 2, y: Math.min(y(0), y(g.point)), width: bw,
        height: Math.max(Math.abs(y(g.point) - y(0)), 1), rx: 2, style: `fill: ${colorOf(j)}` });
    }
    if (g.low !== null && g.high !== null) {
      svgNode(svg, "line", { x1: cx(j), x2: cx(j), y1: y(g.low), y2: y(g.high), class: "m2-spread" });
    }
    if (show) {
      g.values.forEach(([, value], m) => {
        const dx = g.values.length > 1 ? ((m % 5) - 2) * Math.min(3, bw / 8) : 0;
        marker(svg, j, cx(j) + dx, y(value), 2.6);
      });
    }
  });
  if (main && main.stars && !pairs.length) {
    svgNode(svg, "text", { x: (cx(0) + cx(k - 1)) / 2, y: 14, class: "m2-stars", "text-anchor": "middle" }, main.stars);
  }
  pairs.forEach((t, p) => {
    const a = names.indexOf(t.group_a), b = names.indexOf(t.group_b);
    const by = 16 + 14 * p;
    svgNode(svg, "path", { d: `M${cx(a)} ${by + 4}v-3H${cx(b)}v3`, class: "m2-bracket" });
    svgNode(svg, "text", { x: (cx(a) + cx(b)) / 2, y: by - 1.5, class: "m2-stars", "text-anchor": "middle",
      style: "font-size: 9px" }, t.stars);
  });
  panel.groups.forEach((g, j) => {
    const hit = svgNode(svg, "rect", { x: cx(j) - slot / 2, y: 0, width: slot, height: H, class: "m2-hit" });
    hit.addEventListener("pointermove", (event) => {
      const [, py] = svgPoint(svg, event, W, H);
      const near = show ? g.values.filter(([, value]) => Math.abs(y(value) - py) < 5)
        .sort((d, e) => Math.abs(y(d[1]) - py) - Math.abs(y(e[1]) - py))[0] : null;
      const heading = [h("b", {}, panel.name)];
      if (near) {
        tips.show(event, [{ color: colorOf(j), value: withUnit(near[1], panel.unit), name: `${near[0]} (${g.group})` }], heading);
        return;
      }
      tips.show(event, [{ color: colorOf(j), value: withUnit(g.point, panel.unit),
        name: `${g.group}: ${g.low === null ? "" : `${fmt(g.low)} to ${fmt(g.high)}, `}${recordings(g.n)}` },
      ...testRows(panel.tests)], heading);
    });
    hit.addEventListener("pointerleave", tips.hide);
  });
  return h("div", {}, h("div", { class: "m2-small-title" }, `${panel.name} (${panel.unit})`), svg);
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

// The fingerprints (moseq2_viz.steps.fingerprint_data): a heat map per measure, a row per recording, the groups
// apart and named on the left in their colours, a stronger blue where the recording spends more of its time.
function fingerprintChart(d, groupOrder, tips) {
  const rows = d.rows, panels = d.panels, groups = d.groups;
  const W = 780, L = 118, GAP = 10, T = 22, AXIS = 38, BETWEEN = 4;
  const rowH = Math.max(3, Math.min(16, 240 / Math.max(rows.length, 1)));
  const blocks = groupBlocks(rows);
  const top = (b) => T + blocks[b].first * rowH + b * BETWEEN;
  const plotH = rows.length * rowH + (blocks.length - 1) * BETWEEN;
  const H = T + plotH + AXIS;
  const pw = (W - L - GAP * (panels.length - 1)) / panels.length;
  const index = (g) => Math.max(groupOrder.indexOf(g), 0);
  const svg = svgRoot(W, H, "Each recording's fingerprint: how each measure of its movement was spread, and how often it used each syllable");
  svg.setAttribute("class", "m2-chart m2-wide");
  panels.forEach((panel, k) => {
    const px = L + k * (pw + GAP);
    svgNode(svg, "text", { x: px + pw / 2, y: T - 8, class: "m2-chart-label", "text-anchor": "middle" }, panel.title);
    blocks.forEach((block, b) => {
      svgNode(svg, "rect", { x: px, y: top(b), width: pw, height: block.count * rowH, style: "fill: var(--m2-wash)" });
      svgNode(svg, "image", { x: px, y: top(b), width: pw, height: block.count * rowH, preserveAspectRatio: "none",
        href: matrixImage(panel.values.slice(block.first, block.first + block.count), 1), style: "image-rendering: pixelated" });
    });
    const base = T + plotH;
    const columns = panel.values[0] ? panel.values[0].length : 0;
    let ticks = [];
    if (panel.range) {
      const [low, high] = panel.range;
      ticks = innerTicks(low, high, 4).map((value) => [px + ((value - low) / (high - low)) * pw, tickText(value)]);
    } else if (panel.syllables && panel.syllables.length) {
      const s = panel.syllables;
      const step = Math.max(1, Math.ceil(niceStep(Math.max(s[s.length - 1] - s[0], 1), 4)));
      ticks = s.map((value, i) => [value, i]).filter(([value]) => value % step === 0)
        .map(([value, i]) => [px + ((i + 0.5) / Math.max(columns, 1)) * pw, String(value)]);
    }
    // a measure's ticks right at a panel's edge would run into the next panel; each syllable's sits on its column
    for (const [tx, text] of ticks.filter(([tx]) => !panel.range || (tx >= px + 4 && tx <= px + pw - 4))) {
      svgNode(svg, "line", { x1: tx, x2: tx, y1: base, y2: base + 4, class: "m2-grid" });
      svgNode(svg, "text", { x: tx, y: base + 15, class: "m2-tick", "text-anchor": "middle" }, text);
    }
    svgNode(svg, "text", { x: px + pw / 2, y: base + 31, class: "m2-tick", "text-anchor": "middle" }, panel.axis);
  });
  blocks.forEach((block, b) => {
    const mid = top(b) + (block.count * rowH) / 2;
    svgNode(svg, "rect", { x: L - 8, y: top(b), width: 3, height: block.count * rowH, rx: 1, style: `fill: ${colorOf(index(block.group))}` });
    svgNode(svg, "text", { x: L - 14, y: mid + 4, class: "m2-chart-label", "text-anchor": "end" }, cut(block.group, 14));
  });
  rows.forEach((row, i) => {
    const b = blocks.findIndex((block) => i >= block.first && i < block.first + block.count);
    const hit = svgNode(svg, "rect", { x: L, y: top(b) + (i - blocks[b].first) * rowH, width: W - L, height: rowH, class: "m2-hit" });
    hit.addEventListener("pointermove", (event) => tips.show(event, [{ color: colorOf(index(row.group)), value: row.recording, name: row.group }]));
    hit.addEventListener("pointerleave", tips.hide);
  });
  const counts = Object.fromEntries(groups.map((g) => [g, rows.filter((row) => row.group === g).length]));
  return h("div", {}, svg, h("div", { class: "m2-legend" },
    groups.map((g) => h("span", {}, groupKey(index(g)), `${g} (${recordings(counts[g])})`)),
    h("span", {}, FINGERPRINT_CAPTION)));
}

// ---- "Transitions"

// Each group's transitions, the syllables in the communities' order, the same for every group, each community
// outlined, one colour scale for all of them.
function transitionMaps(t, v, tips) {
  const order = t.order, groups = Object.keys(t.groups), names = v.names;
  const size = groups.length === 1 ? 440 : 330;
  let top = 0;
  for (const g of groups) for (const line of t.groups[g].shares) for (const value of line) top = Math.max(top, value || 0);
  top = top || 1;
  const what = t.how === "row" ? (a) => `of what follows syllable ${a}` : () => "of all this group's transitions";
  const maps = groups.map((g) => h("figure", { class: "m2-heat-fig", style: "text-align: left" },
    h("div", { class: "m2-heat-name" }, groupKey(v.groups.findIndex((x) => x.name === g)), g),
    heatMap({ values: t.groups[g].shares, order, top, size, outline: t.community, skip: null,
      label: `How often each syllable follows each other in ${g}`,
      tip: (i, j) => {
        const count = Math.round(t.groups[g].counts[i][j] || 0);
        return [[
          { value: percent(t.groups[g].shares[i][j] || 0), name: what(order[i]) },
          { value: String(count), name: `time${count === 1 ? "" : "s"}` },
        ], [h("b", {}, `${syllableText(order[i], names)} → ${syllableText(order[j], names)}`),
          h("span", { class: "m2-tip-name" }, ` · ${g}`)]];
      },
      onTip: tips.show, onLeave: tips.hide })));
  return h("div", {}, h("div", { class: "m2-heat-wrap" }, maps),
    scaleLegend(percent(top), t.how === "row" ? "Each row adds up to 100%." : "Each group's cells add up to 100%."));
}

// ---- "Syllables that move alike"

// The tree of how often the syllables were placed together, with the cut that makes the groups, over the matrix of
// how often each pair was, the groups outlined.
// The syllables left out of the groups (Claude's draft): one or two in the sentence, more listed under it.
function leftOutLead(leftOut) {
  const n = leftOut.length;
  const which = n > INLINE_UP_TO ? `The ${n} syllables listed below are`
    : `${n === 1 ? "Syllable" : "Syllables"} ${inSentence(leftOut)} ${n === 1 ? "is" : "are"}`;
  return withList(`${which} left out of the groups, with no bout long enough to compare.`, leftOut);
}

function alikeCharts(a, v, tips) {
  const leaves = a.leaves, n = Math.max(leaves.length, 1), names = v.names;
  const W = 760, L = 48, R = 8, T = 12, PH = 170;
  const slot = (W - L - R) / n;
  const upright = slot >= 16;
  const B = upright ? 22 : 30;
  const H = T + PH + B + 12;
  const heights = a.links.flatMap(([, ys]) => ys);
  const scale = niceRange(0, Math.max(1e-9, ...heights, 1 - a.cut), 4);
  const x = (value) => L + (value / (10 * n)) * (W - L - R);  // leaf i at 10 i + 5, as scipy places it
  const y = (value) => T + (1 - value / scale.high) * PH;
  const svg = svgRoot(W, H, "The syllables as a tree, joined lower down when they were placed together more often");
  svg.setAttribute("class", "m2-chart m2-wide");
  for (const t of scale.ticks) {
    svgNode(svg, "line", { x1: L, x2: W - R, y1: y(t), y2: y(t), class: "m2-grid" });
    svgNode(svg, "text", { x: L - 6, y: y(t) + 4, class: "m2-tick", "text-anchor": "end" }, `${Math.round(100 * t)}%`);
  }
  svgNode(svg, "text", { x: 11, y: T + PH / 2, class: "m2-tick", "text-anchor": "middle",
    transform: `rotate(-90 11 ${T + PH / 2})` }, "Share of runs apart");
  for (const [xs, ys] of a.links) {
    svgNode(svg, "polyline", { points: xs.map((value, k) => `${x(value)},${y(ys[k])}`).join(" "), class: "m2-line",
      style: "stroke-width: 1.5" });
  }
  const cutY = y(1 - a.cut);
  svgNode(svg, "line", { x1: L, x2: W - R, y1: cutY, y2: cutY, class: "m2-cut" });
  svgNode(svg, "text", { x: W - R, y: cutY - 5, class: "m2-tick m2-halo", "text-anchor": "end", style: "fill: var(--m2-ink)" },
    `Cut: together in at least ${Math.round(100 * a.cut)}% of runs`);
  const base = T + PH;
  const byName = Object.fromEntries(a.groups.map((g) => [g.name, g.syllables]));
  leaves.forEach((s, i) => {
    const cx = L + (i + 0.5) * slot;
    if (upright) svgNode(svg, "text", { x: cx, y: base + 14, class: "m2-tick", "text-anchor": "middle" }, String(s));
    else {
      svgNode(svg, "text", { x: cx + 3, y: base + 6, class: "m2-tick", "text-anchor": "end", style: "font-size: 9px",
        transform: `rotate(-90 ${cx + 3} ${base + 6})` }, String(s));
    }
  });
  for (const [first, length] of runs(a.group_of)) {
    if (length < 2 || a.group_of[first] === "ungrouped") continue;
    const x1 = L + first * slot + 2, x2 = L + (first + length) * slot - 2;
    svgNode(svg, "path", { d: `M${x1} ${base + B}v4H${x2}v-4`, class: "m2-bracket", style: "stroke: var(--m2-ink)" });
  }
  leaves.forEach((s, i) => {
    const hit = svgNode(svg, "rect", { x: L + i * slot, y: T, width: slot, height: H - T, class: "m2-hit" });
    hit.addEventListener("pointermove", (event) => {
      const group = a.group_of[i];
      const members = (byName[group] || [s]).filter((m) => m !== s);
      tips.show(event, [{ value: group === "ungrouped" ? "in no group" : group,
        name: members.length ? `with ${members.map((m) => syllableText(m, names)).join(", ")}` : "on its own" }],
      [h("b", {}, `Syllable ${syllableText(s, names)}`)]);
    });
    hit.addEventListener("pointerleave", tips.hide);
  });
  const matrix = heatMap({ values: a.together, order: leaves, top: 1, size: Math.min(460, Math.max(240, 12 * n)),
    outline: a.group_of, skip: "ungrouped", label: "How often each pair of syllables was placed together",
    tip: (i, j) => [[
      { value: percent(a.together[i][j] || 0), name: "of runs placed together" },
      { value: fmt(a.similarity[i][j]), name: "similarity of how they move" },
    ], [h("b", {}, `${syllableText(leaves[i], names)} and ${syllableText(leaves[j], names)}`)]],
    onTip: tips.show, onLeave: tips.hide });
  const grouped = a.groups.filter((g) => g.syllables.length > 1);
  return h("div", {}, svg,
    h("div", { class: "m2-group-list" }, grouped.length
      ? grouped.map((g) => h("div", {}, h("b", {}, `${g.name}: `), g.syllables.map((s) => syllableText(s, names)).join(", ")))
      : "At this cut every syllable is on its own."),
    matrix,
    scaleLegend("100%", "How often each pair was placed together; each group is outlined."),
    a.left_out && a.left_out.length
      ? h("div", { class: "m2-section-lead" }, messageBlock(leftOutLead(a.left_out)))
      : null);
}

// ---- the page's sections

function section(title, lead, ...body) {
  return h("div", { class: "m2-section", style: "border-top: 1px solid var(--m2-rule)" },
    h("div", { class: "m2-section-title" }, title),
    lead ? h("div", { class: "m2-section-lead" }, lead) : null, body);
}

// A control from the view settings, its name above it.
function tool(field, value, onChange) {
  return h("div", { class: "m2-tool" }, h("span", { class: "m2-tool-label" }, field.label), control(field, value, onChange));
}

// What the asterisks mean, from the settings drawn; `across` says whether the p-values are corrected over the
// syllables too (the group comparison) or not across the measures (the behavioral summary).
function starsLead(v, across) {
  const s = v.settings, k = v.groups.length;
  if (k < 2 || s.test === "none") return "";
  const by = s.correction === "none" ? "" : CORRECTION_NAMES[s.correction];
  const over = across && by ? `, corrected with ${by} over the syllables` : across ? ", uncorrected" : "";
  const parts = [`${v.test_name}${over}${across ? "" : ", not corrected across the measures"}`];
  if (k > 2 && s.post_hoc !== "none") {
    if (s.post_hoc === "tukey") {
      parts.push(`each pair by Tukey's HSD, which corrects for the pairs itself${across && by ? `, then with ${by} over the syllables` : ""}`);
    } else {
      const pairs = by ? `, corrected with ${by} over the pairs${across ? " and over the syllables" : ""}` : "";
      parts.push(`each pair by ${POST_HOC_NAMES[s.post_hoc]}${pairs}`);
    }
  }
  return ` Asterisks: ${parts.join("; ")}. * below 0.05, ** below 0.01, *** below 0.001.`;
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
  const root = h("div", { class: `m2 m2-analysis phase-${model.get("phase") || "analysis"}` });
  const tip = h("div", { class: "m2-tip", role: "status", hidden: true });
  // Each part of the page repaints on its own, so a run going on leaves the charts alone.
  const head = h("div", {}), results = h("div", {}), foot = h("div", {});
  root.append(head, results, foot, tip);
  el.append(root);
  const keepRows = scrollKeeper();

  // ---- the tooltip: values lead, names follow
  const tips = {
    show(event, rows, heading) {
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
    },
    hide() { tip.hidden = true; },
  };

  const choose = (key) => (value) => model.send({ action: "view", key, value });

  function paintHead() {
    root.className = `m2 m2-analysis phase-${model.get("phase") || "analysis"}`;
    const status = model.get("status");
    const run = model.get("run");
    head.replaceChildren(...[
      problemPanel(model.get("problem")),
      !status.state ? null : status.blocked ? statusBand(status) : computed(status, model.get("parts"), run),
      status.blocked ? null : runWarnings(run, model.get("lines")),
    ].filter(Boolean));
  }

  function settingsSection(v, controls, values) {
    const k = v.groups.length;
    return h("div", { class: "m2-section", style: "border-top: 1px solid var(--m2-rule)" },
      h("div", { class: "m2-section-head" }, h("div", { class: "m2-section-title" }, "How to compare"), exportButton(model)),
      h("div", { class: "m2-section-lead" }, k > 1
        ? "Every chart below follows these choices, each saved to the project as you make it. Only choices that go together are offered."
        : "Every recording is in one group, so there is nothing to test: the charts summarize all the recordings together."),
      h("div", { class: "m2-tools" }, COMPARISON.filter((key) => controls[key])
        .map((key) => tool(controls[key], values[key], choose(key)))));
  }

  function comparisonSection(v, controls, values) {
    const k = v.groups.length, s = v.settings;
    const chart = comparisonChart(v, tips);
    const box = h("div", { style: "max-height: 620px; overflow-y: auto" }, chart.svg);
    keepRows(box);
    const lead = `${k > 1 ? "Each group's" : "The recordings'"} ${v.comparison.name.toLowerCase()} in each syllable: a bar to the `
      + `${POINT_NAMES[s.point_estimate]}, a line for the ${SPREAD_NAMES[s.spread]}`
      + `${s.show_recordings ? ", a marker for each recording" : ""}.${starsLead(v, true)} Hover a row for its numbers.`;
    return section(k > 1 ? "How the groups differ" : "Each syllable", lead,
      controls.measure ? h("div", { class: "m2-tools" }, tool(controls.measure, values.measure, choose("measure"))) : null,
      groupLegend(v.groups), chart.axis, box);
  }

  function summarySection(v, figures) {
    const s = v.settings;
    const lead = `Each recording's measures over all its labelled frames: a bar to ${v.groups.length > 1 ? "each group's" : "the recordings'"} ${POINT_NAMES[s.point_estimate]}, `
      + `a line for the ${SPREAD_NAMES[s.spread]}.${starsLead(v, false)}`;
    let fingerprints = null;
    if (figures.fingerprints) {
      try {
        fingerprints = fingerprintChart(figures.fingerprints, v.groups.map((g) => g.name), tips);
      } catch (error) {
        // Claude's draft
        fingerprints = h("span", { class: "m2-note warn" }, `The fingerprints couldn't be drawn here (${error.message}). Their figure is saved in the plots folder of the model's folder.`);
      }
    }
    return section("Behavioral summary", lead, groupLegend(v.groups),
      h("div", { class: "m2-small-grid" }, v.summary.map((panel) => summaryPanel(panel, v, tips))),
      fingerprints ? h("div", { class: "m2-small-title", style: "margin-top: 18px" }, "Each recording's fingerprint") : null,
      fingerprints ? h("div", { class: "m2-section-lead" }, "One row per recording, grouped: how each measure of the animal's movement was spread, beside how often it used each syllable.") : null,
      fingerprints);
  }

  function transitionSection(v, controls, values) {
    const t = v.transitions;
    const lead = v.notes.transitions || (v.groups.length > 1
      ? "How often each syllable (row) is followed by each other syllable (column), in each group. The syllables are in the order of the communities Fit model found among the transitions of all the recordings, the same order for every group, and each community is outlined. Hover a cell for its numbers."
      : "How often each syllable (row) is followed by each other syllable (column), over all the recordings. The syllables are in the order of the communities Fit model found among those transitions, and each community is outlined. Hover a cell for its numbers.");
    return section("Transitions", lead,
      controls.transitions ? h("div", { class: "m2-tools" }, tool(controls.transitions, values.transitions, choose("transitions"))) : null,
      t.order.length ? transitionMaps(t, v, tips) : null);
  }

  function alikeSection(v, controls, values) {
    if (!v.alike) return section("Syllables that move alike", v.notes.alike || "");
    return section("Syllables that move alike",
      "Fit model grouped the syllables over and over by how alike they move. Syllables placed in one group in at least the share of runs set here are grouped together: lower it to merge more of them, raise it to split them. Hover the tree or the matrix for each syllable's group and each pair's numbers.",
      controls.grouping_cut ? h("div", { class: "m2-tools" }, tool(controls.grouping_cut, values.grouping_cut, choose("grouping_cut"))) : null,
      alikeCharts(v.alike, v, tips));
  }

  function paintResults() {
    const v = model.get("views");
    tips.hide();
    if (!v || !v.groups || !v.groups.length) {
      results.replaceChildren();
      return;
    }
    const controls = model.get("controls"), values = model.get("values"), figures = model.get("figures");
    const parts = [];
    for (const [name, draw] of [["settings", () => settingsSection(v, controls, values)],
      ["comparison", () => comparisonSection(v, controls, values)], ["summary", () => summarySection(v, figures)],
      ["transitions", () => transitionSection(v, controls, values)], ["alike", () => alikeSection(v, controls, values)]]) {
      try {
        parts.push(draw());
      } catch (error) {
        // Claude's draft
        parts.push(h("div", { class: "m2-section" }, h("span", { class: "m2-note warn" },
          `This part of the page couldn't be drawn (${name}: ${error.message}). Its figure and numbers are saved in the model's folder and in exports/analyze/.`)));
      }
    }
    results.replaceChildren(...parts);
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

  for (const name of ["status", "parts", "lines", "problem", "phase", "run"]) model.on(`change:${name}`, paintHead);
  for (const name of ["status", "parts", "run"]) model.on(`change:${name}`, paintFoot);
  for (const name of ["views", "controls", "values", "figures", "exportable"]) model.on(`change:${name}`, paintResults);
  paintHead();
  paintResults();
  paintFoot();
  const poll = setInterval(() => {
    if ((model.get("status") || {}).elsewhere) model.send({ action: "poll" });
  }, 3000);
  return () => { clearInterval(poll); root.remove(); };
}

export default { render };
