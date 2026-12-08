// Step 9, Analysis: what is computed (a row for each part, the crowd movies with a bar while they render),
// then the dashboard: the syllables (name each one, watch its crowd movie once it is ready), how the groups
// differ, how syllables follow each other in each group, and two of the figures the analysis saves. While
// Fit model is not up to date the step waits, saying so, and shows nothing else. State from Python:
// `status`, `parts`, `run`, `lines`, `problem`, `results`, `names`, `labeler`, `decision`, `movies` and
// `figures`. The page sends `start`, `stop`, `name` (as a name is typed), `movie` (the movie's bytes come
// back), `clear_names` and `not_now`.

// Each group's colour in "How the groups differ", in order (the prototype's two first), cycled past six.
const GROUP_COLORS = ["#3987e5", "#d95926", "#2aa654", "#9b5fd0", "#00a0ce", "#c69214"];

// How long, in milliseconds, after the last key a name is saved.
const SAVE_AFTER = 600;

// What each part's row says, by its state: as last read (`current`, `stale`, `none`) or in a run.
const PART_TEXT = { current: "up to date", done: "up to date", stale: "out of date", none: "not computed yet",
  waiting: "waiting", running: "computing", stopped: "stopped", failed: "not finished" };

const FIGURE_SECTIONS = [
  { key: "fingerprints", title: "Behavioral summary",
    lead: "One row per recording, grouped: how each measure of the mouse's movement was spread, beside how often it used each syllable." },
  { key: "dendrogram", title: "Syllables that move alike",
    lead: "Syllables joined lower down the tree move more alike." },
];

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

// A part's mark: a tick when up to date, a spinner while computed, "!" when out of date or cut short, and an
// empty ring when not computed yet.
function partSymbol(state) {
  if (state === "running") return h("span", { class: "m2-spinner", "aria-hidden": "true" });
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
  return h("div", { class: "m2-job", style: "grid-template-columns: 20px 290px 1fr" },
    partSymbol(state),
    h("span", { class: "m2-job-name" }, part.name),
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
        h("span", { class: "m2-spinner", "aria-hidden": "true" }),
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

// A syllable's share of all frames: each group's share weighted by its recordings.
function share(r, i) {
  let total = 0, n = 0;
  for (const g of r.groups) { total += r.usage[g].mean[i] * r.usage[g].n; n += r.usage[g].n; }
  return n ? total / n : 0;
}

// The share of frames of the `k` most used syllables in each group: bars side by side, a whisker for the
// standard error.
function groupBars(r, k) {
  const W = 640, H = 210, L = 40, R = 8, T = 12, B = 30;
  const g = r.groups;
  const shown = r.syllables.slice(0, k);
  const color = (j) => GROUP_COLORS[j % GROUP_COLORS.length];
  const max = Math.max(...g.flatMap((x) => shown.map((_, i) => r.usage[x].mean[i] + r.usage[x].sem[i]))) || 1;
  const slot = (W - L - R) / shown.length;
  const bw = (slot - 6) / g.length;
  const y = (v) => T + (1 - v / max) * (H - T - B);
  const svg = svgRoot(W, H, "Share of frames for each syllable, by group");
  for (const v of [0, max / 2, max]) {
    svgNode(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "m2-grid" });
    svgNode(svg, "text", { x: L - 6, y: y(v) + 4, class: "m2-tick", "text-anchor": "end" }, `${(v * 100).toFixed(0)}%`);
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

// How often one syllable follows another, in one group: darker means more often.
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

// Running: where, that it runs inside the notebook, and Stop. Otherwise the run footer.
function analysisFooter(status, run, onStart, onStop) {
  if (run.state === "running") {
    return h("div", { class: "m2-footer dirty" },
      h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" }, `Analyzing on ${run.where}`),
        "This runs inside this notebook: closing the notebook or restarting its kernel stops it, and the parts done are kept."),
      h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop")));
  }
  return runFooter(status, run, RUN_LABELS, onStart);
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
    const columns = labeler ? null : "grid-template-columns: 70px 110px 110px 1fr";
    const headings = labeler ? ["Syllable", "Name", "Share of frames", "Median length", "Crowd movie"]
      : ["Syllable", "Share of frames", "Median length", "Crowd movie"];
    const rows = r.syllables.map((s, i) => {
      const cell = h("span", {});
      const slot = h("div", { style: "grid-column: 1 / -1; display: none" });
      cells.set(s, cell);
      slots.set(s, slot);
      return h("div", { class: "m2-syll-row", style: columns },
        h("span", { class: "m2-syll-num" }, String(s)),
        labeler ? nameBox(s) : null,
        h("span", {}, `${(share(r, i) * 100).toFixed(1)}%`),
        h("span", {}, `${r.durations[i].toFixed(2)} s`),
        cell, slot);
    });
    const plan = h("div", { class: "m2-plan", onscroll: (e) => { scroll = e.target.scrollTop; } },
      h("div", { class: "m2-syll-row m2-plan-head", style: columns }, headings.map((t) => h("span", { class: "m2-sort" }, t))),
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
        ? "The most used first. Name each one as you watch its crowd movie; names are saved as you type."
        : "The most used first."),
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
        `How often each syllable (row) is followed by each other syllable (column), for the ${t} most used; darker is more often.`,
        h("div", { class: "m2-heat-row" }, r.groups.map((g) => transitionGrid(r, g)))) : null,
    ].filter(Boolean));
  }

  function paintFigures() {
    const shown = model.get("figures");
    figures.replaceChildren(...FIGURE_SECTIONS.filter((f) => shown[f.key]).map((f) => section(f.title, f.lead,
      h("img", { src: shown[f.key], alt: f.title, style: "display: block; max-width: 100%; height: auto; margin: 0 0 12px 0" }))));
  }

  function paintFoot() {
    const status = model.get("status");
    if (!status.state || status.blocked) {
      foot.replaceChildren();
      return;
    }
    foot.replaceChildren(analysisFooter(status, model.get("run"),
      () => model.send({ action: "start", settings: {} }), () => model.send({ action: "stop" })));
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
