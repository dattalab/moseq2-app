// Step 5, Train PCA: its status (up to date or not, and why), the results once trained (how much of
// the animal's shape changes the first components capture, and the components themselves, with the
// Export button), where it runs, more settings folded away, and the button. While it trains, the status
// says how far along it is, with the time left, and the footer holds Stop; on a cluster the training is
// a job that outlives the notebook, and the page asks Python every few seconds where it stands, as it does while
// a run that is not this page's holds the step (`status.elsewhere`). State from Python: `status`, `results`,
// `sections`, `saved`, `run`, `lines`, `problem` and `exportable`.

// How often, in milliseconds, the page asks where a job it shows running stands.
const POLL_EVERY = 3000;

const SVGNS = SVG_NS;

function svgEl(parent, tag, attrs, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}

// Whether the components trained reach 90% of the shape change: `n_for_90` is the last component when they don't.
function reaches90(results) {
  return results.cumulative[results.n_for_90 - 1] >= 0.9;
}

// The share of shape change captured by the first n components, for n = 1 to all of them, with the
// 90% line and the point where it's reached marked; no point is marked when it isn't reached. The point's label
// sits beside it on the side with room, and "90% line" above its line at the left, below the curve's start.
function captureChart(results) {
  const W = 640, H = 220, L = 44, R = 16, T = 14, B = 34;
  const cum = results.cumulative;
  const n = cum.length;
  const x = (i) => L + (i / Math.max(1, n - 1)) * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "m2-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Share of the animal's shape change captured by the first components");
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svgEl(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "m2-grid" });
    svgEl(svg, "text", { x: L - 8, y: y(v) + 4, class: "m2-tick", "text-anchor": "end" }, `${v * 100}%`);
  }
  for (const i of [0, 4, 9, 14, 19, n - 1]) {
    if (i < n) svgEl(svg, "text", { x: x(i), y: H - B + 18, class: "m2-tick", "text-anchor": "middle" }, String(i + 1));
  }
  svgEl(svg, "text", { x: (L + W - R) / 2, y: H - 2, class: "m2-tick", "text-anchor": "middle" }, "Components");
  svgEl(svg, "line", { x1: L, x2: W - R, y1: y(0.9), y2: y(0.9), class: "m2-ref" });
  svgEl(svg, "text", { x: L + 6, y: y(0.9) - 5, class: "m2-tick", "text-anchor": "start" }, "90% line");
  svgEl(svg, "polyline", { points: cum.map((v, i) => `${x(i)},${y(v)}`).join(" "), class: "m2-line" });
  const k = reaches90(results) ? results.n_for_90 - 1 : -1;
  cum.forEach((v, i) => {
    const on = i === k;
    const c = svgEl(svg, "circle", { cx: x(i), cy: y(v), r: on ? 6 : 3.5, class: on ? "m2-point on" : "m2-point" });
    svgEl(c, "title", {}, `First ${i + 1}: ${(v * 100).toFixed(1)}%`);
  });
  if (k >= 0) {
    // Right of the point and below it, where the curve has risen past; left of it and above, where the curve
    // is still below, when the point is in the right half.
    const left = x(k) > (L + W - R) / 2;
    svgEl(svg, "text", { x: left ? x(k) - 10 : x(k) + 10, y: left ? y(cum[k]) - 10 : y(cum[k]) + 18,
      class: "m2-chart-label", "text-anchor": left ? "end" : "start" },
      `${results.n_for_90} components: ${(cum[k] * 100).toFixed(0)}%`);
  }
  return svg;
}

// Each component's image is clear where the shape doesn't change, so it sits on the page's own wash, in
// light and dark; "no change" is that wash.
const WASH = "background: var(--m2-wash); box-shadow: inset 0 0 0 1px var(--m2-rule)";

function componentsGrid(results) {
  return h("div", {},
    h("div", { class: "m2-components" },
      results.components.map((src, i) => h("figure", { class: "m2-component" },
        h("img", { src, alt: `Component ${i + 1}`, width: 96, height: 96, style: WASH }),
        h("figcaption", {}, String(i + 1))))),
    h("div", { class: "m2-legend" },
      h("span", {}, h("span", { class: "m2-swatch", style: "background: #2a78d6" }), "lower than the average shape"),
      h("span", {}, h("span", { class: "m2-swatch", style: WASH }), "no change"),
      h("span", {}, h("span", { class: "m2-swatch", style: "background: #e34948" }), "higher")));
}

// Settings sections from declarations; a section's `note` sits under its title, and a section with
// `fold` starts folded.
function noteSections(sections, values, folds, setValue) {
  return sections.map((s) => {
    const rows = s.fields.filter((f) => shown(f, values)).map((f) => row(f, control(f, values[f.key], (v) => setValue(f.key, v))));
    const note = s.note ? h("div", { class: "m2-section-lead" }, s.note) : null;
    if (!s.fold) return h("div", { class: "m2-section" }, h("div", { class: "m2-section-title" }, s.title), note, rows);
    return h("div", { class: "m2-section" },
      h("details", { class: "m2-fold", open: folds[s.title] || false, ontoggle: (e) => { folds[s.title] = e.target.open; } },
        h("summary", {}, s.title), note, rows));
  });
}

// Status: while the step runs, a spinner, what it's doing and since when, and a bar of how far along with
// the time left under it (none while it copies a PCA, or while its job waits in the queue); otherwise up to
// date or not, and why.
function runStatus(status) {
  if (status.state !== "running") return statusBand(status);
  const percent = status.progress;
  return h("div", { class: "m2-status" },
    h("div", { class: "m2-status-head" }, h("div", { class: "m2-section-title" }, "Status")),
    h("div", { class: "m2-status-line", style: "display: flex; align-items: center; gap: 10px; padding-bottom: 8px" },
      h("span", { class: "m2-spinner", "aria-hidden": "true" }), status.text),
    percent == null ? null : h("div", { style: "padding: 0 18px 8px 18px" },
      h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100,
        "aria-label": status.text }, h("span", { style: `width: ${percent}%` }))),
    percent == null ? null
      : h("div", { class: "m2-status-note" }, timeLeftText({ done: percent, total: 100, step_times: status.step_times })));
}

// The section title of the results, with the Export button at its right.
function resultsTitle(model) {
  const button = exportButton(model);
  return h("div", { class: "m2-section-title" }, "Results",
    button ? h("span", { style: "margin-left: auto; font-size: 14px; font-weight: 400" }, button) : null);
}

// While the step runs: where, that you can keep using the notebook, and Stop (Claude's draft wording). A run
// with no `text` (copying a PCA, about a second) has no Stop.
function runningFooter(title, text, onStop) {
  return h("div", { class: "m2-footer dirty" },
    h("div", { class: "m2-footer-text" }, h("div", { class: "m2-footer-title" }, title), text || null),
    text ? h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop"))
      : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings" }, seen.map((t) => noteChip(t, true)));
}

function render({ model, el }) {
  let saved = structuredClone(model.get("saved"));
  let draft = structuredClone(saved);
  const folds = {};
  const root = h("div", { class: `m2 phase-${model.get("phase") || "pca"}` });
  el.append(root);

  function paint() {
    root.className = `m2 phase-${model.get("phase") || "pca"}`;
    const status = model.get("status");
    const results = model.get("results");
    const run = model.get("run");
    const where = run.where === "the cluster" ? "on the cluster" : "on this computer";
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      runStatus(status),
      runWarnings(run, model.get("lines")),
      results.cumulative ? h("div", { class: "m2-section" },
        resultsTitle(model),
        h("div", { class: "m2-section-lead" }, reaches90(results)
          ? `The first ${results.n_for_90} components capture ${(results.share_at_n * 100).toFixed(0)}% of how the `
            + "animal's shape changes from frame to frame."
          : `All ${results.n_for_90} components capture ${(results.share_at_n * 100).toFixed(0)}% of how the `
            + "animal's shape changes from frame to frame, short of the 90% line."),
        captureChart(results),
        h("div", { class: "m2-section-lead", style: "margin-top: 16px" },
          "Each component is one way the animal's shape changes, most important first."),
        componentsGrid(results)) : null,
      ...noteSections(model.get("sections"), draft, folds, (k, v) => { draft = { ...draft, [k]: v }; paint(); }),
      run.state === "running"
        ? runningFooter(`Training ${where}`,
          run.where === "the cluster"
            ? "The job keeps running if you close the notebook; run this cell again to see where it stands."
            : results.cumulative
              ? "You can keep using the notebook. Stop ends training, and the PCA from before stays."
              : "You can keep using the notebook. Stop ends training.",
          () => model.send({ action: "stop" }))
        : runFooter(status, run, { first: "Train PCA", again: "Train again", stale: "Train PCA again",
          note: "The settings above are saved when training starts." },
          () => model.send({ action: "start", settings: draft })),
    ].filter(Boolean));
  }

  for (const name of ["status", "results", "run", "phase", "problem", "sections", "lines", "exportable"]) {
    model.on(`change:${name}`, paint);
  }
  // A run, a refused start or another GUI changing the saved settings leaves what was typed in the fields.
  model.on("change:saved", () => {
    const now = structuredClone(model.get("saved"));
    draft = keepTyped(draft, saved, now);
    saved = now;
    paint();
  });
  paint();
  // Ask where a run this page shows going on stands (a job's progress; for a run on this computer, only whether
  // the notebook still answers), and after a run that is not this page's until it ends.
  const stopPolling = pollWhile(model, el, root, POLL_EVERY,
    () => model.get("run").state === "running" || (model.get("status") || {}).elsewhere);
  return () => { stopPolling(); root.remove(); };
}

export default { render };
