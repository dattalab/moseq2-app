// Step 7, Fit model: its status (up to date or not, and why; while a fit runs, its round with a bar and
// its latest line about syllable length), the results once fitted (how many syllables, how long they
// last, a strip of one recording's syllables, and how often each occurs, by its number in the model), the
// target syllable length (the changepoints' median, or a length set here),
// where it runs (saying the fit runs apart from the notebook), more settings folded away, and the button.
// The fit runs outside the notebook's kernel; while one runs, the page asks Python every few seconds how
// far it has got, and Stop ends it. State from Python: `status`, `results`, `sections`, `saved`, `run`,
// `lines`, `problem` and `mode`: `trained` when Setup names a model fitted before, which the step labels
// the recordings with ("Label recordings") instead of fitting one.

// How often, in milliseconds, the page asks where a running fit stands.
const POLL_EVERY = 3000;

const STRIP_COLORS = ["#2aa654", "#d66919", "#00a0ce"];   // the three strip colours from the token table

// A few seconds of one recording's syllables: the three that fill most of it in colour, the rest grey.
function syllableStrip(strip, fps) {
  const colorOf = (s) => { const i = strip.colored.indexOf(s); return i >= 0 ? STRIP_COLORS[i] : null; };
  const bars = strip.segments.map(([s, n]) => h("div", {
    title: s >= 0 ? `syllable ${s}, ${(n / fps).toFixed(1)} s` : `no syllable, ${(n / fps).toFixed(1)} s`,
    class: colorOf(s) ? "m2-seg" : "m2-seg rest",
    style: `flex: ${n} 1 0px;${colorOf(s) ? ` background: ${colorOf(s)};` : ""}` }));
  const seconds = strip.segments.reduce((a, [, n]) => a + n, 0) / fps;
  return h("div", { class: "m2-strip-wrap" },
    h("div", { class: "m2-segs" }, bars),
    h("div", { class: "m2-strip-axis-labels" }, h("span", {}, "0 s"), h("span", {}, `${seconds.toFixed(0)} s`)),
    h("div", { class: "m2-legend" },
      strip.colored.map((s, i) => h("span", {}, h("span", { class: "m2-swatch", style: `background: ${STRIP_COLORS[i]}` }), `syllable ${s}`)),
      h("span", {}, h("span", { class: "m2-swatch m2-swatch-rest" }), "other syllables")));
}

// The target syllable length: the changepoints' median (`median`), or a length set here, which starts at
// that median (`field.median`); the note under it says what the median is.
function targetControl(field, value, onChange) {
  const own = value !== "median";
  const choose = (choice) => {
    if ((choice !== "median") === own) return;
    onChange(choice === "median" ? "median" : (field.median ?? field.min));
  };
  return h("div", {},
    segmentedControl(field, own ? "own" : "median", choose),
    own ? h("div", { style: "margin-top: 8px" }, numberControl({ ...field, hint: null }, value, onChange)) : null,
    field.hint ? h("div", {}, h("span", { class: "m2-note" }, field.hint)) : null);
}
CONTROLS.target = targetControl;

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

// The status: up to date or not, and why; while a fit runs, a spinner, its round, a bar, and the fit's
// latest line about how long syllables last.
function fitStatus(status, run) {
  if (status.state !== "running") return statusBand(status);
  const percent = run.total ? Math.min(100, Math.round(100 * (run.done || 0) / run.total)) : 0;
  return h("div", { class: "m2-status" },
    h("div", { class: "m2-status-head" }, h("div", { class: "m2-section-title" }, "Status")),
    h("div", { class: "m2-status-line", style: "display: flex; align-items: center; gap: 10px; padding-bottom: 8px" },
      h("span", { class: "m2-spinner", "aria-hidden": "true" }), status.text),
    run.queued ? null : h("div", { style: "padding: 0 18px 8px 18px" },
      h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100,
        "aria-label": status.text }, h("span", { style: `width: ${percent}%` }))),
    run.stage ? h("div", { class: "m2-status-note" }, run.stage) : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings" }, seen.map((t) => h("span", { class: "m2-note warn" }, t)));
}

// The lead sentence: how many syllables make up 99% of the times syllables occur (Analysis's count), and how
// long they last against the target. Claude's draft.
function resultsLead(r) {
  const median = r.median.toFixed(2);
  const length = r.target == null ? `Their median length is ${median} s.`
    : median === r.target.toFixed(2) ? `Their median length is ${median} s, on the ${median} s target.`
    : `Their median length is ${median} s, aiming for ${r.target.toFixed(2)} s.`;
  return `${r.used} syllables make up 99% of the times syllables occur (the model could use up to ${r.max_states}). ${length}`;
}

function results(r) {
  if (r.median === undefined) return null;
  const fps = r.fps || 30;
  const seconds = Math.round(r.strip.segments.reduce((a, [, n]) => a + n, 0) / fps);
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-section-title" }, "Results"),
    h("div", { class: "m2-section-lead" }, resultsLead(r)),
    durationHistogram(r.hist, r.edges, r.median, "How long syllables last"),
    h("div", { class: "m2-section-lead", style: "margin-top: 18px" }, `${seconds} seconds of ${r.strip.session}, as the model labels it.`),
    syllableStrip(r.strip, fps),
    // Claude's draft: the chart's caption.
    h("div", { class: "m2-section-lead", style: "margin-top: 18px" },
      `How often each syllable occurs (the first ${r.usage.length}).`),
    rankedBars(r.usage, (u) => u.share, (u) => u.syllable, new Set(), "Share of occurrences for each syllable"));
}

// While a fit runs: where, that it outlives the notebook, and Stop. Otherwise the run footer.
function fitFooter(status, run, hasModel, labelling, onStart, onStop, onAnswer) {
  if (run.state === "running") {
    const verb = run.labelling ? "Labelling" : "Fitting";
    return h("div", { class: "m2-footer dirty" },
      h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" }, `${verb} ${run.where === "the cluster" ? "on the cluster" : "on this computer"}`),
        `${run.labelling ? "Labelling" : "The fit"} keeps running if you close the notebook; run this cell again to see where it stands.`),
      h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop")));
  }
  // waiting for Scores and changepoints with no model yet: the button still names the first fit
  const shownStatus = status.state === "blocked" && !hasModel ? { ...status, state: "none" } : status;
  return runFooter(shownStatus, run, labelling
    ? { first: "Label recordings", again: "Label again", stale: "Label recordings",
      note: "The settings above are saved when labelling starts." }
    : { first: "Fit the model", again: "Fit again", stale: "Fit again",
      note: "The settings above are saved when fitting starts." }, onStart, onAnswer);
}

function render({ model, el }) {
  let saved = structuredClone(model.get("saved"));
  let draft = structuredClone(saved);
  const folds = {};
  const root = h("div", { class: `m2 phase-${model.get("phase") || "modeling"}` });
  el.append(root);

  function paint() {
    root.className = `m2 phase-${model.get("phase") || "modeling"}`;
    const status = model.get("status");
    const r = model.get("results");
    const run = model.get("run");
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      fitStatus(status, run),
      runWarnings(run, model.get("lines")),
      results(r),
      ...noteSections(model.get("sections"), draft, folds, (k, v) => { draft = { ...draft, [k]: v }; paint(); }),
      fitFooter(status, run, r.median !== undefined, model.get("mode") === "trained",
        () => model.send({ action: "start", settings: draft }), () => model.send({ action: "stop" }),
        (action) => model.send({ action })),
    ].filter(Boolean));
  }

  for (const name of ["status", "results", "run", "phase", "problem", "sections", "lines", "mode"]) model.on(`change:${name}`, paint);
  // A run, a refused start or another GUI changing the saved settings leaves what was typed in the fields.
  model.on("change:saved", () => {
    const now = structuredClone(model.get("saved"));
    draft = keepTyped(draft, saved, now);
    saved = now;
    paint();
  });
  paint();
  // Ask where a running fit stands while this page shows it.
  const poll = setInterval(() => {
    if (model.get("run").state === "running") model.send({ action: "poll" });
  }, POLL_EVERY);
  return () => { clearInterval(poll); root.remove(); };
}

export default { render };
