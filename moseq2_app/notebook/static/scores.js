// Step 6, Scores and changepoints: status, results (how often the mouse switches movement, and a few
// seconds of one recording with the switches marked), where it runs (saying the work runs inside the
// notebook), more settings, the button. While it runs, a line follows its progress through the scores,
// then the changepoints. State from Python: `status`, `results`, `sections`, `saved`, `run`, `lines`
// and `problem`.

const TRACE_COLORS = ["#3987e5", "#d95926", "#199e70"];   // three categorical slots, apart in every pairing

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

// While the step runs: where, and how far along. You can keep using the notebook meanwhile.
function runningLine(run, verb) {
  if (run.state !== "running") return null;
  return h("div", { class: "m2-progress-line" }, h("span", { class: "m2-spinner", "aria-hidden": "true" }),
    `${verb} on ${run.where}, ${run.progress || 0}%. You can keep using the notebook.`);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings" }, seen.map((t) => h("span", { class: "m2-note warn" }, t)));
}

function results(r) {
  if (r.median === undefined) return null;
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-section-title" }, "Results"),
    h("div", { class: "m2-section-lead" },
      `The mouse switches from one movement to the next about every ${r.median.toFixed(1)} seconds (the median). `
      + "Fit model uses this as its target syllable length."),
    durationHistogram(r.hist, r.edges, r.median, "How long the mouse holds a movement before switching"),
    r.scores ? h("div", { class: "m2-section-lead", style: "margin-top: 18px" },
      `${r.seconds} seconds of ${r.session}: the first three components, with the switches found.`) : null,
    r.scores ? tracesWithChanges(r.scores, r.seconds, r.cps, ["Component 1", "Component 2", "Component 3"], TRACE_COLORS)
      : null);
}

function render({ model, el }) {
  let draft = structuredClone(model.get("saved"));
  const folds = {};
  const root = h("div", { class: "m2 phase-pca" });
  el.append(root);

  function paint() {
    const status = model.get("status");
    const r = model.get("results");
    const run = model.get("run");
    // waiting for Train PCA with nothing computed yet: the button still names the first run
    const shownStatus = status.blocked && r.median === undefined ? { ...status, state: "none" } : status;
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      statusBand(status),
      runningLine(run, "Computing"),
      runWarnings(run, model.get("lines")),
      results(r),
      ...noteSections(model.get("sections"), draft, folds, (k, v) => { draft = { ...draft, [k]: v }; paint(); }),
      runFooter(shownStatus, run, { first: "Compute", again: "Compute again", stale: "Compute again",
        note: "The settings above are saved when it starts." }, () => model.send({ action: "start", settings: draft })),
    ].filter(Boolean));
  }

  for (const name of ["status", "results", "run", "problem", "sections", "lines"]) model.on(`change:${name}`, paint);
  model.on("change:saved", () => { draft = structuredClone(model.get("saved")); paint(); });
  paint();
  return () => { root.remove(); };
}

export default { render };
