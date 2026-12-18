// Step 6, Scores and changepoints: status, results (how often the animal switches movement, and a few
// seconds of one recording with the switches marked, with the Export button), where it runs, more
// settings, the button. While it runs, the status says how far along it is through the scores, then the
// changepoints, with the time left, and the footer holds Stop; on a cluster the run is a job that outlives
// the notebook, and the page asks Python every few seconds where it stands, as it does while a run that is not
// this page's holds the step (`status.elsewhere`). State from Python: `status`, `results`, `sections`, `saved`,
// `run`, `lines`, `problem` and `exportable`.

// How often, in milliseconds, the page asks where a job it shows running stands.
const POLL_EVERY = 3000;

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

// Status: while the step runs, a spinner, what it's doing and since when, and a bar of how far along with
// the time left under it (none while its job waits in the queue); otherwise up to date or not, and why.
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

function results(r, model) {
  if (r.median === undefined) return null;
  return h("div", { class: "m2-section" },
    resultsTitle(model),
    h("div", { class: "m2-section-lead" },
      `The animal switches from one movement to the next about every ${r.median.toFixed(1)} seconds (the median). `
      + "Fit model uses this as its target syllable length."),
    durationHistogram(r.hist, r.edges, r.median, "How long the animal holds a movement before switching"),
    r.scores ? h("div", { class: "m2-section-lead", style: "margin-top: 18px" },
      `${r.seconds} seconds of ${r.session}: the first three components, with the switches found.`) : null,
    r.scores ? tracesWithChanges(r.scores, r.seconds, r.cps, ["Component 1", "Component 2", "Component 3"], TRACE_COLORS)
      : null);
}

function render({ model, el }) {
  let saved = structuredClone(model.get("saved"));
  let draft = structuredClone(saved);
  const folds = {};
  const root = h("div", { class: "m2 phase-pca" });
  el.append(root);

  function paint() {
    const status = model.get("status");
    const r = model.get("results");
    const run = model.get("run");
    // waiting for Train PCA with nothing computed yet: the button still names the first run
    const shownStatus = status.state === "blocked" && r.median === undefined ? { ...status, state: "none" } : status;
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      runStatus(status),
      runWarnings(run, model.get("lines")),
      results(r, model),
      ...noteSections(model.get("sections"), draft, folds, (k, v) => { draft = { ...draft, [k]: v }; paint(); }),
      run.state === "running"
        ? runningFooter(`Computing ${run.where === "the cluster" ? "on the cluster" : "on this computer"}`,
          run.where === "the cluster"
            ? "The job keeps running if you close the notebook; run this cell again to see where it stands."
            : "You can keep using the notebook. Stop ends the run, and whatever it hasn't finished stays as it was.",
          () => model.send({ action: "stop" }))
        : runFooter(shownStatus, run, { first: "Compute", again: "Compute again", stale: "Compute again",
          note: "The settings above are saved when it starts." }, () => model.send({ action: "start", settings: draft }),
        (action) => model.send({ action })),
    ].filter(Boolean));
  }

  for (const name of ["status", "results", "run", "problem", "sections", "lines", "exportable"]) {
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
