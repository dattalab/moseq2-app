// Step 7, Fit model: its status (up to date or not, and why; while a fit runs, its round with a bar and
// its latest line about syllable length, then each stage of the syllables' results with a bar), the
// results once fitted (how many syllables, how long they last, and how often each occurs, by its number
// in the model), the target syllable length (the changepoints' median, or a length set here),
// where it runs (saying the fit runs apart from the notebook), more settings folded away, and the button.
// The fit runs outside the notebook's kernel; while one runs, the page asks Python every few seconds how
// far it has got, saying when it last heard ("Last updated") and how long the rounds or the stage going on
// have left, and Stop ends it; labelling new recordings with the model runs the same way, and the page
// follows it in its words while it runs. Each part of the page repaints on its own, so what a check of the
// run changes leaves the results and the settings as they are. State from Python: `status`, `results`,
// `sections`, `saved`, `run`, `lines` and `problem`.

// How often, in milliseconds, the page asks where a running fit stands.
const POLL_EVERY = 3000;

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
    field.hint ? h("div", {}, noteChip(field.hint)) : null);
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

// How long the run has left, under its bar: the fitting rounds' time left, saying the syllables' results
// follow; a stage of those results', with which of them it is; labelling's own. Claude's drafts.
function fitTimeLeft(run) {
  const left = timeLeftText({ done: run.done || 0, total: run.total, step_times: run.step_times || [] });
  if (run.labelling) return `${left}.`;
  if (run.stage_number) return `${left} in this stage (${run.stage_number} of ${run.stages}).`;
  return `${left} in the fitting rounds; then each syllable's statistics, crowd movie, group and Syllable explorer measures are computed.`;
}

// The status: up to date or not, and why; while a fit runs, a spinner, its round, when the page last heard
// from it, a bar with the time left under it, and the fit's latest line about how long syllables last.
function fitStatus(status, run) {
  if (status.state !== "running") return statusBand(status);
  const percent = run.total ? Math.min(100, Math.round(100 * (run.done || 0) / run.total)) : 0;
  const counting = !run.queued && run.state === "running";
  return h("div", { class: "m2-status" },
    h("div", { class: "m2-status-head" }, h("div", { class: "m2-section-title" }, "Status"),
      run.state === "running" ? lastUpdated(run.checked) : null),
    h("div", { class: "m2-status-line", style: "display: flex; align-items: center; gap: 10px; padding-bottom: 8px" },
      h("span", { class: "m2-spinner", "aria-hidden": "true" }), status.text),
    counting ? h("div", { style: "padding: 0 18px 8px 18px" },
      h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100,
        "aria-label": status.text }, h("span", { style: `width: ${percent}%` }))) : null,
    counting ? h("div", { class: "m2-status-note m2-time-left" }, fitTimeLeft(run)) : null,
    run.stage ? h("div", { class: "m2-status-note" }, run.stage) : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings" }, seen.map((t) => noteChip(t, true)));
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
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-section-title" }, "Results"),
    h("div", { class: "m2-section-lead" }, resultsLead(r)),
    durationHistogram(r.hist, r.edges, r.median, "How long syllables last"),
    // Claude's draft: the chart's caption.
    h("div", { class: "m2-section-lead", style: "margin-top: 18px" },
      `How often each syllable occurs (the first ${r.usage.length}).`),
    rankedBars(r.usage, (u) => u.share, (u) => u.syllable, new Set(), "Share of occurrences for each syllable"));
}

// While a fit runs: where, and where it was started when that was outside a notebook (`run.started_in`), whether it
// outlives the notebook (a cluster job does; a process on this computer ends with the kernel), and Stop. Otherwise the run footer.
function fitFooter(status, run, hasModel, onStart, onStop, onAnswer) {
  if (run.state === "running") {
    const verb = run.labelling ? "Labelling" : "Fitting";
    const started = run.started_in ? `, started ${run.started_in}` : "";
    return h("div", { class: "m2-footer dirty" },
      h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" },
          `${verb} ${run.where === "the cluster" ? "on the cluster" : "on this computer"}${started}`),
        run.where === "the cluster"
          ? `${run.labelling ? "Labelling" : "The fit"} keeps running if you close the notebook; run this cell again when you come back to see where it stands.`
          : run.labelling
            ? "You can keep using the notebook. Stop or closing the notebook ends the labelling; run this cell again to start it again."
            : "You can keep using the notebook. Stop or closing the notebook ends the fit; run this cell again to continue it from its last save."),
      h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop")));
  }
  // waiting for Scores and changepoints with no model yet: the button still names the first fit
  const shownStatus = status.state === "blocked" && !hasModel ? { ...status, state: "none" } : status;
  return runFooter(shownStatus, run, { first: "Fit the model", again: "Fit again", stale: "Fit again",
    note: "The settings above are saved when fitting starts." }, onStart, onAnswer);
}

function render({ model, el }) {
  let saved = structuredClone(model.get("saved"));
  let draft = structuredClone(saved);
  const folds = {};
  const root = h("div", { class: `m2 phase-${model.get("phase") || "modeling"}` });
  // The status and what the run warns, the results and settings, and the footer: each repaints on its own.
  const head = h("div", {}), body = h("div", {}), foot = h("div", {});
  root.append(head, body, foot);
  el.append(root);

  function paintHead() {
    root.className = `m2 phase-${model.get("phase") || "modeling"}`;
    const run = model.get("run");
    head.replaceChildren(...[
      problemPanel(model.get("problem")),
      fitStatus(model.get("status"), run),
      runWarnings(run, model.get("lines")),
    ].filter(Boolean));
  }

  function paintBody() {
    body.replaceChildren(...[
      results(model.get("results")),
      ...noteSections(model.get("sections"), draft, folds, (k, v) => { draft = { ...draft, [k]: v }; paintBody(); }),
    ].filter(Boolean));
  }

  function paintFoot() {
    foot.replaceChildren(fitFooter(model.get("status"), model.get("run"), model.get("results").median !== undefined,
      () => model.send({ action: "start", settings: draft }), () => model.send({ action: "stop" }),
      (action) => model.send({ action })));
  }

  function paint() {
    paintHead();
    paintFoot();
  }

  for (const name of ["status", "phase", "problem", "lines"]) model.on(`change:${name}`, paint);
  // A check of a running fit that finds only the time moved changes only "Last updated".
  onRunChange(model, root, paint);
  model.on("change:results", () => { paintBody(); paintFoot(); });
  model.on("change:sections", paintBody);
  // A run, a refused start or another GUI changing the saved settings leaves what was typed in the fields.
  model.on("change:saved", () => {
    const now = structuredClone(model.get("saved"));
    draft = keepTyped(draft, saved, now);
    saved = now;
    paintBody();
  });
  paint();
  paintBody();
  // Ask where a running fit stands while this page shows it.
  const stopPolling = pollWhile(model, el, root, POLL_EVERY,
    () => model.get("run").state === "running" || (model.get("status") || {}).elsewhere);
  return () => { stopPolling(); root.remove(); };
}

export default { render };
