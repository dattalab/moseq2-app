// Apply model: labelling recordings added to the project after the model was fitted, with the project's own
// model and PCA. Its status (waiting for Fit model, can't label and why, how many included recordings have no
// labels from the model yet, or up to date; while labelling runs, how far it has got, with a bar, the time
// it has left and when the page last heard from it), the new
// recordings one per line, where it runs (saying labelling runs apart from the notebook), the help page, and
// the button. Labelling runs outside the notebook's kernel, as a fit does; while it runs, the page asks Python
// every few seconds how far it has got, and Stop ends it. While labelling started elsewhere computes the scores
// and changepoints first, the status says so, the button is held and the page asks after it until it ends
// (`status.elsewhere`). State from Python: `status`, `results`, `sections`, `saved`, `run`, `lines`, `help_page` and
// `problem`.

// How often, in milliseconds, the page asks where running labelling stands.
const POLL_EVERY = 3000;

function spinnerStatus(text, bar, checked) {
  return h("div", { class: "m2-status" },
    h("div", { class: "m2-status-head" }, h("div", { class: "m2-section-title" }, "Status"), lastUpdated(checked)),
    h("div", { class: "m2-status-line", style: "display: flex; align-items: center; gap: 10px; padding-bottom: 8px" },
      h("span", { class: "m2-spinner", "aria-hidden": "true" }), text),
    bar);
}

// The status: what the project needs; while labelling runs, a spinner, how far it has got, a bar with the time
// left under it and when the page last heard from it; while it is starting (the PC scores computed first), a
// spinner and the latest line it said.
function applyStatus(status, run, lines) {
  if (status.state === "running") {
    const percent = run.total ? Math.min(100, Math.round(100 * (run.done || 0) / run.total)) : 0;
    const bar = run.queued || !run.total ? null : [h("div", { style: "padding: 0 18px 8px 18px" },
      h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100,
        "aria-label": status.text }, h("span", { style: `width: ${percent}%` }))),
      h("div", { class: "m2-status-note m2-time-left" },
        `${timeLeftText({ done: run.done || 0, total: run.total, step_times: run.step_times || [] })}.`)];
    return spinnerStatus(status.text, bar, run.state === "running" ? run.checked : null);
  }
  if (run.state === "running") {
    const said = lines.filter((l) => l.kind === "status").map((l) => l.text);
    return spinnerStatus(said.length ? said[said.length - 1] : "Getting ready…", null);
  }
  return statusBand(status);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings" }, seen.map((t) => noteChip(t, true)));
}

// The included recordings the model labels nothing of, one per line, in a box that keeps its scroll position
// when the page is drawn again. Claude's draft.
function newRecordings(names, scroll) {
  if (!names.length) return null;
  const lead = names.length === 1
    ? "This recording has no labels from the model yet."
    : `These ${names.length} recordings have no labels from the model yet.`;
  const list = h("div", { class: "m2-plan", onscroll: (e) => { scroll.top = e.target.scrollTop; } },
    names.map((name) => h("div", { class: "m2-plan-row" }, h("span", { class: "m2-check-name" }, name))));
  requestAnimationFrame(() => { list.scrollTop = scroll.top; });
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-section-title" }, "New recordings"),
    h("div", { class: "m2-section-lead" }, lead),
    list);
}

// Settings sections from declarations, a section's `note` under its title.
function applySections(sections, values, setValue) {
  return sections.map((s) => h("div", { class: "m2-section" },
    h("div", { class: "m2-section-title" }, s.title),
    s.note ? h("div", { class: "m2-section-lead" }, s.note) : null,
    s.fields.filter((f) => shown(f, values)).map((f) => row(f, control(f, values[f.key], (v) => setValue(f.key, v))))));
}

// The help page (`help_page`: its name and address from Python), in a band of its own under the sections, lined up
// with their text.
function helpLine(help) {
  if (!help || !help.page) return null;
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-section-lead", style: "margin: 10px 0 6px 0" }, "Adding recordings to a project with a model: see ",
      h("a", { class: "m2-doc", href: help.link, target: "_blank", rel: "noopener" }, help.page), "."));
}

// While labelling runs: where, whether it outlives the notebook (only a cluster job does), and Stop. Otherwise the run footer.
function applyFooter(status, run, onStart, onStop) {
  if (run.state === "running" && status.state === "running") {
    return h("div", { class: "m2-footer dirty" },
      h("div", { class: "m2-footer-text" },
        h("div", { class: "m2-footer-title" }, `Labelling ${run.where === "the cluster" ? "on the cluster" : "on this computer"}`),
        run.where === "the cluster"
          ? "Labelling keeps running if you close the notebook; run this cell again when you come back to see where it stands."
          : "You can keep using the notebook. Stop or closing the notebook ends the labelling; run this cell again to start it again."),
      h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button", onclick: onStop }, "Stop")));
  }
  return runFooter(status, run, { first: "Label new recordings", again: "Label new recordings",
    stale: "Label new recordings", note: "The settings above are saved when labelling starts." }, onStart);
}

function render({ model, el }) {
  let saved = structuredClone(model.get("saved"));
  let draft = structuredClone(saved);
  const scroll = { top: 0 };
  const root = h("div", { class: `m2 phase-${model.get("phase") || "modeling"}` });
  el.append(root);

  function paint() {
    root.className = `m2 phase-${model.get("phase") || "modeling"}`;
    const status = model.get("status");
    const run = model.get("run");
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      applyStatus(status, run, model.get("lines")),
      runWarnings(run, model.get("lines")),
      newRecordings((model.get("results") || {}).to_label || [], scroll),
      ...applySections(model.get("sections"), draft, (k, v) => { draft = { ...draft, [k]: v }; paint(); }),
      helpLine(model.get("help_page")),
      applyFooter(status, run, () => model.send({ action: "start", settings: draft }), () => model.send({ action: "stop" })),
    ].filter(Boolean));
  }

  for (const name of ["status", "results", "phase", "problem", "sections", "lines"]) model.on(`change:${name}`, paint);
  // A check of running labelling that finds only the time moved changes only "Last updated".
  onRunChange(model, root, paint);
  // A run, a refused start or another GUI changing the saved settings leaves what was typed in the fields.
  model.on("change:saved", () => {
    const now = structuredClone(model.get("saved"));
    draft = keepTyped(draft, saved, now);
    saved = now;
    paint();
  });
  paint();
  // Ask where running labelling stands while this page shows it.
  const poll = setInterval(() => {
    if (model.get("run").state === "running" || model.get("status").elsewhere) model.send({ action: "poll" });
  }, POLL_EVERY);
  return () => { clearInterval(poll); root.remove(); };
}

export default { render };
