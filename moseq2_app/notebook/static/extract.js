// Step 3, Extract: what this run will do (one row per recording), where it runs, more settings
// folded away, and a footer with the button that starts it. While it runs, the rows show progress,
// each extracting row the time it has left, and the list when the page last heard how the run stands.
// State from Python: `recordings` (each with its plan; a failing one, whose animal could not be measured, with
// its `problem`), `facts` (what the recordings decide for every extraction, shown as facts), `sections`, `saved`,
// `run`, `status` (a run that is not this page's, `elsewhere`) and `problem`. While a run is shown going on, here or
// elsewhere, the page asks Python every few seconds where it stands.

// How often, in milliseconds, the page asks where a run going on stands.
const POLL_EVERY = 3000;

const PLAN = {
  new: { cls: "new", label: "New" },
  redo: { cls: "redo", label: "Redo" },
  done: { cls: "done", label: "Up to date" },
  "in progress": { cls: "muted", label: "In progress" },
  failing: { cls: "failed", label: "Can't be extracted" },
};

function planSummary(recordings) {
  const n = (p) => recordings.filter((r) => r.plan === p).length;
  return h("div", { class: "m2-summary" },
    n("new") ? h("span", { class: "m2-chip new" }, `${n("new")} new`) : null,
    n("redo") ? h("span", { class: "m2-chip redo" }, `${n("redo")} to redo`) : null,
    n("in progress") ? h("span", { class: "m2-chip muted" }, `${n("in progress")} in progress`) : null,
    n("failing") ? h("span", { class: "m2-chip failed" }, `${n("failing")} can't be extracted`) : null,
    h("span", { class: "m2-chip done" }, `${n("done")} up to date`));
}

// The stage a row shows while its recording is measured, before any recording is extracted (the project layer's
// MEASURING). A row whose measuring has counted every step waits for its extraction.
const MEASURING = "Measuring";

function rowState(item) {
  if (item.state === "running" && item.stage === MEASURING) {
    return item.total && item.done >= item.total ? "waiting" : "measuring";
  }
  return item.state;
}

// How many recordings this run measures: those measured or being measured, and those of the run the list read
// as not measured yet whose measuring has not begun.
function toMeasure(items, recordings) {
  const begun = new Set(Object.keys(items).filter((key) => items[key].stage === MEASURING));
  return begun.size + recordings.filter((r) => r.unmeasured && r.id in items && !begun.has(r.id)).length;
}

function runSummary(items, checked, recordings) {
  const states = Object.values(items);
  const n = (s) => states.filter((v) => rowState(v) === s).length;
  const measured = states.filter((v) => v.stage === MEASURING && rowState(v) === "waiting").length;
  return h("div", { class: "m2-summary" },
    n("measuring") ? h("span", { class: "m2-chip new" },
      `Measuring the animals: ${measured} of ${Math.max(toMeasure(items, recordings), measured + n("measuring"))} done`)
      : null,
    n("done") ? h("span", { class: "m2-chip done" }, `${n("done")} extracted`) : null,
    n("running") ? h("span", { class: "m2-chip new" }, `${n("running")} extracting`) : null,
    n("starting") ? h("span", { class: "m2-chip new" }, `${n("starting")} initializing`) : null,
    n("queued") ? h("span", { class: "m2-chip muted" }, `${n("queued")} in the queue`) : null,
    n("waiting") ? h("span", { class: "m2-chip muted" }, `${n("waiting")} waiting`) : null,
    n("failed") ? h("span", { class: "m2-chip failed" }, `${n("failed")} failed`) : null,
    n("cancelled") ? h("span", { class: "m2-chip muted" }, `${n("cancelled")} cancelled`) : null,
    lastUpdated(checked));
}

function percent(item) {
  return item.total ? Math.round(100 * item.done / item.total) : 0;
}

// A running row's words: the pass it is counting, when it says; while it is measured, the frames read of how many,
// then its background, arena and animal (Claude's drafts, for John).
function extractingText(item) {
  if (item.stage === MEASURING) {
    const frames = item.total ? item.total - 2 : 0;
    return item.done < frames ? `Measuring the animal: ${item.done} of ${frames} frames read`
      : "Measuring the animal";
  }
  return item.stage ? `Extracting, ${item.stage.toLowerCase()}: ${percent(item)}%` : `Extracting, ${percent(item)}%`;
}

function timeLeftInRow(item) {
  return item.stage ? `${timeLeftText(item)} in this pass` : timeLeftText(item);
}

function planRow(r, item) {
  const shownState = item ? rowState(item) : "";
  let chip;
  if (item && rowState(item) === "waiting" && item.state === "running") item = { ...item, state: "waiting" };
  if (item) {
    chip = item.state === "done" ? h("span", { class: "m2-chip done" }, "Extracted")
      : item.state === "failed" ? h("span", { class: "m2-chip failed" }, "Failed")
      : item.state === "queued" ? h("span", { class: "m2-chip muted" }, "In the queue")
      : item.state === "cancelled" ? h("span", { class: "m2-chip muted" }, "Cancelled")
      : item.state === "starting" ? h("span", { class: "m2-chip new" }, "Initializing extraction")
      : item.state === "waiting" || item.state === "stopped" ? h("span", { class: "m2-chip muted" }, "Waiting")
      : h("span", { class: "m2-chip new m2-counting" }, extractingText(item));
  } else {
    const p = PLAN[r.plan] || PLAN.new;
    const tip = r.plan === "in progress" || r.plan === "done" ? r.reason || null
      : r.changed && r.changed.length > 1 ? r.changed.join("\n") : null;
    chip = h("span", { class: `m2-chip ${p.cls}`, title: tip },
      r.plan === "redo" ? `Redo: ${r.reason}` : p.label);
  }
  const running = item && (item.state === "running" || item.state === "done");
  const extracting = item && item.state === "running" && item.stage !== MEASURING;
  return h("div", { class: "m2-plan-row", "data-key": r.id, "data-state": shownState },
    h("span", { class: r.plan === "done" && !item ? "m2-check-name m2-dim" : "m2-check-name" }, r.label),
    chip,
    r.meta || extracting ? h("div", { class: "m2-plan-meta" },
      h("span", { class: "m2-check-meta" }, r.meta || ""),
      extracting ? h("span", { class: "m2-check-meta m2-left" }, timeLeftInRow(item)) : null) : null,
    running ? h("div", { class: "m2-bar" }, h("span", { style: `width: ${item.state === "done" ? 100 : percent(item)}%` })) : null,
    item && item.problem && item.problem.title ? problemPanel(item.problem, "m2-in-row")
      : !item && r.problem && r.problem.title ? problemPanel(r.problem, "m2-in-row") : null);
}

// Sorting the list: by name, or by what happens to each recording (problems and work first).
const STATE_ORDER = { failed: 0, running: 1, starting: 1, queued: 2, waiting: 2, stopped: 2, cancelled: 2,
  "in progress": 2, failing: 0, new: 3, redo: 4, done: 5 };

function sortRows(rows, run, sort) {
  const key = (r) => {
    const item = run.items && run.items[r.id];
    return item ? (item.state === "done" ? 5 : STATE_ORDER[item.state]) : STATE_ORDER[r.plan];
  };
  const sorted = [...rows].sort((a, b) => sort.by === "name"
    ? a.label.localeCompare(b.label, undefined, { numeric: true })
    : key(a) - key(b) || a.label.localeCompare(b.label, undefined, { numeric: true }));
  return sort.desc ? sorted.reverse() : sorted;
}

function sortHeader(sort, onSort) {
  const col = (by, label) => {
    const on = sort.by === by;
    return h("button", { class: on ? "m2-sort on" : "m2-sort", type: "button",
      "aria-sort": on ? (sort.desc ? "descending" : "ascending") : "none",
      onclick: () => onSort(on ? { by, desc: !sort.desc } : { by, desc: false }) },
      label, h("span", { class: "m2-sort-arrow", "aria-hidden": "true" }, on ? (sort.desc ? "▼" : "▲") : "▲"));
  };
  return h("div", { class: "m2-plan-head" }, col("name", "Recording"), col("state", "What happens"));
}

function render({ model, el }) {
  let draft = structuredClone(model.get("saved"));
  let sort = { by: "state", desc: false };
  const folds = {};
  const keepScroll = scrollKeeper();  // the list of recordings keeps its place as updates rebuild it
  const root = h("div", { class: `m2 phase-${model.get("phase")}` });
  el.append(root);

  function settingsSection(s) {
    const rows = s.fields.filter((f) => shown(f, draft)).map((f) => row(f, control(f, draft[f.key], (v) => {
      draft = { ...draft, [f.key]: v }; paint();
    })));
    if (!s.fold) return h("div", { class: "m2-section" }, h("div", { class: "m2-section-title" }, s.title), rows);
    const det = h("details", { class: "m2-fold", open: folds[s.title] || false,
      ontoggle: (e) => { folds[s.title] = e.target.open; } },
      h("summary", {}, s.title, h("span", { class: "m2-fold-hint" }, s.fold_hint || "")), rows);
    return h("div", { class: "m2-section" }, det);
  }

  function actionFooter(run, targets) {
    const start = () => model.send({ action: "start", settings: draft });
    const label = (n) => (n === 1 ? "Extract 1 recording" : `Extract ${n} recordings`);
    if (run.state === "running") {
      const cluster = run.where === "the cluster";
      return h("div", { class: "m2-footer dirty" },
        h("div", { class: "m2-footer-text" },
          h("div", { class: "m2-footer-title" }, cluster ? "Extracting on the cluster" : "Extracting on this computer"),
          cluster ? "The jobs keep running if you close the notebook; run this cell again when you come back to see where they stand."
            : "You can keep using the notebook; this list keeps up."),
        h("div", { class: "m2-buttons" }, h("button", { class: "m2-button", type: "button",
          onclick: () => model.send({ action: "stop" }) }, "Stop")));
    }
    const status = model.get("status") || {};
    if (status.elsewhere) {
      return h("div", { class: "m2-footer dirty" },
        h("div", { class: "m2-footer-text" },
          h("div", { class: "m2-footer-title" }, status.text),
          "Extract can start again once that run ends; this list keeps up with it."),
        h("div", { class: "m2-buttons" },
          h("button", { class: "m2-button primary", type: "button", disabled: true },
            targets.length ? label(targets.length) : "Extract")));
    }
    if (run.state === "finished") {
      const failed = Object.entries(run.items).filter(([, v]) => v.state === "failed").map(([k]) => k);
      return h("div", { class: "m2-footer" },
        h("div", { class: "m2-footer-text" },
          failed.length ? `Finished at ${run.finished_at}, with ${failed.length} failed. Fix it above, then extract it again.`
            : `Finished at ${run.finished_at}. Next: 4 Extraction diagnostics, the cell below.`),
        h("div", { class: "m2-buttons" },
          failed.length ? h("button", { class: "m2-button primary", type: "button", onclick: start }, label(failed.length))
            : null));
    }
    const busy = model.get("recordings").some((r) => r.plan === "in progress");
    const failing = model.get("recordings").filter((r) => r.plan === "failing").length;
    return h("div", { class: "m2-footer" },
      h("div", { class: "m2-footer-text m2-saved" },
        targets.length ? "The settings above are saved when extraction starts."
          : failing ? `Fix the ${failing === 1 ? "recording" : "recordings"} that can't be extracted, then run this cell again.`
          : busy ? "Every recording is up to date or being extracted on the cluster." : "Every recording is up to date."),
      h("div", { class: "m2-buttons" },
        h("button", { class: "m2-button primary", type: "button", disabled: targets.length === 0, onclick: start },
          targets.length ? label(targets.length) : "Nothing to extract")));
  }

  function factsSection(facts) {
    if (!facts || !facts.length) return null;
    return h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "This project"),
      facts.map((f) => row(f, h("div", { class: "m2-fact" }, f.value))));
  }

  function warnings(lines) {
    const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
    if (!seen.length) return null;
    return h("div", { class: "m2-warnings" }, seen.map((t) => noteChip(t, true)));
  }

  function paint() {
    const recordings = model.get("recordings");
    const run = model.get("run");
    const targets = recordings.filter((r) => r.plan === "new" || r.plan === "redo").map((r) => r.id);
    const active = run.state === "running" || run.state === "finished";
    const shownRows = active ? recordings.filter((r) => r.id in run.items) : recordings;
    const extra = active ? Object.keys(run.items).filter((k) => !recordings.some((r) => r.id === k))
      .map((k) => ({ id: k, label: k, plan: "new" })) : [];
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      h("div", { class: "m2-section" },
        h("div", { class: "m2-section-title" }, active ? "Progress" : "What this run will do"),
        active ? runSummary(run.items, run.state === "running" ? run.checked : null, recordings) : planSummary(recordings),
        keepScroll(h("div", { class: "m2-plan" },
          sortHeader(sort, (s) => { sort = s; paint(); }),
          sortRows([...shownRows, ...extra], active ? run : {}, sort).map((r) => planRow(r, active ? run.items[r.id] : null)))),
        active ? warnings(model.get("lines")) : null),
      active ? null : factsSection(model.get("facts")),
      ...model.get("sections").map(settingsSection),
      actionFooter(run, targets)].filter(Boolean));
  }

  // How far each extracting row has counted, updated in place (`onRunChange`); a row whose count moved it to
  // another state (a recording measured, now waiting for its extraction) repaints the window.
  function patch(run) {
    const rows = [...root.querySelectorAll(".m2-plan-row[data-key]")];
    if (rows.some((rowEl) => run.items && run.items[rowEl.dataset.key]
        && rowState(run.items[rowEl.dataset.key]) !== rowEl.dataset.state)) {
      paint();
      return;
    }
    for (const rowEl of rows) {
      const item = run.items && run.items[rowEl.dataset.key];
      if (!item || item.state !== "running") continue;
      const chip = rowEl.querySelector(".m2-counting");
      if (chip) chip.textContent = extractingText(item);
      const left = rowEl.querySelector(".m2-left");
      if (left) left.textContent = timeLeftInRow(item);
      const fill = rowEl.querySelector(".m2-bar > span");
      if (fill) fill.style.width = `${percent(item)}%`;
    }
  }

  onRunChange(model, root, paint, patch);
  model.on("change:recordings", paint);
  model.on("change:problem", paint);
  model.on("change:sections", paint);
  model.on("change:facts", paint);
  model.on("change:status", paint);
  model.on("change:saved", () => { draft = structuredClone(model.get("saved")); paint(); });
  paint();
  // Ask where the run stands while this page shows it going on: a cluster run's rows follow its jobs, and on
  // either kind the list's "Last updated" moves. A run that is not this page's is asked after too, until it ends.
  const poll = setInterval(() => {
    if (model.get("run").state === "running" || (model.get("status") || {}).elsewhere) model.send({ action: "poll" });
  }, POLL_EVERY);
  return () => { clearInterval(poll); root.remove(); };
}

export default { render };
