// Step 8, Name syllables: the status (how many syllables have names), then, while the model's syllables lack
// any of their results, the four stages with each one's state and the button that computes them; then the
// syllables group by group, each group's crowd movies playing side by side in step and every syllable with
// its key numbers and a name box, saved as it is typed; a threshold over the groups to cut them again, for
// exploring; and the Export button. While Fit model hasn't been run the step waits, saying so, and shows
// nothing else. State from Python: `status`, `page`, `stages`, `names`, `naming`, `decision`, `words`, `run`,
// `lines`, `problem` and `exportable`. The page sends `start`, `stop`, `name` (as a name is typed), `cut`,
// `movie` (a group's movie comes back in pieces), `clear_names` and `export`; while the status shows the results
// being computed elsewhere (`status.elsewhere`, the command line's), it sends `poll` every 3 seconds until that run
// ends.

// How long, in milliseconds, after the last key a name is saved.
const SAVE_AFTER = 600;

// What each stage's row says, by its state: as last read (`current`, `none`) or in a run (Claude's drafts).
const STAGE_TEXT = { current: "computed", done: "computed", none: "not computed yet", waiting: "waiting",
  starting: "starting", running: "computing", stopped: "stopped", failed: "not finished" };

// The columns of each group's syllables, wide enough that no heading wraps.
const COLUMNS = "grid-template-columns: 64px minmax(150px, 1fr) 72px 128px 84px 68px";

// The spinner of a stage being computed (Analysis's), a full ring on a light or a dark page.
const SPINNER = "width: 16px; height: 16px; flex: 0 0 16px; box-sizing: border-box; border-width: 2.5px; "
  + "border-color: var(--m2-rule-strong); border-top-color: var(--m2-phase)";

function percentOf(v) {
  return `${Math.round(v * 100)}%`;
}

// A key number as its column shows it, a dash when there is none.
function shownNumber(v, unit, digits) {
  return v === null || v === undefined ? "–" : `${v.toFixed(digits)}${unit}`;
}

function stageSymbol(state) {
  if (state === "running" || state === "starting") return h("span", { class: "m2-spinner", "aria-hidden": "true", style: SPINNER });
  if (state === "current" || state === "done") return h("span", { class: `m2-symbol-inline ${STATUS.good.cls}` }, STATUS.good.symbol);
  if (state === "stopped" || state === "failed") return h("span", { class: `m2-symbol-inline ${STATUS.warning.cls}` }, STATUS.warning.symbol);
  return h("span", { "aria-hidden": "true", style: "display: inline-block; box-sizing: border-box; width: 16px; height: 16px; "
    + "margin-left: 1px; border-radius: 999px; border: 1.5px solid var(--m2-rule-strong)" });
}

// A stage's row: its mark, its name, its state, and while it counts, a bar with the time it has left.
function stageRow(stage, item) {
  const state = item ? item.state : stage.state;
  const counting = state === "running" && item && item.total;
  const percent = counting ? Math.min(100, Math.round((100 * (item.done || 0)) / item.total)) : 0;
  const meta = counting ? `${STAGE_TEXT.running}, ${item.done || 0} of ${item.total} · ${timeLeftText(item)}` : STAGE_TEXT[state] || "";
  return h("div", { class: "m2-job", style: "grid-template-columns: 20px 350px 1fr" },
    stageSymbol(state),
    h("span", { class: "m2-job-name", style: "white-space: nowrap; overflow: hidden; text-overflow: ellipsis" }, stage.name),
    h("span", { class: "m2-check-meta" }, meta),
    counting ? h("div", { class: "m2-bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0,
      "aria-valuemax": 100, "aria-label": stage.name }, h("span", { style: `width: ${percent}%` })) : null);
}

function runWarnings(run, lines) {
  if (run.state !== "running" && run.state !== "finished") return null;
  const seen = [...new Set(lines.filter((l) => l.kind === "warning").map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-warnings", style: "padding: 0 18px" },
    seen.map((t) => noteChip(t, true)));
}

// The syllables of a group with no crowd movie (Claude's draft): one or two in the sentence, more listed under it.
function noMovieNote(without) {
  const n = without.length;
  const which = n === 1 ? `syllable ${without[0]}` : n > INLINE_UP_TO ? `the ${n} syllables listed below`
    : `syllables ${inSentence(without)}`;
  return withList(`No crowd movie for ${which}: no bout of ${n === 1 ? "it" : "theirs"} suits a movie.`, without);
}

// A group's title and what it holds (Claude's drafts).
function groupTitle(group) {
  if (group.key === "all") return "All syllables";
  return group.number === null ? "In no group" : `Group ${group.number}`;
}

function groupMeta(group) {
  const n = group.syllables.length;
  const syllables = `${n} syllable${n === 1 ? "" : "s"}`;
  if (group.key === "all") return syllables;
  if (group.number === null) return `${syllables}, none grouped with another`;
  return group.share === null || group.share === undefined ? syllables : `${syllables}, ${percentOf(group.share)} of the time`;
}

function render({ model, el }) {
  const root = h("div", { class: `m2 phase-${model.get("phase") || "modeling"}` });
  // The status, what is computed, the syllables and the footer: each repaints on its own, so a name being typed
  // and a movie playing carry on while a run moves.
  const head = h("div", {}), compute = h("div", {}), body = h("div", {}), foot = h("div", {});
  root.append(head, compute, body, foot);
  el.append(root);

  const boxes = new Map();     // each syllable's name box, kept across repaints so typing carries on
  const pending = new Map();   // each name typed and not yet saved, by syllable: its timer
  const clips = new Map();     // each group's movie asked for, by key: a URL to play, "" when there is none
  const asked = new Set();     // the movies asked for and not yet come
  const pieces = new Map();    // the pieces of each movie on its way
  const videos = new Map();    // each movie's <video>, kept across repaints so playback carries on
  const slots = new Map();     // each group's place for its movie, by key
  let version = null;

  const focused = () => (el.getRootNode().activeElement || document.activeElement);
  const words = () => model.get("words") || {};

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
        style: "width: 100%", oninput: () => later(s), onchange: () => save(s) });
      boxes.set(s, box);
    }
    box.disabled = !model.get("naming");
    return box;
  }

  // A saved name reaches each box not being typed in.
  function fillNames() {
    const names = model.get("names");
    const active = focused();
    for (const [s, box] of boxes) if (!pending.has(s) && box !== active) box.value = names[String(s)] || "";
  }

  // ---- each group's movie, asked for as the group comes into view
  function keyOf(group) {
    return `${version}:${group.syllables.join("-")}`;
  }

  function ask(key, syllables) {
    if (clips.has(key) || asked.has(key)) return;
    asked.add(key);
    model.send({ action: "movie", key, syllables });
  }

  const seen = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      const slot = entry.target;
      ask(slot.dataset.key, JSON.parse(slot.dataset.syllables));
      seen.unobserve(slot);
    }
  }, { rootMargin: "200px" });

  function paintSlot(key) {
    const slot = slots.get(key);
    if (!slot) return;
    if (!clips.has(key)) {
      // Claude's draft
      slot.replaceChildren(h("div", { class: "m2-check-meta", style: "padding: 18px 0" }, "Loading the crowd movies…"));
      return;
    }
    const url = clips.get(key);
    if (url === "") {
      slot.replaceChildren(h("span", { class: "m2-note warn" }, "None of these syllables has a crowd movie to show."));
      return;
    }
    if (!videos.has(key)) {
      const v = h("video", { class: "m2-video", src: url, controls: true, autoplay: true, loop: true, playsinline: true,
        style: "width: auto; max-width: 100%", "aria-label": `Crowd movies of syllables ${key.split(":")[1].split("-").join(", ")}` });
      v.muted = true;
      videos.set(key, v);
    }
    slot.replaceChildren(videos.get(key));
  }

  function forgetMovies() {
    for (const url of clips.values()) if (url) URL.revokeObjectURL(url);
    clips.clear();
    asked.clear();
    pieces.clear();
    videos.clear();
  }

  function onMessage(msg, buffers) {
    if (!msg || msg.movie === undefined) return;
    const key = msg.movie;
    if (msg.missing) {
      asked.delete(key);
      clips.set(key, "");
      paintSlot(key);
      return;
    }
    const got = pieces.get(key) || [];
    got[msg.part] = buffers[0];
    pieces.set(key, got);
    if (got.filter(Boolean).length < msg.parts) return;
    pieces.delete(key);
    asked.delete(key);
    clips.set(key, URL.createObjectURL(new Blob(got, { type: "video/mp4" })));
    paintSlot(key);
  }

  // ---- the parts of the page
  function paintHead() {
    root.className = `m2 phase-${model.get("phase") || "modeling"}`;
    const status = model.get("status");
    head.replaceChildren(...[
      problemPanel(model.get("problem")),
      status.state ? statusBand(status) : null,
      status.blocked ? null : runWarnings(model.get("run"), model.get("lines")),
    ].filter(Boolean));
  }

  // While any of the syllables' results is missing: what they are, each stage's row, and how a run ended.
  function paintCompute() {
    const stages = model.get("stages");
    const run = model.get("run");
    if (!stages.length || model.get("status").blocked) {
      compute.replaceChildren();
      return;
    }
    const running = run.state === "running";
    const items = running || run.state === "stopped" || run.state === "failed" ? run.items || {} : {};
    const none = stages.every((s) => s.state === "none");
    compute.replaceChildren(h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, words().missing_title),
      h("div", { class: "m2-section-lead" }, none ? words().missing_none : words().missing_some),
      h("div", { class: "m2-joblist", style: "padding: 0 0 12px 0" }, stages.map((s) => stageRow(s, items[s.key]))),
      run.state === "stopped" ? h("div", { class: "m2-section-lead" }, `Stopped at ${run.finished_at}. What was computed is kept.`) : null));
  }

  // The threshold the groups are cut at, as a share of the grouping's tries, and what it means now.
  function cutRow(page) {
    const w = words();
    const field = { label: w.cut_label, help: w.cut_help, type: "number", min: 50, max: 100, step: 5, slider: true, unit: "%" };
    const moved = Math.abs(page.tau - page.fitted_tau) > 1e-9;
    const note = moved
      ? w.cut_moved.replace("{percent}", percentOf(page.tau)).replace("{fitted}", percentOf(page.fitted_tau))
      : w.cut_at_fit.replace("{percent}", percentOf(page.fitted_tau));
    return row({ ...field, note }, h("div", {},
      numberControl(field, Math.round(page.tau * 100), (v) => model.send({ action: "cut", tau: v / 100 })),
      moved ? h("button", { class: "m2-button quiet", type: "button", style: "margin-top: 6px",
        onclick: () => model.send({ action: "cut", tau: null }) }, "Back to the fit's groups") : null));
  }

  function syllableRow(item) {
    return h("div", { class: "m2-syll-row", style: COLUMNS },
      h("span", { class: "m2-syll-num" }, String(item.syllable)),
      nameBox(item.syllable),
      h("span", {}, item.usage === null ? "–" : `${(item.usage * 100).toFixed(1)}%`),
      h("span", {}, shownNumber(item.median_s, " s", 2)),
      h("span", {}, shownNumber(item.speed, " mm/s", 0)),
      h("span", {}, shownNumber(item.height, " mm", 0)));
  }

  function groupBlock(group, bySyllable) {
    const key = keyOf(group);
    // every syllable at once (no groups yet) is too many to tile: each group's movie only
    const slot = group.key === "all" ? null
      : h("div", { "data-key": key, "data-syllables": JSON.stringify(group.syllables), style: "margin: 6px 0 8px 0" });
    if (slot) {
      slots.set(key, slot);
      paintSlot(key);
      if (!clips.has(key)) {
        if (seen) seen.observe(slot);
        else ask(key, group.syllables);
      }
    }
    const members = group.syllables.map((s) => bySyllable.get(s)).filter(Boolean);
    // a syllable has no crowd movie for want of a bout that suits one only once the movies are all rendered
    const rendering = model.get("stages").some((s) => s.stage === "crowd_movies" && s.state !== "current");
    const without = rendering ? [] : members.filter((m) => !m.movie).map((m) => m.syllable);
    return h("div", { style: "border-top: 1px solid var(--m2-rule); padding: 12px 0 10px 0" },
      h("div", { style: "display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 12px" },
        h("span", { style: "font-weight: 700; font-size: 15px" }, groupTitle(group)),
        h("span", { class: "m2-check-meta" }, groupMeta(group))),
      slot,
      without.length ? h("div", { class: "m2-check-meta", style: "margin: 0 0 6px 0" },
        messageBlock(noMovieNote(without))) : null,
      h("div", { class: "m2-plan", style: "max-height: none; overflow: visible" },
        h("div", { class: "m2-syll-row m2-plan-head", style: COLUMNS },
          ["Syllable", "Name", "Usage", "Median duration", "Speed", "Height"].map((t) => h("span", { style: "white-space: nowrap" }, t))),
        members.map(syllableRow)));
  }

  function paintBody() {
    const page = model.get("page");
    const status = model.get("status");
    slots.clear();
    if (seen) seen.disconnect();
    if (!page.syllables || !page.syllables.length || status.blocked) {
      body.replaceChildren();
      return;
    }
    if (page.version !== version) {
      forgetMovies();
      version = page.version;
    }
    const active = focused();
    const typing = [...boxes.values()].includes(active) ? [active, active.selectionStart, active.selectionEnd] : null;
    const bySyllable = new Map(page.syllables.map((s) => [s.syllable, s]));
    const groups = page.groups.length ? page.groups
      : [{ key: "all", number: null, syllables: page.syllables.map((s) => s.syllable), share: null }];
    const decision = model.get("decision");
    const button = exportButton(model);
    body.replaceChildren(h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Syllables",
        button ? h("span", { style: "margin-left: auto; font-size: 14px; font-weight: 400" }, button) : null),
      h("div", { class: "m2-section-lead" }, words().lead),
      decision && decision.title ? h("div", { class: "m2-detail warn", role: "alert", style: "margin: 0 0 12px 0" },
        h("div", { class: "m2-detail-title" }, decision.title),
        h("div", {}, decision.text),
        h("div", { class: "m2-buttons", style: "margin-top: 10px" }, decision.choices.map((c, i) => h("button", {
          class: i === 0 ? "m2-button primary" : "m2-button", type: "button",
          onclick: () => model.send({ action: c.action }) }, c.label)))) : null,
      page.added_text ? h("div", { style: "margin: 0 0 10px 0" },
        noteChip(page.added_text)) : null,
      page.groups.length ? cutRow(page) : null,
      groups.map((g) => groupBlock(g, bySyllable))));
    fillNames();
    if (typing && typing[0].isConnected) {
      typing[0].focus({ preventScroll: true });
      typing[0].setSelectionRange(typing[1], typing[2]);
    }
  }

  // While what is missing is computed: where, and Stop; while some is missing: the button.
  function paintFoot() {
    const status = model.get("status");
    const run = model.get("run");
    const stages = model.get("stages");
    if (run.state === "running") {
      foot.replaceChildren(h("div", { class: "m2-footer dirty" },
        h("div", { class: "m2-footer-text" },
          h("div", { class: "m2-footer-title" }, `Computing on ${run.where}`),
          "You can keep using the notebook. Stop keeps what is done."),
        h("div", { class: "m2-buttons" },
          h("button", { class: "m2-button", type: "button", onclick: () => model.send({ action: "stop" }) }, "Stop"))));
      return;
    }
    if (!stages.length || status.blocked) {
      foot.replaceChildren();
      return;
    }
    foot.replaceChildren(h("div", { class: "m2-footer" },
      status.behind
        ? h("div", { class: "m2-footer-text" }, h("div", { class: "m2-note warn", style: "margin: 0" }, messageBlock(status.behind)))
        : h("div", { class: "m2-footer-text m2-saved" }, "Computing runs in the background, so you can keep using the notebook."),
      h("div", { class: "m2-buttons" },
        h("button", { class: "m2-button primary", type: "button", disabled: status.state === "running",
          onclick: () => model.send({ action: "start", settings: {} }) }, words().compute))));
  }

  function onRun() {
    paintHead();
    paintCompute();
    paintFoot();
  }

  model.on("msg:custom", onMessage);
  for (const name of ["status", "lines", "problem", "phase"]) model.on(`change:${name}`, paintHead);
  let blocked = !!model.get("status").blocked;
  model.on("change:status", () => {
    paintCompute();
    paintFoot();
    // the syllables show unless the step waits; a status line that only counts names leaves them as they are
    if (!!model.get("status").blocked !== blocked) {
      blocked = !blocked;
      paintBody();
    }
  });
  model.on("change:run", onRun);
  model.on("change:stages", () => { paintCompute(); paintFoot(); paintBody(); });
  for (const name of ["page", "naming", "decision", "words", "exportable"]) model.on(`change:${name}`, paintBody);
  model.on("change:names", fillNames);
  paintHead();
  paintCompute();
  paintBody();
  paintFoot();
  const poll = setInterval(() => {
    if ((model.get("status") || {}).elsewhere) model.send({ action: "poll" });
  }, 3000);
  return () => {
    clearInterval(poll);
    if (seen) seen.disconnect();
    forgetMovies();
    root.remove();
  };
}

export default { render };
