// Step 4, Extraction diagnostics: the recordings that extracted unusually (why, a short video, and a
// switch to leave each out), then how every recording compares on each measure, then the usual
// unsaved-changes footer. State from Python: `recordings` (each with its reasons, whether it has a
// clip, and its numbers), `measures`, `left_out`, `saved_at` and `problem`. A clip is asked for the
// first time Watch is pressed, and arrives as bytes.

// One measure across every recording: a dot per recording on one axis. Recordings to check are
// drawn in amber and named; the rest are grey. Hovering a dot names it and gives its value. A
// recording with no number for the measure has no dot.
function dotStrip(measure, recordings, flagged) {
  const W = 640, H = 70, padL = 8, padR = 8, y = 42;
  const placed = recordings.filter((r) => typeof r.values[measure.key] === "number");
  const vals = placed.map((r) => r.values[measure.key]);
  const lo = vals.length ? Math.min(...vals) : 0, hi = vals.length ? Math.max(...vals) : 0;
  const span = hi - lo || 1;
  const x = (v) => padL + ((v - lo) / span) * (W - padL - padR);
  const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "m2-strip");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${measure.label} for every recording`);
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.append(e);
    return e;
  };
  el("line", { x1: padL, x2: W - padR, y1: y, y2: y, class: "m2-strip-axis" });
  if (!vals.length) return svg;
  el("text", { x: padL, y: H - 2, class: "m2-strip-tick" }, `${fmt(lo)} ${measure.unit}`);
  el("text", { x: W - padR, y: H - 2, class: "m2-strip-tick", "text-anchor": "end" }, `${fmt(hi)} ${measure.unit}`);
  const ordered = [...placed].sort((a, b) => flagged.has(a.id) - flagged.has(b.id));
  for (const r of ordered) {
    const on = flagged.has(r.id);
    const c = el("circle", { cx: x(r.values[measure.key]), cy: y, r: on ? 6 : 4.5, class: on ? "m2-dot-flag" : "m2-dot" });
    const t = document.createElementNS(ns, "title");
    t.textContent = `${r.label}: ${fmt(r.values[measure.key])} ${measure.unit}`;
    c.append(t);
  }
  // Names of the recordings to check, above their dots: two rows, so neighbours don't overlap.
  const taken = [];
  const named = placed.filter((r) => flagged.has(r.id)).sort((a, b) => a.values[measure.key] - b.values[measure.key]);
  for (const r of named) {
    const cx = x(r.values[measure.key]);
    const tx = Math.min(Math.max(cx, 70), W - 70);
    const rowY = taken.some((p) => p.row === 0 && Math.abs(p.x - tx) < 150) ? 12 : 26;
    taken.push({ x: tx, row: rowY === 26 ? 0 : 1 });
    el("line", { x1: cx, x2: cx, y1: rowY + 3, y2: y - 7, class: "m2-strip-leader" });
    el("text", { x: tx, y: rowY, class: "m2-strip-name", "text-anchor": "middle" }, r.label);
  }
  return svg;
}

function render({ model, el }) {
  let draft = [...model.get("left_out")];
  const watching = new Set();
  const clips = {};   // each recording's clip, as a URL to play; "" when it has none
  const videos = {};  // each recording's <video>, kept across repaints so playback carries on
  const root = h("div", { class: `m2 phase-${model.get("phase")}` });
  el.append(root);

  function forgetClips() {
    for (const url of Object.values(clips)) if (url) URL.revokeObjectURL(url);
    for (const id of Object.keys(clips)) delete clips[id];
    for (const id of Object.keys(videos)) delete videos[id];
    watching.clear();
  }

  function video(r) {
    if (!clips[r.id]) return null;
    if (!videos[r.id]) {
      const v = h("video", { class: "m2-video", src: clips[r.id], controls: true, autoplay: true, loop: true,
        playsinline: true, "aria-label": `The extraction of ${r.label}` });
      v.muted = true;
      videos[r.id] = v;
    }
    return videos[r.id];
  }

  function watch(r) {
    if (watching.has(r.id)) {
      watching.delete(r.id);
    } else {
      watching.add(r.id);
      if (!(r.id in clips)) model.send({ action: "clip", id: r.id });
    }
    paint();
  }

  function flaggedCard(r) {
    const out = draft.includes(r.id);
    const shown = watching.has(r.id);
    return h("div", { class: out ? "m2-card off" : "m2-card" },
      h("div", { class: "m2-card-head" },
        h("span", { class: "m2-card-name" }, r.label),
        // primary: the card's main action; quiet: drawn light beside the switch
        r.clip ? h("button", { class: "m2-button quiet primary", type: "button", "aria-expanded": shown ? "true" : "false",
          onclick: () => watch(r) }, shown ? "Hide video" : "Watch") : null,
        h("label", { class: "m2-toggle" },
          h("input", { type: "checkbox", role: "switch", checked: out, "aria-label": `Leave ${r.label} out`,
            onchange: (e) => { draft = e.target.checked ? [...draft, r.id] : draft.filter((x) => x !== r.id); paint(); } }),
          h("span", { class: "m2-toggle-track", "aria-hidden": "true" }),
          h("span", {}, "Leave out"))),
      h("div", { class: "m2-summary" }, r.reasons.map((why) => h("span", { class: "m2-chip redo" }, why))),
      shown ? video(r) : null);
  }

  function paint() {
    const recordings = model.get("recordings");
    const problem = problemPanel(model.get("problem"));
    if (!recordings.length) {
      root.replaceChildren(...[problem].filter(Boolean));
      return;
    }
    const flaggedList = recordings.filter((r) => r.reasons.length);
    const flagged = new Set(flaggedList.map((r) => r.id));
    const label = (id) => (recordings.find((r) => r.id === id) || { label: id }).label;
    const saved = model.get("left_out");
    const changes = [
      ...draft.filter((x) => !saved.includes(x)).map((x) => `Left out: ${label(x)}`),
      ...saved.filter((x) => !draft.includes(x)).map((x) => `Included again: ${label(x)}`),
    ];
    root.replaceChildren(...[
      problem,
      h("div", { class: "m2-section" },
        h("div", { class: "m2-section-title" }, "Recordings to check"),
        flaggedList.length
          ? h("div", { class: "m2-section-lead" },
              `${flaggedList.length} of ${recordings.length} recordings extracted unusually. Watch each one and decide `
              + "whether to leave it out; most turn out fine.")
          : h("div", { class: "m2-section-lead" }, "Every recording extracted as expected."),
        flaggedList.map(flaggedCard)),
      h("div", { class: "m2-section" },
        h("div", { class: "m2-section-title" }, "How every recording compares"),
        h("div", { class: "m2-section-lead" }, "One dot per recording; hover a dot to see which it is."),
        model.get("measures").map((m) => h("div", { class: "m2-strip-row" },
          h("div", { class: "m2-row-label" }, m.label),
          dotStrip(m, recordings, flagged)))),
      footer({
        changes,
        savedAt: model.get("saved_at"),
        onRevert: () => { draft = [...model.get("left_out")]; paint(); },
        onSave: () => model.send({ action: "save", left_out: draft }),
      })].filter(Boolean));
  }

  function onMessage(msg, buffers) {
    if (!msg || msg.clip === undefined) return;
    clips[msg.clip] = !msg.missing && buffers && buffers.length
      ? URL.createObjectURL(new Blob([buffers[0]], { type: "video/mp4" })) : "";
    paint();
  }

  model.on("msg:custom", onMessage);
  model.on("change:left_out", () => { draft = [...model.get("left_out")]; paint(); });
  model.on("change:saved_at", paint);
  model.on("change:problem", paint);
  model.on("change:recordings", () => { forgetClips(); paint(); });
  paint();
  return () => { model.off("msg:custom", onMessage); forgetClips(); root.remove(); };
}

export default { render };
