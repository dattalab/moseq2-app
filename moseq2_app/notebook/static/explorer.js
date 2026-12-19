// Step 8, the Syllable explorer (moseq2_app/notebook/explorer.py's docstring says what it shows). Appended after
// kit.js and steps.js. The status, then, while the model's syllables lack any of their results, the four stages with
// each one's state and the button that computes them; then the explorer itself; while Fit model hasn't been run the
// step waits, saying so, and shows nothing else. State from Python: `status`, `data`, `stages`, `picked`, `tags`,
// `words`, `run`, `lines`, `problem` and `exportable`. Picks come in two groups, the compared syllables and the ones
// they are compared against (the `picked` trait holds both); tags live in `tags`, which the page sets as they
// change; crowd movies are asked for with {action: "movie", syllable} and come back in pieces. The page also sends
// `start`, `stop` and `export`; while the status shows the results being computed elsewhere (`status.elsewhere`),
// it sends `poll` every 3 seconds until that run ends.

function svgEl(tag, attrs = {}, text) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

const PICK = ["#3987e5", "#d95926", "#199e70", "#d14fbd", "#a37f00", "#8c564b"];  // one per syllable, one compared
const GROUP_COLORS = ["#3987e5", "#d95926"];  // the compared group, the group it is compared against (or pooled)
const ALL_COLOR = "#8a8f99";                  // all syllables, when the compared group has nothing to compare against

function ordinal(n) {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function numberText(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function mix(a, b, t) {
  const p = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
}

// The explorer for `data` (moseq2_viz.explorer.page), drawn into `el`, with `titleExtra` at the end of its title
// line. Returns what the step's page hands it: each crowd movie as it arrives, and each change to the tags.
function explore(model, el, data, titleExtra) {
  const rows = data.rows;
  const lineRows = rows.filter((r) => r.kind === "line");
  const byId = new Map(data.syllables.map((s) => [s.id, s]));
  const slots = new Map();      // each picked syllable's color, kept while it stays picked
  const clips = new Map();      // each syllable's movie: a URL, or "" when it has none
  const asked = new Set();
  const videos = new Map();     // kept across repaints so playback carries on
  let colorBy = "";
  const NO_TAG = "\u0000none";  // the "(no tag)" choice, which no typed tag can equal
  const showing = new Set();      // the tags whose syllables the map shows in full; empty shows every syllable
  const tagOf = (id) => model.get("tags")[String(id)] || [];
  // whether the tag filter shows syllable `id`; only shown syllables can be picked on the map
  const visible = (id) => !showing.size || (showing.has(NO_TAG) && !tagOf(id).length)
    || tagOf(id).some((t) => showing.has(t));

  const root = h("div", { class: "m2-ex-body" });
  const mapPart = h("div", { class: "m2-section" });
  const chartPart = h("div", { class: "m2-section" });
  const moviePart = h("div", { class: "m2-section" });
  root.append(
    h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Syllable explorer", titleExtra),
      h("p", { class: "m2-ex-lead" },
        "Each dot is a syllable, placed so that syllables that move alike sit near each other. Click a dot, or drag ",
        "a box around several, to pick them; then pick more to compare them against.")),
    mapPart, moviePart, chartPart);
  el.append(root);

  // The compared group (A) and the group it is compared against (B), each of any size. A plain click or drag adds to
  // A while A is empty and to B after that; a shift-click or shift-drag always adds to A. Clicking a picked dot lets
  // go of it; shift-clicking it, or clicking its name under "Picked", moves it to the other group. While the tag
  // filter is on, only the syllables it shows can be picked, and its button puts all of them in A, emptying B.
  // While A holds one syllable and every pick can have a color of its own (PICK's), every pick has one; past that,
  // A keeps its color and B is pooled under one (`pooledAgainst`); once A holds more, the two groups each have one.
  let groupA = [], groupB = [];
  const allPicks = () => [...groupA, ...groupB];
  const grouped = () => groupA.length > 1;
  const pooledAgainst = () => !grouped() && allPicks().length > PICK.length;
  function commit() {
    if (!groupA.length && groupB.length) groupA = [groupB.shift()];
    const keep = allPicks();
    for (const id of [...slots.keys()]) if (!keep.includes(id)) slots.delete(id);
    for (const id of keep) {
      if (slots.has(id)) continue;
      const used = new Set(slots.values());
      let slot = 0;
      while (used.has(slot)) slot += 1;
      slots.set(id, slot);
    }
    model.set("picked", keep);
    model.save_changes();
    paint();
  }
  function add(ids, toA) {
    groupA = groupA.filter((i) => !ids.includes(i));
    groupB = groupB.filter((i) => !ids.includes(i));
    if (toA || !groupA.length) groupA = [...groupA, ...ids];
    else groupB = [...groupB, ...ids];
    commit();
  }
  function letGo(id) {
    groupA = groupA.filter((i) => i !== id);
    groupB = groupB.filter((i) => i !== id);
    commit();
  }
  function moveAcross(id) {
    if (groupB.includes(id)) { groupB = groupB.filter((i) => i !== id); groupA = [...groupA, id]; }
    else if (groupA.length > 1) { groupA = groupA.filter((i) => i !== id); groupB = [...groupB, id]; }
    commit();
  }
  const ownColor = (id) => PICK[slots.get(id) % PICK.length];
  // the pooled syllables' color: the second group's, or the first's when the compared syllable has that one
  const againstColor = () => GROUP_COLORS.find((c) => c !== ownColor(groupA[0]));
  const colorOf = (id) => (grouped() ? GROUP_COLORS[groupA.includes(id) ? 0 : 1]
    : pooledAgainst() && !groupA.includes(id) ? againstColor() : ownColor(id));
  groupA = model.get("picked").slice(0, 1);
  groupB = model.get("picked").slice(1);
  allPicks().forEach((id, k) => slots.set(id, k));

  // ---- the map
  const W = 470, H = 470, PAD = 22;
  // The map shown is one of data.maps, picked with the slider under it. Its frame fits the middle 94% of the dots
  // on each axis, so one or two outlying syllables can't squash the rest; those sit at the frame's edge.
  let mapAt = data.map_start;
  const indexOf = new Map(data.syllables.map((s, k) => [s.id, k]));
  const quantile = (v, q) => { const s = [...v].sort((a, b) => a - b), i = q * (s.length - 1), f = Math.floor(i);
    return s[f] + (s[Math.min(f + 1, s.length - 1)] - s[f]) * (i - f); };
  let px, py;
  function frame() {
    const xy = data.maps[mapAt].xy;
    const fit = (vals, size) => {
      const lo = quantile(vals, 0.03), hi = quantile(vals, 0.97);
      return (v) => Math.min(size - 16, Math.max(16, PAD + ((v - lo) / ((hi - lo) || 1)) * (size - 2 * PAD)));
    };
    const fx = fit(xy.map((p) => p[0]), W), fy = fit(xy.map((p) => p[1]), H);
    px = (s) => fx(xy[indexOf.get(s.id)][0]);
    py = (s) => fy(xy[indexOf.get(s.id)][1]);
  }
  const mapBox = h("div", { class: "m2-ex-mapwrap" });
  const slider = h("input", { type: "range", class: "m2-ex-slider", min: 0, max: data.maps.length - 1, step: 1,
    value: data.map_start, "aria-label": "How clumped the map is",
    oninput: (e) => { mapAt = Number(e.target.value); paintMap(true); } });
  const sliderRow = h("div", { class: "m2-ex-sliderrow" },
    h("span", { class: "m2-ex-soft" }, "Clumped"), slider, h("span", { class: "m2-ex-soft" }, "Spread out"));

  function fillOf(s) {
    if (!colorBy) return null;
    const row = rows.find((r) => r.key === colorBy);
    const v = row.values[s.id];
    if (row.centered) {
      const edge = Math.max(...Object.values(row.values).map(Math.abs)) || 1;
      const t = v / edge;
      return t >= 0 ? mix("#e4e4e4", "#3f62a2", t) : mix("#e4e4e4", "#c0582a", -t);
    }
    return mix("#e3e9f5", "#1f3f7a", row.pct[s.id]);
  }

  function legend() {
    if (!colorBy) return null;
    const row = rows.find((r) => r.key === colorBy);
    const vals = Object.values(row.values);
    if (row.centered) {
      const edge = Math.max(...vals.map(Math.abs));
      return h("div", { class: "m2-ex-legend" },
        h("span", {}, `−${numberText(edge)}`),
        h("span", { class: "m2-ex-ramp", style: "background: linear-gradient(90deg, #c0582a, #e4e4e4, #3f62a2)" }),
        h("span", {}, `+${numberText(edge)} ${row.unit}`));
    }
    return h("div", { class: "m2-ex-legend" },
      h("span", {}, `${numberText(shownOf(row, Math.min(...vals)))}`),
      h("span", { class: "m2-ex-ramp", style: "background: linear-gradient(90deg, #e3e9f5, #1f3f7a)" }),
      h("span", {}, `${numberText(shownOf(row, Math.max(...vals)))} ${row.unit}`));
  }

  // The whole map part, or with `onlyMap` just the dots, as the slider moves (redrawing the slider would end the drag).
  function paintMap(onlyMap = false) {
    frame();
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "m2-ex-map", role: "img",
      "aria-label": "Map of the syllables" });
    const tip = h("div", { class: "m2-ex-tip", hidden: true });
    const box = svgEl("rect", { class: "m2-ex-box", visibility: "hidden" });
    const hit = svgEl("rect", { x: 0, y: 0, width: W, height: H, class: "m2-ex-hit" });
    svg.append(hit);
    const chosen = allPicks();
    const counts = new Map([[NO_TAG, 0]]);
    for (const s of data.syllables) {
      const own = tagOf(s.id);
      if (!own.length) counts.set(NO_TAG, (counts.get(NO_TAG) || 0) + 1);
      for (const t of new Set(own)) counts.set(t, (counts.get(t) || 0) + 1);
    }
    for (const t of [...showing]) if (!counts.has(t)) showing.delete(t);
    const order = [...data.syllables].sort((a, b) => chosen.includes(a.id) - chosen.includes(b.id));
    for (const s of order) {
      const on = chosen.includes(s.id);
      const g = svgEl("g", { class: visible(s.id) || on ? "m2-ex-dot" : "m2-ex-dot dim",
        transform: `translate(${px(s)},${py(s)})` });
      const fill = visible(s.id) || on ? fillOf(s) : null;  // syllables the tag filter hides stay plain gray
      const isFocus = groupA.includes(s.id);  // the compared syllables are filled with their color; the others only ringed
      if (on) g.append(svgEl("circle", { r: 14, class: "m2-ex-ring", style: `stroke: ${colorOf(s.id)}` }));
      g.append(svgEl("circle", { r: 10, class: isFocus ? "m2-ex-disc on" : fill ? "m2-ex-disc colored" : "m2-ex-disc",
        style: isFocus ? `fill: ${colorOf(s.id)}` : fill ? `fill: ${fill}` : null }));
      g.append(svgEl("text", { y: 3.5, class: isFocus ? "m2-ex-num on" : "m2-ex-num",
        style: !isFocus && fill && (rows.find((r) => r.key === colorBy).pct[s.id] > 0.6) ? "fill: #ffffff" : null },
        String(s.id)));
      g.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!allPicks().includes(s.id)) { if (visible(s.id)) add([s.id], e.shiftKey); }
        else if (e.shiftKey) moveAcross(s.id);
        else letGo(s.id);
      });
      g.addEventListener("pointerenter", () => {
        const t = model.get("tags")[String(s.id)] || [];
        tip.replaceChildren(h("b", {}, `Syllable ${s.id}`), ` · ${s.instances.toLocaleString()} instances`,
          t.length ? h("div", { class: "m2-ex-tip-tags" }, t.join(", ")) : null);
        tip.style.left = `${(px(s) / W) * 100}%`;
        tip.style.top = `${(py(s) / H) * 100}%`;
        tip.hidden = false;
      });
      g.addEventListener("pointerleave", () => { tip.hidden = true; });
      svg.append(g);
    }
    svg.append(box);

    // dragging a box over the background picks the dots inside it
    let start = null;
    const at = (e) => {
      const p = svg.createSVGPoint();
      p.x = e.clientX; p.y = e.clientY;
      return p.matrixTransform(svg.getScreenCTM().inverse());
    };
    let shift = false;
    hit.addEventListener("pointerdown", (e) => {
      start = at(e);
      shift = e.shiftKey;
      hit.setPointerCapture(e.pointerId);
    });
    hit.addEventListener("pointermove", (e) => {
      if (!start) return;
      const p = at(e);
      box.setAttribute("x", Math.min(p.x, start.x)); box.setAttribute("y", Math.min(p.y, start.y));
      box.setAttribute("width", Math.abs(p.x - start.x)); box.setAttribute("height", Math.abs(p.y - start.y));
      box.setAttribute("visibility", "visible");
    });
    hit.addEventListener("pointerup", (e) => {
      if (!start) return;
      const p = at(e);
      const [l, r, t, b] = [Math.min(p.x, start.x), Math.max(p.x, start.x), Math.min(p.y, start.y), Math.max(p.y, start.y)];
      start = null;
      box.setAttribute("visibility", "hidden");
      if (r - l < 5 && b - t < 5) return;
      const inside = data.syllables
        .filter((s) => visible(s.id) && px(s) >= l && px(s) <= r && py(s) >= t && py(s) <= b).map((s) => s.id);
      if (inside.length) add(inside, shift);
    });
    mapBox.replaceChildren(svg, tip);
    if (onlyMap) return;

    const select = h("select", { class: "m2-select m2-ex-select", "aria-label": "Color the map by",
      onchange: (e) => { colorBy = e.target.value; paintMap(); } },
      h("option", { value: "", selected: !colorBy }, "Nothing"),
      lineRows.map((r) => h("option", { value: r.key, selected: r.key === colorBy }, r.label)));
    const chip = (id) => h("span", { class: groupA.includes(id) ? "m2-ex-pick focus" : "m2-ex-pick",
      style: groupA.includes(id) ? `border-color: ${colorOf(id)}` : null },
      h("span", { class: "m2-ex-swatch", style: `background: ${colorOf(id)}` }),
      h("button", { class: "m2-ex-pickname", title: "Move it to the other group", onclick: () => moveAcross(id) },
        `Syllable ${id}`),
      h("button", { class: "m2-ex-x", title: `Let go of syllable ${id}`, onclick: () => letGo(id) }, "×"));
    const list = chosen.length
      ? h("div", {},
          h("div", { class: "m2-ex-groupline" }, h("span", { class: "m2-ex-grouplabel" }, "Compared"),
            h("div", { class: "m2-ex-picks" }, groupA.map(chip))),
          h("div", { class: "m2-ex-groupline" }, h("span", { class: "m2-ex-grouplabel" }, "Against"),
            h("div", { class: "m2-ex-picks" },
              groupB.length ? groupB.map(chip) : h("span", { class: "m2-ex-soft" }, "all syllables"))),
          h("div", { class: "m2-ex-soft m2-ex-small", style: "margin-top: 6px" },
            "A plain click or drag adds to the syllables they are compared against; shift-click or shift-drag adds to ",
            "the compared ones. Click a name to move it to the other group. While tags are chosen under ",
            "“Show syllables with tag”, only the syllables shown can be picked."),
          h("button", { class: "m2-button quiet", style: "margin-left: -12px",
            onclick: () => { groupA = []; groupB = []; slots.clear(); commit(); } }, "Clear"))
      : h("div", { class: "m2-ex-soft" }, "Nothing picked yet.");
    mapPart.replaceChildren(
      h("div", { class: "m2-ex-maprow" },
        h("div", {}, mapBox, sliderRow),
        h("div", { class: "m2-ex-side" },
          h("div", { class: "m2-ex-label" }, "Picked"), list,
          h("div", { class: "m2-ex-label", style: "margin-top: 18px" }, "Color the map by"), select, legend(),
          h("div", { class: "m2-ex-label", style: "margin-top: 18px" }, "Show syllables with tag"),
          tagFilter(counts))));
  }

  // One toggle per tag in use, "(no tag)" first; a syllable shows in full when it has any of the tags turned on.
  // While any is on, a button compares every syllable shown against all syllables, and "Show all" turns them off.
  function tagFilter(counts) {
    const names = [...counts.keys()].filter((t) => t !== NO_TAG).sort((a, b) => a.localeCompare(b));
    const options = [NO_TAG, ...names];
    const toggle = (t) => { if (showing.has(t)) showing.delete(t); else showing.add(t); paintMap(); };
    const shown = data.syllables.map((s) => s.id).filter(visible);
    const compareShown = () => { groupA = shown; groupB = []; commit(); };
    return h("div", {},
      h("div", { class: "m2-ex-tagfilter" },
        options.map((t) => h("button", { class: showing.has(t) ? "m2-ex-tagopt on" : "m2-ex-tagopt",
          "aria-pressed": showing.has(t) ? "true" : "false", onclick: () => toggle(t) },
          t === NO_TAG ? "(no tag)" : t, h("span", { class: "m2-ex-tagcount" }, String(counts.get(t)))))),
      showing.size ? h("div", { class: "m2-ex-tagactions" },
        h("button", { class: "m2-button", onclick: compareShown,
          title: "Compare them against all syllables, replacing what is picked" },
          shown.length === 1 ? `Compare syllable ${shown[0]}` : `Compare the ${shown.length} shown`),
        h("button", { class: "m2-button quiet", onclick: () => { showing.clear(); paintMap(); } }, "Show all"))
        : null);
  }

  // ---- the chart
  // Each row's lanes: one per pick while the compared group holds one syllable and every pick has a color of its own;
  // past that, the compared syllable's and one pooling those it is compared against; otherwise one per group, with
  // all syllables standing in for the second group while it is empty.
  function lanes() {
    if (pooledAgainst()) return [{ color: colorOf(groupA[0]), ids: groupA }, { color: againstColor(), ids: groupB }];
    if (!grouped()) return allPicks().map((id) => ({ color: colorOf(id), ids: [id] }));
    return [{ color: GROUP_COLORS[0], ids: groupA, name: "Compared" },
      groupB.length ? { color: GROUP_COLORS[1], ids: groupB, name: "Against" }
        : { color: ALL_COLOR, ids: data.syllables.map((s) => s.id), name: "All syllables", all: true }];
  }
  // a syllable's histogram on the row's axis, summing to 1; a group's is its syllables' averaged, each counting once
  function shape(row, id) {
    const d = row.kind === "angle" ? row.roses[id] : row.violins[id];
    const total = d.reduce((a, b) => a + b, 0) || 1;
    return d.map((x) => x / total);
  }
  function pooled(row, ids) {
    const shapes = ids.map((id) => shape(row, id));
    return shapes[0].map((_, k) => shapes.reduce((a, sh) => a + sh[k], 0) / shapes.length);
  }
  const toMax = (d) => { const m = Math.max(...d) || 1; return d.map((x) => x / m); };
  // One pick: how far its percentile among all syllables is from the 50th. Otherwise: how well the row sets the
  // compared lane apart from the rest, as one minus the share of the compared histogram that overlaps the rest's.
  function scoreOf(row, ls) {
    if (ls.length === 1) return row.kind === "angle" ? row.pct[ls[0].ids[0]] / 2 : Math.abs(row.pct[ls[0].ids[0]] - 0.5);
    const own = pooled(row, ls[0].ids);
    const rest = pooled(row, ls.slice(1).flatMap((l) => l.ids));
    return 1 - own.reduce((a, x, k) => a + Math.min(x, rest[k]), 0);
  }

  const median = (v) => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  const PW = 560, LANE = 24, TOP = 6, AXIS = 18;
  const shownOf = (row, v) => (row.log ? 10 ** v : v);
  function lineRow(row, ls) {
    const height = TOP + ls.length * LANE + AXIS;
    const svg = svgEl("svg", { viewBox: `0 0 ${PW} ${height}`, class: "m2-ex-plot", role: "img",
      "aria-label": row.label });
    const L = 8, R = PW - 8;
    const xOf = (v) => L + ((Math.min(row.hi, Math.max(row.lo, v)) - row.lo) / (row.hi - row.lo)) * (R - L);
    const bottom = TOP + ls.length * LANE;
    svg.append(svgEl("line", { x1: L, x2: R, y1: bottom, y2: bottom, class: "m2-ex-axis" }));
    if (row.centered && row.lo < 0 && row.hi > 0)
      svg.append(svgEl("line", { x1: xOf(0), x2: xOf(0), y1: TOP - 2, y2: bottom, class: "m2-ex-zero" }));
    ls.forEach((lane, i) => {
      const mid = TOP + i * LANE + LANE / 2;
      const dens = lane.ids.length === 1 ? row.violins[lane.ids[0]] : toMax(pooled(row, lane.ids));
      const step = (R - L) / dens.length;
      const up = dens.map((d, k) => `${L + (k + 0.5) * step},${mid - d * (LANE / 2 - 2)}`);
      const down = dens.map((d, k) => `${L + (k + 0.5) * step},${mid + d * (LANE / 2 - 2)}`).reverse();
      svg.append(svgEl("polygon", { points: [...up, ...down].join(" "), class: "m2-ex-violin",
        style: `fill: ${lane.color}; stroke: ${lane.color}` }));
      if (lane.ids.length === 1)
        svg.append(svgEl("circle", { cx: xOf(row.values[lane.ids[0]]), cy: mid, r: 4.5, class: "m2-ex-value",
          style: `fill: ${lane.color}` }));
      else if (!lane.all)  // a tick per syllable at its average
        for (const id of lane.ids) svg.append(svgEl("line", { x1: xOf(row.values[id]), x2: xOf(row.values[id]),
          y1: mid - LANE / 2 + 1, y2: mid + LANE / 2 - 1, class: "m2-ex-member", style: `stroke: ${lane.color}` }));
    });
    const mx = xOf(row.median);
    svg.append(svgEl("line", { x1: mx, x2: mx, y1: TOP - 4, y2: bottom + 3, class: "m2-ex-median" }));
    svg.append(svgEl("text", { x: L, y: height - 3, class: "m2-ex-tick" }, numberText(shownOf(row, row.lo))),
      svgEl("text", { x: R, y: height - 3, class: "m2-ex-tick", "text-anchor": "end" }, numberText(shownOf(row, row.hi))));
    const values = h("div", { class: "m2-ex-values" }, ls.map((lane) => {
      const v = lane.ids.map((id) => row.values[id]);
      const text = lane.ids.length === 1
        ? [`${numberText(shownOf(row, v[0]))} ${row.unit}`, ` · ${ordinal(Math.round(row.pct[lane.ids[0]] * 100))}`]
        : lane.all ? [`${numberText(shownOf(row, median(v)))} ${row.unit}`, " · all syllables' median"]
          : [`${numberText(shownOf(row, median(v)))} ${row.unit}`,
            ` · ${numberText(shownOf(row, Math.min(...v)))} to ${numberText(shownOf(row, Math.max(...v)))}`];
      return h("div", { class: "m2-ex-valueline" }, h("span", { class: "m2-ex-swatch", style: `background: ${lane.color}` }),
        h("span", {}, text[0]), h("span", { class: "m2-ex-soft" }, text[1]));
    }));
    return [svg, values];
  }

  function angleRow(row, ls) {
    const S = 76, Rr = 30;
    const svg = svgEl("svg", { viewBox: `0 0 ${PW} ${S + 6}`, class: "m2-ex-plot", role: "img", "aria-label": row.label });
    const direction = (ids) => {  // the syllables' directions averaged, each weighted by how strongly it holds one
      let x = 0, y = 0;
      for (const id of ids) {
        const a = (row.values[id] * Math.PI) / 180;
        x += row.strength[id] * Math.cos(a); y += row.strength[id] * Math.sin(a);
      }
      return [(Math.atan2(y, x) * 180) / Math.PI, Math.hypot(x, y) / ids.length];
    };
    ls.forEach((lane, i) => {
      const cx = 8 + Rr + 4 + i * (S + 18), cy = S / 2 + 3;
      svg.append(svgEl("circle", { cx, cy, r: Rr, class: "m2-ex-rose-ring" }));
      const bins = lane.ids.length === 1 ? row.roses[lane.ids[0]] : toMax(pooled(row, lane.ids));
      const w = (2 * Math.PI) / bins.length;
      bins.forEach((c, k) => {
        if (c <= 0) return;
        const r = Rr * Math.sqrt(c), a0 = k * w, a1 = (k + 1) * w;
        const p = `M${cx},${cy} L${cx + r * Math.cos(a0)},${cy + r * Math.sin(a0)} ` +
          `A${r},${r} 0 0 1 ${cx + r * Math.cos(a1)},${cy + r * Math.sin(a1)} Z`;
        svg.append(svgEl("path", { d: p, class: "m2-ex-wedge", style: `fill: ${lane.color}` }));
      });
      const all = (row.median * Math.PI) / 180;
      svg.append(svgEl("line", { x1: cx, y1: cy, x2: cx + (Rr + 4) * Math.cos(all), y2: cy + (Rr + 4) * Math.sin(all),
        class: "m2-ex-median" }));
      if (lane.all) return;
      for (const id of lane.ids) {
        const own = (row.values[id] * Math.PI) / 180, len = Rr * Math.min(1, row.strength[id] * 2 + 0.2);
        svg.append(svgEl("line", { x1: cx, y1: cy, x2: cx + len * Math.cos(own), y2: cy + len * Math.sin(own),
          class: lane.ids.length === 1 ? "m2-ex-arrow" : "m2-ex-arrow thin", style: `stroke: ${lane.color}` }));
      }
    });
    const values = h("div", { class: "m2-ex-values" }, ls.map((lane) => {
      const [deg, strength] = direction(lane.ids);
      return h("div", { class: "m2-ex-valueline" }, h("span", { class: "m2-ex-swatch", style: `background: ${lane.color}` }),
        h("span", {}, `${Math.round((deg + 360) % 360)}°`),
        h("span", { class: "m2-ex-soft" }, strength < 0.2 ? " · no strong direction" : ""));
    }));
    return [svg, values];
  }

  function paintChart() {
    if (!groupA.length) {
      chartPart.replaceChildren(h("div", { class: "m2-section-title" }, "How they differ"),
        h("p", { class: "m2-ex-soft" }, "Pick syllables on the map to compare them here."));
      return;
    }
    const ls = lanes();
    const sorted = rows.map((r) => [scoreOf(r, ls), r]).sort((a, b) => b[0] - a[0]).map(([, r]) => r);
    const how = ls.length === 1
      ? [`From where syllable ${groupA[0]} stands furthest from the middle of all syllables to where it is most `,
        "typical. Each shape shows every instance of the syllable; its dot is the syllable's average. The number after ",
        "each value is its percentile among all syllables."]
      : pooledAgainst()
        ? [`From where syllable ${groupA[0]} stands most apart from the ${groupB.length} syllables it is compared `,
          "against to where it blends in with them. Its shape shows every instance of it, and its dot is its average; ",
          "the other shape pools the instances of the syllables it is compared against, each syllable counting ",
          "equally, and each tick is one syllable's average."]
      : !grouped()
        ? [`From where syllable ${groupA[0]} stands most apart from the syllables it is compared against to where it `,
          "blends in with them. Each shape shows every instance of a syllable; its dot is the syllable's average."]
        : [`From where the compared syllables stand most apart from ${groupB.length ? "the others" : "all syllables"} `,
          "to where they blend in. Each shape pools the instances of a group's syllables, each syllable counting ",
          "equally; each tick is one syllable's average, and the numbers are the group's median and range."];
    chartPart.replaceChildren(
      h("div", { class: "m2-section-title" }, "How they differ"),
      h("p", { class: "m2-ex-soft" }, ...how, " The dashed line is the median of all syllables."),
      h("div", { class: "m2-ex-rows" }, sorted.map((row) => {
        const [plot, values] = row.kind === "angle" ? angleRow(row, ls) : lineRow(row, ls);
        return h("div", { class: "m2-ex-row" },
          h("div", { class: "m2-ex-rowlabel" }, row.label,
            row.kind === "line" ? h("div", { class: "m2-ex-soft m2-ex-small" },
              `All syllables' median: ${numberText(shownOf(row, row.median))} ${row.unit}`) : null,
            row.kind === "angle" ? h("div", { class: "m2-ex-soft m2-ex-small" },
              "Which way the mouse points. Right of the image is 0°, down is 90°; the dashed line is all syllables' ",
              "average direction.") : null),
          plot, values);
      })));
  }

  // ---- crowd movies and tags
  const pieces = new Map();    // the pieces of each movie on its way
  function onMovie(msg, buffers) {
    const id = msg.movie;
    if (msg.missing) {
      clips.set(id, "");
    } else {
      const got = pieces.get(id) || [];
      got[msg.part] = buffers[0];
      pieces.set(id, got);
      if (got.filter(Boolean).length < msg.parts) return;
      pieces.delete(id);
      clips.set(id, URL.createObjectURL(new Blob(got, { type: "video/mp4" })));
    }
    asked.delete(id);
    paintMovies();
  }

  function movieOf(id) {
    if (!clips.has(id)) {
      if (!asked.has(id)) { asked.add(id); model.send({ action: "movie", syllable: id }); }
      return h("div", { class: "m2-ex-movie m2-ex-soft" }, "Loading the crowd movie…");
    }
    const url = clips.get(id);
    if (!url) return h("div", { class: "m2-ex-movie m2-ex-soft" }, "No crowd movie for this syllable.");
    if (!videos.has(id)) videos.set(id, h("video", { class: "m2-ex-movie", src: url, autoplay: true, loop: true,
      muted: true, playsinline: true, controls: true, "aria-label": `Crowd movie of syllable ${id}` }));
    const v = videos.get(id);
    v.muted = true;
    return v;
  }

  function setTags(id, list) {
    model.set("tags", { ...model.get("tags"), [String(id)]: list });
    model.save_changes();
  }

  function paintMovies() {
    const ids = allPicks();
    for (const id of [...videos.keys()]) if (!ids.includes(id)) videos.delete(id);
    if (!ids.length) { moviePart.replaceChildren(); return; }
    moviePart.replaceChildren(
      h("div", { class: "m2-section-title" }, "Crowd movies and tags"),
      h("p", { class: "m2-ex-soft" }, "The tags start from what the numbers below say. Remove any that don't fit and ",
        "add your own; they are saved as you change them."),
      ...[["Compared", groupA], ["Against", groupB]].filter(([, g]) => g.length).map(([name, g]) =>
        h("div", { class: "m2-ex-cardrow" }, h("div", { class: "m2-ex-grouplabel" }, name),
          h("div", { class: "m2-ex-cards" }, g.map(card)))));
  }

  function card(id) {
    const tags = model.get("tags");
    const own = tags[String(id)] || [];
    const input = h("input", { class: "m2-ex-tagin", type: "text", placeholder: "Add a tag",
      "aria-label": `Add a tag to syllable ${id}`,
      onkeydown: (e) => {
        if (e.key !== "Enter") return;
        const t = e.target.value.trim();
        if (t && !own.includes(t)) setTags(id, [...own, t]);
        e.target.value = "";
      } });
    return h("div", { class: "m2-ex-card", style: `border-top-color: ${colorOf(id)}` },
      h("div", { class: "m2-ex-cardhead" }, h("b", {}, `Syllable ${id}`),
        h("span", { class: "m2-ex-soft" }, ` · ${byId.get(id).instances.toLocaleString()} instances`)),
      movieOf(id),
      h("div", { class: "m2-ex-chips" }, own.map((t) => h("span", { class: "m2-ex-chip" }, t,
        h("button", { class: "m2-ex-x", title: `Remove “${t}”`, onclick: () => setTags(id, own.filter((x) => x !== t)) },
          "×"))), input));
  }

  function paint() { paintMap(); paintChart(); paintMovies(); }
  paint();
  return {
    onMovie,
    onTags: () => { paintMap(); paintMovies(); },
    forget: () => { for (const url of clips.values()) if (url) URL.revokeObjectURL(url); },
  };
}


// ---- the step around the explorer: its status, what is computed, and the footer

// What each stage's row says, by its state: as last read (`current`, `none`) or in a run (Claude's drafts).
const STAGE_TEXT = { current: "computed", done: "computed", none: "not computed yet", waiting: "waiting",
  starting: "starting", running: "computing", stopped: "stopped", failed: "not finished" };

// The spinner of a stage being computed (Analysis's), a full ring on a light or a dark page.
const SPINNER = "width: 16px; height: 16px; flex: 0 0 16px; box-sizing: border-box; border-width: 2.5px; "
  + "border-color: var(--m2-rule-strong); border-top-color: var(--m2-phase)";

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
  return h("div", { class: "m2-job", style: "grid-template-columns: 20px 400px 1fr" },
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

function render({ model, el }) {
  const root = h("div", { class: `m2 phase-${model.get("phase") || "modeling"} m2-ex` });
  // The status, what is computed, the explorer and the footer: each repaints on its own, so a movie playing and a
  // pick carry on while a run moves.
  const head = h("div", {}), compute = h("div", {}), body = h("div", {}), foot = h("div", {});
  root.append(head, compute, body, foot);
  el.append(root);
  const words = () => model.get("words") || {};
  let shown = null;     // the explorer drawn, and the data it was drawn from
  let drawnFrom = null;
  // the Export button, in the explorer's title line
  const exportSlot = h("span", { style: "margin-left: auto; font-size: 14px; font-weight: 400" });
  const paintExport = () => { const b = exportButton(model); exportSlot.replaceChildren(...(b ? [b] : [])); };

  function paintHead() {
    root.className = `m2 phase-${model.get("phase") || "modeling"} m2-ex`;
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

  // The explorer, drawn again only when what it shows changes.
  function paintBody() {
    const data = model.get("data");
    const status = model.get("status");
    if (!data.syllables || !data.syllables.length || status.blocked) {
      if (shown) shown.forget();
      shown = null;
      drawnFrom = null;
      body.replaceChildren();
      return;
    }
    if (drawnFrom === data && shown) return;
    if (shown) shown.forget();
    body.replaceChildren();
    drawnFrom = data;
    paintExport();
    shown = explore(model, body, data, exportSlot);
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

  model.on("msg:custom", (msg, buffers) => {
    if (msg && msg.movie !== undefined && shown) shown.onMovie(msg, buffers);
  });
  for (const name of ["status", "lines", "problem", "phase"]) model.on(`change:${name}`, paintHead);
  let blocked = !!model.get("status").blocked;
  model.on("change:status", () => {
    paintCompute();
    paintFoot();
    if (!!model.get("status").blocked !== blocked) {
      blocked = !blocked;
      paintBody();
    }
  });
  model.on("change:run", () => { paintHead(); paintCompute(); paintFoot(); });
  model.on("change:stages", () => { paintCompute(); paintFoot(); });
  model.on("change:data", paintBody);
  model.on("change:exportable", paintExport);
  model.on("change:tags", () => { if (shown) shown.onTags(); });
  paintHead();
  paintCompute();
  paintBody();
  paintFoot();
  const poll = setInterval(() => {
    if ((model.get("status") || {}).elsewhere) model.send({ action: "poll" });
  }, 3000);
  return () => {
    clearInterval(poll);
    if (shown) shown.forget();
    root.remove();
  };
}

export default { render };
