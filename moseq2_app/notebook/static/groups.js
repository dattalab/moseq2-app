// Step 8, Assign groups: a count per group; a filter by name and a second box that gives the group typed
// into it to every recording the filter shows, filling in their rows as it is typed; then the list,
// sortable by name or group, each row's group editable on its own with the groups already used suggested.
// Footer as in Setup.
// State from Python: `recordings` (each `id`, its session key, and `label`), `groups` (saved), `draft`,
// `filter`, `shown` (the ids the filter shows), `counts`, `changes_title` and `changes` (the footer),
// `saved_at` and `problem`. Every edit is a message (`filter`, `group_shown`, `set`, `revert`, `save`):
// Python changes the draft and the page redraws from it. Only the sort order is the page's own.

function render({ model, el }) {
  let sort = { by: "name", desc: false };
  const root = h("div", { class: `m2 phase-${model.get("phase")}` });
  el.append(root);
  // each GUI its own suggestions list, so two open on one page don't share an id
  const listId = `m2-group-names-${Math.random().toString(36).slice(2, 10)}`;
  const byName = (a, b) => a.localeCompare(b, undefined, { numeric: true });

  // The list, the counts and the footer repaint on their own, so typing in the boxes above them keeps focus.
  const problemSlot = h("div", {});
  const datalist = h("datalist", { id: listId });
  const counts = h("div", { class: "m2-summary" });
  const shownCount = h("span", { class: "m2-count-text" });
  const plan = h("div", { class: "m2-plan" });
  const footerSlot = h("div", {});

  function visible(labels) {
    const draft = model.get("draft");
    const compare = sort.by === "name"
      ? (a, b) => byName(labels[a], labels[b])
      : (a, b) => byName(draft[a] || "", draft[b] || "") || byName(labels[a], labels[b]);
    const list = [...model.get("shown")].sort(compare);
    return sort.desc ? list.reverse() : list;
  }

  function paintCounts() {
    const all = model.get("counts");
    datalist.replaceChildren(...all.map((c) => h("option", { value: c.group })));
    counts.replaceChildren(...all.map((c) =>
      h("span", { class: c.default ? "m2-chip redo" : "m2-chip new" }, `${c.group}: ${c.count}`)));
  }

  function paintList() {
    const recordings = model.get("recordings");
    const labels = Object.fromEntries(recordings.map((r) => [r.id, r.label]));
    const draft = model.get("draft");
    const list = visible(labels);
    shownCount.textContent = list.length === recordings.length
      ? `All ${recordings.length} shown` : `${list.length} of ${recordings.length} shown`;

    // a row being typed in keeps its text and cursor, and the list its scroll, when the rows are redrawn
    const active = plan.contains(document.activeElement) ? document.activeElement : null;
    const kept = active && active.dataset.id
      ? { id: active.dataset.id, value: active.value, start: active.selectionStart, end: active.selectionEnd } : null;
    const scroll = plan.scrollTop;

    const col = (by, label) => {
      const on = sort.by === by;
      return h("button", { class: on ? "m2-sort on" : "m2-sort", type: "button",
        onclick: () => { sort = on ? { by, desc: !sort.desc } : { by, desc: false }; paintList(); } },
        label, h("span", { class: "m2-sort-arrow", "aria-hidden": "true" }, on && sort.desc ? "▼" : "▲"));
    };
    const empty = !recordings.length
      ? "No recordings are included. Tick them in Setup's recording list (step 1)."
      : !list.length ? `No recording's name contains "${model.get("filter")}".` : null;
    const rows = list.map((id) => h("div", { class: "m2-group-row" },
      h("span", { class: "m2-check-name", title: id }, labels[id]),
      h("input", { class: "m2-input m2-text", list: listId, value: draft[id] || "", placeholder: "default",
        "data-id": id, "aria-label": `Group of ${labels[id]}`,
        onchange: (e) => { groupBox.value = ""; model.send({ action: "set", id, group: e.target.value }); } })));
    plan.replaceChildren(
      h("div", { class: "m2-plan-head" }, col("name", "Recording"), col("group", "Group")),
      ...(empty ? [h("div", { class: "m2-group-row" }, h("span", { class: "m2-dim" }, empty))] : rows));

    plan.scrollTop = scroll;
    if (kept) {
      const again = [...plan.querySelectorAll("input[data-id]")].find((input) => input.dataset.id === kept.id);
      if (again) {
        again.value = kept.value;
        again.focus();
        again.setSelectionRange(kept.start, kept.end);
      }
    }
  }

  function paintFooter() {
    footerSlot.replaceChildren(footer({
      changes: model.get("changes"),
      title: model.get("changes_title"),
      savedAt: model.get("saved_at"),
      onRevert: () => { groupBox.value = ""; model.send({ action: "revert" }); },
      onSave: () => { groupBox.value = ""; model.send({ action: "save" }); },
    }));
  }

  function paintProblem() {
    problemSlot.replaceChildren(...[problemPanel(model.get("problem"))].filter(Boolean));
  }

  const filterBox = h("input", { class: "m2-input", type: "search", placeholder: "Filter by name",
    value: model.get("filter"), "aria-label": "Filter recordings by name",
    oninput: (e) => { groupBox.value = ""; model.send({ action: "filter", text: e.target.value }); } });
  const groupBox = h("input", { class: "m2-input m2-text", list: listId, placeholder: "group for all shown",
    "aria-label": "Group for every recording shown",
    oninput: (e) => model.send({ action: "group_shown", group: e.target.value }) });

  root.replaceChildren(problemSlot, datalist,
    h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Groups"),
      counts,
      h("div", { class: "m2-section-lead" },
        "Filter the recordings by name, then type a group to give it to every recording shown. "
        + "You can still change any one recording's group in its row."),
      h("div", { class: "m2-bulk" }, filterBox, groupBox, shownCount),
      plan),
    footerSlot);

  for (const name of ["recordings", "draft", "shown"]) model.on(`change:${name}`, paintList);
  model.on("change:counts", paintCounts);
  for (const name of ["changes", "changes_title", "saved_at"]) model.on(`change:${name}`, paintFooter);
  model.on("change:problem", paintProblem);
  model.on("change:filter", () => {
    if (document.activeElement !== filterBox) filterBox.value = model.get("filter");
    paintList();
  });
  paintProblem();
  paintCounts();
  paintList();
  paintFooter();
  return () => { root.remove(); };
}

export default { render };
