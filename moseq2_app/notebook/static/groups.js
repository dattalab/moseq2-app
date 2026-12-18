// Step 9, Assign groups: a count per group; a filter by name and a second box that gives the group typed
// into it to the selected recordings, or every recording the filter shows when none is selected, filling in
// their rows as it is typed; "Import groups from a spreadsheet"; then the list, sortable by name or group,
// its rows selected as a file manager selects files (`pickRows` in kit.js), each row's group editable on its
// own with the groups already used suggested. Footer as in Setup.
// State from Python: `recordings` (each `id`, its session key, and `label`), `groups` (saved), `draft`,
// `filter`, `shown` (the ids the filter shows), `counts`, `changes_title` and `changes` (the footer),
// `saved_at`, `problem` and `table` (the table being imported, empty when none is). Every edit is a message
// (`filter`, `group_rows`, `set`, `revert`, `save`, `import_table` with the file's bytes, `table_choice`,
// `close_table`): Python changes the draft and the page redraws from it. The sort order and the selection are
// the page's own.

function render({ model, el }) {
  let sort = { by: "name", desc: false };
  let sel = noSelection();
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
  const selectedText = h("span", { class: "m2-selected-text", "aria-live": "polite" });
  const plan = h("div", { class: "m2-plan", role: "listbox", "aria-multiselectable": "true",
    "aria-label": "Recordings and their groups", tabindex: "0",
    onkeydown: (e) => {
      if (e.target !== plan) return;  // a row's group box keeps its own keys
      const next = keyRows(sel, order(), e);
      if (next) { e.preventDefault(); select(next); }
    } });
  const importSlot = h("div", {});
  const footerSlot = h("div", {});

  const order = () => visible(Object.fromEntries(model.get("recordings").map((r) => [r.id, r.label])));
  // what the second box gives a group to: the selected recordings, or every one shown when none is selected
  const targets = () => { const list = order(), picked = shownRows(sel, list).ids;
    return picked.size ? list.filter((id) => picked.has(id)) : list; };
  function select(next) {
    sel = next;
    groupBox.value = "";
    paintList();
  }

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
    sel = shownRows(sel, list);
    shownCount.textContent = list.length === recordings.length
      ? `All ${recordings.length} shown` : `${list.length} of ${recordings.length} shown`;
    selectedText.textContent = selectionText(sel.ids.size);
    groupBox.placeholder = sel.ids.size ? `group for the ${sel.ids.size} selected` : "group for all shown";
    groupBox.setAttribute("aria-label", sel.ids.size ? "Group for every recording selected"
      : "Group for every recording shown");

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
    const rows = list.map((id) => h("div", { class: sel.ids.has(id) ? "m2-group-row selected" : "m2-group-row",
      role: "option", "aria-selected": sel.ids.has(id) ? "true" : "false",
      onclick: (e) => { if (e.target.tagName !== "INPUT") select(clickRows(sel, id, order(), e)); } },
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
    oninput: (e) => model.send({ action: "group_rows", group: e.target.value, ids: targets() }) });

  // ---- a table of groups: the file goes to Python, which reads it and answers with `table`
  const fileInput = h("input", { type: "file", accept: ".csv,.xlsx", style: "display: none",
    onchange: (e) => {
      const file = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!file) return;
      groupBox.value = "";
      file.arrayBuffer().then((data) => model.send({ action: "import_table", name: file.name }, undefined, [data]));
    } });
  const importButton = h("button", { class: "m2-button quiet", type: "button",
    title: "Read each recording's group from a CSV or Excel file with a column naming the recordings and one "
      + "giving their groups. Nothing is saved until you press Save.",
    onclick: () => fileInput.click() }, "Import groups from a spreadsheet");

  function paintTable() {
    const table = model.get("table");
    if (!table || !table.name) { importSlot.replaceChildren(); return; }
    const choose = (label, key, options, value) => h("label", {}, label,
      h("select", { class: "m2-select", "aria-label": label,
        onchange: (e) => model.send({ action: "table_choice", [key]: options[e.target.selectedIndex] }) },
        options.map((o) => h("option", { value: o, selected: o === value }, o))));
    const at = (column) => table.columns.indexOf(column);
    const chosen = [at(table.recording_column), at(table.group_column)];
    const cellClass = (i) => (chosen.includes(i) ? "chosen" : undefined);
    const preview = h("table", { class: "m2-import-table" },
      h("thead", {}, h("tr", {}, table.columns.map((c, i) => h("th", { class: cellClass(i) }, c)))),
      h("tbody", {}, table.preview.map((row) => h("tr", {}, row.map((v, i) => h("td", { class: cellClass(i), title: v }, v))))));
    const more = table.rows > table.preview.length
      ? h("div", { class: "m2-import-more" }, `First ${table.preview.length} of ${table.rows} rows.`) : null;
    importSlot.replaceChildren(h("div", { class: "m2-import" },
      h("div", { class: "m2-import-head" }, `Groups from ${table.name}`,
        h("button", { class: "m2-button quiet", type: "button", onclick: () => model.send({ action: "close_table" }) },
          "Done")),
      h("div", { class: "m2-import-choices" },
        table.sheets.length > 1 ? choose("Sheet", "sheet", table.sheets, table.sheet) : null,
        choose("Recordings in column", "recording_column", table.columns, table.recording_column),
        choose("Groups in column", "group_column", table.columns, table.group_column)),
      preview, more,
      table.summary.map((line, i) => noteChip(line, i > 0 || !table.matched)),
      h("div", { class: "m2-import-more" },
        "The groups it gives are unsaved changes below: press Save to keep them, or Revert to drop them.")));
  }

  root.replaceChildren(problemSlot, datalist,
    h("div", { class: "m2-section" },
      h("div", { class: "m2-section-title" }, "Groups"),
      counts,
      h("div", { class: "m2-section-lead" },
        "Filter the recordings by name or select them in the list, then type a group to give it to the selected "
        + "recordings, or to every recording shown when none is selected. You can still change any one "
        + "recording's group in its row, or import every recording's group from a spreadsheet."),
      h("div", { class: "m2-bulk" }, filterBox, groupBox, shownCount, importButton, fileInput),
      importSlot,
      h("div", { class: "m2-selection-line" }, selectedText),
      plan),
    footerSlot);

  for (const name of ["recordings", "draft", "shown"]) model.on(`change:${name}`, paintList);
  model.on("change:counts", paintCounts);
  for (const name of ["changes", "changes_title", "saved_at"]) model.on(`change:${name}`, paintFooter);
  model.on("change:problem", paintProblem);
  model.on("change:table", paintTable);
  model.on("change:filter", () => {
    if (document.activeElement !== filterBox) filterBox.value = model.get("filter");
    paintList();
  });
  paintProblem();
  paintTable();
  paintCounts();
  paintList();
  paintFooter();
  return () => { root.remove(); };
}

export default { render };
