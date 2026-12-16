// Step 1, Setup: the installation checks, then the project's own settings as a settings page.
// State from Python: `checks`, `sections` (each a title and its fields), `saved` (the saved values),
// `saved_at`, `project_exists` and `problem`. The draft lives here until Save sends it to Python.

function describeChanges(sections, saved, draft) {
  const out = [];
  for (const section of sections) {
    for (const f of section.fields) {
      const a = saved[f.key], b = draft[f.key];
      if (JSON.stringify(a) === JSON.stringify(b)) continue;
      if (f.type === "choice") {
        const label = (v) => (f.choices.find((c) => c.value === v) || { label: v }).label;
        out.push(`${f.label}: ${label(b)} (was ${label(a)})`);
      } else if (f.type === "checklist") {
        const name = (id) => (f.items.find((i) => i.id === id) || { label: id }).label;
        const left = b.filter((x) => !a.includes(x)), back = a.filter((x) => !b.includes(x));
        if (left.length) out.push(withList(`Left out: ${inSentence(left.map(name))}`, left.map(name)));
        if (back.length) out.push(withList(`Included again: ${inSentence(back.map(name))}`, back.map(name)));
      }
    }
  }
  return out;
}

// The Animals hint follows the page's camera and animals: which head/tail detection they pick
// (`hints`), or the trained classifier that takes their place (`fixed_hint`). The animals with
// implants have no version for Azure and Orbbec cameras; the camera counts as Azure when chosen
// so, or when it is detected and the recordings show it (`detected_camera`).
function withContext(field, draft) {
  if (field.key !== "animals") return field;
  if (field.fixed_hint) return { ...field, hint: field.fixed_hint };
  const hint = (field.hints || {})[draft.animals] || field.hint;
  const camera = draft.camera_type === "auto" ? (field.detected_camera || "kinect") : draft.camera_type;
  if (camera !== "azure" || !(field.implants || []).includes(draft.animals)) return { ...field, hint };
  return { ...field, hint,
    choices: field.choices.map((c) => c.value === draft.animals ? { ...c, warning: field.azure_note } : c) };
}

function render({ model, el }) {
  let draft = structuredClone(model.get("saved"));
  const root = h("div", { class: `m2 phase-${model.get("phase")}` });
  el.append(root);

  function setDraft(key, value) {
    draft = { ...draft, [key]: value };
    paint();
  }

  function paint() {
    const sections = model.get("sections");
    const saved = model.get("saved");
    const exists = model.get("project_exists");
    const changes = describeChanges(sections, saved, draft);
    root.replaceChildren(...[
      problemPanel(model.get("problem")),
      statusStrip(model.get("checks"), () => model.send({ action: "recheck" })),
      ...sections.map((s) => h("div", { class: "m2-section" },
        h("div", { class: "m2-section-title" }, s.title),
        s.fields.map((f) => { const g = withContext(f, draft); return row(g, control(g, draft[f.key], (v) => setDraft(f.key, v))); }))),
      footer({
        changes: exists ? changes : ["Save starts a project in this folder with the settings above.", ...changes],
        title: exists ? undefined : "Not a project yet",
        savedAt: model.get("saved_at"),
        onRevert: () => { draft = structuredClone(model.get("saved")); paint(); },
        onSave: () => model.send({ action: "save", draft }),
      })].filter(Boolean));
  }

  const repaint = () => paint();
  model.on("change:saved", () => { draft = structuredClone(model.get("saved")); paint(); });
  for (const name of ["checks", "sections", "saved_at", "project_exists", "problem"]) model.on(`change:${name}`, repaint);
  paint();
  return () => { root.remove(); };
}

export default { render };
