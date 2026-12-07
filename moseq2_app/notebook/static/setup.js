// Step 1, Setup: the installation checks, then the project's own settings as a settings page.
// State from Python: `checks`, `sections` (each a title and its fields), `saved` (the saved values),
// `saved_at`, `project_exists` and `problem`. The draft lives here until Save sends it to Python.
// A field with `show_if` shows only while the setting it names holds that value ("Syllables from"
// shows the paths of a model fitted before only when it says so).

function describeChanges(sections, saved, draft) {
  const out = [];
  for (const section of sections) {
    for (const f of section.fields.filter((f) => shown(f, draft))) {
      const a = saved[f.key], b = draft[f.key];
      if (JSON.stringify(a) === JSON.stringify(b)) continue;
      if (f.type === "text") {
        out.push(b ? `${f.label}: ${b}` : `${f.label}: cleared`);
      } else if (f.type === "choice") {
        const label = (v) => (f.choices.find((c) => c.value === v) || { label: v }).label;
        out.push(`${f.label}: ${label(b)} (was ${label(a)})`);
      } else if (f.type === "checklist") {
        const name = (id) => (f.items.find((i) => i.id === id) || { label: id }).label;
        const left = b.filter((x) => !a.includes(x)), back = a.filter((x) => !b.includes(x));
        if (left.length) out.push(`Left out: ${left.map(name).join(", ")}`);
        if (back.length) out.push(`Included again: ${back.map(name).join(", ")}`);
      }
    }
  }
  return out;
}

// The Animals hint follows the page's camera and animals: which head/tail detection they pick
// (`hints`), or the trained classifier that takes their place (`fixed_hint`). The animals with
// implants have no version for Azure and Orbbec cameras; the camera counts as Azure when chosen
// so, or when it is detected and the recordings show it (`detected_camera`).
// Where a model's PCA is when Setup names none: `_pca/pca.h5` in the model's project, the folder
// above its `models` folder (`moseq2_common.trained.default_pca`).
function besideModel(model) {
  const sep = model.includes("\\") && !model.includes("/") ? "\\" : "/";
  const parts = model.split(/[\\/]/);
  parts.pop();
  if (parts.length && parts[parts.length - 1] === "models") parts.pop();
  return [...parts, "_pca", "pca.h5"].join(sep);
}

function withContext(field, draft) {
  if (field.key === "syllables_from") {
    return { ...field, hint: draft.syllables_from === "trained" ? field.trained_hint : "" };
  }
  if (field.key === "trained_pca") {
    const model = (draft.trained_model || "").trim();
    return { ...field, placeholder: model ? `Beside the model: ${besideModel(model)}` : "" };
  }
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
        s.fields.filter((f) => shown(f, draft))
          .map((f) => { const g = withContext(f, draft); return row(g, control(g, draft[f.key], (v) => setDraft(f.key, v))); }))),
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
