// Step 2, Arena tool: the frame above the arena widget. It shows only what matters, and nothing
// otherwise: one line while head/tail detection downloads the first time, the problem if that fails
// (or if the notebook is not in a project), and, when the widget finds no recording to show, what
// its search found. State from Python: `detection`, `problem` and `lines`.

function detectionLine(d) {
  if (!d || d.state !== "downloading") return null;
  return h("div", { class: "m2-progress-line" }, h("span", { class: "m2-spinner", "aria-hidden": "true" }), d.text);
}

function frameNotes(lines) {
  const seen = [...new Set(lines.map((l) => l.text))];
  if (!seen.length) return null;
  return h("div", { class: "m2-section" },
    h("div", { class: "m2-warnings" }, seen.map((t) => h("span", { class: "m2-note warn" }, t))));
}

function render({ model, el }) {
  const root = h("div", { class: `m2 phase-${model.get("phase")}` });
  el.append(root);

  function paint() {
    const parts = [
      problemPanel(model.get("problem")),
      detectionLine(model.get("detection")),
      frameNotes(model.get("lines")),
    ].filter(Boolean);
    root.replaceChildren(...parts);
    // with nothing to say, the frame takes no room above the widget
    root.style.display = parts.length ? "" : "none";
  }

  model.on("change:detection", paint);
  model.on("change:problem", paint);
  model.on("change:lines", paint);
  paint();
  return () => { root.remove(); };
}

export default { render };
