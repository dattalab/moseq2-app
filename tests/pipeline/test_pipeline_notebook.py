"""The version 2 pipeline notebook, the one notebook a person runs from recordings to comparing their groups.

``MoSeq2-Pipeline.ipynb`` is the Welcome cell and then, for each of the ten
steps in order, its header and a two-line cell: the step's import from
``moseq2_app.notebook`` and its call. After the ten comes Apply model, the cell
a person runs for recordings added after the fit, with a header of its own and
no step number. It is the only notebook in ``notebooks/``.

Every header is drawn in its step's phase colour, the colour ``kit.css`` gives
the step's GUI, and no phase colour can be taken for a status colour (red,
amber, green). The Welcome lists the ten steps, under a drawing that is there
as decoration. The Extraction preview is a step of the notebook that saves
nothing, so ``moseq2 show-status`` has no line for it.

Four steps share their name with the module that defines them in
``moseq2_app.notebook`` (``setup``, ``extract``, ``diagnostics``, ``analysis``),
and the cell's import gives the step's function whichever was imported first.
"""

from __future__ import annotations

import importlib
import inspect
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

from cells import NOTEBOOKS

PIPELINE = "MoSeq2-Pipeline.ipynb"

#: Each step's function, its module in ``moseq2_app.notebook``, and the title its header gives it, in order.
STEPS = (
    ("setup", "setup", "Setup"),
    ("extraction_preview", "preview", "Extraction preview"),
    ("extract", "extract", "Extract"),
    ("diagnostics", "diagnostics", "Extraction diagnostics"),
    ("train_pca", "pca", "Train PCA"),
    ("scores_and_changepoints", "scores", "Scores and changepoints"),
    ("fit_model", "fit", "Fit model"),
    ("name_syllables", "names", "Name syllables"),
    ("assign_groups", "groups", "Assign groups"),
    ("analysis", "analysis", "Analysis"),
)
#: The step that saves nothing, which ``moseq2 show-status`` leaves out.
PREVIEW = "Extraction preview"
#: The cell after the ten steps, the same way.
APPLY = ("apply_model", "apply", "Apply model")
#: Each GUI phase as the headers name it.
PHASE_NAMES = {"extraction": "Extraction", "pca": "PCA", "modeling": "Modeling", "analysis": "Analysis"}


def _cells(name=PIPELINE):
    return json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]


def _code(name=PIPELINE):
    return ["".join(cell["source"]) for cell in _cells(name) if cell["cell_type"] == "code"]


def _text(cell):
    """A markdown cell's words, without its markup."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", "".join(cell["source"]))).strip()


def _kit_colours():
    """``kit.css``'s colours: each phase's (``extraction``, ``pca``, ``modeling``, ``analysis``) and the status
    colours (``good``, ``warn``, ``crit``)."""
    import moseq2_app.notebook

    css = (Path(moseq2_app.notebook.__file__).parent / "static" / "kit.css").read_text(encoding="utf-8")
    phases = dict(re.findall(r"\.m2\.phase-(\w+) \{ --m2-phase: (#[0-9a-f]{6});", css))
    status = dict(re.findall(r"--m2-(good|warn|crit): (#[0-9a-f]{6});", css))
    return phases, status


def _oklab(hex_colour):
    """OKLab (Ottosson 2020) of an sRGB hex colour, scaled by 100 so distances read as the dataviz skill's ΔE."""
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    l_, m_, s_ = (v ** (1 / 3) for v in (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                                         0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                                         0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    return (100 * (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_),
            100 * (1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_),
            100 * (0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_))


def _delta_e(a, b):
    return sum((x - y) ** 2 for x, y in zip(_oklab(a), _oklab(b))) ** 0.5


def _widget_phase(module, title):
    """The phase of the GUI ``moseq2_app.notebook.<module>`` opens for the step titled ``title``."""
    from moseq2_app.status import STEPS as STATUS_STEPS

    step = next((key for key, name in STATUS_STEPS.items() if name == title), None)
    mod = importlib.import_module(f"moseq2_app.notebook.{module}")
    widgets = [c for _, c in inspect.getmembers(mod, inspect.isclass)
               if c.__module__ == mod.__name__ and getattr(c, "PHASE", None)
               and (getattr(c, "STEP", None) == step if step else getattr(c, "NAME", None) == title)]
    assert len(widgets) == 1, (module, title, widgets)
    return widgets[0].PHASE


def test_each_step_cell_is_two_lines():
    assert _code() == [f"from moseq2_app.notebook import {step}\n{step}()" for step, _, _ in (*STEPS, APPLY)]


def test_the_steps_are_numbered_1_to_10_in_order():
    """After the Welcome cell, each step's header comes right before its cell, says which of the ten it is, and
    carries its number and the title ``moseq2 show-status`` gives the step (``moseq2_app.status.STEPS``), the
    Extraction preview's its GUI's name."""
    from moseq2_app.status import STEPS as STATUS_STEPS

    assert [title for _, _, title in STEPS if title != PREVIEW] == list(STATUS_STEPS.values())
    cells = _cells()
    assert cells[0]["cell_type"] == "markdown"
    pairs = list(zip(cells[1::2], cells[2::2]))

    assert len(cells) == 1 + 2 * (len(STEPS) + 1) and len(pairs) == len(STEPS) + 1
    for number, ((step, _, title), (header, code)) in enumerate(zip(STEPS, pairs), start=1):
        assert header["cell_type"] == "markdown" and code["cell_type"] == "code", step
        assert re.search(rf", step {number} of {len(STEPS)} {number} {re.escape(title)} ", _text(header)), _text(header)
        assert "".join(code["source"]).endswith(f"{step}()"), step


def test_apply_model_is_the_last_cell_after_the_ten_steps():
    """Apply model comes last, after Analysis: its header names it, takes no step number, and links the help page
    that says when to run it."""
    header, code = _cells()[-2:]

    assert header["cell_type"] == "markdown" and code["cell_type"] == "code"
    assert "".join(code["source"]) == "from moseq2_app.notebook import apply_model\napply_model()"
    assert " Apply model " in f" {_text(header)} " and " step " not in _text(header)
    assert "How do I Apply a MoSeq Model to New Data?" in _text(header)


def test_the_headers_use_the_guis_phase_colours():
    """Each header's edge is the colour ``kit.css`` gives its step's GUI, and its phase is the GUI's."""
    phases, _ = _kit_colours()
    headers = _cells()[1::2]

    assert len(headers) == len(STEPS) + 1
    for (_, module, title), header in zip((*STEPS, APPLY), headers):
        phase = _widget_phase(module, title)
        source = "".join(header["source"])
        edge = re.search(r"border-left: 4px solid (#[0-9a-f]{6})", source).group(1)
        assert edge == phases[phase], (title, edge, phase, phases[phase])
        assert _text(header).startswith(f"{PHASE_NAMES[phase]},"), (title, phase)


def _hue_gap(a, b):
    """How far apart two colours' OKLCH hues are, in degrees round the circle."""
    import math

    (_, a1, b1), (_, a2, b2) = _oklab(a), _oklab(b)
    gap = abs(math.degrees(math.atan2(b1, a1)) - math.degrees(math.atan2(b2, a2))) % 360
    return min(gap, 360 - gap)


def test_no_phase_colour_reads_as_a_status_colour():
    """Red, amber and green mean failed, warning and good, so every phase colour's hue sits at least 45 degrees
    from each of theirs (the gold and rose these replaced sat 17 and 20 degrees from amber and red) and at least
    15 ΔE (OKLab x100, normal vision) from them; the four phases are at least 15 ΔE from one another, the dataviz
    skill's normal-vision floor."""
    phases, status = _kit_colours()

    assert set(phases) == {"extraction", "pca", "modeling", "analysis"} and set(status) == {"good", "warn", "crit"}
    for (phase, colour), (kind, reserved) in itertools.product(phases.items(), status.items()):
        assert _hue_gap(colour, reserved) >= 45, (phase, colour, kind, reserved, _hue_gap(colour, reserved))
        assert _delta_e(colour, reserved) >= 15, (phase, colour, kind, reserved, _delta_e(colour, reserved))
    for (a, ca), (b, cb) in itertools.combinations(phases.items(), 2):
        assert _delta_e(ca, cb) >= 15, (a, ca, b, cb, _delta_e(ca, cb))


def test_the_welcome_lists_the_ten_steps_in_order():
    welcome = _text(_cells()[0])
    position = 0
    for number, (_, _, title) in enumerate(STEPS, start=1):
        found = re.compile(rf" {number} {re.escape(title)} ").search(welcome, position)
        assert found, (number, title)
        position = found.end()


def test_the_welcome_anchor_is_decoration():
    """The drawing under the title is an image with no alternative text and nothing to read: no syllable, number
    or time on it, and no syllable strip."""
    source = "".join(_cells()[0]["source"])
    images = re.findall(r"<img [^>]*>", source)

    assert len(images) == 1
    assert 'alt=""' in images[0] and 'src="data:image/svg+xml;base64,' in images[0]
    assert "syllable" not in source.split("Welcome to Motion Sequencing")[0].lower()
    assert 'title="syllable' not in source


def test_only_the_pipeline_notebook_ships():
    assert sorted(path.name for path in NOTEBOOKS.glob("*.ipynb")) == [PIPELINE]


def test_the_notebook_version_matches_the_others():
    versions = {path.name: json.loads(path.read_text(encoding="utf-8"))["metadata"].get("moseq2", {}).get("version")
                for path in NOTEBOOKS.glob("*.ipynb")}

    assert versions[PIPELINE] is not None
    assert set(versions.values()) == {versions[PIPELINE]}


#: Run in a fresh interpreter, so nothing the suite imported decides the order: each step's module imported
#: first and then the step's name, then (in a second interpreter) the name first and then the module.
ORDER_CHECK = """
import importlib, json, sys
steps = json.loads(sys.argv[1])
module_first = sys.argv[2] == "module"
found = {}
for step, module in steps:
    if module_first:
        importlib.import_module(f"moseq2_app.notebook.{module}")
    namespace = {}
    exec(f"from moseq2_app.notebook import {step}", namespace)
    if not module_first:
        importlib.import_module(f"moseq2_app.notebook.{module}")
        exec(f"from moseq2_app.notebook import {step}", namespace)
    function = namespace[step]
    found[step] = [type(function).__name__, getattr(function, "__module__", None),
                   type(importlib.import_module(f"moseq2_app.notebook.{module}")).__name__]
print(json.dumps(found))
"""


def test_each_step_name_is_its_function_whichever_is_imported_first():
    """``from moseq2_app.notebook import analysis`` gives the function after anything imported
    ``moseq2_app.notebook.analysis``, and the module stays importable as itself."""
    steps = json.dumps([[step, module] for step, module, _ in (*STEPS, APPLY)])
    for order in ("module", "name"):
        run = subprocess.run([sys.executable, "-c", ORDER_CHECK, steps, order], capture_output=True, text=True,
                             timeout=600)
        assert run.returncode == 0, run.stderr
        found = json.loads(run.stdout.strip().splitlines()[-1])

        assert found == {step: ["function", f"moseq2_app.notebook.{module}", "module"]
                         for step, module, _ in (*STEPS, APPLY)}, order
