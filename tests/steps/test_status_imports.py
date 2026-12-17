"""A status read imports only what judging the steps needs: every step's declaration lives in a module that
imports none of the libraries the step runs on, so ``moseq2 show-status`` and the GUIs' status lines answer in
seconds."""

import subprocess
import sys

from moseq2_common.up_to_date import DECLARED

#: The modules a status read imports: the status itself and the steps' declarations.
STATUS_MODULES = ("moseq2_app.status", *sorted(set(DECLARED.values())))

#: What none of them may import: each takes a second or more to import, and judging a step needs none of it.
HEAVY = ("jax", "dask", "sklearn", "networkx", "matplotlib.pyplot", "anywidget", "IPython", "torch", "onnxruntime")


def test_judging_the_steps_imports_none_of_what_they_run_on():
    code = (f"import sys\nimport {', '.join(STATUS_MODULES)}\n"
            f"print(' '.join(name for name in {HEAVY!r} if name in sys.modules))")
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert found == []


def test_a_fits_first_use_of_jax_leaves_numpys_seed_as_it_was():
    """The model's file layer is imported on a fit's first use, after a seed set with ``np.random.seed``; importing
    jax draws from numpy's global generator, so the seed the fit draws must be the one it draws once jax is in."""
    code = ("import numpy as np\nimport moseq2_model.project\n"
            "np.random.seed(0)\nfirst = np.random.randint(2 ** 31)\n"
            "np.random.seed(0)\nfrom moseq2_model import steps\n"
            "print(first == np.random.randint(2 ** 31), 'jax' in __import__('sys').modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["True", "True"]
