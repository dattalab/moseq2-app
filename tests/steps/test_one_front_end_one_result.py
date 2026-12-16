"""Every step with two front ends gives one result through either.

The same project, copied twice, is taken through the pipeline once on the
command line and once through the notebook's functions: extraction of every
recording (``moseq2 extract`` and the Extract GUI), which lists them as the
project's sessions, the two PCA steps (``moseq2 train-pca`` and
``scores-and-changepoints``, and their GUIs), fitting a model (``moseq2
fit-model`` and ``moseq2_model.project.fit_model`` with the syllables' results
after it, as the notebook's Fit model step runs it) and the analysis (``moseq2 analyze`` and
``moseq2_viz.project.analyze``, which the notebook's Analysis step calls). After
each step the two outputs must hold the same data, and their records the same
run, apart from the times, the front end and the command typed. Each step's
random draws are seeded alike on both sides (the sessions' uuids, PCA's
compressed SVD, the changepoints' random projections), so a difference is a
difference in what the front ends handed the step.

The ``.h5`` outputs are compared dataset by dataset, the model files key by key,
the analysis tables column by column, and the records field by field with each
project's folder written as ``<project>``.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import uuid as uuid_module
from pathlib import Path

import h5py
import joblib
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_common.yaml import read_yaml, write_yaml

RECORDINGS = ("saline_example_0", "amphetamine_example_0")
FRONT_ENDS = ("cli", "notebook")

#: Record fields that describe when or how a run was started, not what it did.
NOT_COMPARED = {"started", "ended", "duration_seconds", "front_end", "command", "fingerprint"}


@contextlib.contextmanager
def working_in(folder):
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def cli(program, *args, cwd):
    """Run a command as a person in ``cwd`` types it; it must succeed."""
    module = __import__(f"moseq2_{program}.cli", fromlist=["cli"])
    with working_in(cwd):
        result = CliRunner().invoke(module.cli, [str(a) for a in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


@pytest.fixture(scope="module")
def projects(tmp_path_factory, raw_sessions):
    """Two copies of one project: two recordings and a config.yaml set for a small, quick run."""
    from moseq2_extract.project import generate_config

    base = tmp_path_factory.mktemp("one_front_end")
    roots = {}
    for front_end in FRONT_ENDS:
        root = base / front_end
        root.mkdir()
        for name in RECORDINGS:
            shutil.copytree(Path(raw_sessions) / name, root / name)
        generate_config(str(root / "config.yaml"), "k2", overwrite=True)
        config = read_yaml(str(root / "config.yaml"))
        config["extract"]["num_frames"] = 120
        # the fixture's head/tail classifier, so nothing is downloaded
        config["extract"]["flip_classifier"] = str(Path(raw_sessions) / "flip_classifier_k2_c57_10to13weeks.npz")
        config["pca"].update({"dask_cache_path": str(root / "dask_cache")})
        for step in ("train-pca", "scores-and-changepoints"):
            config["computing"][step]["cores"] = 1
        config["model"].update({"num_iter": 5, "npcs": 5, "kappa": 100, "robust": False})
        write_yaml(config, str(root / "config.yaml"))
        roots[front_end] = root
    return roots


@pytest.fixture(autouse=True)
def seeded(monkeypatch):
    """The same random draws on both sides: uuids in extraction order, the SVD's and numpy's global seed."""
    import dask.array.linalg as linalg

    import moseq2_extract.helpers.wrappers as extract_wrappers
    import moseq2_extract.project as extract_project
    import moseq2_pca.util as pca_util

    counter = iter(range(10 ** 6))
    for module in (extract_wrappers, extract_project):
        monkeypatch.setattr(module, "uuid4", lambda: uuid_module.UUID(int=next(counter)))
    svd = linalg.svd_compressed
    monkeypatch.setattr(linalg, "svd_compressed", lambda *a, **k: svd(*a, **{**k, "seed": 0}))
    monkeypatch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))

    def reseed():
        np.random.seed(0)
        nonlocal counter
        counter = iter(range(10 ** 6))

    return reseed


def both(seeded, projects, cli_side, notebook_side):
    """Run one step on each side, with the same seeds."""
    for front_end, run in (("cli", cli_side), ("notebook", notebook_side)):
        seeded()
        with contextlib.redirect_stdout(io.StringIO()):
            run(projects[front_end])


# ------------------------------------------------------------------ comparing


def plain(value, root):
    """``value`` with ``root`` written as ``<project>``, arrays as lists."""
    if isinstance(value, dict):
        return {str(k): plain(v, root) for k, v in value.items() if k not in NOT_COMPARED}
    if isinstance(value, (list, tuple)):
        return [plain(v, root) for v in value]
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    if isinstance(value, str):
        return value.replace(str(Path(root).resolve()), "<project>").replace(str(root), "<project>")
    return value


def same(a, b, where):
    """Assert two values read from the two sides are the same data."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), f"{where}: keys {sorted(a)} != {sorted(b)}"
        for key in a:
            same(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, (list, tuple)) and not (len(a) and isinstance(a[0], (int, float, np.number))):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{where}: {a} != {b}"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, (np.ndarray, list, tuple, float, np.number)) and not isinstance(a, (bool, np.bool_)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, f"{where}: shape {a.shape} != {b.shape}"
        if a.dtype.kind in "fc":
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=True, err_msg=where)
        else:
            np.testing.assert_array_equal(a, b, err_msg=where)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def h5_contents(path, root):
    """Every dataset of an ``.h5`` (strings with the project folder written as ``<project>``), and its record."""
    from moseq2_common.records import read_record

    found = {}
    with h5py.File(path, "r") as f:
        def visit(name, node):
            if isinstance(node, h5py.Dataset):
                value = node[()]
                if isinstance(value, np.ndarray) and value.dtype.kind in "SOU":
                    value = [plain(v, root) for v in value.ravel().tolist()]
                found[name] = plain(value, root) if isinstance(value, (bytes, str)) else value
        f.visititems(visit)
    return found, plain(read_record(path), root)


def same_h5(projects, relative):
    sides = {front_end: h5_contents(projects[front_end] / relative, projects[front_end]) for front_end in FRONT_ENDS}
    (cli_data, cli_record), (nb_data, nb_record) = sides["cli"], sides["notebook"]
    same(cli_data, nb_data, f"{relative} data")
    same(cli_record, nb_record, f"{relative} record")


def same_record(projects, relative):
    from moseq2_common.records import read_record

    same(*[plain(read_record(projects[f] / relative), projects[f]) for f in FRONT_ENDS], f"{relative} record")


def bookkeeping(projects):
    same(*[read_yaml(str(projects[f] / "moseq2-project.yaml")) for f in FRONT_ENDS], "moseq2-project.yaml")


# ------------------------------------------------------------------ the steps, in order


def extract_in_the_gui(root):
    """The Extract GUI opened in ``root``, its button pressed; waits for the run, which must finish."""
    from moseq2_app.notebook import extract

    with working_in(root):
        widget = extract()
        widget.start()
        run = widget.wait()
    assert run["state"] == "finished", (run, widget.problem)
    assert sorted(run["items"]) == [f"{name}/depth.avi" for name in sorted(RECORDINGS)], run
    assert all(item["state"] == "done" for item in run["items"].values()), run


def test_extract(projects, seeded):
    both(seeded, projects, lambda root: cli("app", "extract", cwd=root), extract_in_the_gui)
    for name in RECORDINGS:
        same_h5(projects, Path("aggregate_results") / name / "results.h5")
    bookkeeping(projects)


def pressed(step):
    """A step's notebook cell, run in the project folder, and its button pressed; it must finish."""
    def run(root):
        import moseq2_app.notebook as notebook

        with working_in(root):
            widget = getattr(notebook, step)()
            widget.start(dict(widget.saved))
            run = widget.wait()
        assert run["state"] == "finished", (run, widget.problem)
    return run


def test_train_pca(projects, seeded):
    both(seeded, projects, lambda root: cli("app", "train-pca", cwd=root), pressed("train_pca"))
    same_h5(projects, "_pca/pca.h5")
    bookkeeping(projects)


def test_scores_and_changepoints(projects, seeded):
    both(seeded, projects, lambda root: cli("app", "scores-and-changepoints", cwd=root),
         pressed("scores_and_changepoints"))
    same_h5(projects, "_pca/pca_scores.h5")
    same_h5(projects, "_pca/changepoints.h5")
    bookkeeping(projects)


def model_contents(path, root):
    """A model file's contents, but the fitted model object (its parameters are compared under their own key)."""
    return plain({k: v for k, v in joblib.load(path).items() if k != "model"}, root)


def test_fit_model(projects, seeded):
    from moseq2_common.project import Project
    from moseq2_model.project import fit_model
    from moseq2_viz.names import after_fit

    both(seeded, projects, lambda root: cli("app", "fit-model", cwd=root),
         lambda root: fit_model(Project.at(root), after=after_fit))
    same(*[model_contents(projects[f] / "models" / "model.p", projects[f]) for f in FRONT_ENDS], "model.p")
    same_record(projects, "models/model.p")
    bookkeeping(projects)


def table_contents(path, root):
    """A table's columns, strings with the project folder written as ``<project>``."""
    import pandas as pd

    table = pd.read_parquet(path)
    return {column: ([plain(v, root) for v in table[column]] if table[column].dtype == object
                     else table[column].to_numpy()) for column in table.columns}


def test_analyze(projects, seeded):
    import pandas as pd

    from moseq2_common.project import Project
    from moseq2_viz.project import analyze

    both(seeded, projects, lambda root: cli("app", "analyze", cwd=root), lambda root: analyze(Project.at(root)))
    for table in ("moseq_df", "stats_df"):
        same(*[table_contents(projects[f] / "models" / "model" / f"{table}.parquet", projects[f])
               for f in FRONT_ENDS], table)
    for output in ("models/model/moseq_df.parquet", "models/model/syllable_measures.csv",
                   "models/model/plots/group_comparison"):
        same_record(projects, output)
    for table in ("group_summary", "recording_measures"):
        same(*[pd.read_csv(projects[f] / "exports" / "analyze" / f"{table}.csv").to_dict("list") for f in FRONT_ENDS],
             f"exports/analyze/{table}.csv")
    bookkeeping(projects)
