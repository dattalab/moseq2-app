"""PCA's file layer takes extraction files and output files, and knows nothing of projects or sessions.

``moseq2_pca.steps.train_pca``, ``apply_pca`` and ``compute_changepoints`` each
take the extractions to read as a list of ``.h5`` files, in the order to read
them, the files they read and write, the step's options and where it runs
(``computing``). Run on extractions that sit inside a project folder, from that
folder, the three chained still read none of the project's files and write
nothing but their outputs: the extractions here sit in a trap project
(``tests/layers.py``) whose ``moseq2-project.yaml`` lists them under other
names, whose ``config.yaml`` leaves one of them out and sets other Train PCA
settings.
Each record notes the files it read. Unusable components say which argument
takes the components file. An output that already exists, with overwrite off,
is a decision the step raises before anything else; neither layer asks it.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import h5py
import pytest

import moseq2_pca
import moseq2_pca.util as util
from layers import listing, trap_project
from pca_projects import SESSIONS, write_extraction

from moseq2_common.project import OverwriteNeeded
from moseq2_common.records import InputError, read_record
from moseq2_pca import steps
from moseq2_pca.helpers.data import read_trained_settings
from moseq2_pca.options import ApplyPCAOptions, ChangepointsOptions, TrainPCAOptions

STEPS = ("train_pca", "apply_pca", "compute_changepoints")


def call(step, extractions, *files, **kwargs):
    """``step`` of the file layer on ``extractions``, the files it reads and writes, then its options."""
    return getattr(steps, step)(extractions, *files, **kwargs)


def one_core(step):
    """Where ``step`` runs: this computer, one dask worker."""
    from moseq2_pca.options import ScoresComputing, TrainPCAComputing

    return (TrainPCAComputing if step == "train_pca" else ScoresComputing)(cores=1)


#: When each extraction of ``SESSIONS`` was recorded here: zebra first, then xerus, then yak, an order that is
#: neither their alphabetical order nor the order a test names them in.
RECORDED = {"xerus": "2020-01-02T10:00:00.000000-05:00", "yak": "2020-01-03T10:00:00.000000-05:00",
            "zebra": "2020-01-01T10:00:00.000000-05:00"}


@pytest.fixture
def trapped(tmp_path, monkeypatch):
    """The extractions of ``SESSIONS`` inside a trap project, the working folder the trap; (the trap, the files,
    in alphabetical order). Each was recorded at its ``RECORDED`` time."""
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    folder = tmp_path / "trap"
    files = []
    for key, where, uuid, _ in SESSIONS:
        files.append(str(write_extraction(folder / "aggregate_results" / where / "results.h5", uuid, where,
                                          RECORDED[where])))
    trap = trap_project(folder, sessions={key: f"aggregate_results/{where}" for key, where, *_ in SESSIONS},
                        exclude=[SESSIONS[0][0]])
    monkeypatch.chdir(folder)
    return trap, files


def test_each_step_takes_files_and_reads_no_project_file(trapped):
    """Each step reads the files in the order given: yak, zebra, xerus, which is neither their alphabetical
    order nor the order they were recorded in, so a step that sorted them either way would read another."""
    trap, (xerus, yak, zebra) = trapped
    files = [yak, zebra, xerus]
    out = trap.folder / "standalone_pca"
    components, scores, changepoints = out / "pca.h5", out / "pca_scores.h5", out / "changepoints.h5"
    before = listing(trap.folder)

    call("train_pca", files, str(components), TrainPCAOptions(), computing=one_core("train_pca"))
    call("apply_pca", files, str(components), str(scores), ApplyPCAOptions(), computing=one_core("apply_pca"))
    call("compute_changepoints", files, str(components), str(changepoints), ChangepointsOptions(),
         scores_file=str(scores), computing=one_core("compute_changepoints"))

    for output in (components, scores, changepoints):
        record = read_record(output)
        assert record["project"] is None
        assert [item["relative_path"] for item in record["inputs"]] == [None] * len(record["inputs"])
        assert record["notes"]["extractions"] == files
        assert "sessions" not in record["notes"]
        assert [item["path"] for item in record["inputs"] if "uuid" in item] == files
    # trained with the options given, not the trap config.yaml's (its Fourier transform, 7 components)
    assert read_trained_settings(str(components)) == {"use_fft": TrainPCAOptions().use_fft}
    with h5py.File(components, "r") as f:
        assert len(f["components"]) == TrainPCAOptions().rank
    assert trap.unchanged()
    new = listing(trap.folder) - before
    assert new and all(path == out or out in path.parents for path in new), sorted(new)


def test_the_file_layer_takes_no_session_names():
    for name in STEPS:
        parameters = inspect.signature(getattr(steps, name)).parameters
        names = list(parameters)
        assert names[0] == "extractions", name
        assert not {"sessions", "output_dir", "exclude", "project", "input_dir"} & set(names), name
        assert "output_file" in names and "computing" in names and "reporter" in names, name
        assert parameters["computing"].kind is inspect.Parameter.KEYWORD_ONLY, name
    for name in ("apply_pca", "compute_changepoints"):
        names = list(inspect.signature(getattr(steps, name)).parameters)
        assert names[1:3] == ["components_file", "output_file"], name


def test_components_advice_names_the_argument(trapped):
    _, files = trapped
    missing = Path.cwd() / "nowhere" / "pca.h5"

    with pytest.raises(InputError) as error:
        call("apply_pca", files, str(missing), str(Path.cwd() / "out" / "pca_scores.h5"), ApplyPCAOptions(),
             computing=one_core("apply_pca"))

    assert str(error.value) == (f"apply-pca needs {missing}, which does not exist. Pass the components file "
                                "train-pca wrote as `components_file`.")
    assert not (Path.cwd() / "out").exists()


def _options(step):
    return {"train_pca": TrainPCAOptions, "apply_pca": ApplyPCAOptions,
            "compute_changepoints": ChangepointsOptions}[step]()


def _files(step, out):
    """The files ``step`` reads and writes in ``out``: the components and its output."""
    names = {"train_pca": "pca.h5", "apply_pca": "pca_scores.h5", "compute_changepoints": "changepoints.h5"}
    output = out / names[step]
    return (str(output),) if step == "train_pca" else (str(out / "pca.h5"), str(output))


@pytest.mark.parametrize("step, option", [("train_pca", "overwrite_pca_train"), ("apply_pca", "overwrite_pca_apply")])
def test_an_existing_output_is_a_decision_raised_before_anything_is_printed(trapped, capsys, step, option):
    _, files = trapped
    out = Path.cwd() / "_pca"
    out.mkdir()
    existing = Path(_files(step, out)[-1])
    existing.write_bytes(b"an earlier run's output")

    with pytest.raises(OverwriteNeeded) as decision:
        call(step, files, *_files(step, out), _options(step), computing=one_core(step))

    assert decision.value.output == existing
    assert decision.value.option == option
    assert decision.value.keyword == "replace_existing"
    assert capsys.readouterr() == ("", "")
    assert existing.read_bytes() == b"an earlier run's output"

    kept = call(step, files, *_files(step, out), _options(step), computing=one_core(step), replace_existing=False)

    assert kept == (steps.TrainPCAResult(None) if step == "train_pca" else steps.ApplyPCAResult(None))
    assert capsys.readouterr() == ("", "")
    assert existing.read_bytes() == b"an earlier run's output"


@pytest.mark.parametrize("step", STEPS)
def test_a_step_given_no_extractions_says_what_to_pass(tmp_path, step):
    out = tmp_path / "_pca"

    with pytest.raises(ValueError) as error:
        call(step, [], *_files(step, out), _options(step), computing=one_core(step))

    assert str(error.value) == (
        f"{step} was given no extractions to read. Pass the extraction .h5 files to read, in the order to read them."
    )
    assert not out.exists()


def _module(name: str) -> ast.Module:
    return ast.parse((Path(moseq2_pca.__file__).parent / f"{name}.py").read_text())


#: What reads or writes a project's files: none of it is imported by the file layer.
PROJECT_NAMES = {"session_index", "sessions_folder", "extraction_keys", "check_given_exclude", "load", "update",
                 "relative_path", "read_config", "read_exclude", "find_project"}


def test_the_file_layer_reaches_no_project_file():
    module = _module("steps")
    imported = {alias.asname or alias.name for node in ast.walk(module)
                if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    imported |= {alias.name for node in ast.walk(module)
                 if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert not imported & PROJECT_NAMES, sorted(imported & PROJECT_NAMES)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            arguments = {arg.arg for arg in [*node.args.args, *node.args.kwonlyargs, *node.args.posonlyargs]}
            assert not arguments & {"project", "exclude"}, node.name


def test_neither_layer_asks():
    for name in ("steps", "project"):
        calls = [node for node in ast.walk(_module(name))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input"]
        assert calls == [], name
