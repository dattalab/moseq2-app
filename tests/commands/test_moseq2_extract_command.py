"""``moseq2 extract`` in a project, ``moseq2 standalone extract`` on recordings named, and ``moseq2 run-job``.

``moseq2 extract`` lists every recording it plans as a session before it
extracts any, saves the settings typed before the run, and on a cluster submits
one job per recording asking for 4 CPUs and running ``moseq2 run-job`` through
the Python that submitted it (to the stand-ins in ``tests/fake_slurm``).
``moseq2 standalone extract`` reads and writes no project file, takes
recordings on the command line or in a list file, and writes each one's
outputs into ``proc/`` beside it. Each says which recording it is on and how
many it has to do ("Extracting 1 of 2: saline_example_0"). A recording that
fails is named with its error and the rest are extracted; the run ends with a
summary, and exits 1 when every failure was an expected one, 3 when one looks
like a bug.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

from click.testing import CliRunner

from moseq2_app.cli import BUG_LINE, cli
from moseq2_common.bookkeeping import load
from moseq2_common.errors import ExpectedError
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml, write_config
from extract_projects import dat_recording, small_project
from layers import trap_project
from slurm_fakes import fake_slurm, submitted_lines  # noqa: F401 -- the fixture

TWO = ("saline_example_0", "saline_example_1")


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def _computing(project, **values):
    data = read_yaml(str(project.config_file))
    data["computing"]["extract"].update(values)
    write_config(data, str(project.config_file))


def test_moseq2_extract_lists_every_session_then_extracts(tmp_path, raw_sessions, monkeypatch):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    monkeypatch.setattr("moseq2_extract.project.measure_probes", lambda project, **kwargs: {})
    seen = []

    def extract_recording(project_, input_file, opts, **kwargs):
        listed = load(project_).sessions
        seen.append((Path(input_file).parent.name, sorted(listed),
                     sorted(Path(project.folder).rglob("results.h5"))))

    monkeypatch.setattr("moseq2_extract.project.extract_recording", extract_recording)
    result = _run(["extract"], project.folder)

    assert result.exit_code == 0, result.output
    keys = [f"{name}/depth.avi" for name in TWO]
    assert seen == [(TWO[0], keys, []), (TWO[1], keys, [])]
    assert "Extracted 2 of 2 recordings." in result.stderr
    lines = result.stderr.splitlines()
    assert [line for line in lines if line.startswith("Extracting ")] == [
        "Extracting 1 of 2: saline_example_0", "Extracting 2 of 2: saline_example_1"]


def test_typed_settings_are_saved_before_the_run(tmp_path, raw_sessions, monkeypatch):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    monkeypatch.setattr("moseq2_extract.project.measure_probes", lambda project, **kwargs: {})
    at_run = []
    monkeypatch.setattr("moseq2_extract.project.extract_recording",
                        lambda project_, input_file, opts, **kwargs: at_run.append((input_file, opts)))

    assert _run(["extract", "--frame-trim", "5", "6"], project.folder).exit_code == 0
    assert read_yaml(str(project.config_file))["extract"]["frame_trim"] == [5, 6]
    assert {opts.frame_trim for _, opts in at_run} == {(5, 6)}

    at_run.clear()
    result = _run(["extract", "--cable", "saline_example_0/depth.avi"], project.folder)
    assert result.exit_code == 0, result.output
    assert read_yaml(str(project.config_file))["tethered"] is True
    assert [(Path(f).parent.name, opts.tethered) for f, opts in at_run] == [("saline_example_0", True)]


def test_standalone_extract_takes_a_list_and_reads_no_project_file(tmp_path, raw_sessions):
    folder = tmp_path / "project"
    for name in TWO:
        shutil.copytree(Path(raw_sessions) / name, folder / name)
    trap = trap_project(folder, sessions={f"{name}/depth.avi": f"elsewhere/{name}" for name in TWO})

    result = _run(["standalone", "extract", *(f"{name}/depth.avi" for name in TWO), "--num-frames", "30"], folder)

    assert result.exit_code == 0, result.output
    assert trap.unchanged()
    assert [line for line in result.stderr.splitlines() if line.startswith("Extracting ")] == [
        f"Extracting {k} of 2: {name}/depth.avi" for k, name in enumerate(TWO, 1)]
    for name in TWO:
        h5 = folder / name / "proc" / "results.h5"
        record = read_record(h5)
        assert record["project"] is None
        assert (record["options"]["num_frames"], record["options"]["frame_trim"]) == (30, [0, 0])
    assert not (folder / "aggregate_results").exists() and not (folder / "elsewhere").exists()


def test_standalone_files_from_reads_one_path_per_line(tmp_path, monkeypatch):
    for name in ("a", "b", "c"):
        (tmp_path / "data" / name).mkdir(parents=True)
        (tmp_path / "data" / name / "depth.avi").write_bytes(b"x")
    listed = tmp_path / "lists" / "recordings.txt"
    listed.parent.mkdir()
    listed.write_text(f"# this week's\n../data/a/depth.avi\n\n{tmp_path / 'data' / 'b' / 'depth.avi'}\n")
    called = []
    monkeypatch.setattr("moseq2_extract.steps.extract",
                        lambda recording, output_dir, opts, **kwargs: called.append(Path(recording).resolve()))

    result = _run(["standalone", "extract", "data/c/depth.avi", "--files-from", listed], tmp_path)

    assert result.exit_code == 0, result.output
    assert called == [(tmp_path / "data" / name / "depth.avi").resolve() for name in ("c", "a", "b")]

    listed.write_text("../data/a/depth.avi\n../data/gone/depth.avi\n")
    result = _run(["standalone", "extract", "--files-from", listed], tmp_path)
    assert result.exit_code == 1
    assert result.stderr == (f"Error: {listed} names ../data/gone/depth.avi on line 2, which does not exist.\n"
                             "To fix it: correct or delete that line.\n")


def test_standalone_files_from_keeps_a_hash_inside_a_path(tmp_path, monkeypatch):
    """Only a line starting with ``#`` is a comment: a ``#`` inside a path is part of the path."""
    (tmp_path / "data" / "run #2").mkdir(parents=True)
    (tmp_path / "data" / "run #2" / "depth.avi").write_bytes(b"x")
    listed = tmp_path / "recordings.txt"
    listed.write_text("  # indented comment\ndata/run #2/depth.avi\n")
    called = []
    monkeypatch.setattr("moseq2_extract.steps.extract",
                        lambda recording, output_dir, opts, **kwargs: called.append(Path(recording).resolve()))

    result = _run(["standalone", "extract", "--files-from", listed], tmp_path)

    assert result.exit_code == 0, result.output
    assert called == [(tmp_path / "data" / "run #2" / "depth.avi").resolve()]


class BrokenRecording(ExpectedError, ValueError):
    """A recording the stand-in cannot extract, as an extraction step reports a problem with the data."""


def _standalone_failing(tmp_path, monkeypatch, error):
    """``moseq2 standalone extract a/depth.avi b/depth.avi`` with ``a`` failing with ``error``."""
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "depth.avi").write_bytes(b"x")

    def extract(recording, output_dir, opts, **kwargs):
        if Path(recording).parent.name == "a":
            raise error

    monkeypatch.setattr("moseq2_extract.steps.extract", extract)
    return _run(["standalone", "extract", "a/depth.avi", "b/depth.avi"], tmp_path)


def test_standalone_extract_names_an_expected_failure_its_fix_and_the_summary(tmp_path, monkeypatch):
    result = _standalone_failing(tmp_path, monkeypatch, BrokenRecording(
        "the depth video in a/depth.avi is broken", fix="record the session again."))

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stderr and BUG_LINE not in result.stderr
    assert result.stderr == (
        "Extracting 1 of 2: a/depth.avi\n"
        "a/depth.avi: the depth video in a/depth.avi is broken\n"
        "To fix it: record the session again.\n"
        "Extracting 2 of 2: b/depth.avi\n"
        "Extracted 1 of 2 recordings; 1 failed.\n"
        "Fix the problem each error names, then extract the recordings that failed again with "
        "`moseq2 standalone extract`.\n"
        "Failed:\n"
        "  a/depth.avi\n"
        "    BrokenRecording: the depth video in a/depth.avi is broken\n")


#: A failure whose fix the notebook and the command line say in their own words, as the cabled track's refusal of a
#: rat's recording does.
TWO_FIXES = ExpectedError("a/depth.avi shows a rat, and the cable repair is for mice.",
                          fix="in Setup, set Animals to No cable, then press Extract again.",
                          command_line_fix="run `moseq2 setup --no-cable`, then `moseq2 extract` again.")


def test_moseq2_extract_says_a_failures_fix_in_the_command_lines_words(tmp_path, raw_sessions, monkeypatch):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    monkeypatch.setattr("moseq2_extract.project.measure_probes", lambda project, **kwargs: {})

    def refuse(*args, **kwargs):
        raise TWO_FIXES

    monkeypatch.setattr("moseq2_extract.project.extract_recording", refuse)
    result = _run(["extract"], project.folder)

    assert result.exit_code == 1, result.output
    assert f"To fix it: {TWO_FIXES.command_line_fix}" in result.stderr.splitlines()
    assert TWO_FIXES.fix not in result.stderr


def test_standalone_extract_says_a_failures_fix_in_the_command_lines_words(tmp_path, monkeypatch):
    result = _standalone_failing(tmp_path, monkeypatch, TWO_FIXES)

    assert result.exit_code == 1, result.output
    assert f"To fix it: {TWO_FIXES.command_line_fix}" in result.stderr.splitlines()
    assert TWO_FIXES.fix not in result.stderr


def test_the_notebooks_run_says_its_own_fix(tmp_path, raw_sessions, monkeypatch):
    from moseq2_extract import project as extraction
    from reporting import CollectingReporter

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    monkeypatch.setattr("moseq2_extract.project.measure_probes", lambda project, **kwargs: {})

    def refuse(*args, **kwargs):
        raise TWO_FIXES

    monkeypatch.setattr("moseq2_extract.project.extract_recording", refuse)
    reporter = CollectingReporter()
    extraction.extract(project, reporter=reporter)

    assert f"To fix it: {TWO_FIXES.fix}" in reporter.statuses
    assert not any(TWO_FIXES.command_line_fix in line for line in reporter.statuses)


def test_standalone_extract_reports_a_failure_that_looks_like_a_bug(tmp_path, monkeypatch):
    result = _standalone_failing(tmp_path, monkeypatch, KeyError("a bug"))

    assert result.exit_code == 3, result.output
    lines = result.stderr.splitlines()
    assert lines[:3] == ["Extracting 1 of 2: a/depth.avi", "Unexpected error: 'a bug'", "could not extract a/depth.avi"]
    assert "Extracted 1 of 2 recordings; 1 failed." in lines
    assert "Traceback (most recent call last):" in lines
    assert lines[-1] == BUG_LINE


def test_moseq2_extract_takes_no_skip_completed(tmp_path, raw_sessions):
    """The plan decides what ``moseq2 extract`` skips, so it offers no ``--skip-completed`` and saves none;
    ``moseq2 standalone extract``, which has no plan, keeps it."""
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    before = Path(project.config_file).read_text()

    result = _run(["extract", "--skip-completed"], project.folder)

    assert result.exit_code == 2, result.output
    assert "No such option '--skip-completed'" in result.stderr
    assert Path(project.config_file).read_text() == before
    assert "--skip-completed" not in _run(["extract", "--help"], project.folder).output
    assert "--skip-completed" in _run(["standalone", "extract", "--help"], project.folder).output


def test_standalone_output_dir_with_several_recordings_is_refused(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "depth.avi").write_bytes(b"x")

    result = _run(["standalone", "extract", "a/depth.avi", "b/depth.avi", "--output-dir", "out"], tmp_path)

    assert result.exit_code == 1
    assert result.stderr == ("Error: `--output-dir` names one recording's output folder, and 2 recordings were "
                             "given.\nTo fix it: leave out --output-dir to write each recording's outputs into "
                             "proc/ beside it, or extract one recording per command.\n")


def _jobs(tmp_path, raw_sessions, fake_slurm):
    fake_slurm.hold()
    project = small_project(tmp_path / "project", raw_sessions, TWO, num_frames=30)
    _computing(project, cluster_type="slurm")
    result = _run(["extract"], project.folder)
    assert result.exit_code == 0, result.output
    return project, result


def test_cluster_jobs_ask_for_4_cpus_and_run_with_4_threads(tmp_path, raw_sessions, fake_slurm):
    """Neither recording is measured yet, so jobs 1001 and 1002 measure them and each extraction job waits on
    both, deciding the project's crop when it starts."""
    project, result = _jobs(tmp_path, raw_sessions, fake_slurm)

    lines = submitted_lines(project)
    assert len(lines) == 2
    for name, line in zip(TWO, lines):
        words = shlex.split(line)
        assert words[6:15] == ["--dependency=afterany:1001:1002", "-c", "4", "--mem=16GB", "-p", "short",
                               "-t", "1:00:00", "--wrap"]
        job_file = Path(project.folder) / "aggregate_results" / name / "extract-job.yaml"
        assert words[15] == shlex.join([sys.executable, "-m", "moseq2_app", "run-job", str(job_file)]) + "; "
        job = read_yaml(str(job_file))
        assert "threads" not in job["extract"] and "compress_threads" not in job["extract"]
        assert job["job"] == {"project": str(Path(project.folder).absolute()), "session": f"{name}/depth.avi",
                              "uuid": load(project).sessions[f"{name}/depth.avi"].uuid,
                              "recording": f"{name}/depth.avi", "cpus": 4}
    assert "Submitted 2 jobs (1003 to 1004)." in result.stderr
    assert not list(Path(project.folder).rglob("results.h5"))


def test_a_job_runs_its_recording_from_its_settings_file(tmp_path, raw_sessions, fake_slurm):
    project, _ = _jobs(tmp_path, raw_sessions, fake_slurm)
    job_file = Path(project.folder) / "aggregate_results" / TWO[0] / "extract-job.yaml"

    result = _run(["run-job", job_file], tmp_path)

    assert result.exit_code == 0, result.output
    h5 = Path(project.folder) / "aggregate_results" / TWO[0] / "results.h5"
    record = read_record(h5)
    assert (record["options"]["threads"], record["options"]["compress_threads"]) == (4, 4)
    assert record["project"] == str(Path(project.folder).resolve())
    import h5py

    with h5py.File(h5, "r") as f:
        uuid = f["metadata/uuid"][()]
    assert (uuid.decode() if isinstance(uuid, bytes) else uuid) == load(project).sessions[f"{TWO[0]}/depth.avi"].uuid


def test_compressing_after_extraction_needs_no_old_command(tmp_path, raw_sessions, monkeypatch):
    project = small_project(tmp_path / "project", raw_sessions, (), num_frames=None, extract={"compress": True})
    recording = dat_recording(Path(project.folder) / "session_1", raw_sessions, n_frames=60)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))

    result = _run(["extract"], project.folder)

    assert result.exit_code == 0, result.output
    assert (recording.parent / "depth.avi").is_file()
    assert (Path(project.folder) / "aggregate_results" / "session_1" / "results.h5").is_file()
