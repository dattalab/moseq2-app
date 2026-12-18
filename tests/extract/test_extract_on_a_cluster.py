"""Extract on a SLURM cluster: one job per recording, followed from any notebook or terminal until it ends.

With ``computing.extract.cluster_type: slurm``, ``moseq2_extract.project.extract``
submits one job per recording it extracts (``sbatch --parsable``) and records the
job's id beside the recording's outputs (``extract-submitted.yaml``). Each job
reports through a ``ProgressFileReporter`` into ``extract-progress.json``;
``cluster_runs`` reads those files and one ``squeue`` (then one ``sacct`` for the
jobs gone from the queue) into each recording's state, falling back to the
progress files where the cluster keeps no accounting, and into how far it has
got: whether its batches have begun (a running job whose batches have not reads
as initializing in the GUI) and when its latest batches were done. The Extract
GUI polls while it shows a cluster run, saying when it last heard from the
jobs, Stop cancels the jobs (``stop``), ``moseq2 extract --wait``
follows them (``follow``), a GUI opened later picks them up again, and a rerun
submits nothing for a recording whose job is queued or running. A cabled project
fetches the cable model before it submits a job, and submits none when it can't;
a job SLURM ends deletes what it had begun.

Every test runs against the stand-ins in ``tests/fake_slurm`` (``slurm_fakes``);
no SLURM command runs. A project's recordings have their startup probes cached
before it submits (``extract_projects.cache_probe``), so submitting measures
nothing; the tests whose jobs extract measure the real probes instead.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from moseq2_common.yaml import read_yaml, write_config
from moseq2_extract.depth.loop import FIRST_PASS, SECOND_PASS
from extract_projects import cache_probe, small_project, stand_in_cable_model
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

TWO = ("saline_example_0", "saline_example_1")
KEYS = tuple(f"{name}/depth.avi" for name in TWO)

#: What W14 asks for, with the job's log named.
LOG_FIX = "read the job's log, {log}, then press Extract again (`moseq2 extract` on the command line)."


def _project(tmp_path, raw_sessions, names=TWO, *, probes=True, num_frames=30, **computing):
    """A project of ``names`` extracting on the cluster; with ``probes``, each recording's probe is cached."""
    project = small_project(tmp_path / "project", raw_sessions, names, num_frames=num_frames)
    data = read_yaml(str(project.config_file))
    data["computing"]["extract"].update(cluster_type="slurm", **computing)
    write_config(data, str(project.config_file))
    if probes:
        for name in names:
            cache_probe(project, f"{name}/depth.avi")
    return project


def _folder(project, name) -> Path:
    return Path(project.folder) / "aggregate_results" / name


def _submitted(project, name) -> dict:
    return read_yaml(str(_folder(project, name) / "extract-submitted.yaml"))


def _now(seconds_ago: float = 0) -> str:
    return (datetime.now().astimezone() - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")


def _progress(project, name, *, job, state="running", done=0, total=None, seconds_ago=0, message=None, fix=None,
              **more):
    """Write ``name``'s progress file as its job writes it in its first pass; ``more`` adds or replaces its other
    fields."""
    path = _folder(project, name) / "extract-progress.json"
    path.write_text(json.dumps({"state": state, "stage": FIRST_PASS, "done": done, "total": total,
                                "updated": _now(seconds_ago), "message": message, "fix": fix, "job": job, **more}))
    return path


def _run(args, cwd):
    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def _extract(project):
    from moseq2_extract import project as extraction

    return extraction.extract(project, reporter=CollectingReporter())


def _open(project, monkeypatch):
    from moseq2_app.notebook import extract

    monkeypatch.chdir(project.folder)
    return extract()


def _states(widget) -> dict:
    return {key: (item["state"], item.get("done"), item.get("total")) for key, item in widget.run["items"].items()}


# ------------------------------------------------------------------------------- submitting


def test_submitting_records_each_recordings_job_id_beside_its_record(tmp_path, raw_sessions, fake_slurm):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)

    run = _extract(project)

    assert sorted(run.jobs) == list(KEYS)
    calls = fake_slurm.calls("sbatch")
    assert len(calls) == 2
    for number, (name, call) in enumerate(zip(TWO, calls)):
        folder = _folder(project, name)
        submitted = _submitted(project, name)
        assert str(submitted["job_id"]) == str(1001 + number)
        assert (submitted["settings_file"], submitted["log"]) == ("extract-job.yaml", "extract-job.log")
        assert datetime.fromisoformat(submitted["submitted"]).tzinfo is not None
        words = shlex.split(submitted["sbatch"])
        assert words[1:] == call, "the line recorded is the line run"
        assert words[:6] == ["sbatch", "--parsable", "-J", "moseq2-extract", "-o", str(folder / "extract-job.log")]
        assert words[6:14] == ["-c", "4", "--mem=16GB", "-p", "short", "-t", "1:00:00", "--wrap"]
        assert words[14] == shlex.join([sys.executable, "-m", "moseq2_app", "run-job",
                                        str(folder / "extract-job.yaml")]) + "; "
        assert (folder / "extract-job.yaml").is_file()
    assert not (Path(project.folder) / "extract_out.sh").exists()
    assert not list(Path(project.folder).rglob("results.h5"))


def _cabled(project):
    data = read_yaml(str(project.config_file))
    data["tethered"] = True
    write_config(data, str(project.config_file))


def test_a_cabled_project_fetches_the_cable_model_before_it_submits(tmp_path, raw_sessions, fake_slurm,
                                                                   monkeypatch):
    from moseq2_extract.depth import models

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    _cabled(project)
    cached, model = stand_in_cable_model(monkeypatch, tmp_path / "models", cached=False)
    jobs_before = []

    def download(url, destination):
        jobs_before.append(len(fake_slurm.calls("sbatch")))
        Path(destination).write_bytes(model)

    monkeypatch.setattr(models, "_download", download)

    run = _extract(project)

    assert jobs_before == [0] and cached.read_bytes() == model
    assert sorted(run.jobs) == list(KEYS) and len(fake_slurm.calls("sbatch")) == 2


def test_a_cable_model_that_cannot_be_fetched_submits_no_job(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    from moseq2_extract.depth import models
    from moseq2_extract.depth.models import ModelDownloadError

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    _cabled(project)
    stand_in_cable_model(monkeypatch, tmp_path / "models", cached=False)

    def offline(url, destination):
        raise OSError("Network is unreachable")

    monkeypatch.setattr(models, "_download", offline)

    with pytest.raises(ModelDownloadError, match="Network is unreachable"):
        _extract(project)

    assert fake_slurm.calls("sbatch") == []
    assert not any((_folder(project, name) / "extract-submitted.yaml").exists() for name in TWO)


def test_moseq2_extract_submits_and_says_how_to_follow(tmp_path, raw_sessions, fake_slurm):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)

    result = _run(["extract"], project.folder)

    assert result.exit_code == 0, result.output
    assert ("Submitted 2 jobs (1001 to 1002). Run `moseq2 extract` again to see where they stand, "
            "`moseq2 extract --wait` to follow them, or `moseq2 extract --stop` to cancel them.") in result.stderr

    fake_slurm.set("1001", state="RUNNING")
    _progress(project, TWO[0], job="1001", done=1, total=2)
    again = _run(["extract"], project.folder)

    assert again.exit_code == 0, again.output
    assert f"{KEYS[0]}: in progress on the cluster, running as job 1001 (pass 1 of 2, 50% done)." in again.stderr
    assert f"{KEYS[1]}: in progress on the cluster, waiting in the queue as job 1002." in again.stderr
    assert len(fake_slurm.calls("sbatch")) == 2, "a rerun submitted a recording whose job is on the cluster"

    _progress(project, TWO[0], job="1001", done=1, total=4, stage=SECOND_PASS)
    later = _run(["extract"], project.folder)
    assert f"{KEYS[0]}: in progress on the cluster, running as job 1001 (pass 2 of 2, 25% done)." in later.stderr


def test_sbatch_refusing_a_job_names_its_answer(tmp_path, raw_sessions, fake_slurm):
    from moseq2_common.slurm import SubmitError

    fake_slurm.hold()
    fake_slurm.fail("REFUSED", TWO[1])
    project = _project(tmp_path, raw_sessions)

    with pytest.raises(SubmitError) as raised:
        _extract(project)

    error = raised.value
    assert error.message == (f"The cluster refused the job for {KEYS[1]}. sbatch said: sbatch: error: Batch job "
                             "submission failed: Invalid partition name specified")
    assert error.fix == ("check that the partition short exists and that this computer can submit jobs "
                         "(`sbatch --version`), then press Extract again.")
    assert str(_submitted(project, TWO[0])["job_id"]) == "1001", "the job submitted before stays recorded"
    assert not (_folder(project, TWO[1]) / "extract-submitted.yaml").exists()

    result = _run(["extract"], project.folder)
    assert result.exit_code == 1
    assert f"Error: The cluster refused the job for {KEYS[1]}." in result.stderr
    assert "To fix it: check that the partition short exists" in result.stderr


def test_two_hours_picked_in_the_gui_is_two_hours_on_the_cluster(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    """Time per job's dropdown sends the choice picked as text ("2" for 2 hours): the job asks SLURM for
    2:00:00, and config.yaml keeps 2:00:00, not SLURM's 2 minutes."""
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1])
    widget = _open(project, monkeypatch)
    (time_per_job,) = [f for s in widget.sections for f in s["fields"] if f["key"] == "wall_time"]
    assert {"value": 2, "label": "2 hours"} in time_per_job["choices"]

    widget.start({**widget.saved, "wall_time": "2"})
    run = widget.wait(120)

    assert run["state"] == "running", widget.problem
    (call,) = fake_slurm.calls("sbatch")
    assert call[call.index("-t") + 1] == "2:00:00"
    assert read_yaml(str(project.config_file))["computing"]["extract"]["wall_time"] == "2:00:00"


# ------------------------------------------------------------------------------- following


def test_rows_show_waiting_running_done_from_the_queue_and_progress_files(tmp_path, raw_sessions, fake_slurm,
                                                                         monkeypatch):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    widget = _open(project, monkeypatch)

    widget.start()
    run = widget.wait(120)

    assert (run["state"], run["where"]) == ("running", "the cluster"), widget.problem
    assert _states(widget) == {KEYS[0]: ("queued", 0, None), KEYS[1]: ("queued", 0, None)}
    assert [r["plan"] for r in widget.recordings] == ["in progress", "in progress"]

    fake_slurm.set("1001", state="RUNNING")
    _progress(project, TWO[0], job="1001", done=2, total=5)
    polls = len(fake_slurm.calls("squeue"))
    widget.poll()
    assert len(fake_slurm.calls("squeue")) == polls + 1, "one squeue per poll"
    assert _states(widget) == {KEYS[0]: ("running", 2, 5), KEYS[1]: ("queued", 0, None)}

    fake_slurm.set("1001", state="COMPLETED")
    _progress(project, TWO[0], job="1001", state="finished", done=5, total=5)
    fake_slurm.set("1002", state="RUNNING")
    widget.poll()
    assert _states(widget) == {KEYS[0]: ("done", 5, 5), KEYS[1]: ("starting", 0, None)}
    assert widget.run["state"] == "running"

    fake_slurm.set("1002", state="COMPLETED")
    _progress(project, TWO[1], job="1002", state="finished", done=4, total=4)
    widget.poll()
    assert widget.run["state"] == "finished"
    assert widget.run["finished_at"]
    assert _states(widget) == {KEYS[0]: ("done", 5, 5), KEYS[1]: ("done", 4, 4)}


def test_a_running_job_reads_initializing_until_its_batches_begin(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    import importlib

    extract_gui = importlib.import_module("moseq2_app.notebook.extract")  # the module, not the function it exports
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1])
    times = iter(f"9:41:{second:02d} am" for second in range(60))
    monkeypatch.setattr(extract_gui, "checked_now", lambda: next(times))
    widget = _open(project, monkeypatch)
    widget.start()
    widget.wait(120)
    assert widget.run["checked"] == "9:41:00 am"

    fake_slurm.set("1001", state="RUNNING")
    widget.poll()
    assert _states(widget) == {KEYS[0]: ("starting", 0, None)}, "running, with no progress file yet"

    # the job has started and is finding the background and the arena
    _progress(project, TWO[0], job="1001", stage="Estimating the background", counting=False, step_times=[])
    widget.poll()
    assert _states(widget) == {KEYS[0]: ("starting", 0, None)}

    marks = [[1765800000.0, 0], [1765800021.5, 1], [1765800044.0, 2]]
    _progress(project, TWO[0], job="1001", done=2, total=12, counting=True, step_times=marks)
    widget.poll()
    assert _states(widget) == {KEYS[0]: ("running", 2, 12)}
    assert widget.run["items"][KEYS[0]]["step_times"] == marks
    assert widget.run["checked"] == "9:41:03 am", "every poll says when the page heard from the jobs"


def test_an_older_progress_file_keeps_the_batch_times_seen_before(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1])
    _extract(project)
    fake_slurm.set("1001", state="RUNNING")
    marks = [[100.0, 2], [121.0, 3], [140.0, 4], [162.0, 5]]
    _progress(project, TWO[0], job="1001", done=5, total=10, counting=True, step_times=marks)
    runs = extraction.cluster_runs(project)
    assert (runs[KEYS[0]].counting, runs[KEYS[0]].step_times) == (True, tuple(tuple(m) for m in marks))

    _progress(project, TWO[0], job="1001", seconds_ago=30, counting=False, step_times=[])  # an older copy
    again = extraction.cluster_runs(project, previous=runs)

    assert (again[KEYS[0]].done, again[KEYS[0]].counting, again[KEYS[0]].step_times) == (
        5, True, tuple(tuple(m) for m in marks))

    # a file that holds something else as its batch times holds none
    _progress(project, TWO[0], job="1001", done=6, total=10, counting=True, step_times="garbled")
    assert extraction.cluster_runs(project, previous=again)[KEYS[0]].step_times == ()


def test_a_job_keeps_when_its_pass_began_and_its_latest_frames_were_done(tmp_path, raw_sessions, fake_slurm,
                                                                          monkeypatch):
    from moseq2_common.report import KEPT_STEP_TIMES, read_progress
    from moseq2_extract import project as extraction
    from moseq2_extract.depth import run as depth_run

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1], probes=False, num_frames=20)
    _extract(project)
    monkeypatch.setenv("SLURM_JOB_ID", "1001")
    monkeypatch.setattr(depth_run, "SLAB_FRAMES", 2)  # the second pass's 20 frames in ten slabs

    extraction.run_job(_folder(project, TWO[0]) / "extract-job.yaml", reporter=CollectingReporter())

    progress = read_progress(_folder(project, TWO[0]) / "extract-progress.json")
    # the pass counted last is the second, a slab of frames a step
    assert (progress["state"], progress["counting"], progress["done"], progress["total"]) == ("finished", True, 20,
                                                                                              20)
    assert [done for _, done in progress["step_times"]] == [0, *range(20 - 2 * (KEPT_STEP_TIMES - 2), 21, 2)], \
        "when the second pass began, then its latest slabs"
    stamps = [when for when, _ in progress["step_times"]]
    assert stamps == sorted(stamps)


def test_the_job_reports_through_the_same_reporter_interface(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    from moseq2_common.report import ProgressFileReporter, Reporter, read_progress
    from moseq2_extract import project as extraction

    assert isinstance(ProgressFileReporter(tmp_path / "p.json"), Reporter)
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, probes=False)
    _extract(project)
    monkeypatch.setenv("SLURM_JOB_ID", "1001")

    extraction.run_job(_folder(project, TWO[0]) / "extract-job.yaml", reporter=CollectingReporter())

    progress = read_progress(_folder(project, TWO[0]) / "extract-progress.json")
    assert set(progress) >= {"state", "stage", "done", "total", "updated", "message"}
    assert progress["state"] == "finished"
    assert progress["total"] and progress["done"] == progress["total"]
    assert progress["message"] is None and progress["job"] == "1001"
    assert datetime.fromisoformat(progress["updated"]).tzinfo is not None
    assert (_folder(project, TWO[0]) / "results.h5").is_file()

    # a job that stops on a problem with its recording names the problem
    monkeypatch.setenv("SLURM_JOB_ID", "1002")
    recording = Path(project.folder) / KEYS[1]
    recording.unlink()
    with pytest.raises(Exception) as raised:
        extraction.run_job(_folder(project, TWO[1]) / "extract-job.yaml", reporter=CollectingReporter())
    progress = read_progress(_folder(project, TWO[1]) / "extract-progress.json")
    assert progress["state"] == "failed"
    assert progress["message"] == str(raised.value)
    assert progress["job"] == "1002"


def test_a_job_slurm_ends_deletes_its_cache_and_the_outputs_it_had_begun(tmp_path, raw_sessions, fake_slurm,
                                                                         monkeypatch):
    """SLURM ends a job it cancels (Stop, ``scancel``) or that reaches its time limit with SIGTERM."""
    import signal

    from moseq2_common.report import read_progress
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, probes=False)
    _extract(project)
    monkeypatch.setenv("SLURM_JOB_ID", "1001")
    frames = []

    def scancel_at_the_tenth_frame():
        frames.append(1)
        if len(frames) == 10:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr("moseq2_extract.depth.loop.checkpoint", scancel_at_the_tenth_frame)
    handler = signal.getsignal(signal.SIGTERM)

    with pytest.raises(KeyboardInterrupt):
        extraction.run_job(_folder(project, TWO[0]) / "extract-job.yaml", reporter=CollectingReporter())

    folder = _folder(project, TWO[0])
    left = sorted(p.name for p in folder.iterdir())
    assert len(frames) == 10
    assert [name for name in left if name.startswith(".results") or name.startswith("results")] == [], left
    assert read_progress(folder / "extract-progress.json")["state"] == "failed"
    assert signal.getsignal(signal.SIGTERM) == handler


def test_wait_follows_the_jobs_until_they_finish(tmp_path, raw_sessions, fake_slurm):
    project = _project(tmp_path, raw_sessions, probes=False)

    result = _run(["extract", "--wait"], project.folder)

    assert result.exit_code == 0, result.output
    for key, name in zip(KEYS, TWO):
        assert (_folder(project, name) / "results.h5").is_file()
        assert f"{key}: extracted." in result.stderr
        assert (_folder(project, name) / "extract-job.log").is_file()
    assert "Extracted 2 of 2 recordings." in result.stderr
    assert set(job["state"] for job in fake_slurm.jobs().values()) == {"COMPLETED"}

    from moseq2_extract import project as extraction

    assert [p.plan for p in extraction.plan(project)] == ["done", "done"]


def test_a_job_has_not_ended_while_the_queue_still_lists_it(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    _extract(project)
    # each job has written how it ended, and its process is still exiting
    for job in ("1001", "1002"):
        fake_slurm.set(job, state="RUNNING")
    _progress(project, TWO[0], job="1001", state="finished", done=5, total=5)
    _progress(project, TWO[1], job="1002", state="failed", done=1, total=5, message="The recording has no "
              "timestamps.", fix="put depth_ts.txt beside it.")

    runs = extraction.cluster_runs(project)

    assert {key: (run.state, run.done, run.total) for key, run in runs.items()} == {
        KEYS[0]: ("running", 5, 5), KEYS[1]: ("running", 1, 5)}
    assert [p.plan for p in extraction.plan(project)] == ["in progress", "in progress"]

    # `moseq2 extract --wait` follows them until the queue lets them go
    waits = []

    def the_jobs_leave_the_queue(seconds):
        waits.append(seconds)
        fake_slurm.set("1001", state="COMPLETED")
        fake_slurm.set("1002", state="FAILED", exit_code="1:0")

    monkeypatch.setattr(extraction, "time", SimpleNamespace(sleep=the_jobs_leave_the_queue))
    run = extraction.follow(project, list(KEYS), reporter=CollectingReporter())

    assert waits == [3.0], "it returned while the queue still listed the jobs"
    assert run.extracted == [KEYS[0]]
    assert run.failed[KEYS[1]].message == "The recording has no timestamps."
    assert fake_slurm.calls("sacct") == [], "a job's progress file says how it ended; sacct is not asked"


# ------------------------------------------------------------------------------- failures


def test_out_of_memory_becomes_the_problem_with_a_bigger_memory_fix(tmp_path, raw_sessions, fake_slurm,
                                                                   monkeypatch):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    widget = _open(project, monkeypatch)
    widget.start()
    widget.wait(120)

    fake_slurm.set("1001", state="OUT_OF_MEMORY", exit_code="0:125")
    run = extraction.cluster_runs(project)[KEYS[0]]

    assert run.state == "failed"
    assert run.problem.message == "The job ran out of its 16 GB of memory."
    assert run.problem.fix == "raise Memory per job to 24 GB and press Extract again."
    assert run.problem.command_line_fix == "run `moseq2 extract --memory 24GB`."

    widget.poll()
    item = widget.run["items"][KEYS[0]]
    assert item["state"] == "failed"
    assert (item["problem"]["title"], item["problem"]["fix"]) == (
        "The job ran out of its 16 GB of memory.", "raise Memory per job to 24 GB and press Extract again.")


def test_out_of_time_suggests_twice_the_time(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.fail("TIMEOUT", TWO[0])
    project = _project(tmp_path, raw_sessions, TWO[:1])
    _extract(project)
    fake_slurm.wait_for(lambda jobs: jobs["1001"]["state"] == "TIMEOUT")

    run = extraction.cluster_runs(project)[KEYS[0]]

    assert run.state == "failed"
    assert run.problem.message == "The job ran out of its 1 hour."
    assert run.problem.fix == "raise Time per job to 2 hours and press Extract again."
    assert run.problem.command_line_fix == "run `moseq2 extract --wall-time 2:00:00`."


def test_a_job_that_stops_on_a_problem_shows_the_problem_it_found(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    _extract(project)
    fake_slurm.set("1001", state="FAILED", exit_code="1:0")
    _progress(project, TWO[0], job="1001", state="failed", message="The recording has no timestamps.",
              fix="put depth_ts.txt beside it.", command_line_fix="put depth_ts.txt beside it, then run it again.",
              help_page="Timestamps")
    fake_slurm.set("1002", state="NODE_FAIL", reason="NodeDown")

    runs = extraction.cluster_runs(project)

    problem = runs[KEYS[0]].problem
    assert (problem.message, problem.fix, problem.command_line_fix, problem.help_page) == (
        "The recording has no timestamps.", "put depth_ts.txt beside it.",
        "put depth_ts.txt beside it, then run it again.", "Timestamps")
    assert runs[KEYS[1]].problem.message == "The job stopped with SLURM state NODE_FAIL (NodeDown)."
    assert runs[KEYS[1]].problem.fix == LOG_FIX.format(log=_folder(project, TWO[1]) / "extract-job.log")


def test_a_finished_job_is_judged_from_its_progress_file_when_sacct_is_missing(tmp_path, raw_sessions,
                                                                              fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    fake_slurm.no_accounting()
    project = _project(tmp_path, raw_sessions)
    _extract(project)
    fake_slurm.set("1001", state="COMPLETED")
    _progress(project, TWO[0], job="1001", state="finished", done=3, total=3)

    runs = extraction.cluster_runs(project)

    assert (runs[KEYS[0]].state, runs[KEYS[0]].done, runs[KEYS[0]].total) == ("done", 3, 3)
    assert runs[KEYS[1]].state == "queued"

    # and where sacct is not installed at all
    (fake_slurm.bin / "sacct").unlink()
    assert extraction.cluster_runs(project)[KEYS[0]].state == "done"


def test_a_job_gone_from_the_queue_with_a_stalled_progress_file_is_failed(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    fake_slurm.no_accounting()
    project = _project(tmp_path, raw_sessions)
    _extract(project)
    for job in ("1001", "1002"):
        fake_slurm.set(job, state="COMPLETED")
    _progress(project, TWO[0], job="1001", done=2, total=5, seconds_ago=extraction.STALLED_AFTER + 60)
    _progress(project, TWO[1], job="1002", done=2, total=5, seconds_ago=10)

    runs = extraction.cluster_runs(project)

    assert runs[KEYS[0]].state == "failed"
    assert runs[KEYS[0]].problem.message == ("The job left the queue without finishing, and the cluster keeps no "
                                             "record of why.")
    assert runs[KEYS[0]].problem.fix == LOG_FIX.format(log=_folder(project, TWO[0]) / "extract-job.log")
    assert runs[KEYS[1]].state == "running", "a progress file written moments ago is a job still writing"


def test_progress_reader_never_moves_a_bar_backwards_or_fails_on_a_half_written_file(tmp_path, raw_sessions,
                                                                                    fake_slurm):
    from moseq2_common.report import read_progress
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1])
    _extract(project)
    fake_slurm.set("1001", state="RUNNING")
    path = _progress(project, TWO[0], job="1001", done=5, total=10, seconds_ago=0)
    runs = extraction.cluster_runs(project)
    assert (runs[KEYS[0]].state, runs[KEYS[0]].done) == ("running", 5)

    _progress(project, TWO[0], job="1001", done=3, total=10, seconds_ago=30)  # an older copy, from a cache
    runs = extraction.cluster_runs(project, previous=runs)
    assert (runs[KEYS[0]].state, runs[KEYS[0]].done, runs[KEYS[0]].total) == ("running", 5, 10)

    path.write_text("")
    assert read_progress(path) is None
    runs = extraction.cluster_runs(project, previous=runs)
    assert (runs[KEYS[0]].state, runs[KEYS[0]].done) == ("running", 5)

    path.write_text('{"state": "running", "do')
    assert read_progress(path) is None
    runs = extraction.cluster_runs(project, previous=runs)
    assert (runs[KEYS[0]].state, runs[KEYS[0]].done) == ("running", 5)

    path.unlink()
    assert read_progress(path) is None
    runs = extraction.cluster_runs(project, previous=runs)
    assert (runs[KEYS[0]].state, runs[KEYS[0]].done) == ("running", 5)


# ------------------------------------------------------------------------------- stopping and coming back


def test_stop_cancels_the_recorded_jobs(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    widget = _open(project, monkeypatch)
    widget.start()
    widget.wait(120)
    fake_slurm.set("1001", state="RUNNING")

    widget.stop()

    assert fake_slurm.calls("scancel") == [["1001", "1002"]]
    assert {job["state"] for job in fake_slurm.jobs().values()} == {"CANCELLED"}
    assert widget.run["state"] == "stopped"
    assert {item["state"] for item in widget.run["items"].values()} == {"cancelled"}
    assert widget.problem["title"].startswith("Cancelled 2 cluster jobs at ")
    assert widget.problem["fix"] == "press Extract to submit the recordings that hadn't finished."
    for name in TWO:
        assert _submitted(project, name)["cancelled"]

    # a cancelled recording is extracted again by the next run; `moseq2 extract --stop` cancels from a terminal
    assert _run(["extract"], project.folder).exit_code == 0
    result = _run(["extract", "--stop"], project.folder)
    assert result.exit_code == 0, result.output
    assert "Cancelled 2 cluster jobs (1003 and 1004)." in result.stderr
    assert fake_slurm.calls("scancel")[-1] == ["1003", "1004"]


def test_a_cluster_run_found_ended_says_when_its_last_job_ended():
    """The time a cluster run finished is its latest job's, compared as times: 10:01 am is later than 9:59 am,
    though it sorts first as text. A run that ended on another day gives the date."""
    from moseq2_app.notebook.extract import _last

    today = datetime.now().replace(second=0, microsecond=0)
    ends = [today.replace(hour=10, minute=1), today.replace(hour=9, minute=59)]
    yesterday = (today - timedelta(days=1)).replace(hour=23, minute=0)

    assert _last([ends[1].astimezone().isoformat(), ends[0].astimezone().isoformat(), None, "not a time"]) == \
        "10:01 am"
    assert _last([yesterday.astimezone().isoformat()]) == f"{yesterday:%Y-%m-%d} at 11:00 pm"
    assert _last([None]) == ""


def test_reopening_picks_the_jobs_up_again(tmp_path, raw_sessions, fake_slurm, monkeypatch):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    first = _open(project, monkeypatch)
    first.start()
    first.wait(120)
    fake_slurm.set("1001", state="RUNNING")
    _progress(project, TWO[0], job="1001", done=3, total=5)
    first.poll()

    reopened = _open(project, monkeypatch)

    assert (reopened.run["state"], reopened.run["where"]) == ("running", "the cluster")
    assert _states(reopened) == _states(first) == {KEYS[0]: ("running", 3, 5), KEYS[1]: ("queued", 0, None)}

    # once every job has ended, one that failed still shows, with why
    fake_slurm.set("1001", state="OUT_OF_MEMORY", exit_code="0:125")
    fake_slurm.set("1002", state="COMPLETED")
    _progress(project, TWO[1], job="1002", state="finished", done=4, total=4)
    later = _open(project, monkeypatch)

    assert (later.run["state"], later.run["where"]) == ("finished", "the cluster")
    assert later.run["finished_at"]
    assert _states(later) == {KEYS[0]: ("failed", 3, 5), KEYS[1]: ("done", 4, 4)}
    assert later.run["items"][KEYS[0]]["problem"]["title"] == "The job ran out of its 16 GB of memory."


def test_a_rerun_while_jobs_are_queued_submits_nothing_for_them(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions)
    _extract(project)
    fake_slurm.set("1002", state="FAILED", exit_code="1:0")
    shutil.copytree(Path(raw_sessions) / "amphetamine_example_0", Path(project.folder) / "amphetamine_example_0")
    new = "amphetamine_example_0/depth.avi"
    cache_probe(project, new)

    planned = {p.key: p.plan for p in extraction.plan(project)}
    assert planned == {new: "new", KEYS[0]: "in progress", KEYS[1]: "new"}

    run = _extract(project)

    assert sorted(run.jobs) == sorted([new, KEYS[1]])
    assert len(fake_slurm.calls("sbatch")) == 4
    assert str(_submitted(project, TWO[0])["job_id"]) == "1001"
    assert str(_submitted(project, TWO[1])["job_id"]) in ("1003", "1004")


def test_a_failed_recording_is_resubmitted_by_a_plain_rerun(tmp_path, raw_sessions, fake_slurm):
    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1])
    assert _run(["extract"], project.folder).exit_code == 0
    fake_slurm.set("1001", state="OUT_OF_MEMORY", exit_code="0:125")
    _progress(project, TWO[0], job="1001", done=1, total=3, seconds_ago=5)

    result = _run(["extract"], project.folder)

    assert result.exit_code == 0, result.output
    assert str(_submitted(project, TWO[0])["job_id"]) == "1002"
    assert not (_folder(project, TWO[0]) / "extract-progress.json").exists(), "the old job's progress is cleared"
    assert "Submitted 1 job (1002)." in result.stderr


def test_recordings_not_measured_yet_are_measured_by_jobs_the_extraction_jobs_wait_for(tmp_path, raw_sessions,
                                                                                       fake_slurm, monkeypatch):
    """Nothing is measured in the process that submits: each recording not measured yet gets a measuring job, and
    every extraction job starts once they have all ended, deciding the project's crop then."""
    from moseq2_extract import project as extraction
    from moseq2_extract.depth import run as depth_run

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, probes=False)
    monkeypatch.setattr(depth_run, "measure", lambda *a, **k: pytest.fail("the submitting process measured"))

    run = _extract(project)

    calls = fake_slurm.calls("sbatch")
    assert len(calls) == 4
    measuring, extracting = calls[:2], calls[2:]
    ids = sorted(fake_slurm.jobs())[:2]
    for args, name in zip(measuring, TWO):
        assert args[args.index("-o") + 1] == str(_folder(project, name) / extraction.MEASURE_JOB_LOG)
        assert not any(word.startswith("--dependency") for word in args)
    for args in extracting:
        assert f"--dependency=afterany:{ids[0]}:{ids[1]}" in args
    assert sorted(run.jobs) == list(KEYS)
    for name in TWO:
        job = read_yaml(str(_folder(project, name) / "extract-job.yaml"))["job"]
        assert "pixel_size_mm" not in job
        assert read_yaml(str(_folder(project, name) / "measure-job.yaml"))["job"]["measure"] is True


def test_a_measuring_job_keeps_the_probe_and_stage1(tmp_path, raw_sessions, fake_slurm):
    from moseq2_extract import project as extraction

    fake_slurm.hold()
    project = _project(tmp_path, raw_sessions, TWO[:1], probes=False)
    _extract(project)
    recording = Path(project.folder) / KEYS[0]
    assert extraction.cached_probe(project, recording) is None

    extraction.run_job(_folder(project, TWO[0]) / "measure-job.yaml", reporter=CollectingReporter())

    assert extraction.cached_probe(project, recording) is not None
    assert extraction.cached_stage1(project, recording) is not None
