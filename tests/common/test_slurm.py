"""The sbatch line, in one place, and what a step's cluster job asks for.

``sbatch_command`` writes the line ``moseq2 extract`` and ``moseq2 fit-model``
run, the job's command quoted as ``--wrap``'s one argument. Where each step
runs, on a cluster included, is its ``computing`` block; on a cluster
``moseq2 extract`` always says each job it submits. A job on the tests' stand-in
cluster has the CPUs and memory it asked for in its environment, as on SLURM,
whatever the shell running the tests holds.
"""

from __future__ import annotations

import subprocess

from click.testing import CliRunner

from moseq2_common.slurm import sbatch_command
from moseq2_common.yaml import read_yaml, write_yaml
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture


def test_sbatch_command_matches_batch_extracts_line():
    assert sbatch_command("moseq2-extract extract --config-file c.yaml d.dat; ", ncpus=1,
                          memory="5GB", partition="short", wall_time="3:00:00", prefix="") == (
        "sbatch -c 1 --mem=5GB -p short -t 3:00:00 "
        "--wrap 'moseq2-extract extract --config-file c.yaml d.dat; '"
    )


def test_a_job_has_the_allocation_it_asked_for_not_the_shells(tmp_path, monkeypatch, fake_slurm):
    """Inside a job, the step sizes its work from ``SLURM_CPUS_ON_NODE`` and ``SLURM_MEM_PER_NODE`` (the PCA steps'
    local dask cluster), so the stand-in sets them from ``-c`` and ``--mem`` as SLURM does, and the shell's own, set
    in an interactive SLURM session and unset on GitHub's runners, never reach the job."""
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "99")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "7")
    log = tmp_path / "job.log"
    command = 'echo "$SLURM_JOB_ID $SLURM_CPUS_ON_NODE $SLURM_MEM_PER_NODE ${SLURM_MEM_PER_CPU:-unset}"'

    submitted = subprocess.run(["sbatch", "--parsable", "-c", "3", "--mem=5GB", "-o", str(log), "--wrap", command],
                               capture_output=True, text=True, check=True)
    job_id = submitted.stdout.strip()
    fake_slurm.wait_for(lambda jobs: jobs[job_id]["state"] == "COMPLETED")

    assert log.read_text().split() == [job_id, "3", "5120", "unset"]


def test_fit_jobs_request_16gb_and_auto_time_by_default(tmp_path, monkeypatch):
    """A fit's job asks for what an extraction job asks for, 16GB and a time set from its work.

    ``auto`` gives a fit's job three times what its frames take for its rounds,
    at least an hour (``moseq2_model.options.wall_time_hours``). The model
    section holds none of it: ``moseq2 setup`` writes it into the
    ``computing.fit-model`` block.
    """
    from moseq2_app.cli import cli
    from moseq2_extract.options import ExtractComputing
    from moseq2_model.options import FitComputing, wall_time_hours

    assert (FitComputing().memory, FitComputing().wall_time) == ("16GB", "auto")
    assert "gpus" not in FitComputing().as_dict()
    assert (ExtractComputing().memory, ExtractComputing().wall_time) == ("16GB", "auto")
    # the walkthrough's 719,372 frames take 22 s a round: 300 rounds are 1.8 hours, three times that 5.5
    assert (wall_time_hours(719_372, 300), wall_time_hours(600, 3)) == (6, 1)

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.yaml"
    result = CliRunner().invoke(cli, ["setup"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    written = read_yaml(str(config))
    computing = written["computing"]["fit-model"]
    assert (computing["memory"], computing["wall_time"]) == ("16GB", "auto") and "gpus" not in computing
    assert "memory" not in written["model"] and "wall_time" not in written["model"]


def test_moseq2_extract_always_says_each_job_it_submits(tmp_path, monkeypatch, fake_slurm):
    """On a cluster, ``moseq2 extract`` says each job it submits, and has no switch to stop it."""
    from moseq2_app.cli import cli

    fake_slurm.hold()
    (tmp_path / "session_1").mkdir()
    (tmp_path / "session_1" / "depth.avi").write_bytes(b"\0")  # a placeholder: nothing is extracted on a cluster
    (tmp_path / "flip.npz").write_bytes(b"\0")  # a placeholder head/tail classifier, so nothing is downloaded
    config = tmp_path / "config.yaml"
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["setup"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    data = read_yaml(str(config))
    data["extract"]["flip_classifier"] = str(tmp_path / "flip.npz")
    # a time per job given, since `auto` reads the placeholder recording's length
    data["computing"]["extract"].update(cluster_type="slurm", wall_time="3:00:00")
    write_yaml(data, str(config))

    result = CliRunner().invoke(cli, ["extract"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert "session_1/depth.avi: submitted as job 1001." in result.stderr, result.stderr
    assert len(fake_slurm.calls("sbatch")) == 1
    for switch in ("--get-cmd", "--no-get-cmd"):
        refused = CliRunner().invoke(cli, ["extract", switch])
        assert refused.exit_code == 2 and f"No such option '{switch}'" in refused.output, refused.output
