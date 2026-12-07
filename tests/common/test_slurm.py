"""The sbatch line, in one place, and what a step's cluster job asks for.

``sbatch_command`` writes the line ``moseq2 extract`` and ``moseq2 fit-model``
run, the job's command quoted as ``--wrap``'s one argument, with
``--gres=gpu:N`` when the job asks for GPUs. Where each step runs, on a cluster
included, is its ``computing`` block; on a cluster ``moseq2 extract`` always
says each job it submits.
"""

from __future__ import annotations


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


def test_sbatch_command_asks_for_the_gpus_a_fit_asks_for():
    assert sbatch_command("python -m moseq2_app run-job models/fit-job.yaml; ", ncpus=8, memory="16GB",
                          partition="gpu", wall_time="2:00:00", prefix="module load x; ", gpus=1) == (
        "sbatch -c 8 --mem=16GB -p gpu -t 2:00:00 --gres=gpu:1 "
        "--wrap 'module load x; python -m moseq2_app run-job models/fit-job.yaml; '"
    )


def test_fit_jobs_request_16gb_and_auto_time_by_default(tmp_path, monkeypatch):
    """A fit's job asks for what an extraction job asks for, 16GB and a time set from its work, and no GPU.

    ``auto`` gives a fit's job three times what its frames take for its rounds,
    at least an hour (``moseq2_model.options.wall_time_hours``). The model
    section holds none of it: ``moseq2 setup`` writes it into the
    ``computing.fit-model`` block.
    """
    from moseq2_app.cli import cli
    from moseq2_extract.options import ExtractComputing
    from moseq2_model.options import FitComputing, wall_time_hours

    assert (FitComputing().memory, FitComputing().wall_time, FitComputing().gpus) == ("16GB", "auto", 0)
    assert (ExtractComputing().memory, ExtractComputing().wall_time) == ("16GB", "auto")
    # the walkthrough's 719,372 frames take 22 s a round: 300 rounds are 1.8 hours, three times that 5.5
    assert (wall_time_hours(719_372, 300), wall_time_hours(600, 3)) == (6, 1)

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.yaml"
    result = CliRunner().invoke(cli, ["setup"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    written = read_yaml(str(config))
    computing = written["computing"]["fit-model"]
    assert (computing["memory"], computing["wall_time"], computing["gpus"]) == ("16GB", "auto", 0)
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
