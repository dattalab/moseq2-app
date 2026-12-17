"""The sbatch line, in one place, what a step's cluster job asks for, and how a job ends on SIGTERM.

``sbatch_command`` writes the line ``moseq2 extract`` and ``moseq2 fit-model``
run, the job's command quoted as ``--wrap``'s one argument. Where each step
runs, on a cluster included, is its ``computing`` block; on a cluster
``moseq2 extract`` always says each job it submits. Inside
``terminate_as_interrupt`` SIGTERM ends the block as Ctrl-C does, and outside
it, or off the main thread, SIGTERM is handled as before. A SIGTERM whose
interrupt is lost (``lost_sigterm``) still ends the block at its next
checkpoint, and an output being written then is not put in place.
"""

from __future__ import annotations

import os
import signal
import threading

import pytest
from click.testing import CliRunner

from lost_sigterm import lose_a_sigterm
from moseq2_common.records import atomic_output
from moseq2_common.report import checkpoint
from moseq2_common.slurm import sbatch_command, terminate_as_interrupt, terminated
from moseq2_common.yaml import read_yaml, write_yaml
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

#: Why the tests that send this process SIGTERM don't run on Windows, where ``os.kill`` ends a process outright.
NO_SIGTERM = "on Windows, os.kill ends the process instead of sending it a signal"


def test_sbatch_command_matches_batch_extracts_line():
    assert sbatch_command("moseq2-extract extract --config-file c.yaml d.dat; ", ncpus=1,
                          memory="5GB", partition="short", wall_time="3:00:00", prefix="") == (
        "sbatch -c 1 --mem=5GB -p short -t 3:00:00 "
        "--wrap 'moseq2-extract extract --config-file c.yaml d.dat; '"
    )


def test_sigterm_inside_the_block_ends_it_as_ctrl_c_and_the_handler_comes_back():
    before = signal.getsignal(signal.SIGTERM)
    cleaned = []
    with pytest.raises(KeyboardInterrupt):
        with terminate_as_interrupt():
            try:
                os.kill(os.getpid(), signal.SIGTERM)  # Python runs the handler before the next line
                cleaned.append(False)
            finally:
                cleaned.append(True)
    assert cleaned == [True]
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.skipif(os.name == "nt", reason=NO_SIGTERM)
def test_a_sigterm_whose_interrupt_is_lost_ends_the_block_at_the_next_checkpoint():
    """The interrupt is dropped where it was raised (inside a garbage-collector callback), the block goes on, and
    its next checkpoint raises it again; once the block has ended, nothing is left of it."""
    went_on = []
    with pytest.raises(KeyboardInterrupt):
        with terminate_as_interrupt():
            assert lose_a_sigterm() == [KeyboardInterrupt]
            went_on.append(terminated())
            checkpoint()
            went_on.append("past the checkpoint")
    assert went_on == [True]
    assert not terminated()
    checkpoint()


@pytest.mark.skipif(os.name == "nt", reason=NO_SIGTERM)
def test_an_output_written_after_a_lost_sigterm_is_not_put_in_place(tmp_path):
    output = tmp_path / "model.p"
    output.write_bytes(b"the model from before")
    with pytest.raises(KeyboardInterrupt):
        with terminate_as_interrupt():
            with atomic_output(output) as temporary:
                assert lose_a_sigterm() == [KeyboardInterrupt]
                temporary.write_bytes(b"the new model")
    assert output.read_bytes() == b"the model from before"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.p"]


def test_off_the_main_thread_the_block_changes_nothing():
    before = signal.getsignal(signal.SIGTERM)
    seen = []

    def inside():
        with terminate_as_interrupt():
            seen.append(signal.getsignal(signal.SIGTERM))

    thread = threading.Thread(target=inside)
    thread.start()
    thread.join()
    assert seen == [before]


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
    from extract_projects import cache_probe
    from moseq2_app.cli import cli
    from moseq2_common.project import Project

    fake_slurm.hold()
    (tmp_path / "session_1").mkdir()
    (tmp_path / "session_1" / "depth.avi").write_bytes(b"\0")  # a placeholder: nothing is extracted on a cluster
    config = tmp_path / "config.yaml"
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["setup"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    # the placeholder can't be measured, so a mouse's measurements stand in for it, as a submit needs them
    cache_probe(Project.at(tmp_path), "session_1/depth.avi")
    data = read_yaml(str(config))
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
