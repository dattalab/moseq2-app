"""The Extract step: extract every recording in the project.

    from moseq2_app.notebook import extract
    extract()

The heaviest step, and the one every later step is built on. The notebook's
cell opens the Extract GUI; pressing its button runs
``moseq2_extract.project.extract``, which ``moseq2 extract`` runs too. It walks
the project for depth recordings of the types ``config.yaml``'s ``extensions``
names, plans each one (new, to redo, or up to date), lists every planned
recording as a session in ``moseq2-project.yaml``, and extracts what the plan
says on this computer or, with ``computing.extract.cluster_type`` set to
``slurm``, submits one job per recording. What it leaves behind is a folder for each recording in
``aggregate_results/``, named from the recording's path in the project, holding
the cropped frames, the scalars computed from them, a movie of the recording
with the animal found, a quality-check contact sheet and a record of the
settings used. Nothing is written beside the recordings. Before it extracts,
the step measures each recording's animal once (its startup probe, cached in
``.moseq2/probes``) and cuts every recording's frames at the project's crop,
the coarsest pixel any of them needs.

The tests split along that seam. The ones that only need to know which
recordings were chosen run against a directory of empty files with a stand-in
for the extraction of one recording, which costs nothing. The ones that need
real output use the chain's own extraction, which runs once for the whole
suite.

A recording that fails is recorded in the run's ``failed`` and the rest are
extracted, so the step finishes without raising; a test reads the run and the
files on disk.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from extract_projects import cache_probe
from video import index_is_at_the_front, probe

from moseq2_common.project import Project
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml, write_config

from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

#: The four recordings' folders.
RECORDINGS = [
    "amphetamine_example_0",
    "amphetamine_example_1",
    "saline_example_0",
    "saline_example_1",
]

#: The four sessions, keyed by recording.
SESSIONS = [f"{name}/depth.avi" for name in RECORDINGS]

#: An ``extensions`` setting that leaves out ``.mkv``.
EXTENSIONS = [".avi", ".dat", ".tar.gz"]

#: What extraction writes into every recording's session folder.
OUTPUTS = (
    "results.h5",
    "results.mp4",
    "results_qc.png",
)

#: The measurements that read zero rather than NaN when no mouse was found: an
#: area or a height of nothing is a legitimate zero.
ZERO_WHEN_EMPTY = ("area_mm", "area_px", "height_ave_mm")

#: The measurements taken between frames, so one frame without a mouse costs
#: the frame after it as well.
VELOCITIES = (
    "velocity_2d_mm",
    "velocity_2d_px",
    "velocity_3d_mm",
    "velocity_3d_px",
    "velocity_theta",
)

#: Every per-frame measurement the rest of the pipeline reads.
SCALARS = (
    "angle",
    "area_mm",
    "area_px",
    "centroid_x_mm",
    "centroid_x_px",
    "centroid_y_mm",
    "centroid_y_px",
    "height_ave_mm",
    "length_mm",
    "length_px",
    "velocity_2d_mm",
    "velocity_2d_px",
    "velocity_3d_mm",
    "velocity_3d_px",
    "velocity_theta",
    "width_mm",
    "width_px",
)


def proc(project, recording):
    """The session folder extraction writes one recording's outputs into."""
    return Path(project) / "aggregate_results" / recording


def set_settings(root, section, **values):
    """Set ``values`` in ``root``'s config.yaml: in ``section``, or, for ``computing``, its ``extract`` block."""
    config_file = Path(root) / "config.yaml"
    data = read_yaml(str(config_file))
    block = data["computing"]["extract"] if section == "computing" else data[section]
    block.update(values)
    write_config(data, str(config_file))


def build_fake_project(root, recordings=RECORDINGS, extension=".avi"):
    """A project of empty depth files, for testing which recordings get chosen.

    The step finds recordings with ``find_recordings``, which decides from
    filenames alone and never opens anything. The config is the one
    ``generate_config`` writes. An empty file has no animal to measure, so each
    has a mouse's startup probe cached (``cache_probe``), and the step measures
    none of them.
    """
    from moseq2_extract.project import generate_config

    root = Path(root)
    for name in recordings:
        session = root / name
        session.mkdir(parents=True)
        (session / f"depth{extension}").touch()
        (session / "metadata.json").write_text("{}")
        cache_probe(Project.at(root), f"{name}/depth{extension}")
    generate_config(str(root / "config.yaml"), overwrite=True)
    return root


def run_extraction(root, **kwargs):
    """The Extract step's run in the project at ``root``."""
    from moseq2_extract.project import extract

    return extract(Project.at(root), **kwargs)


@pytest.fixture
def chosen(monkeypatch):
    """Record the recordings the step extracts, and extract none.

    Returns the list, which fills in as the run extracts each recording.
    """
    recorded = []

    def record(project, input_file, opts, **kwargs):
        recorded.append(input_file)

    monkeypatch.setattr("moseq2_extract.project.extract_recording", record)
    return recorded


def test_every_recording_is_found(tmp_path, chosen):
    """1. The step's search: one depth file per recording, in sorted order."""
    root = build_fake_project(tmp_path / "project")
    run_extraction(root)

    assert chosen == sorted(str(root / name / "depth.avi") for name in RECORDINGS)


def test_only_the_named_extensions_are_searched(tmp_path, chosen):
    """2. A recording in a format ``extensions`` leaves out is left alone."""
    root = build_fake_project(tmp_path / "project", extension=".mkv")
    set_settings(root, "extract", extensions=EXTENSIONS)
    run_extraction(root)
    assert chosen == []

    set_settings(root, "extract", extensions=[".mkv"])
    run_extraction(root)
    assert len(chosen) == len(RECORDINGS)


def test_the_nidaq_stream_is_not_a_recording(tmp_path, chosen):
    """With its NI-DAQ stream on, the Kinect v2 app writes ``nidaq.dat`` beside
    ``depth.dat``; only the depth file is a recording."""
    root = build_fake_project(tmp_path / "project", extension=".dat")
    for name in RECORDINGS:
        (root / name / "nidaq.dat").touch()
    run_extraction(root)

    assert chosen == sorted(str(root / name / "depth.dat") for name in RECORDINGS)


def test_a_missing_config_is_reported_before_the_search(tmp_path, chosen):
    """3. The step's first check: ``moseq2 extract`` in a folder of recordings with no config.yaml stops,
    naming the folder, and extracts nothing."""
    from click.testing import CliRunner

    from moseq2_app.cli import cli

    root = build_fake_project(tmp_path / "project")
    (root / "config.yaml").unlink()
    before = os.getcwd()
    os.chdir(root)
    try:
        result = CliRunner().invoke(cli, ["extract"], prog_name="moseq2")
    finally:
        os.chdir(before)

    assert result.exit_code == 1, result.output
    assert f"{root} has no config.yaml" in result.stderr
    assert chosen == []


@pytest.mark.skipif(not os.path.isdir("/tmp"), reason="no /tmp on this platform")
def test_recordings_under_tmp_are_extracted(chosen):
    """4. Where a project lives is not the step's business.

    Recordings under ``/tmp``, or under any path with a ``tmp`` component
    such as ``/data/tmp/pilot``, are extracted like any others.
    """
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        root = build_fake_project(Path(tmp) / "project")
        run_extraction(root)

    assert len(chosen) == len(RECORDINGS)


@pytest.mark.parametrize(
    "named",
    [
        [RECORDINGS[0], RECORDINGS[2]],
        [RECORDINGS[0], RECORDINGS[3]],
        RECORDINGS[:2],
        RECORDINGS[2:],
    ],
)
def test_naming_recordings_extracts_only_those(tmp_path, chosen, named):
    """5. What a user does when they do not want all of them: name the recordings
    (``moseq2 extract RECORDING ...``), each by its path or its session key."""
    root = build_fake_project(tmp_path / "project")

    first, *rest = named
    run_extraction(root, recordings=[str(root / first / "depth.avi"), *(f"{name}/depth.avi" for name in rest)])

    assert chosen == [str(root / name / "depth.avi") for name in named]


def test_the_slurm_branch_submits_one_job_per_recording(tmp_path, chosen, fake_slurm):
    """6. The other half of the dispatch.

    With ``computing.extract.cluster_type`` set to ``slurm``, the step writes
    each recording's job settings file into its session folder, submits one job
    per recording running ``moseq2 run-job`` on that file, records the
    submission beside it (``extract-submitted.yaml``), and stops. The jobs go to
    the stand-ins in ``tests/fake_slurm``, which hold them in the queue.
    """
    fake_slurm.hold()
    root = build_fake_project(tmp_path / "project", extension=".dat")
    set_settings(root, "computing", cluster_type="slurm")

    run = run_extraction(root)

    calls = fake_slurm.calls("sbatch")
    assert len(calls) == len(RECORDINGS)
    assert sorted(run.jobs) == [f"{name}/depth.dat" for name in RECORDINGS]
    for key, job_file in run.jobs.items():
        assert Path(job_file).parent == proc(root, key.split("/")[0])
        submitted = read_yaml(str(Path(job_file).parent / "extract-submitted.yaml"))
        assert str(job_file) in submitted["sbatch"] and "run-job" in submitted["sbatch"]
        assert read_yaml(str(job_file))["job"]["recording"] == key
    assert chosen == [], "the local extractor ran on the slurm branch"


def test_every_recording_is_extracted(extracted):
    """7. The step's output: a full session folder for each recording, and nothing beside it."""
    for name in RECORDINGS:
        written = sorted(p.name for p in proc(extracted, name).iterdir())
        assert written == sorted(OUTPUTS), name
        assert not (Path(extracted) / name / "proc").exists(), name


def test_the_extracted_frames_are_a_cropped_movie_of_the_mouse(extracted):
    """8. The frames every later step reads.

    Cropped to the configured size, one frame per frame of the recording, and
    paired with the mask that produced them.
    """
    for name in RECORDINGS:
        with h5py.File(proc(extracted, name) / "results.h5") as f:
            assert f["frames"].shape == (600, 80, 80)
            assert f["frames"].dtype == np.uint8
            assert f["frames_mask"].shape == f["frames"].shape
            assert f["frames_mask"].dtype == bool
            assert f["timestamps"].shape == (600,)
            assert np.all(np.diff(f["timestamps"][:]) > 0), "timestamps go backwards"


def test_a_mouse_is_found_in_every_frame(extracted):
    """9. The frames hold a mouse rather than correctly shaped emptiness.

    The background is built from frames sampled across the whole recording, so
    no single pose survives it, and the mouse is found from the first frame on.
    """
    for name in RECORDINGS:
        with h5py.File(proc(extracted, name) / "results.h5") as f:
            found = (f["frames"][:] > 0).sum(axis=(1, 2))

        assert (found > 0).all(), f"{name}: no mouse in frames {np.flatnonzero(found == 0)}"
        assert found.mean() > 100, f"{name}: mouse averages {found.mean():.0f} pixels"


def test_every_scalar_is_measured(extracted):
    """10. The seventeen per-frame measurements the modeling and analysis read.

    Which frames carry a value and which do not is the next test's business.
    """
    for name in RECORDINGS:
        with h5py.File(proc(extracted, name) / "results.h5") as f:
            assert sorted(f["scalars"]) == sorted(SCALARS), name
            for scalar in SCALARS:
                values = f[f"scalars/{scalar}"]
                assert values.shape == (600,), f"{name}: {scalar}"
                assert values.dtype == np.float32, f"{name}: {scalar}"


def test_a_frame_without_a_mouse_has_no_measurements(extracted):
    """11. The scalars and the frames agree about which frames hold a mouse.

    Twelve of the measurements are NaN where nothing was found. The two
    counted in pixels read zero instead, since zero pixels is what was
    measured. The five velocities are differences between frames, so an empty
    frame takes the frame after it with it.
    """
    for name in RECORDINGS:
        with h5py.File(proc(extracted, name) / "results.h5") as f:
            empty = (f["frames"][:] > 0).sum(axis=(1, 2)) == 0
            after = np.concatenate([[False], empty[:-1]])
            for scalar in SCALARS:
                values = f[f"scalars/{scalar}"][:]
                missing = ~np.isfinite(values)
                if scalar in ZERO_WHEN_EMPTY:
                    assert not missing.any(), f"{name}: {scalar} went NaN"
                    assert (values[empty] == 0).all(), f"{name}: {scalar}"
                    continue
                expected = empty | after if scalar in VELOCITIES else empty
                np.testing.assert_array_equal(
                    missing, expected, err_msg=f"{name}: {scalar}"
                )


def test_each_recording_reports_itself_finished(extracted):
    """12. How the next run, and the project's progress report, know this is done: ``results.h5`` exists
    under its final name, with the extraction's record, and nothing is left under a temporary name."""
    for name in RECORDINGS:
        folder = proc(extracted, name)
        record = read_record(folder / "results.h5")
        assert record["step"] == "extract"
        assert record["ended"]
        assert not list(folder.glob(".*partial*"))


def test_every_recording_is_cut_at_the_project_crop_with_its_own_probe(extracted):
    """13. What the step settled before extracting, and what each extraction ran with.

    Each recording's animal is measured once and cached; its extraction runs on
    that probe, and every recording is cut at the project's crop, so the frames
    of one recording and another are at the same scale.
    """
    from moseq2_extract.depth.probe import read_probe
    from moseq2_extract.project import probe_file, project_crop

    project = Project.at(extracted)
    crop = project_crop(project)
    assert crop is not None
    for name in RECORDINGS:
        used = read_record(proc(extracted, name) / "results.h5")["options"]
        cached = read_probe(probe_file(project, Path(extracted) / name / "depth.avi"))
        assert used["probe"]["pixel_size_mm"] == pytest.approx(cached.pixel_size_mm), name
        assert (used["pixel_size_mm"], used["crop_size_px"]) == (crop.pixel_size_mm, crop.crop_size_px), name
        assert used["tethered"] is False, name


def test_the_preview_movie_is_h264(extracted):
    """14a. The movie a user opens to see whether extraction worked.

    Written as H.264 with 4:2:0 chroma, which is what a browser will decode.
    """
    for name in RECORDINGS:
        codec, pix_fmt = probe(proc(extracted, name) / "results.mp4")
        assert (codec, pix_fmt) == ("h264", "yuv420p"), name


def test_the_preview_movie_starts_without_reading_all_of_it(extracted):
    """14b. The index belongs at the front.

    With the moov atom at the end a browser has to fetch the whole file before
    it can show the first frame or seek, which is the difference between a
    preview that opens and one that appears to hang.
    """
    for name in RECORDINGS:
        assert index_is_at_the_front(proc(extracted, name) / "results.mp4"), name


def test_rerunning_the_step_extracts_nothing_again(extracted):
    """15. A second run is free: reopened, the step shows every recording up to date, and pressing its
    button extracts none of them."""
    from moseq2_app.notebook import extract

    before = {
        name: proc(extracted, name).joinpath("results.h5").stat().st_mtime_ns
        for name in RECORDINGS
    }

    cwd = os.getcwd()
    os.chdir(extracted)
    try:
        widget = extract()
        plans = {row["id"]: row["plan"] for row in widget.recordings}
        widget.start()
        run = widget.wait()
    finally:
        os.chdir(cwd)

    assert plans == {key: "done" for key in SESSIONS}
    assert run["state"] == "finished", widget.problem
    assert run["items"] == {}
    for name in RECORDINGS:
        assert (
            proc(extracted, name).joinpath("results.h5").stat().st_mtime_ns
            == before[name]
        ), f"{name} was extracted again"
