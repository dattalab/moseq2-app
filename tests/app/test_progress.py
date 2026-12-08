"""Listing a project's recordings and extraction movies for the arena tool and the flip notebook's preview.

``moseq2_app.roi.sessions`` lists both: ``get_sessions`` the recordings the
arena tool shows, ``extraction_movies`` the movies the preview offers.
"""

from __future__ import annotations

from moseq2_app.roi.sessions import extraction_movies, get_sessions


def test_a_project_under_a_flipped_directory_lists_its_sessions(tmp_path):
    """Only the movies flip correction writes, ``*_flipped.mp4``, are told apart as flipped.

    The preview lists a project's extraction movies with ``extraction_movies``.
    A project kept under a directory with "flipped" in its name still has two
    extractions and two flipped movies.
    """
    project = tmp_path / "flipped_mice" / "project"
    for session in ("s0", "s1"):
        proc = project / "aggregate_results" / session
        proc.mkdir(parents=True)
        (project / session).mkdir()
        (project / session / "depth.dat").write_bytes(b"")
        (project / session / "metadata.json").write_text("{}")
        (proc / "results.mp4").write_bytes(b"")
        (proc / "results_flipped.mp4").write_bytes(b"")

    extracted = extraction_movies(str(project))
    flipped = extraction_movies(str(project), flipped=True)

    assert extracted == {s: str(project / "aggregate_results" / s / "results.mp4") for s in ("s0", "s1")}
    assert flipped == {s: str(project / "aggregate_results" / s / "results_flipped.mp4") for s in ("s0", "s1")}


def test_a_project_under_a_depth_directory_lists_only_its_depth_recordings(tmp_path):
    """A session folder holds one recording, and one with "depth" in its name is taken first.

    A session can hold other movies beside its depth recording, such as
    ``ir.avi`` and ``rgb.avi``. A project kept under a directory with "depth"
    in its name still lists one recording per session in the arena tool.
    """
    project = tmp_path / "depth_study" / "project"
    for session in ("s0", "s1"):
        (project / session).mkdir(parents=True)
        (project / session / "depth.avi").write_bytes(b"")
        (project / session / "ir.avi").write_bytes(b"")
        (project / session / "rgb.avi").write_bytes(b"")

    assert get_sessions(str(project), skip_extracted=False) == [str(project / s / "depth.avi") for s in ("s0", "s1")]


def test_the_arena_tool_takes_the_depth_recording_not_the_nidaq_stream(tmp_path):
    """With its NI-DAQ stream on, the Kinect v2 app writes ``nidaq.dat`` beside
    ``depth.dat``. The arena tool keeps one file per session folder, so a
    second ``.dat`` would replace the recording."""
    for session in ("s0", "s1"):
        (tmp_path / session).mkdir()
        (tmp_path / session / "depth.dat").write_bytes(b"")
        (tmp_path / session / "nidaq.dat").write_bytes(b"")
        (tmp_path / session / "metadata.json").write_text("{}")

    assert get_sessions(str(tmp_path), skip_extracted=False) == [
        str(tmp_path / s / "depth.dat") for s in ("s0", "s1")
    ]
