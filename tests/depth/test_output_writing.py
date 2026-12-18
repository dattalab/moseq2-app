"""How extraction writes its outputs (``moseq2_extract.depth.output``): ``results.mp4`` is encoded at x264's
``MOVIE_PRESET`` and still plays in a browser, and ``results.h5``'s datasets are gzip at level 1."""

from __future__ import annotations

import h5py
import numpy as np

from moseq2_extract.depth import output


def test_the_movie_is_encoded_at_the_movie_preset_and_plays_in_a_browser(tmp_path):
    import av

    background = np.full((60, 70), 600.0, np.float32)
    usable = np.ones((60, 70), bool)
    movie = output.Movie(tmp_path / "results.mp4", (5, 5, 55, 65), background, usable, 30.0)
    rng = np.random.default_rng(0)
    for _ in range(12):
        movie.write(rng.integers(520, 600, (60, 70)).astype(np.uint16), 0.0)
    movie.close()

    data = (tmp_path / "results.mp4").read_bytes()
    # x264 writes the settings it encoded with into the stream; veryfast is one reference frame and subme 2
    settings = data[data.index(b"options: "):].split(b"\x00")[0].decode()
    assert output.MOVIE_PRESET == "veryfast"
    assert " ref=1 " in settings and " subme=2 " in settings, settings
    assert data.index(b"moov") < data.index(b"mdat")
    with av.open(str(tmp_path / "results.mp4")) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264" and stream.codec_context.pix_fmt == "yuv420p"
        assert sum(1 for _ in container.decode(stream)) == 12


def test_results_h5_is_gzip_at_level_1(tmp_path):
    n, size = 5, 8
    results = output.ResultsFile(tmp_path / "results.h5", n, size)
    results.write_frames(0, np.ones((n, size, size), np.uint8), np.ones((n, size, size), bool))
    results.write_trajectory({name: np.zeros(n) for name in output.SCALAR_DESCRIPTIONS}, np.arange(n) * 33.0)
    results.close()
    with h5py.File(tmp_path / "results.h5", "r") as f:
        for name in ("frames", "frames_mask", "timestamps", "metadata/extraction/flips", "scalars/angle"):
            assert (f[name].compression, f[name].compression_opts) == ("gzip", 1), name
