"""The defaults of ``moseq2_viz.options.CrowdMovieOptions``, the file layer's crowd movies.

The defaults: examples of at least 4 frames, 20 examples, 10 frames of padding, a colour
range of 10 to 120 mm, and as many workers as there are CPUs available to the process
(its CPU affinity where the operating system reports one, as on Linux and inside a SLURM
allocation smaller than the node; the machine's count on macOS and Windows, which do not).
"""

from __future__ import annotations

import os

import pytest

#: The defaults.
DEFAULTS = {"min_dur": 4, "max_examples": 20, "pad": 10, "min_height": 10, "max_height": 120}


def _cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def test_crowd_movies_render_with_the_defaults():
    from moseq2_viz.options import CrowdMovieOptions

    reference = CrowdMovieOptions().as_dict()
    assert {k: reference[k] for k in DEFAULTS} == DEFAULTS
    assert reference["processes"] == _cpus()


@pytest.mark.parametrize("affinity", [True, False], ids=["affinity", "no-affinity"])
def test_crowd_movie_workers_follow_the_cpus_available_to_the_process(affinity, monkeypatch):
    """Inside a 3-CPU allocation of a 64-CPU machine, 3 workers; where the OS reports no
    affinity (macOS, Windows), the machine's count. A number given is used as given."""
    from moseq2_viz.options import CrowdMovieOptions

    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    if affinity:
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 5, 9}, raising=False)
        expected = 3
    else:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
        expected = 64

    assert CrowdMovieOptions().processes == expected
    assert CrowdMovieOptions(processes=2).processes == 2
