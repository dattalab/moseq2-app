"""A crowd-movie folder holds the movies and nothing describing them.

What the movies were rendered from (the model's fingerprint, the settings and
the recordings) is in the folder's record, ``crowd_movies.yaml`` beside the
folder, which is the one description of it and what the analysis reads to tell
whether they are up to date.
"""

from __future__ import annotations

from analysis_projects import analysis_files


def test_a_crowd_movie_render_leaves_no_info_file(analysis_project_1_6, tmp_path):
    from moseq2_viz.options import CrowdMovieOptions
    from moseq2_viz.steps import make_crowd_movies

    model, extractions, scores, groups = analysis_files(analysis_project_1_6)
    output = tmp_path / "crowd_movies"
    make_crowd_movies(model, extractions, scores, output,
                      CrowdMovieOptions(specific_syllable=0, max_examples=3, processes=1), groups=groups)

    assert list(output.glob("*.mp4")), sorted(p.name for p in output.iterdir())
    assert not (output / "info.yaml").exists()
    assert (tmp_path / "crowd_movies.yaml").is_file()
