"""
Finding a project's recordings and extraction movies, for the arena tool and the flip notebook's preview.
"""

import os
from glob import glob, escape as glob_escape
from os.path import dirname, basename, join, abspath
from collections import Counter
from pathlib import PurePath
from moseq2_common.bookkeeping import load
from moseq2_common.project import Project, session_key
from moseq2_extract.recordings import (DEFAULT_MAX_DEPTH, RECORDING_EXTENSIONS, extracted_in, find_recordings,
                                       session_outputs)


def get_sessions(data_dir, skip_extracted=True, extensions=('dat', 'mkv', 'avi', 'tar.gz'),
                 max_depth=DEFAULT_MAX_DEPTH):
    """
    Find the recordings the arena tool shows.

    The search is ``moseq2_extract.recordings.find_recordings``: one recording per session
    folder, at most max_depth folders below data_dir, following symlinked folders. Where it
    looked and what it passed over is printed when it finds nothing or leaves anything out,
    and each recording without a metadata.json is named with a warning.

    Args:
        data_dir (str): path to project directory
        skip_extracted (bool, optional): bool flag for skipping extracted sessions. Defaults to True.
        extensions (tuple, optional): extensions to look for depth recordings. Defaults to ('dat', 'mkv', 'avi', 'tar.gz').
        max_depth (int, optional): how many folders below data_dir to search. Defaults to 5.

    Returns:
        (list): sorted paths of the recordings found
    """
    search = find_recordings(data_dir, extensions=extensions, max_depth=max_depth,
                             extracted=extracted_in(Project.at(data_dir)) if skip_extracted else None)
    message = search.report()
    if message:
        print(message)
    return search.recordings


def _movie(outputs, flipped):
    """A session's extraction movie, or with flipped its flip-corrected movie (``results_flipped.mp4``)."""
    return outputs.movie.with_name(f"{outputs.movie.stem}_flipped.mp4") if flipped else outputs.movie


def _session_outputs(data_dir, max_depth=DEFAULT_MAX_DEPTH):
    """Each session of the project in ``data_dir`` with its outputs (``session_outputs``), by the name the
    preview's list gives it: its recording's folder (``_session_names``), or the session key of a session
    moseq2-project.yaml lists whose recording is no longer in the project."""
    project = Project.at(data_dir)
    recordings = find_recordings(data_dir, extensions=RECORDING_EXTENSIONS, max_depth=max_depth).recordings
    keys = [session_key(project, r) for r in recordings]
    named = dict(zip(keys, _session_names(data_dir, recordings)))
    for key in load(project).sessions:
        named.setdefault(key, key)
    return {name: session_outputs(project, key, keys=keys) for key, name in named.items()}


def extraction_movies(data_dir, flipped=False, max_depth=DEFAULT_MAX_DEPTH):
    """
    The movie each session's extraction wrote, in its folder in the project's ``aggregate_results``.

    Sessions are the project's recordings and the sessions its moseq2-project.yaml lists. Each is
    named by its session folder's name, or by the folder's path below data_dir when two session
    folders share a name (``_session_names``). A folder that is not a project, such as
    ``aggregate_results`` itself, lists the movies in it and in its folders, each named by its path
    below the folder.

    Args:
    data_dir (str): the project folder, or a folder holding extractions.
    flipped (bool): return the flip-corrected movies (``results_flipped.mp4``) instead.
    max_depth (int): how many folders below data_dir to search for recordings.

    Returns:
    path_dict (dict): session names paired with the absolute paths of their movies.
    """
    data_dir = abspath(data_dir.strip() or os.getcwd())
    if not os.path.isdir(data_dir):
        print(f'{data_dir} is not a folder. Pass preview_extractions the project folder, or leave it out to use '
              'the folder the notebook is in.')
        return {}

    path_dict = {name: str(_movie(outputs, flipped))
                 for name, outputs in sorted(_session_outputs(data_dir, max_depth).items())
                 if _movie(outputs, flipped).is_file()}

    if not path_dict:
        # a folder of extractions, such as aggregate_results
        movies = sorted(glob(join(glob_escape(data_dir), '*.mp4')) + glob(join(glob_escape(data_dir), '*', '*.mp4')))
        path_dict = {'/'.join(PurePath(os.path.relpath(p, data_dir)).parts): p for p in movies
                     if basename(p).endswith('_flipped.mp4') == flipped}

    if not path_dict:
        movie = 'flip-corrected movie (results_flipped.mp4)' if flipped else 'extraction movie (results.mp4)'
        then = (' and apply the flip classifier to them' if flipped else '')
        print(f'No extractions found under {data_dir}. Looked for an {movie} in the folder of each session in '
              f'{join(data_dir, "aggregate_results")}, and in {data_dir} and its folders. Extract the '
              f'recordings first{then}, or point this cell at the project folder that holds them.')
    return path_dict


def _folder_names(paths, root):
    """
    Name the folder each of ``paths`` is in, as the preview's list shows it.

    A folder is named by its own name when no other path's folder has that name;
    folders that share a name (``GroupA/mouse1`` and ``GroupB/mouse1``) are each
    named by their path below ``root``, with ``/`` between folders on every system.

    Args:
    paths (iterable): paths of files.
    root (str): the project folder they were found under.

    Returns:
    (dict): each path's folder name, by path.
    """
    root = abspath(root)
    folders = {p: abspath(dirname(abspath(p))) for p in paths}
    owners = {}
    for folder in set(folders.values()):
        owners.setdefault(basename(folder), []).append(folder)

    def name(folder):
        if len(owners[basename(folder)]) == 1 or folder == root:
            return basename(folder)
        return '/'.join(PurePath(os.path.relpath(folder, root)).parts)

    return {p: name(f) for p, f in folders.items()}


def _session_names(data_dir, recordings):
    """
    Name each recording by its session folder (``_folder_names``): the folder's name, or its path
    below data_dir when two session folders share a name (``GroupA/mouse1`` and ``GroupB/mouse1``).
    Recordings sharing a folder (several archives) are each named by their own path below data_dir.
    """
    keys = _folder_names(recordings, data_dir)
    counts = Counter(keys.values())
    return [keys[r] if counts[keys[r]] == 1
            else '/'.join(PurePath(os.path.relpath(r, abspath(data_dir))).parts)
            for r in recordings]
