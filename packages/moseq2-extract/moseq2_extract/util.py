"""Utilities the extraction steps share.

- ``filter_warnings``: run a function with FutureWarning and UserWarning silenced.
- ``gen_batch_sequence``: the frame ranges a video is copied in, batch by batch.
- ``convert_raw_to_avi_function``: compress a raw ``.dat`` recording into an ``.avi`` beside it.
- ``mouse_threshold_filter``: whether an extraction's first frames hold an animal, for extraction diagnostics.
"""

import warnings
from os.path import splitext

import h5py
import numpy as np

from moseq2_common.report import current


def filter_warnings(func):
    """
    Applies warnings.simplefilter() to ignore warnings when
     running the main gui functionaity in a Jupyter Notebook.
     The function will filter out: yaml.error.UnsafeLoaderWarning, FutureWarning and UserWarning.

    Args:
    func (function): function to silence enclosed warnings.

    Returns:
    apply_warning_filters (func): Returns passed function after warnings filtering is completed.
    """
    def apply_warning_filters(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)
            warnings.simplefilter(action='ignore', category=UserWarning)
            return func(*args, **kwargs)
    return apply_warning_filters


def gen_batch_sequence(nframes, chunk_size, overlap, offset=0):
    """
    Generates batches used to chunk videos prior to extraction.

    Args:
    nframes (int): total number of frames
    chunk_size (int): the number of desired chunk size
    overlap (int): number of overlapping frames
    offset (int): frame offset

    Returns:
    out (list): the list of batches
    """

    seq = range(offset, nframes)
    out = []
    for i in range(0, len(seq) - overlap, chunk_size - overlap):
        out.append(seq[i:i + chunk_size])
    return out


def convert_raw_to_avi_function(input_file, chunk_size=2000, fps=30, delete=False, threads=3):
    """
    Compress a raw depth recording (.dat) into an .avi beside it, about 8 times smaller.

    The frames are encoded in this process (``moseq2_extract.helpers.wrappers.convert_raw_to_avi_wrapper``),
    so nothing it writes reaches the process's own standard output or error, and the .avi is checked against
    the recording frame by frame before anything is deleted.

    Args:
    input_file (str): path to depth file
    chunk_size (int): size of chunks to process at a time
    fps (int): frames per second
    delete (bool): flag for deleting original depth file
    threads (int): number of threads to write video.

    """
    from moseq2_extract.helpers.wrappers import convert_raw_to_avi_wrapper

    new_file = f'{splitext(input_file)[0]}.avi'
    current().status(f'Converting {input_file} to {new_file}')
    convert_raw_to_avi_wrapper(input_file, new_file, chunk_size, fps, delete, threads, "DEPTH")


def mouse_threshold_filter(h5file, thresh=0):
    """
    Filter frames in h5 files by threshold value.

    Args:
    h5file (str): path to h5 file
    thresh (int): threshold at which to apply filter

    Returns:
    (3d-np boolean array): array of regions to include after threshold filter.
    """

    with h5py.File(h5file, 'r') as f:
        # select 1st 1000 frames
        frames = f['frames'][:min(f['frames'].shape[0], 1000)]
    return np.nanmean(frames) > thresh
