"""
Utility and helper functions for finding and reading files, checking the extractions, and changepoint helper
functions.
"""

import os
import h5py
import warnings
import numpy as np
import scipy.signal
import scipy.stats
from glob import glob
from copy import deepcopy
from moseq2_common.bookkeeping import recording_order
from moseq2_common.h5 import extraction_labels
from moseq2_common.records import StepInputError
from moseq2_common.timestamps import frame_steps, timestamps_path
from os.path import join, abspath


def recursive_find_h5s(root_dir=os.getcwd(), ext='.h5'):
    """
    Recursively find the extractions under ``root_dir``: the ``.h5`` files holding frames and a session uuid,
    listed in the order the sessions were recorded (``moseq2_common.bookkeeping.recording_order``), as a
    project lists them.

    Args:
    root_dir (str): path to base directory to begin recursive search in.
    ext (str): extension to search for

    Returns:
    h5s (list): list of found h5 files
    dicts (list): each extraction's ``uuid`` and acquisition ``metadata``, read from its ``.h5``
    sources (list): the files each session's uuid is read from: the ``.h5`` files themselves
    """

    if not ext.startswith('.'):
        ext = '.' + ext

    def extraction(f):
        try:
            with h5py.File(f, 'r') as h5f:
                if 'frames' not in h5f or 'metadata/uuid' not in h5f:
                    return None
            uuid, metadata = extraction_labels(f)
        except OSError:
            warnings.warn(f'Error reading {f}, skipping...')
            return None
        return {'uuid': uuid, 'metadata': metadata}

    found = [(h5, extraction(h5)) for h5 in glob(join(abspath(root_dir), '**', f'*{ext}'), recursive=True)]
    found = sorted(((h5, info) for h5, info in found if info is not None),
                   key=lambda pair: recording_order(pair[1]['metadata'], pair[0]))
    h5s = [h5 for h5, _ in found]
    dicts = [info for _, info in found]

    return h5s, dicts, list(h5s)


def find_extractions(sessions):
    """
    The extractions a PCA step reads, as ``recursive_find_h5s`` returns them.

    Args:
    sessions (str or list): a folder to search (``recursive_find_h5s``), or the sessions' ``.h5`` files in the
        order to read them (a project's, from ``moseq2_common.bookkeeping.session_index``)

    Returns:
    h5s (list), dicts (list), sources (list): as ``recursive_find_h5s``
    """
    if isinstance(sessions, (str, os.PathLike)):
        return recursive_find_h5s(sessions)
    h5s = [str(h5) for h5 in sessions]
    dicts = []
    for h5 in h5s:
        uuid, metadata = extraction_labels(h5)
        dicts.append({'uuid': uuid, 'metadata': metadata})
    return h5s, dicts, list(h5s)


def gauss_smooth(signal, win_length=None, sig=1.5, kernel=None):
    """
    Perform Gaussian Smoothing on a 1D signal.

    Args:
    signal (1d numpy array): signal to perform smoothing
    win_length (int): window size for gaussian kernel filter
    sig (float): variance of 1d gaussian kernel.
    kernel (tuple): kernel size to use for smoothing

    Returns:
    result (1d numpy array): smoothed signal
    """
    if kernel is None:
        kernel = gaussian_kernel1d(n=win_length, sig=sig)

    result = scipy.signal.convolve(signal, kernel, mode='same', method='direct')

    return result


def gaussian_kernel1d(n=None, sig=3):
    """
    Get 1D gaussian kernel.

    Args:
    n (int): half-width of the window in samples, rounded down to a whole sample.
    sig (int): variance of kernel to use.

    Returns:
    kernel (1d array): 1D numpy kernel, centred on zero.
    """

    if n is None:
        n = np.ceil(sig * 4)
    n = int(n)

    points = np.arange(-n, n + 1)

    kernel = np.exp(-(points**2.0) / (2.0 * sig**2.0))
    kernel /= np.sum(kernel)

    return kernel


#: The whole frames per second ``frame_rate_from_timestamps`` accepts. Depth
#: cameras run at 5 to 90 frames per second. A file that records its timestamps'
#: unit is held to 1 to 1,000. A file from before the unit was recorded is read as
#: milliseconds, and an Azure .mkv extracted then stored seconds, so its rate
#: reads 1000 times too high (about 30,000); those files are held to 1 to
#: 1,000,000, and their dropped frames are still placed correctly, because
#: insert_nans takes the frame period from the same timestamps.
FRAME_RATE_BOUNDS = (1, 1_000)
FRAME_RATE_BOUNDS_UNIT_NOT_RECORDED = (1, 1_000_000)


class FrameTimingError(StepInputError, ValueError):
    """A session's timestamps give no usable frame rate or frame period."""


def frame_rate_from_timestamps(timestamps, session=None, unit=None):
    """
    The whole frames per second a session's timestamps imply, from the median
    gap between them, which is the frame period insert_nans places dropped frames
    with. Stops with the values involved when the timestamps cannot give one.

    Args:
    timestamps (numpy.array): the session's timestamps, in seconds.
    session (str): the session's uuid and file, for the error message.
    unit (str): the unit the session's file records for its timestamps, or None
        when it records none.

    Returns:
    fps (int): frames per second, rounded to a whole number.
    """
    timestamps = np.asarray(timestamps, dtype='float64')
    diffs = np.diff(timestamps)
    with np.errstate(divide='ignore', invalid='ignore'):
        period = np.median(diffs) if len(diffs) > 0 else np.nan
        rate = 1 / period
    low, high = FRAME_RATE_BOUNDS if unit is not None else FRAME_RATE_BOUNDS_UNIT_NOT_RECORDED
    if np.isfinite(rate) and low <= np.round(rate) <= high:
        return np.round(rate).astype('int')

    if len(diffs) == 0:
        cause = f'there are only {len(timestamps)} timestamps, and a frame rate needs at least two.'
    elif not np.isfinite(timestamps).all():
        cause = 'some timestamps are NaN or infinite.'
    elif np.all(diffs == 0):
        cause = 'the timestamps are all equal, so no time passes between frames.'
    elif period < 0:
        cause = 'the timestamps decrease, so they are out of order.'
    elif period == 0:
        cause = 'at least half of the frames have the same timestamp as the frame before.'
    elif rate < low:
        cause = (
            'the timestamps are about 1000 times too large, which is what timestamps in '
            'milliseconds look like where seconds are expected (at extraction, a depth_ts.txt '
            'in microseconds rather than milliseconds), or the recording has very long gaps.'
        )
    elif unit is not None:
        cause = (
            f'the timestamps are far smaller than a camera\'s frame interval for the unit the '
            f'file records ({unit}); timestamps in seconds recorded as milliseconds look like this.'
        )
    else:
        cause = 'the timestamps are far smaller than a camera\'s frame interval, so their unit is not the one expected.'
    name = f'session {session}' if session is not None else 'this session'
    first = ', '.join(f'{d:g}' for d in diffs[:5])
    raise FrameTimingError(
        f'Cannot work out the frame rate of {name} from its timestamps, so dropped frames '
        f'cannot be placed. They give {rate:g} frames per second (rounded to {np.round(rate):g}); '
        f'a frame rate between {low:,} and {high:,} is needed. The first timestamp differences '
        f'are [{first}] seconds. Likely cause: {cause}',
        fix='check the timestamps this session was extracted from (the recording\'s depth_ts.txt, one line per '
            'frame with the time in milliseconds first; its timestamps.csv, in seconds; or, for an .mkv recording '
            'with neither, the frame times stored in the .mkv) and extract the session again.',
    )


def insert_nans(timestamps, data, fps=None):
    """
    Put an empty (NaN) row in data wherever the camera dropped frames, so that
    every row is one frame step.

    The frame period is the median gap between timestamps, which the drops
    themselves do not move, or 1 / fps when fps is given. A gap of n periods,
    rounded to the nearest whole number, holds n - 1 dropped frames.

    Args:
    timestamps (numpy.array): each row's time, in seconds
    data (numpy.array): rows to fill, one per timestamp - can be PC scores
    fps (float): frames per second to place frames with; by default the
        timestamps' own, from the median gap

    Returns:
    filled_data (numpy.array): data with a NaN row for every dropped frame
    data_idx (numpy.array): each row's index into data, NaN for an inserted row
    filled_timestamps (numpy.array): timestamps with one for every inserted row
    """

    timestamps = np.asarray(timestamps)
    gaps = np.diff(timestamps)
    if fps is not None:
        period = 1.0 / fps
    elif len(gaps) > 0:
        period = np.median(gaps)
    else:
        period = np.nan

    if len(gaps) > 0 and not (np.isfinite(period) and period > 0):
        raise FrameTimingError(
            f'Cannot place dropped frames: the frame period from these timestamps is {period:g} '
            f'seconds, and a positive period is needed. The first timestamp differences are '
            f'[{", ".join(f"{d:g}" for d in gaps[:5])}] seconds.',
            fix='check the timestamps the session was extracted from, then extract the session again.',
        )

    steps = frame_steps(timestamps, period)
    data_idx = np.arange(len(timestamps)).astype('float64')

    filled_data = deepcopy(data)
    filled_timestamps = deepcopy(timestamps)

    if filled_data.ndim == 1:
        isvec = True
        filled_data = filled_data[:, None]
    else:
        isvec = False

    nframes, nfeatures = filled_data.shape

    # gap i lies between rows i and i + 1; insert from the end so earlier positions hold
    for gap in np.flatnonzero(steps > 1)[::-1]:
        ninserts = int(steps[gap]) - 1
        idx = gap + 1
        data_idx = np.insert(data_idx, idx, [np.nan] * ninserts)
        insert_timestamps = timestamps[gap] + np.arange(1, ninserts + 1) * period
        filled_data = np.insert(filled_data, idx,
                                np.ones((ninserts, nfeatures)) * np.nan, axis=0)
        filled_timestamps = np.insert(
            filled_timestamps, idx, insert_timestamps)

    if isvec:
        filled_data = np.squeeze(filled_data)

    return filled_data, data_idx, filled_timestamps


def _frame_shapes(h5s, dicts, h5_path='/frames'):
    """Each session's frame size, UUID and file, for the sessions that have frames at h5_path."""
    shapes = []
    for h5, meta in zip(h5s, dicts):
        with h5py.File(h5, 'r') as f:
            if h5_path not in f:
                continue
            shape = tuple(f[h5_path].shape[1:])
        uuid = (meta or {}).get('uuid', 'no uuid in its .h5')
        shapes.append((shape, uuid, h5))
    return shapes


def _frame_size(shape):
    return ' x '.join(str(n) for n in shape)


def _frame_size_rows(shapes):
    """One line per session, its frame size, UUID and file lined up in columns, for the list a message ends with."""
    width = max(len(_frame_size(shape)) for shape, _, _ in shapes)
    return [f'{_frame_size(shape):<{width}}  {uuid}  {h5}' for shape, uuid, h5 in sorted(shapes)]


#: Where frames of another size come from, as the frame-size messages say it. Every extraction this version
#: writes is cut at the same size, so another size means an extraction written by an earlier version.
OTHER_SIZE_CAUSE = ('Every extraction this version of MoSeq2 writes has frames of the same size, so frames of '
                    'another size come from extractions written by an earlier version, which let the crop size be '
                    'set.')
EXTRACT_AGAIN = "`moseq2 extract`, or the notebook's Extract step"


class FrameCountError(StepInputError, ValueError):
    """A session's extraction holds a different number of frames and timestamps."""


class FrameSizeError(StepInputError, ValueError):
    """The extractions' frames are not all one size, or not the size the components were trained on."""


def check_frame_counts(h5s, h5_path='/frames'):
    """
    Stop before PCA when a session's extraction holds a different number of
    frames and timestamps. PCA places each dropped frame from the timestamps,
    one per frame, so without that match the dropped frames cannot be placed
    and the session's timing is unknown. An extraction without timestamps is
    not checked here (PCA times its frames from its frame rate).

    Args:
    h5s (list): paths to the sessions' extracted h5 files.
    h5_path (str): path to the frames inside each h5 file.
    """
    for h5 in h5s:
        with h5py.File(h5, 'r') as f:
            path = timestamps_path(f)
            if path is None or h5_path not in f:
                continue
            n_frames, n_timestamps = len(f[h5_path]), len(f[path])
        if n_frames != n_timestamps:
            raise FrameCountError(
                f'The extraction {h5} holds {n_frames} frames ({h5_path}) and {n_timestamps} timestamps '
                f'({path}). Each frame needs one timestamp, so its dropped frames cannot be placed and its '
                f'timing is unknown. Extract that session again, then run this step again.'
            )


def check_frame_shapes(h5s, dicts, h5_path='/frames'):
    """
    Stop before PCA when the sessions' frames are not all the same size. Every
    session's frames go into one matrix whose columns are a frame's pixels, so
    frames of different sizes (extractions written by an earlier version,
    which let the crop size be set) cannot share one set of components.

    Args:
    h5s (list): paths to the sessions' extracted h5 files.
    dicts (list): the sessions' yaml contents, in the same order, for their UUIDs.
    h5_path (str): path to the frames inside each h5 file.
    """
    shapes = _frame_shapes(h5s, dicts, h5_path)

    if len({shape for shape, _, _ in shapes}) <= 1:
        return

    raise FrameSizeError(
        f'The extracted sessions do not all have the same frame size, so they cannot go into '
        f'one PCA. {OTHER_SIZE_CAUSE} Each session\'s frame size in pixels ({h5_path}), UUID and file are '
        f'listed below.',
        fix=f'extract every session again with this version ({EXTRACT_AGAIN}), then run PCA again.',
        items=_frame_size_rows(shapes), table=True,
    )


#: Where an extraction records the scale its frames were cut at: an attribute of its startup probe's group.
PROBE_GROUP = 'metadata/extraction/probe'


def _pixel_sizes(h5s, dicts):
    """Each session's pixel size in mm (None when its extraction records none), UUID and file."""
    sizes = []
    for h5, meta in zip(h5s, dicts):
        with h5py.File(h5, 'r') as f:
            group = f.get(PROBE_GROUP)
            value = group.attrs.get('pixel_size_mm') if group is not None else None
        uuid = (meta or {}).get('uuid', 'no uuid in its .h5')
        sizes.append((None if value is None else float(value), uuid, h5))
    return sizes


def _pixel_size_rows(sizes):
    """One line per session, its pixel size, UUID and file lined up in columns, for the list a message ends with."""
    shown = [('not recorded' if size is None else f'{size:g} mm', uuid, h5) for size, uuid, h5 in sizes]
    width = max(len(text) for text, _, _ in shown)
    return [f'{text:<{width}}  {uuid}  {h5}' for text, uuid, h5 in sorted(shown)]


def check_pixel_sizes(h5s, dicts):
    """
    Stop before PCA when the sessions' frames were not all cut at the same
    scale (``pixel_size_mm`` in each extraction's ``/metadata/extraction/probe``).
    Frames of one size cut at another scale show the animal at another size,
    so the same pixel covers a different part of it and one set of components
    cannot describe them all. A project extracts every session at one scale;
    sessions extracted in another project, or by an earlier version of MoSeq2,
    which records no scale, can be cut at another.

    Args:
    h5s (list): paths to the sessions' extracted h5 files.
    dicts (list): the sessions' yaml contents, in the same order, for their UUIDs.
    """
    sizes = _pixel_sizes(h5s, dicts)
    if len({size for size, _, _ in sizes}) <= 1:
        return

    raise FrameSizeError(
        'The extracted sessions were not all cut at the same scale, so they cannot go into one PCA: the same '
        'pixel would cover a different part of the animal in each. A project extracts all its sessions at one '
        'scale, so a session cut at another was extracted in another project, or by an earlier version of '
        'MoSeq2, which records no scale. Each session\'s scale in mm a pixel, UUID and file are listed below.',
        fix=f'extract every session again in this project ({EXTRACT_AGAIN}), then run PCA again.',
        items=_pixel_size_rows(sizes), table=True,
    )


def check_frames_match_pca(h5s, dicts, components, pca_file, h5_path='/frames'):
    """
    Stop before applying a PCA when sessions' frames are not the size its
    components were trained on. Each component holds one value per pixel of a
    frame, so a PCA can only score frames with that many pixels.

    Args:
    h5s (list): paths to the sessions' extracted h5 files.
    dicts (list): the sessions' yaml contents, in the same order, for their UUIDs.
    components (numpy.ndarray): the trained components, one per row.
    pca_file (str): the PCA file the components were read from, for the message.
    h5_path (str): path to the frames inside each h5 file.
    """
    pixels = int(np.shape(components)[-1])
    wrong = [(shape, uuid, h5) for shape, uuid, h5 in _frame_shapes(h5s, dicts, h5_path)
             if int(np.prod(shape)) != pixels]
    if not wrong:
        return

    side = int(round(np.sqrt(pixels)))
    trained = f'{pixels} pixels' + (f' (frames of {side} x {side})' if side * side == pixels else '')
    raise FrameSizeError(
        f'The PCA in {pca_file} was trained on frames of {trained}, and '
        f'{len(wrong)} session{"s" if len(wrong) != 1 else ""} '
        f'{"have" if len(wrong) != 1 else "has"} frames of another size, so '
        f'{"they" if len(wrong) != 1 else "it"} cannot be scored with it. {OTHER_SIZE_CAUSE} Each such '
        f'session\'s frame size in pixels ({h5_path}), UUID and file are listed below.',
        fix=f'extract every session again with this version ({EXTRACT_AGAIN}), then train PCA again '
            f"(`moseq2 train-pca`, or the notebook's Train PCA step) and apply it.",
        items=_frame_size_rows(wrong), table=True,
    )


def get_rps(frames, rps=600, normalize=True):
    """
    Get random projections of frames, through a random matrix drawn here (``random_projection_matrix``).

    Args:
    frames (numpy.array): Frames to get dimensions from.
    rps (int): Number of random projections.
    normalize (bool): indicates whether to normalize the random projections.

    Returns:
    rproj (2D numpy array): the projections, shape (rps, frames) when normalized, else (frames, rps)
    """

    if frames.ndim == 3:
        use_frames = frames.reshape(-1, np.prod(frames.shape[1:]))
    elif frames.ndim == 2:
        use_frames = frames

    rproj = use_frames.dot(random_projection_matrix(use_frames.shape[1], rps))

    if normalize:
        rproj = normalize_rps(rproj)

    return rproj


def random_projection_matrix(pixels, rps):
    """The random matrix a recording's frames are projected with: ``pixels`` x ``rps`` standard normal draws from
    numpy's global generator, as float32."""
    return np.random.randn(pixels, rps).astype('float32')


def normalize_rps(rproj):
    """A recording's random projections, shape (frames, rps), z-scored over the frames, then each frame's over the
    projections; returned as (rps, frames), as ``get_changepoints`` takes them."""
    return scipy.stats.zscore(scipy.stats.zscore(rproj).T)


def get_changepoints(scores, k=5, sigma=3, peak_height=.5, peak_neighbors=1,
                     baseline=True, timestamps=None, session=None):
    """
    Compute changepoints and its corresponding distribution. Changepoints describe
    the magnitude of frame-to-frame changes of the animal's pose.

    Args:
    scores (numpy.ndarray): nframes * rows * columns
    k (int): klags - Lag to use for derivative calculation.
    sigma (float): Half-width of the smoothing window in frames, rounded down to whole frames. The Gaussian inside it
    has a standard deviation of 1.5 frames. Also sets how many frames are trimmed from each end of the changepoint
    curve (6 * sigma).
    peak_height (float): user-defined peak Changepoint length.
    peak_neighbors (int): number of peaks in the CP curve.
    baseline (bool): normalize data.
    timestamps (numpy.array): loaded timestamps.
    session (str): the session's uuid and file, named if its timestamps give no frame rate.

    Returns:
    cps (numpy.ndarray): array of changepoint values
    normed_df (numpy.array): array of values for bar plot
    """

    if type(k) is not int:
        k = int(k)

    if type(peak_neighbors) is not int:
        peak_neighbors = int(peak_neighbors)

    normed_df = deepcopy(scores)
    nanidx = np.isnan(normed_df)
    normed_df[nanidx] = 0

    if sigma is not None and sigma > 0:
        for i in range(scores.shape[0]):
            normed_df[i, :] = gauss_smooth(normed_df[i, :], sigma)

    normed_df[:, k // 2:-k // 2] = (normed_df[:, k:] - normed_df[:, :-k])**2

    normed_df[nanidx] = np.nan
    # frames outside the lag window have no squared difference
    normed_df[:, :k // 2] = np.nan
    normed_df[:, -k // 2:] = np.nan
    if sigma is not None and sigma > 0:
        edge = int(6 * sigma)
        if edge > 0:
            normed_df[:, :edge] = np.nan
            normed_df[:, -edge:] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        normed_df = np.nanmean(normed_df, axis=0)

        if baseline:
            normed_df -= np.nanmin(normed_df)

        if timestamps is not None:
            frame_rate_from_timestamps(timestamps, session)
            normed_df, _, _ = insert_nans(timestamps, normed_df)

        normed_df = np.squeeze(normed_df)
        cps = scipy.signal.argrelextrema(
            normed_df, np.greater, order=peak_neighbors)[0]
        cps = cps[np.argwhere(normed_df[cps] > peak_height)]

    return cps, normed_df
