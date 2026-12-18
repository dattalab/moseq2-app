"""
The PCA computations: training the components, the scores and the changepoints.

Each reads the extractions one at a time, ``chunk_size`` frames at a time, as extraction saved them, as float32,
and keeps only what it computes from each chunk, so its memory is set by the frame size and the chunk size, never
by how many frames the project holds (``read_chunks``; the next chunk is read on a thread while the current one is
computed). Nothing here filters the frames, cuts them to a height range, trims the tail, or masks or fills in parts
of the animal. The math library's threads are the step's cores (``math_threads``).

- Training (``train_components``) adds up the frames' covariance, chunk by chunk (each chunk's product in float32,
  summed in float64; about 330 MB for frames of 80 x 80 pixels), then takes its top eigenvectors to machine
  precision (``top_eigenvectors``): the components, their explained variance and the total variance, all from
  one read of the recordings. This is exact PCA, the same as a full SVD of every training frame at once.
- The scores (``compute_scores``) are each chunk times the components, written per recording.
- The changepoints (``find_changepoints``) project each chunk with the recording's random matrix and keep the
  projections, then z-score them and find the peaks of their rate of change per recording.

What each is doing and its progress go to the running step's reporter (``moseq2_common.report.current``): each
computation is one bar counting the frames read. Each chunk is a checkpoint (``moseq2_common.report.checkpoint``):
a step asked to stop, or sent SIGTERM, stops at the next chunk.
"""

import queue
import threading
from contextlib import closing, contextmanager

import h5py
import numpy as np
import scipy.linalg
import scipy.sparse.linalg
from threadpoolctl import threadpool_limits

from moseq2_common import report
from moseq2_common.timestamps import frame_rate, read_timestamps, timestamp_unit, timestamps_path
from moseq2_pca.util import (frame_rate_from_timestamps, get_changepoints, insert_nans, normalize_rps,
                             random_projection_matrix)


#: The bars of the three computations, each counting the frames read.
TRAINING_BAR = 'Computing the components'
SCORES_BAR = 'Computing the scores'
CHANGEPOINTS_BAR = 'Computing the changepoints'


@contextmanager
def math_threads(cores):
    """Run the block with the math library's threads (BLAS and OpenMP) set to ``cores``; as they are when None."""
    if cores is None:
        yield
        return
    with threadpool_limits(limits=max(1, int(cores))):
        yield


_DONE = object()


def read_chunks(h5s, h5_path='/frames', chunk_size=4000):
    """
    Every extraction's frames in turn, ``chunk_size`` at a time: yields ``(index, start, frames)``, the index of
    the extraction in ``h5s``, the first frame's number in it and the frames as stored. The next chunk is read on
    a thread while the caller works on this one, so reading and computing overlap; at most two chunks wait. Close
    the generator (``contextlib.closing``) to stop the reading thread when the caller stops early.
    """
    chunks = queue.Queue(maxsize=2)
    stop = threading.Event()

    def read():
        try:
            for index, h5 in enumerate(h5s):
                with h5py.File(h5, 'r') as f:
                    frames = f[h5_path]
                    for start in range(0, len(frames), chunk_size):
                        if stop.is_set():
                            return
                        chunks.put((index, start, frames[start:start + chunk_size]))
            chunks.put(_DONE)
        except BaseException as error:  # handed to the caller, which raises it
            chunks.put(error)

    reader = threading.Thread(target=read, name='moseq2-pca-reader', daemon=True)
    reader.start()
    try:
        while True:
            item = chunks.get()
            if item is _DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        # let the reader see the stop: empty the queue so a put it is blocked in returns
        while reader.is_alive():
            try:
                chunks.get(timeout=0.1)
            except queue.Empty:
                pass
        reader.join()


def _as_rows(frames, use_fft=False):
    """Frames, shape (n, height, width), as float32 rows of pixels, (n, height * width): each frame's Fourier
    magnitude (``fft_magnitude``) when ``use_fft``."""
    frames = frames.astype('float32')
    if use_fft:
        frames = fft_magnitude(frames).astype('float32')
    return frames.reshape(len(frames), -1)


def _frame_counts(h5s, h5_path):
    counts = []
    for h5 in h5s:
        with h5py.File(h5, 'r') as f:
            counts.append(len(f[h5_path]))
    return counts


def training_rows(n, train_on_subset):
    """Which of a recording's ``n`` frames training uses: all of them when ``train_on_subset`` is 1 or more, else
    ``int(n * train_on_subset)`` of them drawn at random without replacement (numpy's global generator), in order.
    None means all."""
    if train_on_subset >= 1:
        return None
    return np.sort(np.random.choice(n, int(n * train_on_subset), replace=False))


def top_eigenvectors(cov, rank):
    """The ``rank`` largest eigenvalues of the symmetric matrix ``cov`` and their eigenvectors (as columns), to
    machine precision: by Lanczos iteration (ARPACK's ``eigsh``, tolerance 0, from a fixed start), which for the
    few components PCA keeps takes a second where LAPACK's dense solvers take tens; by LAPACK when ``rank`` is
    nearly the whole matrix."""
    pixels = cov.shape[0]
    if rank < pixels - 1:
        start = np.random.RandomState(0).standard_normal(pixels)
        return scipy.sparse.linalg.eigsh(cov, k=rank, which='LA', tol=0, v0=start)
    return scipy.linalg.eigh(cov, subset_by_index=[pixels - rank, pixels - 1], check_finite=False)


def train_components(h5s, rank, *, use_fft=False, train_on_subset=1, h5_path='/frames', chunk_size=4000,
                     cores=None):
    """
    Train PCA on the extractions ``h5s``: exact PCA of their frames (or each frame's Fourier magnitude), from the
    covariance added up one chunk at a time (module docstring).

    Each chunk is centred on the first chunk's mean before its product is taken, so summing products in float32
    loses nothing to the size of the mean; the exact mean comes out of the same pass and is taken off at the end.

    Args:
    h5s (list): the extractions, in the order to read them
    rank (int): how many components to keep
    use_fft (bool): train on each frame's 2D Fourier magnitude
    train_on_subset (float): the share of each recording's frames to train on (``training_rows``)
    h5_path (str): the frames inside each extraction
    chunk_size (int): frames read and worked on at a time
    cores (int or None): the math library's threads

    Returns:
    (dict): ``components`` (rank x pixels, each one's sign set so its largest entry is positive),
        ``singular_values``, ``explained_variance`` (each component's variance, over n - 1 frames),
        ``explained_variance_ratio`` (its share of the total variance) and ``mean`` (the mean frame).
    """
    counts = _frame_counts(h5s, h5_path)
    rows = [training_rows(n, train_on_subset) for n in counts]
    used = sum(n if r is None else len(r) for n, r in zip(counts, rows))
    report.current().status(f'Training on {used:,} frames from {len(h5s)} '
                            f'recording{"s" if len(h5s) != 1 else ""}.')

    shift = total = cov = None
    n = 0
    with math_threads(cores), report.progress(TRAINING_BAR, sum(counts), unit='frames') as bar, \
            closing(read_chunks(h5s, h5_path, chunk_size)) as chunks:
        for index, start, frames in chunks:
            report.checkpoint()
            read = len(frames)
            keep = rows[index]
            if keep is not None:
                keep = keep[(keep >= start) & (keep < start + read)] - start
                frames = frames[keep]
            if len(frames):
                x = _as_rows(frames, use_fft)
                if shift is None:
                    shift = x.mean(axis=0, dtype=np.float64).astype('float32')
                    total = np.zeros(x.shape[1])
                    cov = np.zeros((x.shape[1], x.shape[1]))
                x -= shift
                total += x.sum(axis=0, dtype=np.float64)
                cov += x.T @ x
                n += len(x)
            bar.advance(read)

        if n < 2:
            raise ValueError(f'PCA needs at least 2 frames to train on, and the {len(h5s)} extractions given hold '
                             f'{n} at train_on_subset {train_on_subset:g}.')
        offset = total / n
        cov -= n * np.outer(offset, offset)
        cov /= n - 1
        total_var = float(np.trace(cov))
        pixels = cov.shape[0]
        rank = min(int(rank), pixels)
        eigenvalues, vectors = top_eigenvectors(cov, rank)

    order = np.argsort(eigenvalues)[::-1]
    explained_variance = np.clip(eigenvalues[order], 0, None)
    components = vectors[:, order].T

    # the sign of each component is free: make its largest entry positive
    largest = np.argmax(np.abs(components), axis=1)
    components *= np.sign(components[np.arange(len(components)), largest])[:, None]

    return {
        'components': components,
        'singular_values': np.sqrt(explained_variance * (n - 1)),
        'explained_variance': explained_variance,
        'explained_variance_ratio': explained_variance / total_var,
        'mean': shift.astype(np.float64) + offset,
    }


#: What scoring says of an extraction that holds no timestamps (Claude's draft, for John).
MISSING_TIMESTAMPS = ("{h5} holds no timestamps, so its frames are timed from its frame rate and any frames the "
                      "camera dropped can't be placed. To fix it: extract the recording again (`moseq2 extract`, or "
                      "the notebook's Extract step), which saves its timestamps.")


def get_timestamps(f, frames):
    """
    Read the timestamps from a given h5 file, in seconds.

    The unit comes from the timestamps dataset's ``unit`` attribute, which
    extraction writes; a file without it is read as milliseconds. A file
    without timestamps gets one frame every 1 / its recorded frame rate.

    Args:
    f (read-open h5py File): open "results_00.h5" h5py.File object in read-mode
    frames (numpy.ndarray): list of 2d frames contained in opened h5 File.

    Returns:
    timestamps (numpy.array): array of timestamps for inputted frames variable, in seconds
    """

    if timestamps_path(f) is None:
        report.current().warning(MISSING_TIMESTAMPS.format(h5=f.filename))
        return np.arange(frames.shape[0]) / frame_rate(f)
    return read_timestamps(f, 'seconds')[0]


def get_timestamp_unit(f):
    """
    The unit an open extraction h5 records for its timestamps, or None when it
    records none or has no timestamps.
    """
    path = timestamps_path(f)
    return timestamp_unit(f[path]) if path is not None else None

def copy_metadatas_to_scores(f, f_scores, uuid):
    """
    Copy metadata from individual session extract h5 files to the PCA scores h5 file.

    Args:
    f (read-open h5py File): open "results_00.h5" h5py.File object in read-mode
    f_scores (read-open h5py File): open "pca_scores.h5" h5py.File object in read-mode
    uuid (str): uuid of inputted session h5 "f".
    """

    if '/metadata/acquisition' in f:
        # h5 format post v0.1.3
        metadata_name = f'metadata/{uuid}'
        f.copy('/metadata/acquisition', f_scores, name=metadata_name)
    elif '/metadata/extraction' in f:
        # h5 format pre v0.1.3
        metadata_name = f'metadata/{uuid}'
        f.copy('/metadata/extraction', f_scores, name=metadata_name)


def _session_uuid(h5, source, verbose):
    """The uuid a session's extraction carries (``metadata/uuid`` in ``source``, its ``.h5``), printing the
    h5 path when verbose."""
    with h5py.File(source, 'r') as f:
        uuid = f['metadata/uuid'][()]
    uuid = uuid.decode() if isinstance(uuid, bytes) else str(uuid)
    if verbose:
        report.current().status(f'Loading {h5}')
    return uuid


def _write_scores(f_scores, f, h5, uuid, scores, h5_path):
    """
    Copy a session's metadata into the scores file, fill its dropped frames with NaN
    rows from its timestamps, and write its scores and score indices.
    """
    timestamps = get_timestamps(f, f[h5_path])
    unit = get_timestamp_unit(f)
    copy_metadatas_to_scores(f, f_scores, uuid)

    frame_rate_from_timestamps(timestamps, f'{uuid} ({h5})', unit)
    scores, score_idx, _ = insert_nans(data=scores, timestamps=timestamps)

    f_scores.create_dataset(f'scores/{uuid}', data=scores,
                            dtype='float32', compression='gzip')
    f_scores.create_dataset(f'scores_idx/{uuid}', data=score_idx,
                            dtype='float32', compression='gzip')


def fft_magnitude(frames):
    """
    The magnitude of each frame's 2D Fourier transform, centred, as Train PCA learns from and the scores describe
    when ``use_fft`` is on.

    Args:
    frames (numpy.ndarray): frames, shape (n, height, width).

    Returns:
    (numpy.ndarray): the magnitudes, same shape.
    """
    return np.fft.fftshift(np.abs(np.fft.fft2(frames)), axes=(1, 2))


def compute_scores(pca_components, h5s, yamls, use_fft, save_file, h5_path='/frames', chunk_size=4000,
                   cores=None, verbose=False):
    """
    The PC scores of every extraction: each chunk of frames (or of their Fourier magnitudes, when the components
    were trained on those) times the components, as it is read. Each recording's scores are written to
    ``<save_file>.h5`` once its last chunk is done, with its dropped frames filled with NaN rows
    (``_write_scores``).

    Args:
    pca_components (numpy.array): the components, rank x pixels
    h5s (list): the extractions, in the order to read them
    yamls (list): each extraction's metadata file, beside it
    use_fft (bool): score each frame's 2D Fourier magnitude
    save_file (str): the scores file, without its ``.h5``
    h5_path (str): the frames inside each extraction
    chunk_size (int): frames read and worked on at a time
    cores (int or None): the math library's threads
    verbose (bool): name each extraction as it is read
    """
    components = np.asarray(pca_components, dtype='float32').T
    counts = _frame_counts(h5s, h5_path)
    with h5py.File(f'{save_file}.h5', 'w') as f_scores, math_threads(cores), \
            report.progress(SCORES_BAR, sum(counts), unit='frames') as bar, \
            closing(read_chunks(h5s, h5_path, chunk_size)) as chunks:
        scores = None
        for index, start, frames in chunks:
            report.checkpoint()
            if start == 0:
                scores = np.empty((counts[index], components.shape[1]), dtype='float32')
            scores[start:start + len(frames)] = _as_rows(frames, use_fft) @ components
            bar.advance(len(frames))
            if start + len(frames) >= counts[index]:
                _finish_scores(f_scores, h5s[index], yamls[index], scores, h5_path, verbose)


def _finish_scores(f_scores, h5, yml, scores, h5_path, verbose):
    uuid = _session_uuid(h5, yml, verbose)
    with h5py.File(h5, 'r') as f:
        _write_scores(f_scores, f, h5, uuid, scores, h5_path)


def find_changepoints(changepoint_params, h5s, yamls, save_file, h5_path='/frames', chunk_size=4000, cores=None,
                      verbose=False):
    """
    The model-free changepoints of every extraction, from random projections of its frames: each chunk is
    projected with the recording's random matrix (``random_projection_matrix``, drawn in turn for each recording,
    ``rps`` columns) as it is read, and once the recording's last chunk is done its projections are z-scored
    (``normalize_rps``) and the peaks of their rate of change found (``get_changepoints``). Only the projections,
    ``rps`` numbers a frame, are kept, one recording at a time. Each recording's changepoints, in seconds, and
    its curve are written to ``<save_file>.h5``.

    Every extraction's timestamps are checked for a frame rate before any frame is read, so one that gives none
    stops the step at once.

    Args:
    changepoint_params (dict): the changepoint settings (``moseq2_pca.helpers.data.changepoint_settings``),
        ``rps`` among them
    h5s (list): the extractions, in the order to read them
    yamls (list): each extraction's metadata file, beside it
    save_file (str): the changepoints file, without its ``.h5``
    h5_path (str): the frames inside each extraction
    chunk_size (int): frames read and worked on at a time
    cores (int or None): the math library's threads
    verbose (bool): name each extraction as it is read
    """
    params = dict(changepoint_params)
    nrps = params.pop('rps')

    uuids, rates, timestamps = [], [], []
    for h5, yml in zip(h5s, yamls):
        report.checkpoint()
        uuid = _session_uuid(h5, yml, verbose)
        with h5py.File(h5, 'r') as f:
            stamps = get_timestamps(f, f[h5_path])
            frame_rate_from_timestamps(stamps, f'{uuid} ({h5})', get_timestamp_unit(f))
            # the recording's own frame rate times its changepoints
            rates.append(frame_rate(f))
        uuids.append(uuid)
        timestamps.append(stamps)

    counts = _frame_counts(h5s, h5_path)
    with h5py.File(f'{save_file}.h5', 'w') as f_cps, math_threads(cores), \
            report.progress(CHANGEPOINTS_BAR, sum(counts), unit='frames') as bar, \
            closing(read_chunks(h5s, h5_path, chunk_size)) as chunks:
        # the frame rate the sessions share; each session's own is an attribute of its cps
        if len(set(rates)) == 1:
            f_cps.create_dataset('metadata/fps', data=rates[0], dtype='float32')

        def finish(index, projections):
            cps, curve = get_changepoints(normalize_rps(projections), timestamps=timestamps[index],
                                          session=f'{uuids[index]} ({h5s[index]})', **params)
            if cps is None or curve is None:
                return
            f_cps.create_dataset(f'cps_score/{uuids[index]}', data=curve, dtype='float32', compression='gzip')
            written = f_cps.create_dataset(f'cps/{uuids[index]}', data=cps / rates[index], dtype='float32',
                                           compression='gzip')
            written.attrs['fps'] = np.float32(rates[index])

        projections = matrix = None
        for index, start, frames in chunks:
            report.checkpoint()
            rows = _as_rows(frames)
            if start == 0:
                matrix = random_projection_matrix(rows.shape[1], nrps)
                projections = np.empty((counts[index], nrps), dtype='float32')
            projections[start:start + len(rows)] = rows @ matrix
            bar.advance(len(rows))
            if start + len(rows) >= counts[index]:
                finish(index, projections)
