"""
Utility functions for PCA.

What the computations here are doing, and their progress, go to the running
step's reporter (``moseq2_common.report.current``): each long loop is a bar, and
dask's own progress through a computation is drawn as one (``_ReportedProgress``).
Each long loop is also a checkpoint (``moseq2_common.report.checkpoint``): a
step asked to stop stops there, at the next recording, and while dask computes,
at the bar's next redraw, which also ends a computation whose SIGTERM's interrupt
was lost (``moseq2_common.slurm.terminated``). Training, the scores and the changepoints all read
each frame as extraction saved it, as float32: nothing here filters the frames,
cuts them to a height range, trims the tail, or masks or fills in parts of the
animal.
"""

import dask
import h5py
import numpy as np
import dask.array as da
import dask.array.linalg as lng
from dask.distributed import as_completed
from distributed.diagnostics.progressbar import TextProgressBar
from moseq2_common import report
from moseq2_common.errors import StepStopped
from moseq2_common.slurm import terminated
from moseq2_common.timestamps import frame_rate, read_timestamps, timestamp_unit, timestamps_path
from moseq2_pca.util import insert_nans, get_changepoints, get_rps, frame_rate_from_timestamps


#: The bar dask's progress through the training computation is drawn as.
TRAINING_BAR = 'Computing the components'
#: The bars of the scores and the changepoints, one step per recording.
SCORES_BAR = 'Computing scores in batches'
CHANGEPOINTS_BAR = 'Computing changepoints in batches'


class _Terminated(Exception):
    """SIGTERM reached the step while dask computed: raised out of dask's event loop as an ordinary exception, since
    asyncio lets a ``KeyboardInterrupt`` raised there end the loop's thread instead of reaching the wait, and raised
    again as ``KeyboardInterrupt`` once the wait has returned (``_ReportedProgress``)."""


class _ReportedProgress(TextProgressBar):
    """
    dask's progress through a computation, drawn as a bar of ``reporter``: the
    computation's tasks done, out of all of them. Like dask's own text bar it
    blocks until the computation ends. dask draws from its own event loop's
    thread, so the reporter is the one current where the bar was made.

    It is also the computation's checkpoint, as ``moseq2_common.report.checkpoint``
    is for a loop: once the person asks the step to stop (``Reporter.stop_requested``),
    the next redraw (dask's every 100 ms) raises ``StepStopped`` out of the wait,
    and once SIGTERM has reached the step (``moseq2_common.slurm.terminated``),
    ``KeyboardInterrupt``; the caller closes dask.
    """

    def __init__(self, futures, label, reporter=None):
        self._label = label
        self._reporter = reporter if reporter is not None else report.current()
        self._bar = None
        self._done = 0
        try:
            super().__init__(futures, complete=True)
        except _Terminated:
            raise KeyboardInterrupt from None

    def _draw_bar(self, remaining, all, **kwargs):
        if terminated():
            self._stopped(_Terminated())
        if self._reporter.stop_requested():
            self._stopped(StepStopped("Stopped."))
        if not all:
            return
        if self._bar is None:
            self._bar = self._reporter.progress(self._label, all, unit='tasks').__enter__()
        done = all - remaining
        if done > self._done:
            self._bar.advance(done - self._done)
            self._done = done

    def _draw_stop(self, **kwargs):
        if self._bar is not None:
            self._bar.__exit__(None, None, None)
            self._bar = None

    def _stopped(self, stopped):
        """Stop following the computation and raise ``stopped`` out of the wait."""
        if self._bar is not None:
            self._bar.__exit__(type(stopped), stopped, None)
            self._bar = None
        comm = getattr(self, 'comm', None)
        if comm is not None:
            comm.abort()
        raise stopped


def compute_svd(dask_array, mean, rank, client):
    """
    Runs Singular Vector Decomposition on the inputted frames.

    Args:
    dask_array (dask 2d-array): Reshaped input data array of shape (nframes x nfeatures)
    mean (numpy.array): Means of each row in dask_array.
    rank (int): Rank of the desired thin SVD decomposition.
    client (dask Client): Dask client to process batches.

    Returns:
    s (numpy.array): computed singular values (eigen-values).
    v (numpy.ndarray): computed principal components (eigen-vectors).
    mean (numpy.array): the mean of the frames.
    total_var (float): total variance captured by principal components.
    """

    _, s, v = lng.svd_compressed((dask_array - mean).astype('float64'), rank, n_power_iter=0, compute=True)

    # Compute total variance
    total_var = dask_array.var(ddof=1, axis=0).sum()
    futures = client.compute([s, v, mean, total_var])

    _ReportedProgress(futures, TRAINING_BAR)

    s, v, mean, total_var = client.gather(futures)
    return s, v, mean, total_var

def compute_explained_variance(s, nsamples, total_var):
    """
    Compute the explained variance and explained variance ratio contributed by each computed Principal Component.

    Args:
    s (numpy.array): computed singular values.
    nsamples (int): number of included samples.
    total_var (float): total variance captured by principal components.

    Returns:
    explained_variance (numpy.array): list of floats denoting the explained variance per PC.
    explained_variance_ratio (numpy.array): list of floats denoting the explained variance ratios per PC.
    """

    explained_variance = s ** 2 / (nsamples - 1)
    explained_variance_ratio = explained_variance / total_var

    return explained_variance, explained_variance_ratio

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


def _load_frames(f, h5_path, chunk_size=None):
    """
    Load a session's frames as float32, as a dask array when chunk_size is given and
    a numpy array otherwise.
    """
    if chunk_size is None:
        return f[h5_path][()].astype('float32')
    return da.from_array(f[h5_path], chunks=chunk_size).astype('float32')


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
    when ``use_fft`` is on. A module-level function, so dask can send it to its workers.

    Args:
    frames (numpy.ndarray): frames, shape (n, height, width).

    Returns:
    (numpy.ndarray): the magnitudes, same shape.
    """
    return np.fft.fftshift(np.abs(np.fft.fft2(frames)), axes=(1, 2))


def train_pca_dask(dask_array, use_fft, rank, client):
    """
    Train PCA using dask arrays, on the frames as they are.

    Args:
    dask_array (dask array): chunked frames to train PCA, as extraction saved them
    use_fft (bool): indicates whether to use 2d-FFT on images.
    rank (int): Matrix rank to use
    client (Dask.Client): client object to execute dask operations

    Returns:
    output_dict (dict): dictionary containing PCA training results.
    """

    # The frames as float32
    dask_array = dask_array.astype('float32')

    # Optionally apply FFT to training data
    if use_fft:
        report.current().status('Using FFT...')
        dask_array = dask_array.map_blocks(fft_magnitude, dtype='float32')

    # Reshape the data to 2D matrix
    dask_array = dask_array.reshape(len(dask_array), -1).astype('float32')

    # Compute mean to subtract from data later
    mean = dask_array.mean(axis=0)

    report.current().status('Computing SVD...')

    # Train the PCA
    s, v, mean, total_var = compute_svd(dask_array, mean, rank, client)

    report.current().status('Calculation complete...')

    # correct the sign of the singular vectors
    tmp = np.argmax(np.abs(v), axis=1)
    correction = np.sign(v[np.arange(len(v)), tmp])
    v *= correction[:, None]

    # Get explained variances
    explained_variance, explained_variance_ratio = compute_explained_variance(s, len(dask_array), total_var)

    # Pack computed values into output dictionary
    output_dict = {
        'components': v,
        'singular_values': s,
        'explained_variance': explained_variance,
        'explained_variance_ratio': explained_variance_ratio,
        'mean': mean
    }

    return output_dict


def apply_pca_local(pca_components, h5s, yamls, use_fft,
                    save_file, chunk_size, h5_path='/frames', verbose=False):
    """
    Project the input frame data by the transpose of the given PCs to obtain PCA Scores
    using local cluster/platform.

    Args:
    pca_components (numpy.array): array of computed Principal Components
    h5s (list): list of h5 files
    yamls (list): list of yaml files
    use_fft (bool): indicate whether to use 2D-FFT
    save_file (str): path to pca_scores filename to save
    chunk_size (int): size of chunks to process
    h5_path (str): path to frames within selected h5 file (default: '/frames')
    verbose (bool): print session names as they are being loaded.

    Returns:
    """

    with h5py.File(f'{save_file}.h5', 'w') as f_scores:
        for h5, yml in report.iterate(list(zip(h5s, yamls)), 'Computing scores'):
            report.checkpoint()
            uuid = _session_uuid(h5, yml, verbose)

            with h5py.File(h5, 'r') as f:
                frames = _load_frames(f, h5_path)

                # Apply FFT
                if use_fft:
                    frames = fft_magnitude(frames)

                # Reshape the data to 2D matrix
                frames = frames.reshape(-1, frames.shape[1] * frames.shape[2])

                scores = frames.dot(pca_components.T)
                _write_scores(f_scores, f, h5, uuid, scores, h5_path)


def apply_pca_dask(pca_components, h5s, yamls, use_fft,
                   save_file, chunk_size, client, h5_path='/frames', verbose=False):
    """
    Project input frame data by the transpose of the given PCs to obtain PCA Scores using distributed Dask cluster.

    Args:
    pca_components (numpy.array): array of computed Principal Components
    h5s (list): list of h5 files
    yamls (list): list of yaml files
    use_fft (bool): indicate whether to use 2D-FFT
    save_file (str): path to pca_scores filename to save
    chunk_size (int): size of chunks to process
    client (dask Client): initialized Dask Client object
    h5_path (str): path to frames within selected h5 file (default: '/frames')
    verbose (bool): print session names as they are being loaded.

    Returns:
    """

    futures = []
    uuids = []
    h5_file_pointers = []

    for h5, yml in report.iterate(list(zip(h5s, yamls)), 'Loading Data'):
        report.checkpoint()
        uuid = _session_uuid(h5, yml, verbose)
        h5p = h5py.File(h5, mode='r')
        frames = _load_frames(h5p, h5_path, chunk_size)

        # Apply FFT
        if use_fft:
            frames = frames.map_blocks(fft_magnitude, dtype='float32')

        # Reshape data to 2D and compute scores
        frames = frames.reshape(-1, frames.shape[1] * frames.shape[2])
        scores = frames.dot(pca_components.T)

        futures.append(scores)
        uuids.append(uuid)
        h5_file_pointers.append(h5p)

    # pin the batch size to the number of workers (assume each worker has enough RAM for one session)
    batch_size = len(client.scheduler_info()['workers'])

    with h5py.File(f'{save_file}.h5', 'w') as f_scores, report.progress(SCORES_BAR, len(futures)) as bar:

        batch_count = 0
        batches = range(0, len(futures), batch_size)
        for i in batches:
            # Setting up dask operations
            futures_batch = client.compute(futures[i:i+batch_size])
            uuids_batch = uuids[i:i+batch_size]
            h5s_batch = h5s[i:i+batch_size]

            keys = [tmp.key for tmp in futures_batch]
            batch_count += 1

            for future, result in as_completed(futures_batch, with_results=True):
                report.checkpoint()
                file_idx = keys.index(future.key)

                with h5py.File(h5s_batch[file_idx], mode='r') as f:
                    _write_scores(f_scores, f, h5s_batch[file_idx], uuids_batch[file_idx],
                                  result, h5_path)
                bar.advance()

    # once complete, close open h5 file pointers
    [h5p.close() for h5p in h5_file_pointers]

def get_changepoints_dask(changepoint_params, h5s, yamls, save_file, chunk_size, client, progress_bar=False,
                          h5_path='/frames', verbose=False):
    """
    Compute model-free changepoint block durations using random projections of each session's frames.

    Args:
    changepoint_params (dict): dict of changepoint parameters
    h5s (list): list of h5 files
    yamls (list): list of yaml files
    save_file (str): path to save changepoint files
    chunk_size (int): size of chunks to process in dask.
    client (dask Client): initialized Dask Client object
    progress_bar (bool): display progress bar
    h5_path (str): path to frames within selected h5 file (default: '/frames')
    verbose (bool): print session names as they are being loaded.

    Returns:
    """

    futures = []
    uuids = []
    rates = []
    h5_file_pointers = []
    nrps = changepoint_params.pop('rps')

    for h5, yml in report.iterate(list(zip(h5s, yamls)), 'Setting up calculation', show=not progress_bar):
        report.checkpoint()
        uuid = _session_uuid(h5, yml, verbose)
        h5p = h5py.File(h5, 'r')

        # Load timestamps, and stop here rather than inside the batch if they give no frame rate
        timestamps = get_timestamps(h5p, h5p[h5_path])
        frame_rate_from_timestamps(timestamps, f'{uuid} ({h5})', get_timestamp_unit(h5p))
        # the recording's own frame rate times its changepoints
        rate = frame_rate(h5p)

        frames = _load_frames(h5p, h5_path, chunk_size)
        frames = frames.reshape(-1, frames.shape[1] * frames.shape[2])

        # Compute random projections
        rps = dask.delayed(get_rps, pure=False)(frames, rps=nrps, normalize=True)

        # Compute changepoints delayed job
        cps = dask.delayed(get_changepoints, pure=True)(rps, timestamps=timestamps,
                                                        session=f'{uuid} ({h5})', **changepoint_params)

        futures.append(cps)
        uuids.append(uuid)
        rates.append(rate)
        h5_file_pointers.append(h5p)

    # pin the batch size to the number of workers (assume each worker has enough RAM for one session)
    batch_size = len(client.scheduler_info()['workers'])

    with h5py.File(f'{save_file}.h5', 'w') as f_cps, report.progress(CHANGEPOINTS_BAR, len(futures)) as bar:
        # the frame rate the sessions share; each session's own is an attribute of its cps
        if len(set(rates)) == 1:
            f_cps.create_dataset('metadata/fps', data=rates[0], dtype='float32')

        batch_count = 0

        batches = range(0, len(futures), batch_size)
        for i in batches:
            # Running dask job
            futures_batch = client.compute(futures[i:i+batch_size])
            uuids_batch = uuids[i:i+batch_size]
            rates_batch = rates[i:i+batch_size]
            keys = [tmp.key for tmp in futures_batch]

            batch_count += 1

            for future, result in as_completed(futures_batch, with_results=True):
                report.checkpoint()
                file_idx = keys.index(future.key)
                if result[0] is not None and result[1] is not None:
                    # Writing changepoints to h5 file as batches complete
                    f_cps.create_dataset(f'cps_score/{uuids_batch[file_idx]}', data=result[1],
                                         dtype='float32', compression='gzip')
                    cps = f_cps.create_dataset(f'cps/{uuids_batch[file_idx]}',
                                               data=result[0] / rates_batch[file_idx],
                                               dtype='float32', compression='gzip')
                    cps.attrs['fps'] = np.float32(rates_batch[file_idx])
                bar.advance()

    # once complete, close open h5 file pointers
    [h5p.close() for h5p in h5_file_pointers]
