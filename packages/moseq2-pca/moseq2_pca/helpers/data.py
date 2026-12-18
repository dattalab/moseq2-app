"""
Helper functions for reading and loading PCA data.
"""

import io

import h5py
from moseq2_common import report
from moseq2_common.yaml import dump_block_yaml, read_yaml
from moseq2_common.errors import in_sentence
from moseq2_common.records import StepInputError
from os.path import join, exists


def get_pca_paths(config_data, output_dir):
    """
    Helper function for changepoints_wrapper to perform data-path existence checks.
    Returns paths to saved pre-trained PCA components and PCA Scores files.

    Args:
    config_data (dict): the step's PCA settings
    output_dir (str): path to directory to store PCA data

    Returns:
    config_data (dict): updated config_data dict with the pc component and pc score paths
    pca_file_components (str): path to trained pca file
    pca_file_scores (str): path to pca_scores file
    """

    # Check if there is PCA file from config_data
    if config_data.get('pca_file', None) is not None:
        pca_file = config_data['pca_file']
    else:
        # Assume PCA file is in output_dir
        pca_file = join(output_dir, 'pca.h5')
        config_data['pca_file'] = pca_file

    if not exists(pca_file):
        raise IOError(f'Could not find PCA components file {pca_file}')

    # Get path to PCA Scores
    pca_file_scores = config_data.get('pca_file_scores', join(output_dir, 'pca_scores.h5'))
    config_data['pca_file_scores'] = pca_file_scores

    return config_data, pca_file, pca_file_scores

def changepoint_settings(config_data):
    """
    The changepoint settings in ``config_data``, as ``moseq2_pca.pca.util.find_changepoints`` takes them.

    Args:
    config_data (dict): config parameters

    Returns:
    changepoint_params (dict): dict of relevant changepoint parameters
    """
    return {
        'k': config_data['klags'],
        'sigma': config_data['sigma'],
        'peak_height': config_data['threshold'],
        'peak_neighbors': config_data['neighbors'],
        'rps': config_data['dims']
    }


#: The Train PCA settings a components file carries (``write_trained_settings``): whether it trained on each
#: frame's 2D Fourier transform. The scores prepare each session's frames the same way (``trained_fft``).
TRAINED_SETTINGS = ('use_fft',)

#: The settings an earlier version of Train PCA cleaned the frames with before training, which the components it
#: trained carry: Gaussian and median filters over each frame and over time, the tail filter and the height range.
#: This version trains and scores on the frames as extraction saved them, so components that carry any of these
#: are refused (``read_trained_settings``).
CLEANING_SETTINGS = ('gaussfilter_space', 'gaussfilter_time', 'medfilter_space', 'medfilter_time',
                     'tailfilter_shape', 'tailfilter_size', 'min_height', 'max_height')

#: What to do about components this version cannot score with.
TRAIN_AGAIN = 'train PCA again: `moseq2 train-pca` (or the notebook\'s Train PCA step).'

class TrainedSettingsError(StepInputError, ValueError):
    """The PCA components cannot be used with these settings: ``config.yaml`` sets one they were trained with to
    another value, or the components do not say what they were trained with, or they were trained on frames an
    earlier version cleaned first."""


#: The attribute of the components ``.h5`` holding ``TRAINED_SETTINGS``, as one YAML text block.
SETTINGS_ATTRIBUTE = 'settings'


def write_trained_settings(h5, config_data):
    """Store the ``TRAINED_SETTINGS`` of ``config_data`` in the open components file ``h5``."""
    h5.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({key: config_data[key] for key in TRAINED_SETTINGS})


def read_trained_settings(pca_file):
    """
    The settings the components in ``pca_file`` were trained with (``TRAINED_SETTINGS``).

    Components trained by an earlier version cannot be used when they were trained on frames it prepared in a way
    this version does not: with missing-data PCA, which filled in the parts of the animal a mask hid, or on frames it
    cleaned first (``CLEANING_SETTINGS``). This version trains and scores on the frames as extraction saved them.

    Args:
    pca_file (str): path to the components file.

    Returns:
    (dict): each setting's trained value, as YAML holds it.
    """
    with h5py.File(pca_file, 'r') as f:
        text = f.attrs.get(SETTINGS_ATTRIBUTE)
    if text is None:
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} do not say which settings they were trained with, so their scores '
            'cannot be computed the same way. They were trained by MoSeq2 1.5.0 or earlier. Train PCA again: '
            '`moseq2 train-pca` (or the notebook\'s Train PCA step).'
        )
    stored = read_yaml(io.StringIO(text.decode() if isinstance(text, bytes) else text)) or {}
    if stored.get('missing_data'):
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} were trained with missing-data PCA, which filled in the parts of '
            'the animal that cables or implants hid. This version has no missing-data PCA: it takes the extracted '
            'frames as they are, so these components cannot score them the way they were trained.',
            fix=TRAIN_AGAIN)
    cleaned = [f'{key} {stored[key]}' for key in CLEANING_SETTINGS if key in stored]
    if cleaned:
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} were trained by an earlier version of MoSeq2, on frames it cleaned '
            f'first with {in_sentence(cleaned, below="the {n} settings listed below")}. This version trains and '
            'scores on the extracted frames as they are, with no filters and no height range, so these components '
            'cannot score them the way they were trained.',
            fix=TRAIN_AGAIN, items=cleaned)
    missing = [key for key in TRAINED_SETTINGS if key not in stored]
    if missing:
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} do not say which '
            f'{in_sentence(missing, below="of the {n} settings listed below")} they were trained with.',
            fix=TRAIN_AGAIN, items=missing)
    return {key: stored[key] for key in TRAINED_SETTINGS}


def trained_fft(pca_file):
    """
    Whether the components in ``pca_file`` were trained on each frame's 2D Fourier transform, so the scores take the
    transform of each frame too.

    Args:
    pca_file (str): path to the components file.

    Returns:
    use_fft (bool): whether to score each frame's Fourier transform.
    """
    use_fft = read_trained_settings(pca_file)['use_fft']
    if use_fft:
        report.current().status('Will use FFT...')
    return use_fft
