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
from moseq2_common.frames import select_strel


def get_pca_paths(config_data, output_dir):
    """
    Helper function for changepoints_wrapper to perform data-path existence checks.
    Returns paths to saved pre-trained PCA components and PCA Scores files.

    Args:
    config_data (dict): dict of relevant PCA parameters (image filtering etc.)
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
    The changepoint settings in ``config_data``, as ``get_changepoints_dask`` takes them.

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


#: The Train PCA settings a components file carries (``write_trained_settings``): the filters, the height
#: range and FFT. The scores prepare each session's frames with these values, the ones the components were
#: trained on.
TRAINED_SETTINGS = ('gaussfilter_space', 'gaussfilter_time', 'medfilter_space', 'medfilter_time',
                    'tailfilter_shape', 'tailfilter_size', 'min_height', 'max_height', 'use_fft')

class TrainedSettingsError(StepInputError, ValueError):
    """The PCA components cannot be used with these settings: ``config.yaml`` sets one they were trained with to
    another value, or the components do not say what they were trained with."""


#: The attribute of the components ``.h5`` holding ``TRAINED_SETTINGS``, as one YAML text block.
SETTINGS_ATTRIBUTE = 'settings'


def write_trained_settings(h5, config_data):
    """Store the ``TRAINED_SETTINGS`` of ``config_data`` in the open components file ``h5``."""
    h5.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({key: config_data[key] for key in TRAINED_SETTINGS})


def read_trained_settings(pca_file):
    """
    The settings the components in ``pca_file`` were trained with (``TRAINED_SETTINGS``).

    Components trained by an earlier version with missing-data PCA, which filled in the parts of the mouse a mask
    hid, cannot be used: this version scores the frames as they are, not as those components saw them.

    Args:
    pca_file (str): path to the components file.

    Returns:
    (dict): each setting's trained value, as YAML holds it (lists for tuples).
    """
    with h5py.File(pca_file, 'r') as f:
        text = f.attrs.get(SETTINGS_ATTRIBUTE)
    if text is None:
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} do not say which settings they were trained with (filters, '
            'height range), so their scores and changepoints cannot be computed the same way. '
            'They were trained by MoSeq2 1.5.0 or earlier. Train PCA again: `moseq2 train-pca` (or the '
            'notebook\'s Train PCA step).'
        )
    stored = read_yaml(io.StringIO(text.decode() if isinstance(text, bytes) else text)) or {}
    if stored.get('missing_data'):
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} were trained with missing-data PCA, which filled in the parts of '
            'the mouse that cables or implants hid. This version has no missing-data PCA: it takes the extracted '
            'frames as they are, so these components cannot score them the way they were trained.',
            fix='train PCA again: `moseq2 train-pca` (or the notebook\'s Train PCA step).')
    missing = [key for key in TRAINED_SETTINGS if key not in stored]
    if missing:
        raise TrainedSettingsError(
            f'The PCA components in {pca_file} do not say which '
            f'{in_sentence(missing, below="of the {n} settings listed below")} they were trained with.',
            fix='train PCA again: `moseq2 train-pca` (or the notebook\'s Train PCA step).', items=missing)
    return {key: stored[key] for key in TRAINED_SETTINGS}


def trained_cleaning(pca_file):
    """
    How the components in ``pca_file`` were trained to see frames, as the scoring functions take it.

    Args:
    pca_file (str): path to the components file.

    Returns:
    use_fft (bool): indicates whether to use FFT
    clean_params (dict): dict of image filtering parameters
    """
    trained = read_trained_settings(pca_file)

    use_fft = trained['use_fft']
    if use_fft:
        report.current().status('Will use FFT...')

    clean_params = {
        'gaussfilter_space': trained['gaussfilter_space'],
        'gaussfilter_time': trained['gaussfilter_time'],
        'tailfilter': select_strel(trained['tailfilter_shape'], tuple(trained['tailfilter_size'])),
        'medfilter_time': trained['medfilter_time'],
        'medfilter_space': trained['medfilter_space'],
    }

    return use_fft, clean_params
