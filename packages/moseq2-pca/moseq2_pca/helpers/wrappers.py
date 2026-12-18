"""
Wrapper functions for PCA.

Each wrapper is one computation's work: it reads the extractions one at a time, computes with numpy on the
computer it runs on, the math library's threads set to the step's cores (``config_data['cores']``,
``moseq2_pca.options.step_cores``), and writes its ``.h5`` (``moseq2_pca.pca.util``). What it is doing goes to the
running step's reporter (``moseq2_common.report.current``).
"""

import os
import h5py
import click
import warnings
import numpy as np
from moseq2_common.h5 import h5_to_dict
from moseq2_common import report
from moseq2_pca.viz import plot_pca_results, changepoint_dist
from os.path import abspath, join, exists, splitext, basename, dirname
from moseq2_pca.helpers.data import changepoint_settings, get_pca_paths, trained_fft, write_trained_settings
from moseq2_pca.pca.util import compute_scores, find_changepoints, train_components
from moseq2_pca.util import find_extractions, check_frame_shapes, check_frames_match_pca, check_pixel_sizes


def load_and_check_data(input_dir, output_dir, config_data):
    """
    Find the sessions' extractions, then stop when their frames are not all one size or were not all cut at one
    scale (``check_frame_shapes``, ``check_pixel_sizes``).

    Args:
    input_dir (str or list): the sessions: a folder to search for extracted h5 files, or the sessions' h5 files
        in the order to read them (``moseq2_pca.util.find_extractions``)
    output_dir (str): directory name to save pca results

    Returns:
    output_dir (str): output directory path
    h5s (list): list of found h5 files
    yamls (list): list of corresponding yaml files
    dicts (list): list of corresponding metadata.json files
    """
    # Set up output directory
    output_dir = abspath(output_dir)
    if not exists(output_dir):
        os.makedirs(output_dir)

    h5s, dicts, yamls = find_extractions(input_dir)

    check_frame_shapes(h5s, dicts, config_data.get('h5_path', '/frames'))
    check_pixel_sizes(h5s, dicts)

    return output_dir, h5s, dicts, yamls

def train_pca_wrapper(input_dir, config_data, output_dir, output_file):
    """
    Wrapper function to train PCA.

    Args:
    input_dir (str or list): the sessions, a folder or h5 files (``load_and_check_data``)
    config_data (dict): the step's PCA settings
    output_dir (str): path to directory to store PCA data
    output_file (str): pca model filename

    Returns:
    config_data (dict): updated config_data variable to write back in GUI API
    """

    # Get training data
    output_dir, h5s, dicts, yamls = load_and_check_data(input_dir, output_dir, config_data)

    # Setting path to PCA config file
    save_file = join(output_dir, output_file)

    # Edge Case: Handling pre-existing PCA file
    if not config_data.get('overwrite_pca_train', False):
        if exists(f'{save_file}.h5'):
            click.echo(f'The file {save_file}.h5 already exists.\nWould you like to overwrite it? [y -> yes, n -> no]\n')
            ow = input()
            if ow.lower() != 'y':
                return config_data

    output_dict = train_components(h5s, config_data['rank'], use_fft=config_data['use_fft'],
                                   train_on_subset=config_data.get('train_on_subset', 1),
                                   h5_path=config_data['h5_path'], chunk_size=config_data['chunk_size'],
                                   cores=config_data.get('cores'))

    # Plotting training results
    plot_pca_results(output_dict, save_file, output_dir)

    # Saving PCA to h5 file, with the settings it was trained with
    with h5py.File(f'{save_file}.h5', 'w') as f:
        for k, v in output_dict.items():
            f.create_dataset(k, data=v, compression='gzip', dtype='float32')
        write_trained_settings(f, config_data)

    config_data['pca_file'] = f'{save_file}.h5'

    return config_data

def apply_pca_wrapper(input_dir, config_data, output_dir, output_file):
    """
    Wrapper function to obtain PCA Scores.

    Args:
    input_dir (str or list): the sessions, a folder or h5 files (``load_and_check_data``)
    config_data (dict): the step's PCA settings
    output_dir (str): path to directory to store PCA data
    output_file (str): pca model filename

    Returns:
    config_data (dict): updated config_data variable to write back in GUI API
    success (bool): flag to indicate whether the PCA scores were computed successfully
    """

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # Set up data
    output_dir, h5s, dicts, yamls = load_and_check_data(input_dir, output_dir, config_data)

    # Set path to PCA Scores file
    save_file = join(output_dir, output_file)

    # Handling pre-existing PCA file
    # no intended pca overwrite
    if not config_data.get('overwrite_pca_apply', False):
        if exists(f'{save_file}.h5'):
            click.echo(
                f'The file {save_file}.h5 already exists.\nWould you like to overwrite it? [y -> yes, n -> no]\n')
            ow = input()
            if ow.lower() != 'y':
                return config_data, False

    # Get path to trained PCA file to load PCs from
    config_data, pca_file, pca_file_scores = get_pca_paths(config_data, output_dir)

    report.current().status(f'Loading PCs from {pca_file}')
    with h5py.File(config_data['pca_file'], 'r') as f:
        pca_components = f[config_data['pca_path']][()]

    # Every session's frames must be the size the components were trained on
    check_frames_match_pca(h5s, dicts, pca_components, config_data['pca_file'],
                           config_data.get('h5_path', '/frames'))

    # Whether the components were trained on each frame's Fourier transform
    use_fft = trained_fft(pca_file)

    compute_scores(pca_components=pca_components, h5s=h5s, yamls=yamls, use_fft=use_fft, save_file=save_file,
                   h5_path=config_data['h5_path'], chunk_size=config_data['chunk_size'],
                   cores=config_data.get('cores'), verbose=config_data['verbose'])

    config_data['pca_file_scores'] = save_file + '.h5'
    return config_data, True

def compute_changepoints_wrapper(input_dir, config_data, output_dir, output_file):
    """
    Wrapper function to compute model-free Changepoints.

    Args:
    input_dir (str or list): the sessions, a folder or h5 files (``load_and_check_data``)
    config_data (dict): the step's PCA settings
    output_dir (str): path to directory to store PCA data
    output_file (str): pca model filename

    Returns:
    config_data (dict): updated config_data variable to write back in GUI API
    """

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # Get loaded h5s and yamls
    output_dir, h5s, dicts, yamls = load_and_check_data(input_dir, output_dir, config_data)

    # Set path to changepoints
    save_file = join(output_dir, output_file)

    # Get paths to PCA, PCA Scores file
    config_data, pca_file, pca_file_scores = get_pca_paths(config_data, output_dir)

    # The changepoints come from random projections of each session's frames
    changepoint_params = changepoint_settings(config_data)

    find_changepoints(changepoint_params, h5s=h5s, yamls=yamls, save_file=save_file, h5_path=config_data['h5_path'],
                      chunk_size=config_data['chunk_size'], cores=config_data.get('cores'),
                      verbose=config_data['verbose'])

    # Read Changepoints from saved file
    with h5py.File(f'{save_file}.h5', 'r') as f:
        cps = h5_to_dict(f, 'cps')

    # add change point path to config file
    config_data['changepoint_file'] = save_file + '.h5'
    # Plot and save Changepoint PDF histogram
    block_durs = np.concatenate([np.diff(cp, axis=0) for k, cp in cps.items()])
    out = changepoint_dist(block_durs, headless=True)
    if out:
        fig, _ = out
        fig.savefig(f'{save_file}_dist.png')
        fig.savefig(f'{save_file}_dist.pdf')
        fig.close('all')

    return config_data

def clip_scores_wrapper(pca_file, clip_samples, from_end=False):
    """
    Clip PCA scores from the beginning or end overwriting the original results.

    Args:
    pca_file (str): Path to PCA scores.
    clip_samples (int): number of samples to clip from beginning or end
    from_end (bool): if true clip from end rather than beginning
    """

    with h5py.File(pca_file, 'r') as f:
        store_dir = dirname(pca_file)
        base_filename = splitext(basename(pca_file))[0]
        new_filename = join(store_dir, f'{base_filename}_clip.h5')

        with h5py.File(new_filename, 'w') as f2:
            f.copy('/metadata', f2)
            for key in report.iterate(list(f['/scores'].keys()), 'Copying data'):
                if from_end:
                    f2[f'/scores/{key}'] = f[f'/scores/{key}'][:-clip_samples]
                    f2[f'/scores_idx/{key}'] = f[f'/scores_idx/{key}'][:-clip_samples]
                else:
                    f2[f'/scores/{key}'] = f[f'/scores/{key}'][clip_samples:]
                    f2[f'/scores_idx/{key}'] = f[f'/scores_idx/{key}'][clip_samples:]
