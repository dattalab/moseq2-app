"""
The tests behind Extraction diagnostics (``moseq2_app.diagnostics.check_extractions``): an outlier test
across the sessions' mean scalars, and per session the share of frames dropped, with no mouse, with the
mouse still, with the mouse too small and whose scalars could not be measured.
"""
import numpy as np
import pandas as pd
from copy import deepcopy
from os.path import exists
from sklearn.covariance import EllipticEnvelope
from moseq2_common.h5 import extraction_labels, h5_to_dict
from moseq2_common.timestamps import dropped_frames, read_timestamps


def count_nan_rows(scalar_df):
    """
    Count the number of rows with NaN scalar values.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    n_missing_frames (int): Number of frames with NaN computed scalar values.
    """

    return scalar_df.isnull().any(axis=1).sum()


def count_missing_mouse_frames(scalar_df):
    """
    Count the number of frames where the mouse is not found.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    missing_mouse_frames (int): Number of frames with recorded mouse area ~= 0
    """

    return (scalar_df["area_px"] == 0).sum()


def count_frames_with_small_areas(scalar_df):
    """
    Count the number of frames where the mouse area is more than 2 standard deviations below the mean mouse area.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    corrupt_frames (int): Number of frames where the recorded mouse area is too small
    """

    return (scalar_df["area_px"] < scalar_df["area_px"].mean() - 2 * scalar_df["area_px"].std()).sum()


#: The speed, in mm a frame, under which a frame counts as one where the animal barely moves. The extraction's
#: centroid is smoothed, so a resting animal's speed is small but not zero. Over the 20 recordings of the
#: walkthrough project (719,352 frames), 1.38% of frames were under 0.1 mm a frame in their 1.x extractions and
#: 3.73% in the version 2 ones, flagging two ordinary recordings at five percent; 0.05 puts 1.10% of the version 2
#: frames under it (0.057 matches the 1.x share), from 0.69% to 2.00% a recording.
STILL_SPEED_MM = 0.05


def count_stationary_frames(scalar_df):
    """
    Count the frames where the animal barely moves: its speed is under ``STILL_SPEED_MM``.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    motionless_frames (int): Number of frames where the animal barely moves
    """

    # the first frame has no previous position, so its speed is 0, or NaN when it has no animal
    return int((scalar_df["velocity_2d_mm"].iloc[1:] < STILL_SPEED_MM).sum())


def get_scalar_df(path_dict):
    """
    Compute a scalar dataframe that contains all the extracted sessions recorded scalar values along with their metadata.

    Args:
    path_dict (dict): dictionary of session folder names paired with their extraction paths

    Returns:
    scalar_df (pd.DataFrame): Ddataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)
    """

    scalar_dfs = []

    # Get scalar dicts for all the sessions
    for k, v in path_dict.items():
        if not v.endswith('.mp4'):
            continue
        # Get relevant extraction paths
        h5path = v[:-4] + '.h5'

        if not exists(h5path):
            print(f'No extraction for session {k}: {h5path} does not exist.')
            continue
        uuid, metadata = extraction_labels(h5path)

        tmp = h5_to_dict(h5path, path='scalars')
        tmp = {**tmp, 'uuid': uuid, 'group': 'default'}
        for mk in ['SessionName', 'SubjectName']:
            mv = metadata[mk]
            tmp[mk] = mv[0] if isinstance(mv, list) else mv

        sess_df = pd.DataFrame(tmp)
        scalar_dfs.append(sess_df)

    scalar_df = pd.concat(scalar_dfs)
    return scalar_df


def make_session_status_dicts(paths):
    """
    Return the flag status dicts for all the found completed extracted sessions. Additionally performs dropped frames test on all sessions.

    Args:
    paths (dict): path dict of session names paired with their mp4 paths.

    Returns:
    status_dicts (dict): stacked dictionary object containing all the sessions' flag status dicts.
    """

    status_dicts = {}

    # Get default flags
    flags = {
        'metadata': {},
        'scalar_anomaly': False,
        'dropped_frames': False,
        'corrupted': False,
        'stationary': False,
        'missing': False,
        'size_anomaly': False,
    }

    # Get flags
    for k, v in paths.items():
        if not v.endswith('.mp4'):
            continue

        h5path = v[:-4] + '.h5'

        if not exists(h5path):
            print(f'No extraction for session {k}: {h5path} does not exist.')
            continue

        uuid, metadata = extraction_labels(h5path)
        status_dicts[uuid] = deepcopy(flags)
        status_dicts[uuid]['metadata'] = metadata

        # Count dropped frames as PCA fills them, as a share of the frames the
        # recording would have had without them.
        try:
            timestamps, _ = read_timestamps(h5path, "milliseconds")
        except KeyError:
            print(f'{h5path} timestamps not found.')
            continue
        try:
            dropped = dropped_frames(timestamps)
        except ValueError as e:
            raise ValueError(f'{h5path}: {e}') from e
        share = dropped / max(len(timestamps) + dropped, 1)
        if share >= 0.05:
            status_dicts[uuid]['dropped_frames'] = share

    return status_dicts


def get_scalar_anomaly_sessions(scalar_df, status_dicts):
    """
    Detect outlier sessions using an EllipticEnvelope model based on a subset of their mean scalar values.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)
    status_dicts (dict): stacked dictionary object containing all the sessions' flag status dicts.

    Returns:
    status_dicts (dict): stacked dictionary object containing updated scalar_anomaly flags.
    """

    # Scalar values to measure
    val_keys = ['area_mm', 'length_mm', 'width_mm', 'height_ave_mm', 'velocity_2d_mm', 'velocity_3d_mm']

    mean_df = scalar_df.groupby('uuid').mean(numeric_only=True)

    try:
        outliers = EllipticEnvelope(random_state=0).fit_predict(mean_df[val_keys].to_numpy())
    except Exception as e:
        # create a list of inlier list that matches the mean_df.index length
        outliers = [1] * len(mean_df.index)

    # Get scalar anomalies based on quartile ranges
    for i, index in enumerate(mean_df.index):
        if outliers[i] == -1:
            status_dicts[index]['scalar_anomaly'] = True

    return status_dicts


def run_validation_tests(scalar_df, status_dicts):
    """
    run all the available extraction validation tests and updates the status_dicts flags accordingly.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)
    status_dicts (dict): stacked dictionary object containing all the sessions' flag status dicts.

    Returns:
    status_dicts (dict): stacked dictionary object containing all the sessions' updated flag status dicts.
    """

    sessionNames = list(scalar_df.uuid.unique())

    for s in sessionNames:
        df = scalar_df[scalar_df['uuid'] == s]

        # Count stationary frames
        stat_percent = count_stationary_frames(df) / len(df)
        if stat_percent >= 0.05:
            status_dicts[s]['stationary'] = stat_percent

        # Get frames with missing mouse
        missing_percent = count_missing_mouse_frames(df) / len(df)
        if missing_percent >= 0.05:
            status_dicts[s]['missing'] = missing_percent

        # Get frames with mouse sizes that are too small
        size_anomaly = count_frames_with_small_areas(df) / len(df)
        if size_anomaly >= 0.05:
            status_dicts[s]['size_anomaly'] = size_anomaly
            
        # Get corrupted frame ratio
        corrupted_percent = count_nan_rows(df) / len(df)
        if corrupted_percent >= 0.05:
            status_dicts[s]['corrupted'] = corrupted_percent

    return status_dicts
