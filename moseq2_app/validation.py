"""
The tests behind Extraction diagnostics (``moseq2_app.diagnostics.check_extractions``): a comparison of the
sessions' mean scalars that names a session far from the others (``FAR_FROM_OTHERS``), and per session the
share of frames dropped, with no animal, with the animal still, with the animal very small
(``SMALL_SHARE``) and whose scalars could not be measured. Each test is meant to name only sessions with
extreme values, so a project of ordinary recordings can have none.
"""
import numpy as np
import pandas as pd
from copy import deepcopy
from functools import lru_cache
from os.path import exists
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
    Count the number of frames where the animal is not found.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    missing_mouse_frames (int): Number of frames with recorded animal area ~= 0
    """

    return (scalar_df["area_px"] == 0).sum()


#: A frame's animal is very small when its area is under this share of the recording's median area (over the
#: frames where an animal was found). Over the 21 recordings of the walkthrough project (722,972 frames), at most
#: 0.37% of a recording's frames are under half its median area, so none reaches five percent; the earlier cut, two
#: standard deviations under the mean, puts about 2% of an ordinary recording's frames under it and named one.
SMALL_SHARE = 0.5


def count_frames_with_small_areas(scalar_df):
    """
    Count the frames where an animal is found and its area is under ``SMALL_SHARE`` of the recording's median area.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)

    Returns:
    corrupt_frames (int): Number of frames where the recorded animal area is too small
    """

    area = scalar_df["area_px"]
    found = area[area > 0]
    if found.empty:
        return 0
    return int(((area > 0) & (area < SMALL_SHARE * found.median())).sum())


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


#: The mean scalars the comparison looks at.
COMPARED = ['area_mm', 'length_mm', 'width_mm', 'height_ave_mm', 'velocity_2d_mm', 'velocity_3d_mm']
#: A session is far from the others when its most extreme mean, in robust standard deviations from the sessions'
#: median (``robust_z``), lies further than ordinary sessions reach in all but this share of projects of the same
#: size: so a project of ordinary recordings names none 19 times in 20. A fixed cut does not work: the median
#: absolute deviation of a few sessions is itself uncertain, so ordinary sessions reach 4 robust standard deviations
#: on one of six measures in 42% of projects of 10 and 27% of projects of 20. Over the 21 recordings of the
#: walkthrough project the cut is 5.4, and it names only the cabled clip (5.7, on width); the next is 3.4. The
#: earlier test, an elliptic envelope that names the most unusual tenth, named two there, and a chi-squared cut on
#: that envelope's robust distances named seven, since six measures' covariance fitted to 21 sessions makes
#: ordinary sessions look far.
FAR_FROM_OTHERS = 0.05
#: How many projects of ordinary sessions ``far_cut`` draws to find the cut.
_DRAWS = 2000


def robust_z(values):
    """
    How far each session's value lies from the sessions' median, in robust standard deviations (1.4826 times the
    median absolute deviation).

    Args:
    values (np.ndarray): one row per session, one column per measure; any axes before them are separate sets

    Returns:
    z (np.ndarray): the same shape, 0 in a column whose values are mostly equal, NaN where a value is
    """

    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values, axis=-2, keepdims=True)
    spread = 1.4826 * np.nanmedian(np.abs(values - median), axis=-2, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(spread > 0, (values - median) / spread, 0.0)
    return np.where(np.isnan(values), np.nan, z)


@lru_cache(maxsize=None)
def far_cut(sessions, measures=len(COMPARED)):
    """
    The robust distance (``robust_z``) past which a session is far from the others, among ``sessions`` compared on
    ``measures``: the one the most extreme of ordinary sessions (drawn from one bell-shaped spread) passes in
    ``FAR_FROM_OTHERS`` of projects that size. The draws are seeded, so the cut is the same every run.

    Args:
    sessions (int): how many sessions are compared
    measures (int): how many measures each is compared on

    Returns:
    cut (float): the cut, in robust standard deviations
    """

    rng = np.random.default_rng(0)
    most = np.abs(robust_z(rng.standard_normal((_DRAWS, sessions, measures)))).max(axis=(1, 2))
    return float(np.quantile(most, 1 - FAR_FROM_OTHERS))


def get_scalar_anomaly_sessions(scalar_df, status_dicts):
    """
    Flag the sessions whose mean of one of ``COMPARED`` lies further from the sessions' median, in robust standard
    deviations, than ``far_cut`` for this many sessions. With fewer than three there is nothing to compare against.

    Args:
    scalar_df (pd.DataFrame): dataframe that contains frame by frame scalar and syllable data (moseq_df/scalar_df)
    status_dicts (dict): stacked dictionary object containing all the sessions' flag status dicts.

    Returns:
    status_dicts (dict): stacked dictionary object containing updated scalar_anomaly flags.
    """

    mean_df = scalar_df.groupby('uuid').mean(numeric_only=True)
    if len(mean_df.index) < 3:
        return status_dicts
    z = np.abs(robust_z(mean_df[COMPARED].to_numpy()))
    far = np.nan_to_num(z, nan=0.0).max(axis=1) > far_cut(len(mean_df.index))
    for index, flagged in zip(mean_df.index, far):
        if flagged:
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

        # Get frames with the animal missing
        missing_percent = count_missing_mouse_frames(df) / len(df)
        if missing_percent >= 0.05:
            status_dicts[s]['missing'] = missing_percent

        # Get frames with the animal too small
        size_anomaly = count_frames_with_small_areas(df) / len(df)
        if size_anomaly >= 0.05:
            status_dicts[s]['size_anomaly'] = size_anomaly
            
        # Get corrupted frame ratio
        corrupted_percent = count_nan_rows(df) / len(df)
        if corrupted_percent >= 0.05:
            status_dicts[s]['corrupted'] = corrupted_percent

    return status_dicts
