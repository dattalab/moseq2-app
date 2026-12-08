"""Reading the PC scores, and saving and loading models and their parameters.

``load_model`` reads a model file in the model's numbering of its syllables, the
one every step uses; ``load_dict`` reads any file these functions save, as saved.
"""

import os
import re
import h5py
import joblib
import scipy.io
import numpy as np
from copy import deepcopy
from cytoolz import first
from collections import OrderedDict
from moseq2_common.h5 import h5_to_dict
from moseq2_common.syllables import renumbered


def load_pcs(filename, var_name="features", load_groups=False, npcs=10):
    """
    Load the Principal Component Scores for modeling.

    The groups come from the caller (a project's ``config.yaml``); ``metadata["groups"]`` is filled here only
    from what a ``.mat`` or pickled scores file itself carries, and is empty otherwise.

    Args:
    filename (str): path to the file that contains PC scores
    var_name (str): key for pc scores in the h5 file
    load_groups (bool): read the groups a .mat scores file carries
    npcs (int): Number of PCs to load

    Returns:
    data_dict (OrderedDict): key-value pairs for keys being uuids and values being PC scores.
    metadata (OrderedDict): dictionary containing lists of index-aligned uuids and groups.
    """

    metadata = {
        "uuids": None,
        "groups": {},
    }

    if filename.endswith(".mat"):
        print("Loading data from matlab file")
        data_dict = load_data_from_matlab(filename, var_name, npcs)

        # convert the uuid list to something that will export easily...
        metadata["uuids"] = load_cell_string_from_matlab(filename, "uuids")
        if load_groups:
            metadata["groups"] = dict(
                zip(metadata["uuids"], load_cell_string_from_matlab(filename, "groups"))
            )
        else:
            metadata["groups"] = None

    elif filename.endswith((".z", ".pkl", ".p")):
        print("Loading data from pickle file")
        data_dict = joblib.load(filename)

        if not isinstance(data_dict, OrderedDict):
            data_dict = OrderedDict(data_dict)

        # Reading in PCs and associated groups
        if isinstance(first(data_dict.values()), tuple):
            print("Detected tuple")
            for k, v in data_dict.items():
                data_dict[k] = v[0][:, :npcs]
                metadata["groups"][k] = v[1]
        else:
            for k, v in data_dict.items():
                data_dict[k] = v[:, :npcs]

        metadata["uuids"] = list(data_dict)

    elif filename.endswith(".h5"):
        # Reading PCs from h5 file
        with h5py.File(filename, "r") as f:
            if var_name in f:
                tmp = f[var_name]

                # Reading in PCs into training dict
                if isinstance(tmp, h5py.Dataset):
                    data_dict = OrderedDict([(1, tmp[:, :npcs])])
                elif isinstance(tmp, h5py.Group):
                    data_dict = OrderedDict([(k, v[:, :npcs]) for k, v in tmp.items()])
                else:
                    raise IOError(f"{filename}'s {var_name} holds no scores. Check that it is the scores file "
                                  "Scores and changepoints wrote, and that var_name names its scores.")
            else:
                raise IOError(f"{filename} has no {var_name}. Check that it is the scores file Scores and "
                              "changepoints wrote, and that var_name names its scores (scores, by default).")

            # if all the h5 data keys are uuids, use them to store uuid information
            if all(map(is_uuid, data_dict)):
                metadata["uuids"] = list(data_dict)
            elif "metadata" in f:
                metadata["uuids"] = list(f["metadata"])
    else:
        raise ValueError("Did not understand filetype")

    return data_dict, metadata


def is_uuid(string):
    """
    Check to see if string is a uuid.

    Args:
    string (str): string containing a session uuid in the index file

    Returns:
    (bool): boolean to indicate if a string is a uuid.
    """
    regex = re.compile(
        r"^[a-f0-9]{8}-?[a-f0-9]{4}-?4[a-f0-9]{3}-?[89ab][a-f0-9]{3}-?[a-f0-9]{12}\Z",
        re.I,
    )
    match = regex.match(string)
    return bool(match)


def get_loglikelihoods(arhmm, data, groups, separate_trans, normalize=True):
    """
    Compute the log-likelihoods of the training sessions.

    Args:
    arhmm (ARHMM): the ARHMM model object.
    data (dict): dict object with UUID keys containing the PCS used for training.
    groups (list): list of assigned groups for all corresponding session uuids.
    separate_trans (bool): flag to compute separate log-likelihoods for each modeled group.
    normalize (bool): if set to True this function will normalize by frame counts in each session

    Returns:
    ll (list): list of log-likelihoods for the trained model
    """

    if separate_trans:
        ll = [
            arhmm.log_likelihood(v, group_id=g) for g, v in zip(groups, data.values())
        ]
    else:
        ll = [arhmm.log_likelihood(v) for v in data.values()]
    if normalize:
        ll = [l / len(v) for l, v in zip(ll, data.values())]

    return ll


def get_session_groupings(data_metadata, train_list, hold_out_list):
    """
    Create a list or tuple of assigned groups for training and (optionally) held out data.

    Args:
    data_metadata (dict): dict containing session group information
    all_keys (list): list of all corresponding included session uuids
    hold_out_list (list): list of held-out uuids

    Returns:
    groupings (tuple): 2-tuple containing lists of train groups
    and held-out groups (if held_out_list exists)
    """

    # Get held out groups
    hold_g = [data_metadata["groups"][k] for k in hold_out_list]
    train_g = [data_metadata["groups"][k] for k in train_list]

    # Ensure training groups were found before setting grouping
    if len(train_g) != 0:
        return train_g, hold_g
    return None


def save_dict(filename, obj_to_save=None):
    """
    Save dictionary to file.

    Args:
    filename (str): path to file where dict is being saved.
    obj_to_save (dict): dict to save.
    """

    # Parsing given file extension and saving model accordingly
    if filename.endswith(".mat"):
        print("Saving MAT file", filename)
        scipy.io.savemat(filename, mdict=obj_to_save)
    elif filename.endswith(".z"):
        print("Saving compressed pickle", filename)
        joblib.dump(obj_to_save, filename, compress=("zlib", 4))
    elif filename.endswith((".pkl", ".p")):
        print("Saving pickle", filename)
        joblib.dump(obj_to_save, filename, compress=0)
    elif filename.endswith(".h5"):
        print("Saving h5 file", filename)
        with h5py.File(filename, "w") as f:
            dict_to_h5(f, obj_to_save)
    else:
        raise ValueError("Did not understand filetype")


def load_dict(filename):
    """
    Load dictionary from file.

    Args:
        filename (str): path to file where dict is saved

    Returns:
        obj (dict): loaded dictionary
    """
    if filename.endswith(".h5"):
        return h5_to_dict(filename)
    elif filename.endswith(("pkl", "p", "z")):
        return joblib.load(filename)
    else:
        raise ValueError(f"Does not support filetype {os.path.splitext(filename)[1]}")


def load_model(filename):
    """A model file's contents (``load_dict``), its syllables in the model's numbering: a file fitted before fits
    renumbered their syllables is renumbered as it is read (``moseq2_common.syllables.renumbered``). What isn't a
    model file's contents comes back as ``load_dict`` reads it."""
    return renumbered(load_dict(filename))


def dict_to_h5(h5file, export_dict, path="/"):
    """
    Recursively save dicts to h5 file groups.

    Args:
    h5file (h5py.File): opened h5py File object.
    export_dict (dict): dictionary to save
    path (str): path within h5 to save to.

    Returns:
    """
    # https://codereview.stackexchange.com/questions/120802/recursively-save-python-dictionaries-to-hdf5-files-using-h5py
    for key, item in export_dict.items():
        # Parse key and value types, and load them accordingly
        if isinstance(key, (tuple, int)):
            key = str(key)
        if isinstance(item, str):
            item = item.encode("utf8")

        # Write dict item to h5 based on its data-type
        if isinstance(item, np.ndarray) and item.dtype == object:
            dt = h5py.special_dtype(vlen=np.array(item.flat[0]).dtype)
            h5file.create_dataset(path + key, item.shape, dtype=dt, compression="gzip")
            for tup, _ in np.ndenumerate(item):
                if item[tup] is not None:
                    h5file[path + key][tup] = np.array(item[tup]).ravel()
        elif isinstance(item, (np.ndarray, list)):
            h5file.create_dataset(path + key, data=item, compression="gzip")
        elif isinstance(item, (int, float, str, bytes)):
            h5file.create_dataset(path + key, data=item)
        elif isinstance(item, dict):
            dict_to_h5(h5file, item, path + key + "/")
        else:
            raise ValueError(f"Cannot save {type(item)} type")


def load_data_from_matlab(filename, var_name="features", npcs=10):
    """
    Load PC Scores from a specified variable column in a MATLAB file.

    Args:
    filename (str): path to MATLAB (.mat) file
    var_name (str): variable to load
    npcs (int): number of PCs to load.

    Returns:
    data_dict (OrderedDict): loaded dictionary of uuid and PC-score pairings.
    """

    data_dict = OrderedDict()

    with h5py.File(filename, "r") as f:
        # Loading PCs scores into training data dict
        if var_name in f:
            score_tmp = f[var_name]
            for i in range(len(score_tmp)):
                tmp = f[score_tmp[i][0]]
                score_to_add = tmp[()]
                data_dict[i] = score_to_add[:npcs, :].T

    return data_dict


def load_cell_string_from_matlab(filename, var_name="uuids"):
    """
    Load cell strings from MATLAB file.

    Args:
    filename (str): path to .mat file
    var_name (str): variable name to read

    Returns:
    return_list (list): list of selected loaded variables
    """

    return_list = []
    with h5py.File(filename, "r") as f:

        if var_name in f:
            tmp = f[var_name]

            # change unichr to chr for python 3
            for i in range(len(tmp)):
                tmp2 = f[tmp[i][0]]
                uni_list = ["".join(chr(c.item())) for c in tmp2]
                return_list.append("".join(uni_list))

    return return_list


# per Scott's suggestion
def copy_model(model_obj):
    """
    Return a deep copy of the ARHMM that doesn't contain the training data.

    Args:
    model_obj (ARHMM): model to copy.

    Returns:
    cp (ARHMM): copy of the model
    """

    tmp = []

    # make a deep copy of the data-less version
    for s in model_obj.states_list:
        tmp.append(s.data)
        s.data = None

    cp = deepcopy(model_obj)

    # now put the data back in the model for training

    for s, t in zip(model_obj.states_list, tmp):
        s.data = t

    return cp


def get_parameters_from_model(model):
    """
    Get parameter dictionary from model.

    Args:
    model (ARHMM): model to get parameters from.

    Returns:
    parameters (dict): dictionary containing all modeling parameters
    """

    init_obs_dist = model.init_emission_distn.hypparams

    # Loading transition graph(s)
    if hasattr(model, "trans_distns"):
        trans_dist = model.trans_distns[0]
    else:
        trans_dist = model.trans_distn

    ls_obj = dir(model.obs_distns[0])

    # Packing object parameters into a single dict
    parameters = {
        "kappa": trans_dist.kappa,
        "gamma": trans_dist.gamma,
        "alpha": trans_dist.alpha,
        "nu": np.nan,
        "max_states": trans_dist.N,
        "nu_0": init_obs_dist["nu_0"],
        "sigma_0": init_obs_dist["sigma_0"],
        "kappa_0": init_obs_dist["kappa_0"],
        "nlags": model.nlags,
        "mu_0": init_obs_dist["mu_0"],
        "model_class": model.__class__.__name__,
        "ar_mat": [obs.A for obs in model.obs_distns],
        "sig": [obs.sigma for obs in model.obs_distns],
    }

    if "nu" in ls_obj:
        parameters["nu"] = [obs.nu for obs in model.obs_distns]

    return parameters


def count_frames(data_dict):
    """The number of frames in ``data_dict``'s scores (each recording's array of frames by components) that
    are numbers in every component: the frames a fit is fitted to."""
    return int(sum(np.sum((~np.isnan(v)).all(axis=1)) for v in data_dict.values()))
