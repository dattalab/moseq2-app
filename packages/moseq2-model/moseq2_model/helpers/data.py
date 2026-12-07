"""
Preparing the scores for a fit: whitening, holding out recordings or frames, and the model's parameters.
"""

import click
import random
import warnings
import numpy as np
from collections import OrderedDict
from moseq2_model.util import count_frames
from moseq2_model.train.util import whiten_all, whiten_each


def prepare_model_metadata(data_dict, data_metadata, config_data):
    """
    Set model training metadata parameters, whiten data, split data and return list of heldout keys if applicable, and update all dictionaries.

    Args:
    data_dict (OrderedDict): loaded data dictionary.
    data_metadata (OrderedDict): loaded metadata dictionary.
    config_data (dict): dictionary containing all modeling parameters.

    Returns:
    data_dict (OrderedDict): optionally whitened and updated data dictionary.
    model_parameters (dict): model parameters used to initialize the ARHMM
    train_list (list): list of session uuids to include for training.
    hold_out_list (list): list of session uuids to hold out (if hold_out == True)
    """

    if config_data["kappa"] is None:
        # kappa starts at the number of frames
        config_data["kappa"] = count_frames(data_dict)

    # Optionally hold out sessions for testing
    if config_data["hold_out"] and len(data_dict) >= config_data["nfolds"]:
        click.echo(f"Will hold out 1 fold of {config_data['nfolds']}")

        if config_data["hold_out_seed"] >= 0:
            # Select repeatable random sessions to hold out
            click.echo(f"Settings random seed to {config_data['hold_out_seed']}")
            rnd = random.Random(config_data["hold_out_seed"])
        else:
            # Holding out sessions randomly
            warnings.warn(
                "Random seed not set, will choose a different test set each time this is run..."
            )
            rnd = random
        # sample all uuids, split into nfolds
        splits = np.array_split(
            rnd.sample(list(data_dict), len(data_dict)), config_data["nfolds"]
        )

        # Make list of held out session uuids
        hold_out = list(splits[0])
        # Put remainder of the data in the training set
        train = list(np.concatenate(splits[1:]))
        click.echo("Holding out " + str(hold_out))
        click.echo("Training on " + str(train))
    else:
        click.echo("Training model on all sessions")
        # Set train list to all the uuids
        config_data["hold_out"] = False
        hold_out = []
        train = list(data_dict)

    # Pack all the modeling parameters into a single dict
    model_parameters = {
        "gamma": config_data["gamma"],
        "alpha": config_data["alpha"],
        "kappa": config_data["kappa"],
        "nlags": config_data["nlags"],
        "robust": config_data["robust"],
        "max_states": config_data["max_states"],
        "separate_trans": config_data["separate_trans"],
    }

    # Adding groups to modeling parameters to compute separate transition graphs
    if config_data["separate_trans"]:
        model_parameters["groups"] = {k: data_metadata["groups"][k] for k in train}

    # Whiten the data
    whitening_parameters = None
    if config_data["whiten"][0].lower() == "a":
        click.echo("Whitening the training data using the whiten_all function")
        # in this case, whitening_parameters is a single tuple. The mean and covariance come from
        # the frames the model trains on, so held-out sessions and validation frames do not shape them.
        data_dict, whitening_parameters = whiten_all(
            data_dict, fit_on=_training_frames(data_dict, train, config_data)
        )
    elif config_data["whiten"][0].lower() == "e":
        click.echo("Whitening the training data using the whiten_each function")
        # in this case, whitening_parameters is a dictionary of parameters
        data_dict, whitening_parameters = whiten_each(data_dict)
    else:
        click.echo("Not whitening the data")

    # Applying Additive White Gaussian Noise
    if config_data["noise_level"] > 0:
        click.echo(f'Using {config_data["noise_level"]} STD AWGN.')
        for k, v in data_dict.items():
            data_dict[k] = v + np.random.randn(*v.shape) * config_data["noise_level"]

    return data_dict, model_parameters, train, hold_out, whitening_parameters


def _training_frames(data_dict, train_list, config_data):
    """
    Select the frames the model trains on.

    Args:
    data_dict (OrderedDict): uuid to PC score key-value pairs for all data included in the model.
    train_list (list): uuids of the training sessions.
    config_data (dict): modeling parameters; with hold_out off, a percent_split above 0 keeps the part of
        each session before its validation frames.

    Returns:
    training_data (OrderedDict): uuid to PC score key-value pairs of the training frames.
    """

    training_data = OrderedDict((k, data_dict[k]) for k in train_list)
    if not config_data["hold_out"] and config_data.get("percent_split", 0) > 0:
        training_data, _ = get_training_data_splits(config_data["percent_split"] / 100, training_data)
    return training_data


def get_heldout_data_splits(data_dict, train_list, hold_out_list):
    """
    Split data by session UUIDs into training and held out datasets.

    Args:
    data_dict (OrderedDict): dictionary of all PC scores included in the model
    train_list (list): list of keys included in the training data
    hold_out_list (list): list of keys included in the held out data

    Returns:
    train_data (OrderedDict): dictionary of uuid to PC score key-value pairs for uuids in train_list
    test_data (OrderedDict): dictionary of uuids to PC score key-value pairs for uuids in hold_out_list.
    """

    # Getting OrderedDicts of the training, and testing/held-out data
    train_data = OrderedDict((i, data_dict[i]) for i in train_list)
    test_data = OrderedDict((i, data_dict[i]) for i in hold_out_list)

    return train_data, test_data


def get_training_data_splits(split_frac, data_dict):
    """
    Split the data into a training and held out dataset by splitting each session by some fraction `percent_split`.

    Args:
    split_frac (float): fraction of each session, taken from its end, held out as validation data; the frames before it are the training data.
    data_dict (OrderedDict): dict of uuid-PC Score key-value pairs for all data included in the model.

    Returns:
    training_data (OrderedDict): the split percentage of the training data.
    validation_data (OrderedDict): the split percentage of the validation data
    """

    if not 0 < split_frac < 1:
        raise ValueError('split_frac must be strictly between 0 and 1')

    training_data = OrderedDict()
    validation_data = OrderedDict()

    for k, v in data_dict.items():
        # Hold out the end of the session, sized as sklearn's train_test_split(test_size=split_frac) sized it
        n_train = len(v) - int(np.ceil(len(v) * split_frac))
        training_X, testing_X = v[:n_train], v[n_train:]

        # Setting training data key-value pair
        training_data[k] = training_X

        # Setting validation data key-value pair
        validation_data[k] = testing_X

    return training_data, validation_data
