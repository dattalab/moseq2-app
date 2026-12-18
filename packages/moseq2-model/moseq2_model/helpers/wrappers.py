"""The work of fitting a model to scores already read, and of labelling scores with a model.

``fit_scores`` fits the AR-HMM to each recording's scores and returns what the
model file holds, its syllables numbered by how many times each occurs
(``moseq2_common.syllables``); ``label_scores`` labels scores with a fitted
model's contents, in the model's numbering.
Neither reads or writes a file: the file layer (``moseq2_model.steps``) does.
"""

import os
from os.path import basename, dirname, splitext

import numpy as np
from cytoolz import valmap

from moseq2_common import report
from moseq2_common.errors import with_list
from moseq2_model import stages
from moseq2_common.syllables import renumbered
from moseq2_model.helpers.data import (
    get_heldout_data_splits,
    get_training_data_splits,
    prepare_model_metadata,
)
from moseq2_model.train.models import ARHMM
from moseq2_model.train.saves import FitSave, scores_digest
from moseq2_model.train.util import apply_model, run_e_step, train_model
from moseq2_model.util import (
    copy_model,
    count_frames,
    get_loglikelihoods,
    get_parameters_from_model,
    get_session_groupings,
)

# The extensions save_dict can write a model or applied-model file as.
MODEL_EXTENSIONS = [".p", ".pkl", ".z", ".mat", ".h5"]


def prepare_output_file(dest_file):
    """
    Check that a model file can be written at dest_file before any work starts.

    Creates its folder if needed. Raises ValueError if the extension is not
    one save_dict writes, and PermissionError if the folder is not writable;
    both are real errors rather than asserts, so they hold under ``python -O``.

    Args:
    dest_file (str): path the model or applied-model file will be saved to.
    """
    dest_file = os.path.abspath(dest_file)
    extension = splitext(basename(dest_file))[-1]
    if extension not in MODEL_EXTENSIONS:
        found = f"'{extension}'" if extension else "no extension"
        raise ValueError(with_list(
            f"Cannot save to {dest_file}: it has {found}, and a model file must end in one of the "
            f"{len(MODEL_EXTENSIONS)} extensions listed below. Run again with a path that ends in one of them, for "
            "example model.p.", MODEL_EXTENSIONS))
    os.makedirs(dirname(dest_file), exist_ok=True)

    if not os.access(dirname(dest_file), os.W_OK):
        raise PermissionError(
            f"Cannot save to {dest_file}: you do not have permission to "
            f"write to the folder {dirname(dest_file)}. Choose a path in a folder you "
            "can write to, or change that folder's permissions, and run again."
        )


def fit_scores(data_dict, groups, settings, *, target_frames=None, fps=30.0, save_file=None):
    """
    Fit the AR-HMM to each recording's scores, and return what the model file holds.

    Kappa starts at ``settings["kappa"]`` when it is set, and stays there; else it starts at the number of
    frames and, after every round, moves the median syllable length toward ``target_frames``
    (``moseq2_model.train.util.train_model``). The fit ends by renumbering its syllables by how many times each
    occurs in its labels, the one that occurs most numbered 0, with everything indexed by syllable reordered to
    match and the original numbers recorded (``moseq2_common.syllables.renumbered``).

    Args:
    data_dict (OrderedDict): each recording's scores (frames by components), by uuid, in the order to fit them.
    groups (dict): each recording's group, by uuid.
    settings (dict): ``FitOptions``' values.
    target_frames (float or None): the median syllable length to aim for, in frames.
    fps (float): frames per second, for the status lines' seconds.
    save_file (path or None): where the fit keeps its save (``moseq2_model.train.saves``), continuing from a
        save there of a fit with the same settings on the same scores; no save when None. The save is left in
        place: the caller removes it once the model is written.

    Returns:
    contents (dict): ``loglikes``, ``labels``, ``keys``, ``heldout_ll``, ``model_parameters``,
        ``run_parameters``, ``metadata`` (``uuids`` and ``groups``), ``model``, ``hold_out_list``, ``train_list``,
        ``train_ll``, ``expected_states``, ``whitening_parameters``, ``kappa_history``, ``median_history`` and
        ``renumbered``.
    """
    report.current().status(stages.SETTING_UP)
    fixed = settings.get("kappa") is not None
    config_data = {**settings, "kappa": settings["kappa"] if fixed else count_frames(data_dict)}
    data_metadata = {"uuids": list(data_dict), "groups": dict(groups)}

    data_dict, model_parameters, train_list, hold_out_list, whitening_parameters = prepare_model_metadata(
        data_dict, data_metadata, config_data
    )

    if config_data["hold_out"]:
        train_data, test_data = get_heldout_data_splits(data_dict, train_list, hold_out_list)
    elif config_data["percent_split"] > 0:
        # not holding out recordings: each recording's last percent_split percent is the validation data
        train_data, test_data = get_training_data_splits(config_data["percent_split"] / 100, data_dict)
    else:
        train_data, test_data = data_dict, None

    arhmm = ARHMM(data_dict=train_data, silent=True, **model_parameters)
    save = None
    if save_file is not None:
        save = FitSave(save_file, {**settings, "target_frames": target_frames, "fps": fps},
                       scores_digest(train_data, groups), config_data["num_iter"])
    arhmm, loglikes, labels, kappa_history, median_history = train_model(
        arhmm, config_data["num_iter"], target_frames=None if fixed else target_frames, fps=fps, save=save
    )

    groupings = get_session_groupings(data_metadata, train_list, hold_out_list)
    train_ll = get_loglikelihoods(arhmm, train_data, groupings[0], config_data["separate_trans"])
    heldout_ll = []
    if config_data["hold_out"]:
        heldout_ll = get_loglikelihoods(arhmm, test_data, groupings[1], config_data["separate_trans"])

    return renumbered({
        "loglikes": loglikes,
        "labels": labels,
        "keys": list(arhmm._session_order),
        "heldout_ll": heldout_ll,
        "model_parameters": get_parameters_from_model(arhmm),
        "run_parameters": {**settings, "target_frames": target_frames, "fps": fps},
        "metadata": data_metadata,
        "model": copy_model(arhmm) if config_data.get("save_model", True) else None,
        "hold_out_list": hold_out_list,
        "train_list": train_list,
        "train_ll": train_ll,
        "expected_states": run_e_step(arhmm) if config_data["e_step"] else None,
        "whitening_parameters": whitening_parameters,
        "kappa_history": kappa_history,
        "median_history": median_history,
    })


def label_scores(model_data, data_dict, groups):
    """
    Label each recording's scores with a fitted model, and return the labels by uuid.

    Each recording's labels start with ``nlags`` frames of -5, as a fit's do.

    Args:
    model_data (dict): a model file's contents, with its ``model`` and ``whitening_parameters``.
    data_dict (OrderedDict): each recording's scores, by uuid.
    groups (dict): each recording's group, by uuid; a model fitted with each group's own transitions labels a
        recording with its group's.

    Returns:
    labels (OrderedDict): each recording's labels, by uuid.
    """
    syllables = apply_model(
        model_data["model"],
        model_data["whitening_parameters"],
        data_dict,
        {"uuids": list(data_dict), "groups": dict(groups)},
        model_data["run_parameters"]["whiten"],
    )
    nlags = model_data["run_parameters"].get("nlags", 3)
    return valmap(lambda v: np.concatenate(([-5] * nlags, v)), syllables)
