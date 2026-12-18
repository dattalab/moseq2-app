"""ARHMM utility functions: the fitting loop, the labels, applying a model, whitening.

``train_model`` runs a fit's rounds (Gibbs sweeps). After each one it measures
the labels' median syllable length (``median_syllable_frames``) and, when the
fit aims for a syllable length, multiplies kappa by that length over the
median, so the next round's syllables move toward it. A round that leaves any
of the model's parameters not a number (NaN) stops the fit (``FitNaNError``).
"""

import numpy as np
from functools import partial
from cytoolz import valmap, itemmap
from collections import OrderedDict, defaultdict
from moseq2_common.errors import ExpectedError, in_sentence
from moseq2_common.report import checkpoint, current, progress
from moseq2_model import stages

# Importing jax, as jax_moseq does, draws from numpy's global random generator. The project layer imports this
# module on a fit's first use rather than when it is imported, so the generator's state is put back: a fit seeded
# with ``np.random.seed`` draws the same sampler seed whether or not jax was imported before (``ARHMM``'s ``seed``).
_before_jax = np.random.get_state()
from jax_moseq.utils import check_for_nans  # noqa: E402 -- between taking and putting back the state
np.random.set_state(_before_jax)
del _before_jax

from moseq2_model.train.backend import use_compile_cache  # noqa: E402

use_compile_cache()

#: The progress bar of a fit's rounds, as the command line shows it (W31).
FIT_BAR = "Fitting the model"

#: How many rounds apart a fit says how long its syllables last (W32).
REPORT_EVERY = 25

#: What each of the model's parameters and states is, as a message names it.
PARAMETER_WORDS = {
    "Ab": "movement dynamics (Ab)",
    "Q": "noise (Q)",
    "nu": "noise tails (nu)",
    "pi": "transition probabilities (pi)",
    "betas": "syllable frequencies (betas)",
    "z": "syllable labels (z)",
    "tau": "frame weights (tau)",
    "x": "scores (x)",
}

#: Where to report a fit that keeps stopping.
ISSUES = "https://github.com/dattalab/moseq2-app/issues"


class FitNaNError(ExpectedError):
    """A round of fitting left some of the model's parameters not numbers (NaN), so the fit stopped (W39).

    ``round`` is the round that did it, ``total`` the rounds the fit was to run, ``parameter`` what went NaN in
    words (one, or a list of them: more than two are listed last, one per line), and ``log`` where the fit's output
    is, for a report.
    """

    def __init__(self, round, total, parameter, log=None):
        self.round = round
        self.total = total
        self.parameter = parameter
        self.log = log
        names = [parameter] if isinstance(parameter, str) else list(parameter)
        where = log or "this command's output"
        report = f"If it stops at the same round, please report it at {ISSUES} with the fit's log, {where}."
        # The fixes' second halves are Claude's drafts, for John: leaving a recording out puts Train PCA, and
        # Scores and changepoints after it, out of date, and Fit model waits for both.
        super().__init__(
            f"The fit stopped at round {round} of {total}: the model's "
            f"{in_sentence(names, below='parameters listed below')} stopped being numbers (NaN). The model from "
            "before is kept.",
            fix="run Extraction diagnostics and leave out any recording it flags, then run Train PCA and Scores "
                f"and changepoints again before fitting again. {report}",
            command_line_fix="run `moseq2 check-extractions` and leave out any recording it flags (`moseq2 setup "
                             "--exclude RECORDING`), then run `moseq2 train-pca` and `moseq2 "
                             f"scores-and-changepoints` again before `moseq2 fit-model`. {report}", items=names)

    def with_log(self, log):
        """The same error, naming ``log`` as the fit's log."""
        return FitNaNError(self.round, self.total, self.parameter, log=log)


def _parameter(path):
    """A NaN's place in the model (``("params", "Ab")``) in words."""
    name = str(path[-1]) if path else "state"
    return PARAMETER_WORDS.get(name, name)


def check_model_for_nans(model, sweep, num_iter):
    """Raise ``FitNaNError`` if the backend's model state holds any NaN after round ``sweep`` of ``num_iter``.

    Runs ``jax_moseq.utils.check_for_nans`` on the jax-moseq model dictionary, the same check keypoint-moseq
    makes after each resampling step. A model without a ``model_dict`` (a stand-in in a test) is not checked.
    """
    state = getattr(model, "model_dict", None)
    if state is None:
        return
    any_nans, nan_info, _ = check_for_nans(state)
    if not any_nans:
        return
    names = list(dict.fromkeys(_parameter(path) for path, _ in nan_info))
    raise FitNaNError(sweep, num_iter, names)


def median_syllable_frames(model):
    """The median length, in frames, of the runs of one label in the model's current labels.

    Labels follow ``get_labels_from_model``: the ``nlags`` leading frames of every session carry -5. Rows the fit
    left out (a frame or one of its lags was NaN) also count as -5 here, and every run of a label below 0 is
    dropped. A model without per-session labels (a stand-in in a test) gives its ``median_frames``.
    """
    if not hasattr(model, "_valid"):
        return float(model.median_frames)
    z = np.asarray(model.model_dict["states"]["z"])
    runs = []
    for i, n in enumerate(model._lengths):
        seq = z[i, :n].astype(np.int64)
        seq[~model._valid[i, :n]] = -5
        seq = np.concatenate([np.full(model.nlags, -5), seq])
        change = np.flatnonzero(np.diff(seq) != 0) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [seq.size]])
        keep = seq[starts] >= 0
        runs.append((ends - starts)[keep])
    runs = np.concatenate(runs) if runs else np.array([])
    return float(np.median(runs)) if runs.size else float("nan")


def round_line(i, n, median_frames, fps, target_frames=None):
    """What a fit says every ``REPORT_EVERY`` rounds (W32)."""
    line = f"Round {i} of {n}: syllables last {median_frames / fps:.2f} s at the median"
    if target_frames is None:
        return line + "."
    return line + f", aiming for {target_frames / fps:.2f} s."


def train_model(model, num_iter=300, *, target_frames=None, fps=30.0, report_every=REPORT_EVERY, save=None):
    """Run ``num_iter`` rounds of fitting on ``model``, aiming its syllables at ``target_frames`` frames.

    After each round the labels' median syllable length is measured (``median_syllable_frames``); with
    ``target_frames``, kappa is then multiplied by ``target_frames`` over that median for the next round, and
    without it kappa stays as it is. Every round advances the bar ``FIT_BAR`` and checks whether the person asked
    the fit to stop (``moseq2_common.report.checkpoint``); every ``report_every`` rounds a status line says how
    long syllables last (``round_line``, at ``fps`` frames a second). A round that leaves a NaN in the model raises
    ``FitNaNError`` and nothing more is fitted. Before the first round a status line says jax is compiling the
    sampler (``moseq2_model.stages.COMPILING``); a fit continued from its save says so instead
    (``moseq2_model.stages.CONTINUING``), and says how long syllables last after its first round.

    ``save`` (a ``moseq2_model.train.saves.FitSave``) is the fit's save: a save of this fit is continued from,
    and the fit saves as it goes (``FitSave.due``), after its last round, and when it is stopped or ended by a
    signal, at the last round it finished; a round that leaves a NaN is never saved.

    Returns ``(model, log_likelihood, labels, kappa_history, median_history)``: the kappa each round ran with and
    the median syllable length, in frames, it gave.
    """
    kappa_history, median_history = [], []
    start = 0
    with progress(FIT_BAR, num_iter, unit="rounds") as bar:
        if save is not None:
            resumed = save.resume(model)
            if resumed is not None:
                start, kappa_history, median_history = resumed.rounds, resumed.kappa_history, resumed.median_history
                bar.advance(start)
        if start == 0:
            current().status(stages.COMPILING)
        # The fit's state after the last round it finished, for the save made when it stops partway.
        done = (start, getattr(model, "model_dict", None), float(model.kappa))
        try:
            for itr in range(start, num_iter):
                checkpoint()
                kappa = float(model.kappa)
                model.resample_model()
                check_model_for_nans(model, itr + 1, num_iter)
                median = median_syllable_frames(model)
                kappa_history.append(kappa)
                median_history.append(median)
                if target_frames is not None and itr + 1 < num_iter and np.isfinite(median) and median > 0:
                    model.set_kappa(kappa * target_frames / median)
                done = (itr + 1, model.model_dict if save is not None else None, float(model.kappa))
                if save is not None and save.due(itr + 1):
                    save.save(*done, kappa_history, median_history)
                bar.advance()
                if (itr + 1) % report_every == 0 or itr + 1 == num_iter or (start and itr == start):
                    current().status(round_line(itr + 1, num_iter, median, fps, target_frames))
        except FitNaNError:
            raise
        except BaseException:
            if save is not None and done[0] > start:
                save.save(*done, kappa_history, median_history)
            raise
    return model, model.log_likelihood(), get_labels_from_model(model), kappa_history, median_history


def get_labels_from_model(model):
    """
    Grab model labels for each training dataset and place them in a list.

    Args:
    model (ARHMM): trained ARHMM

    Returns:
    labels (list): An array of predicted syllable labels for each training session
    """

    labels = [
        np.append(np.repeat(-5, model.nlags), s.stateseq) for s in model.states_list
    ]
    return labels


def apply_model(model, whitening_params, data_dict, metadata, whiten="all"):
    """
    Apply pre-trained model to data_dict. Note that this function might produce unexpected behavior
    if the model was trained using separate transition matrices for different groups of sessions.

    Args:
        model (ARHMM): pre-trained model
        whitening_params (namedtuple or dict): whitening parameters
        data_dict (OrderedDict): data to apply model to
        metadata (dict): metadata for data_dict

    Returns:
        labels (dict): dictionary of labels predicted per session after modeling
    """

    # whiten data function
    mu, L, offset = (
        whitening_params["mu"],
        whitening_params["L"],
        whitening_params["offset"],
    )
    apply_whitening = lambda x: np.linalg.solve(L, (x - mu).T).T + offset

    # check for whiten parameters to see if whiten_all or whiten_each
    if whiten[0].lower() == "e":
        # this approach is not recommended, but supported
        center = whitening_params[list(whitening_params)[0]]["offset"] == 0
        whitened_data, _ = whiten_each(data_dict, center)
    else:
        whitened_data = valmap(apply_whitening, data_dict)

    # apply model to data
    if "SeparateTrans" in str(type(model)):
        # not recommended, but supported
        labels = itemmap(
            lambda item: (
                item[0],
                model.heldout_viterbi(item[1], group_id=metadata["groups"][item[0]]),
            ),
            whitened_data,
        )
    else:
        labels = valmap(model.heldout_viterbi, whitened_data)

    return labels


# taken from moseq by @mattjj and @alexbw
def whiten_all(data_dict, center=True, fit_on=None):
    """
    Whiten the PC Scores (with Cholesky decomposition) using all the data to compute the covariance matrix.

    Args:
    data_dict (OrderedDict): Training dataset
    center (bool): Indicates whether to center data by subtracting the mean PC score.
    fit_on (OrderedDict): the data the mean and covariance are estimated from, when only part of data_dict
        should shape the transform (the training data, with held-out data present); defaults to data_dict.

    Returns:
    data_dict (OrderedDict): Whitened training data dictionary
    """

    non_nan = lambda x: x[~np.isnan(np.reshape(x, (x.shape[0], -1))).any(1)]
    meancov = lambda x: (x.mean(0), np.cov(x, rowvar=False, bias=1))
    contig = partial(np.require, dtype=np.float64, requirements="C")

    fit_on = data_dict if fit_on is None else fit_on
    mu, Sigma = meancov(np.concatenate(list(map(non_nan, fit_on.values()))))
    L = np.linalg.cholesky(Sigma)

    offset = 0.0 if center else mu
    # set up function to whiten data
    apply_whitening = lambda x: np.linalg.solve(L, (x - mu).T).T + offset
    whitening_parameters = {"mu": mu, "L": L, "offset": offset}
    return (
        OrderedDict((k, contig(apply_whitening(v))) for k, v in data_dict.items()),
        whitening_parameters,
    )


# taken from moseq by @mattjj and @alexbw
def whiten_each(data_dict, center=True):
    """
    Whiten the PC scores for each training dataset separately.

    Args:
    data_dict (OrderedDict): Training dataset
    center (bool): Boolean flag that indicates whether to center data by subtracting the mean PC score.

    Returns:
    data_dict (OrderedDict): Whitened training data dictionary
    """
    whitening_parameters = {}
    for k, v in data_dict.items():
        tmp_dict, whitening_parameters[k] = whiten_all({k: v}, center=center)
        data_dict[k] = tmp_dict[k]

    return data_dict, whitening_parameters


def run_e_step(arhmm):
    """
    Compute the expected state sequence for sessions in the training dataset and place them in a list.

    Args:
    arhmm (ARHMM): model to compute expected states from.

    Returns:
    e_states (list): list of expected states
    """

    arhmm._E_step()
    return [s.expected_states for s in arhmm.states_list]


def zscore_each(data_dict, center=True):
    """
    z-score each set of PC Scores separately

    Args:
    data_dict (OrderedDict): Training dictionary
    center (bool): Indicates whether to center data by subtracting the mean PC score.

    Returns:
    data_dict (OrderedDict): z-scored training data dictionary
    """

    for k, v in data_dict.items():
        tmp_dict = zscore_all({k: v}, center=center)
        data_dict[k] = tmp_dict[k]

    return data_dict


def zscore_all(data_dict, npcs=10, center=True):
    """
    z-score the PC Scores altogether.

    Args:
    data_dict (OrderedDict): Training dictionary
    npcs (int): number of pcs included
    center (bool): Indicates whether to center data by subtracting the mean PC score.

    Returns:
    data_dict (OrderedDict): z-scored training data dictionary
    """

    scores = np.concatenate(list(data_dict.values()))[:, :npcs]
    mu, sig = np.nanmean(scores, axis=0), np.nanstd(scores, axis=0)

    for k, v in data_dict.items():
        numerator = v[:, :npcs] - mu if center else v[:, :npcs]
        data_dict[k] = numerator / sig

    return data_dict


# taken from syllables by @alexbw
def get_crosslikes(arhmm, frame_by_frame=False):
    """
    Get the cross-likelihoods, a measure of confidence in label segmentation, for each model label.

    Args:
    arhmm: the ARHMM model object
    frame_by_frame (bool): if True, the cross-likelihoods will be computed for each frame.

    Returns:
    All_CLs (list): a dictionary containing cross-likelihoods for each syllable pair.
    CL (np.ndarray): the average cross-likelihood for each syllable pair
    """

    all_CLs = defaultdict(list)
    Nstates = arhmm.num_states

    if frame_by_frame:
        # Optionally compute Cross-state log-likelihoods over all frame
        for s in arhmm.states_list:
            for j in range(Nstates):
                likes = s.aBl[s.stateseq == j]
                for i in range(Nstates):
                    all_CLs[(i, j)].append(likes[:, i] - likes[:, j])
        all_CLs = valmap(np.concatenate, all_CLs)
    else:
        # Compute cross log-likelihoods across all modeling states
        for s in arhmm.states_list:
            for j in range(Nstates):
                for sl in slices_from_indicators(s.stateseq == j):
                    likes = np.nansum(s.aBl[sl], axis=0)
                    for i in range(Nstates):
                        all_CLs[(i, j)].append(likes[i] - likes[j])

    # Pack cross log-likelihoods into a square confusion matrix
    CL = np.zeros((Nstates, Nstates))
    for (i, j), _ in np.ndenumerate(CL):
        CL[i, j] = np.nanmean(all_CLs[(i, j)])

    return all_CLs, CL


def slices_from_indicators(indseq):
    """
    Compute start and stop indices (slices) for each contiguous sequence of True values in `indseq`.

    Args:
    indseq (list): Indicator array, containing True and False values

    Returns:
    (list): list of slices from `indseq`.
    """

    return [sl for sl in rleslices(indseq) if indseq[sl.start]]


def rleslices(seq):
    """
    Get changepoint slices

    Args:
    seq (list): list of labels

    Returns:
    (map generator): slices of syllable changepoints
    """

    (pos,) = np.where(np.diff(seq) != 0)
    pos = np.concatenate(([0], pos + 1, [len(seq)]))
    return map(slice, pos[:-1], pos[1:])
