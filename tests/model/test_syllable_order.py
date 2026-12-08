"""A fit ends by numbering its syllables by how many times each occurs, the one that occurs most numbered 0.

``fit_scores`` hands what the model file holds to
``moseq2_common.syllables.renumbered``, which reorders every array in it indexed
by syllable, and the model object reorders its own (``JaxARHMM.renumber``, its
``BY_SYLLABLE`` arrays and its labels). The renumbered model labels any
recording, and scores its likelihood, exactly as before, up to the renumbering;
the file records each syllable's number before. A model file without the record
is renumbered by the same rule when it is read (``load_model``, and viz's
``parse_model_results``), and labels written with a model are in its numbering
and carry its record.

Each model is a ``FAST``-length fit of ``model_projects``' synthetic scores with
seven syllables, a number no other axis of the model has, in each of the four
kinds: Gaussian or robust noise, one transition matrix or one per group.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import pytest

from model_projects import FAST, write_scores
from reporting import CollectingReporter

UUIDS = ["s0", "s1", "s2"]
GROUPS = {"s0": "A", "s1": "B", "s2": "A"}
#: The syllables each model has: no other axis of a model of ten components with three lags is this long.
STATES = 7
#: The fits' settings: (robust, separate_trans) by kind.
KINDS = {"gaussian": (False, False), "robust": (True, False), "gaussian by group": (False, True),
         "robust by group": (True, True)}
#: What numpy's generator is seeded with before each fit, so a fit can be made again.
SEED = 11
#: The parts of a jax-moseq model with no syllable axis: the generator's key, each frame's noise weight (robust),
#: and the settings.
NOT_BY_SYLLABLE = (("seed",), ("states", "tau"), ("hypparams",))


def _settings(kind: str) -> dict:
    from moseq2_model.options import FitOptions

    robust, separate_trans = KINDS[kind]
    return FitOptions(**{**FAST, "max_states": STATES}, robust=robust, separate_trans=separate_trans,
                      e_step=True).as_dict()


def _fit(data, kind: str, *, raw: bool) -> dict:
    """A fit's contents; ``raw``: as they were before renumbering, with the fitted model itself, its data on it."""
    from moseq2_model.helpers import wrappers

    np.random.seed(SEED)
    if not raw:
        return wrappers.fit_scores(data, GROUPS, _settings(kind), target_frames=10)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wrappers, "renumbered", lambda contents: contents)
        patch.setattr(wrappers, "copy_model", lambda model: model)
        return wrappers.fit_scores(data, GROUPS, _settings(kind), target_frames=10)


@pytest.fixture(scope="module")
def scores(tmp_path_factory):
    return write_scores(tmp_path_factory.mktemp("scores") / "pca_scores.h5", UUIDS)


@pytest.fixture(scope="module")
def data(scores):
    from moseq2_model.util import load_pcs

    loaded, _ = load_pcs(str(scores), var_name="scores")
    return loaded


@pytest.fixture(scope="module")
def raw_fits(data):
    """Each kind's fit, before renumbering; made on first use."""
    made = {}

    def fit(kind):
        if kind not in made:
            made[kind] = _fit(data, kind, raw=True)
        return made[kind]

    return fit


def _group(model, uuid):
    return GROUPS[uuid] if model._groups is not None else None


def _transitions(model) -> dict:
    """Each group's transition matrix and weights (one, under None, without groups)."""
    if model._groups is None:
        return {None: (model.trans_distn.trans_matrix, model.trans_distn.beta)}
    return {group: (d.trans_matrix, d.beta) for group, d in model.trans_distns.items()}


def _what_it_gives(model, data) -> dict:
    """Everything a model gives that depends on how its syllables are numbered."""
    from moseq2_model.util import get_parameters_from_model

    parameters = get_parameters_from_model(model)
    return {
        "viterbi": [model.heldout_viterbi(x, group_id=_group(model, uuid)) for uuid, x in data.items()],
        "likelihood": [model.log_likelihood(x, group_id=_group(model, uuid)) for uuid, x in data.items()],
        "total": model.log_likelihood(),
        "stateseqs": [np.array(s) for s in model.stateseqs],
        "posterior": np.array(model._E_step()),
        "frame_likelihoods": [np.array(model._session_aBl(i)) for i in range(len(data))],
        "ar_mat": [np.array(a) for a in parameters["ar_mat"]],
        "sig": [np.array(s) for s in parameters["sig"]],
        "nu": parameters["nu"],
        "transitions": {g: (np.array(p), np.array(b)) for g, (p, b) in _transitions(model).items()},
    }


def _derangement(size: int) -> np.ndarray:
    """A renumbering that moves every syllable."""
    rng = np.random.default_rng(0)
    order = rng.permutation(size)
    while (order == np.arange(size)).any():
        order = rng.permutation(size)
    return order


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_renumbered_model_labels_and_scores_as_before_up_to_the_renumbering(kind, raw_fits, data):
    model = raw_fits(kind)["model"]
    kept = model._model
    order = _derangement(STATES)
    new = np.argsort(order)
    before = _what_it_gives(model, data)
    try:
        model.renumber(order)
        after = _what_it_gives(model, data)
    finally:
        model._model = kept
        model._clear_derived()

    for b, a in zip(before["viterbi"], after["viterbi"]):
        np.testing.assert_array_equal(a, new[b])
    for b, a in zip(before["stateseqs"], after["stateseqs"]):
        np.testing.assert_array_equal(a, new[b])
    np.testing.assert_allclose(after["likelihood"], before["likelihood"], rtol=1e-5)
    np.testing.assert_allclose(after["total"], before["total"], rtol=1e-5)
    np.testing.assert_allclose(after["posterior"], before["posterior"][..., order], rtol=1e-4, atol=1e-6)
    for b, a in zip(before["frame_likelihoods"], after["frame_likelihoods"]):
        np.testing.assert_allclose(a, b[:, order], rtol=1e-6)
    for number, original in enumerate(order):
        np.testing.assert_array_equal(after["ar_mat"][number], before["ar_mat"][original])
        np.testing.assert_array_equal(after["sig"][number], before["sig"][original])
        if isinstance(before["nu"], list):
            assert after["nu"][number] == before["nu"][original]
    assert list(after["transitions"]) == list(before["transitions"])
    for group, (pi, beta) in before["transitions"].items():
        np.testing.assert_array_equal(after["transitions"][group][0], pi[np.ix_(order, order)])
        np.testing.assert_array_equal(after["transitions"][group][1], beta[order])


def _leaves(tree, path=()):
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from _leaves(value, (*path, key))
        else:
            yield (*path, key), np.asarray(value)


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_array_indexed_by_syllable_is_renumbered(kind, raw_fits):
    """Every part of a jax-moseq model either has a syllable axis, and ``BY_SYLLABLE`` names it, or is one known
    to have none; a part a later jax-moseq adds fails here until it is placed."""
    from moseq2_model.train.backend import BY_SYLLABLE, LABELS

    model = raw_fits(kind)["model"]
    for path, value in _leaves(model.model_dict):
        axes = tuple(axis for axis, size in enumerate(value.shape) if size == STATES)
        if path[:2] in BY_SYLLABLE:
            assert len(path) == 2
            assert axes == tuple(sorted(axis % value.ndim for axis in BY_SYLLABLE[path])), path
        elif path == LABELS:
            assert value.max() < STATES and axes == ()
        else:
            assert any(path[:len(known)] == known for known in NOT_BY_SYLLABLE), (
                f"{path} (shape {value.shape}) is a part of the model renumber doesn't know")
            assert axes == (), path


def test_a_renumbering_gives_each_syllable_one_number(raw_fits):
    model = raw_fits("robust")["model"]

    with pytest.raises(ValueError, match="gives each one new number from 0 to 6"):
        model.renumber([0, 1, 2, 3, 4, 5, 5])


def _relabelled(labels, new):
    return np.where(labels >= 0, new[np.maximum(labels, 0)], labels)


@pytest.mark.parametrize("kind", ["robust", "gaussian by group"])
def test_a_fit_ends_with_syllable_0_the_one_that_occurs_most(kind, raw_fits, data):
    from moseq2_common.syllables import occurrences, usage_order

    raw = raw_fits(kind)
    contents = _fit(data, kind, raw=False)

    order = usage_order(raw["labels"], STATES)
    new = np.argsort(order)
    assert contents["renumbered"] == {"by": "usage", "original": order.tolist()}
    counts = occurrences(contents["labels"], STATES)
    assert (np.diff(counts) <= 0).all() and counts[0] > 0
    for after, before in zip(contents["labels"], raw["labels"]):
        np.testing.assert_array_equal(after, _relabelled(before, new))
    for number, original in enumerate(order):
        np.testing.assert_array_equal(contents["model_parameters"]["ar_mat"][number],
                                      raw["model_parameters"]["ar_mat"][original])
        np.testing.assert_array_equal(contents["model_parameters"]["sig"][number],
                                      raw["model_parameters"]["sig"][original])
    if KINDS[kind][0]:
        assert contents["model_parameters"]["nu"] == [raw["model_parameters"]["nu"][o] for o in order]
    else:
        assert np.isnan(contents["model_parameters"]["nu"])
    for after, before in zip(contents["expected_states"], raw["expected_states"]):
        np.testing.assert_array_equal(after, np.asarray(before)[:, order])
    # the model saved is renumbered as well, so it labels the recordings with the labels saved beside it
    for after, before in zip(contents["model"].stateseqs, raw["model"].stateseqs):
        np.testing.assert_array_equal(after, new[before])
    for group, (pi, beta) in _transitions(raw["model"]).items():
        renumbered_pi, renumbered_beta = _transitions(contents["model"])[group]
        np.testing.assert_array_equal(renumbered_pi, np.asarray(pi)[np.ix_(order, order)])
        np.testing.assert_array_equal(renumbered_beta, np.asarray(beta)[order])
    # what a fit scores is the same in any numbering
    assert contents["loglikes"] == raw["loglikes"] and contents["train_ll"] == raw["train_ll"]


@pytest.fixture
def unrecorded(tmp_path, raw_fits):
    """A model file fitted before fits renumbered their syllables: no record, numbered as the sampler left it."""
    from moseq2_model.util import copy_model, save_dict

    raw = raw_fits("robust by group")
    path = tmp_path / "model.p"
    save_dict(str(path), {**raw, "model": copy_model(raw["model"])})
    return path


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_model_file_without_the_record_is_renumbered_when_read(unrecorded, raw_fits):
    from moseq2_common.syllables import usage_order
    from moseq2_model.util import load_dict, load_model
    from moseq2_viz.model.util import model_numbering, parse_model_results

    raw = raw_fits("robust by group")
    digest = _digest(unrecorded)
    assert "renumbered" not in load_dict(str(unrecorded))

    read = load_model(str(unrecorded))
    parsed = parse_model_results(str(unrecorded))

    order = usage_order(raw["labels"], STATES)
    new = np.argsort(order)
    for contents in (read, parsed):
        assert contents["renumbered"] == {"by": "usage", "original": order.tolist()}
        for after, before in zip(contents["labels"], raw["labels"]):
            np.testing.assert_array_equal(after, _relabelled(before, new))
        for number, original in enumerate(order):
            np.testing.assert_array_equal(contents["model_parameters"]["ar_mat"][number],
                                          raw["model_parameters"]["ar_mat"][original])
        for after, before in zip(contents["model"].stateseqs, raw["model"].stateseqs):
            np.testing.assert_array_equal(after, new[before])
    _, original = model_numbering(parsed)
    assert original == order.tolist()
    # read in memory: the file is as it was
    assert _digest(unrecorded) == digest


def test_labels_written_with_a_model_are_in_its_numbering_and_carry_its_record(unrecorded, scores, data, tmp_path):
    """Labelling with the renumbered model gives the original model's labels, renumbered; the labels file
    records the model's renumbering, and viz reads its labels as they are."""
    from moseq2_model import steps
    from moseq2_model.helpers.wrappers import label_scores
    from moseq2_model.options import ApplyOptions
    from moseq2_model.util import load_dict, load_model
    from moseq2_viz.model.util import model_numbering, parse_model_results

    model = load_model(str(unrecorded))
    new = np.argsort(model["renumbered"]["original"])
    output = tmp_path / "labels.p"

    steps.apply_model(unrecorded, scores, output, ApplyOptions(), groups=GROUPS, reporter=CollectingReporter())

    applied = load_dict(str(output))
    assert applied["renumbered"] == model["renumbered"]
    before = label_scores(load_dict(str(unrecorded)), OrderedDict(data), GROUPS)
    assert applied["keys"] == UUIDS
    for uuid, labels in zip(applied["keys"], applied["labels"]):
        np.testing.assert_array_equal(labels, _relabelled(before[uuid], new))
    parsed = parse_model_results(str(output))
    for read, written in zip(parsed["labels"], applied["labels"]):
        np.testing.assert_array_equal(read, written)
    assert model_numbering(parsed)[1] == model["renumbered"]["original"]
