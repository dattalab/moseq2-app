"""How a model's syllables are numbered: by how many times each occurs, the one that occurs most numbered 0.

Every fit ends by renumbering its syllables this way (``moseq2_model``), so the
model file holds the one numbering every later step uses: Fit model's results,
Analysis, and the labels a model fitted before gives other recordings. A
syllable occurs once for each run of it in a recording's labels (a bout), which
is how 1.x counted a syllable's usage (``relabel_by_usage(..., count="usage")``);
labels below 0 are no syllable. Syllables that occur equally often keep their
order.

Renumbering reorders everything in a model file that is indexed by syllable
(``renumber``): the labels, each syllable's autoregressive parameters, noise and
degrees of freedom (``model_parameters``), the posterior over syllables
(``expected_states``), and the model object itself, which reorders its own
parameters and labels (its ``renumber``), so the model labels any data exactly as
before, up to the renumbering. keypoint-MoSeq's ``reindex_syllables_in_checkpoint``
does the same to a checkpoint.

The file records that its syllables were renumbered under ``RENUMBERED``:
``by``, what they were counted by (``usage``, occurrences), and ``original``, each
syllable's number before (``original[new] == old``). Labels written with a model
carry the model's record, since they are in its numbering. A model file without
the record (fitted by 1.x, or by a 1.6 build before fits renumbered) is
renumbered by the same rule when it is read (``renumbered``), in memory; the
file itself is left as it is.

Every view of a model shows the same syllables: the n that make up ``SHARE``
(99%) of the times syllables occur, syllables 0 to n - 1 (``shown_syllables``).
Fit model's count, each syllable's statistics, crowd movie, group and
Syllable explorer measures, the transitions and every chart and export use
those n.

Once the model is saved, Fit model's run goes on to compute each syllable's
statistics, render its crowd movie, group similar syllables and measure the
syllables for the Syllable explorer (``moseq2_viz.syllable_results``); ``AFTER_FIT`` names those stages as their
progress bars do, so whoever follows the run can say which it is at.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["AFTER_FIT", "BY", "RENUMBERED", "SHARE", "covering", "occurrences", "original_numbers", "renumber",
           "renumbered", "shown_syllables", "usage_order"]

#: The key of a model file that records its syllables were renumbered.
RENUMBERED = "renumbered"
#: What the syllables are counted by: occurrences, 1.x's ``count="usage"``.
BY = "usage"
#: The share of the times syllables occur that the syllables every view shows make up.
SHARE = 0.99
#: The stages Fit model's run goes on to once the model is saved, in order, each named as its progress bar is
#: (``moseq2_viz.syllable_results``).
AFTER_FIT = ("Computing each syllable's statistics", "Rendering each syllable's crowd movie",
             "Grouping similar syllables", "Measuring the syllables for the Syllable explorer")


def _sequences(labels) -> list[np.ndarray]:
    """``labels`` (one array per recording, as a list or by recording) as a list of arrays."""
    values = labels.values() if isinstance(labels, Mapping) else labels
    return [np.asarray(item) for item in values]


def occurrences(labels, num_states: int | None = None) -> np.ndarray:
    """How many times each syllable occurs in ``labels`` (one array of labels per recording): the runs of it, a run
    of labels below 0 being no syllable. An array of ``num_states`` counts, or as many as the largest label needs
    when None."""
    found = []
    for sequence in _sequences(labels):
        sequence = sequence.ravel()
        if sequence.size == 0:
            continue
        starts = np.concatenate(([True], sequence[1:] != sequence[:-1]))
        found.append(sequence[starts])
    runs = np.concatenate(found).astype(np.int64) if found else np.array([], dtype=np.int64)
    runs = runs[runs >= 0]
    size = int(runs.max()) + 1 if runs.size else 0
    if num_states is not None:
        if size > num_states:
            raise ValueError(f"The labels hold syllable {size - 1}, and the model has only {num_states} syllables "
                             f"(0 to {num_states - 1}). Check that the labels are this model's.")
        size = num_states
    return np.bincount(runs, minlength=size)


def usage_order(labels, num_states: int | None = None) -> np.ndarray:
    """The syllables, the one that occurs most in ``labels`` first (``occurrences``): ``order[new] == old``.
    Syllables that occur equally often keep their order."""
    return np.argsort(-occurrences(labels, num_states), kind="stable")


def covering(labels, share: float) -> int:
    """How many syllables, counted from 0, make up ``share`` of the times syllables occur in ``labels``: the
    smallest n for which syllables 0 to n - 1 occur at least that share of the time. With labels in a model's
    numbering, where the syllable that occurs most is 0, these are the n that occur most."""
    counts = occurrences(labels)
    total = counts.sum()
    if total == 0:
        return 0
    return int(min(np.searchsorted(np.cumsum(counts) / total, share) + 1, counts.size))


def shown_syllables(labels) -> int:
    """How many syllables every view of a model shows, counted from 0: the n that make up ``SHARE`` of the times
    syllables occur in ``labels`` (``covering``), in the model's numbering."""
    return covering(labels, SHARE)


def original_numbers(contents: Mapping) -> list[int] | None:
    """Each syllable's number before ``contents`` (a model file's) was renumbered, ``original[new] == old``; None
    when it records no renumbering."""
    record = contents.get(RENUMBERED) if isinstance(contents, Mapping) else None
    if not isinstance(record, Mapping) or record.get("original") is None:
        return None
    return [int(number) for number in record["original"]]


def _num_states(contents: Mapping) -> int | None:
    """How many syllables the model in ``contents`` has: its parameters', its model object's or its settings'."""
    parameters = contents.get("model_parameters")
    if isinstance(parameters, Mapping) and parameters.get("ar_mat") is not None:
        return len(parameters["ar_mat"])
    model = contents.get("model")
    if getattr(model, "num_states", None) is not None:
        return int(model.num_states)
    for source in (parameters, contents.get("run_parameters")):
        if isinstance(source, Mapping) and source.get("max_states") is not None:
            return int(source["max_states"])
    return None


def _reordered(values, order: np.ndarray):
    """``values``, one per syllable (a list or an array), in ``order``."""
    if isinstance(values, np.ndarray):
        return values[order]
    if isinstance(values, (list, tuple)) and len(values) == len(order):
        return [values[old] for old in order]
    return values


def _relabelled(labels, new: np.ndarray):
    """``labels`` (one array per recording, as a list or by recording) with each syllable ``old`` numbered
    ``new[old]``; labels below 0 stay as they are."""

    def one(sequence):
        sequence = np.asarray(sequence)
        out = sequence.copy()
        kept = sequence >= 0
        out[kept] = new[sequence[kept].astype(np.int64)]
        return out

    if isinstance(labels, Mapping):
        return type(labels)((key, one(value)) for key, value in labels.items())
    return [one(sequence) for sequence in labels]


def renumber(contents: dict, order: Sequence[int]) -> dict:
    """Number the syllables of ``contents`` (a model file's) as ``order`` says, ``order[new] == old`` (module
    docstring), and record it. ``contents`` and the model object it holds are changed in place and returned."""
    order = np.asarray(order, dtype=np.int64)
    if sorted(order.tolist()) != list(range(order.size)):
        raise ValueError(f"A renumbering gives every syllable one new number, and {order.tolist()} doesn't.")
    new = np.argsort(order)
    if contents.get("labels") is not None:
        contents["labels"] = _relabelled(contents["labels"], new)
    parameters = contents.get("model_parameters")
    if isinstance(parameters, Mapping):
        parameters = dict(parameters)
        for key in ("ar_mat", "sig", "nu"):
            if key in parameters:
                parameters[key] = _reordered(parameters[key], order)
        contents["model_parameters"] = parameters
    expected = contents.get("expected_states")
    if isinstance(expected, (list, tuple)):
        contents["expected_states"] = [np.asarray(item)[..., order] for item in expected]
    if contents.get("model") is not None:
        contents["model"].renumber(order)
    earlier = original_numbers(contents)
    original = order if earlier is None else np.asarray(earlier)[order]
    contents[RENUMBERED] = {"by": BY, "original": [int(number) for number in original]}
    return contents


def renumbered(contents):
    """``contents`` (a model file's, as read) with its syllables numbered by ``usage_order`` of its own labels,
    unless it records they already are (``RENUMBERED``). Anything that isn't a model file's contents comes back as
    it was."""
    if not isinstance(contents, dict) or contents.get(RENUMBERED) is not None or contents.get("labels") is None:
        return contents
    return renumber(contents, usage_order(contents["labels"], _num_states(contents)))
