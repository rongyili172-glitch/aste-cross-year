"""Exact extraction metrics and replicate-level uncertainty. All reported rates use 0 to 100."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import t as student

from corpus import POLARITIES


class Counts(NamedTuple):
    tp: int
    predicted: int
    gold: int
    exact_count: int
    sentences: int


def validate(row, guesses):
    n = len(row.words)
    if len(guesses) != len(set(guesses)):
        raise ValueError(f"Duplicate prediction at {row.uid}")
    for item in guesses:
        a, b, c, d, p = item
        if not (
            all(type(j) is int for j in (a, b, c, d))
            and 0 <= a <= b < n
            and 0 <= c <= d < n
            and p in POLARITIES
        ):
            raise ValueError(f"Invalid triplet at {row.uid}: {item}")


def row_counts(row, guesses):
    gold = set(row.gold)
    pred = set(guesses)
    return Counts(len(gold & pred), len(pred), len(gold), int(gold == pred), 1)


def total(counts):
    vals = list(counts)
    if not vals:
        raise ValueError("Empty evaluation stratum")
    return Counts(*map(sum, zip(*vals)))


def scores(counts):
    t, p, g, m, n = counts
    if not (0 <= t <= min(p, g) and 0 <= m <= n and n > 0 and g > 0):
        raise ValueError(counts)
    return dict(
        precision=100 * t / max(p, 1), recall=100 * t / g, f1=200 * t / (p + g), exact=100 * m / n
    )


def score(rows, predictions):
    return total(row_counts(r, predictions[r.uid]) for r in rows)


def contributions(old, new):
    """Exact, ordered decomposition evaluated at the baseline aggregate F1."""
    if old.keys() != new.keys():
        raise ValueError("Strata differ")
    c0, c1 = total(old.values()), total(new.values())
    f0 = 2 * c0.tp / (c0.gold + c0.predicted)
    denom = c1.gold + c1.predicted
    detail = {}
    for label, ref in old.items():
        cur = new[label]
        assert cur.gold == ref.gold and cur.sentences == ref.sentences
        detail[label] = 100 * (2 * (cur.tp - ref.tp) - f0 * (cur.predicted - ref.predicted)) / denom
    assert abs(scores(c1)["f1"] - scores(c0)["f1"] - sum(detail.values())) < 1e-10
    return detail


def interval(draws):
    x = np.asarray(draws, dtype="float64")
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    if len(x) == 1:
        return dict(
            repetitions=1,
            mean=x[0],
            sd=None,
            lower=None,
            upper=None,
            minimum=x[0],
            maximum=x[0],
            positive=int(x[0] > 0),
        )
    k = len(x)
    avg = x.mean()
    sd = x.std(ddof=1)
    length = sd * student.ppf(0.975, k - 1) / np.sqrt(k)
    return dict(
        repetitions=k,
        mean=avg,
        sd=sd,
        lower=avg - length,
        upper=avg + length,
        minimum=x.min(),
        maximum=x.max(),
        positive=int(np.count_nonzero(x > 0)),
    )


def cluster_bootstrap(paired, clusters, replicates=20000, seed=243290):
    """Use one review resample for both treatments in every replicate.

    paired has axes [draw, exposure (0 excluded, 1 included), row, count].
    Resample the rows of a whole review as a block. Keep the fitted models fixed.
    """
    data = np.asarray(paired, dtype="float64")
    assert data.ndim == 4 and data.shape[1:] == (2, len(clusters), 5)
    units = sorted(set(clusters))
    groups = np.array([[int(c == tag) for c in clusters] for tag in units], dtype="float64")
    by_cluster = np.einsum("ur,karj->ukaj", groups, data, optimize=True)
    rng = np.random.default_rng(seed)
    n = len(units)
    stats = []
    nblocks = data.shape[0]
    for i in range(0, replicates, 1000):
        b = min(1000, replicates - i)
        w = rng.multinomial(n, np.full(n, 1 / n), size=b)
        sums = (w @ by_cluster.reshape(n, -1)).reshape(b, nblocks, 2, 5)
        f = 200 * sums[:, :, :, 0] / (sums[:, :, :, 1] + sums[:, :, :, 2])
        m = 100 * sums[:, :, :, 3] / sums[:, :, :, 4]
        stats.append(np.stack([np.mean(x[:, :, 1] - x[:, :, 0], axis=1) for x in [f, m]], axis=1))
    values = np.concatenate(stats)
    assert len(values) == replicates and np.isfinite(values).all()
    return [
        dict(
            metric=met,
            clusters=n,
            resamples=replicates,
            lower=np.quantile(values[:, j], 0.025),
            upper=np.quantile(values[:, j], 0.975),
        )
        for j, met in enumerate(("f1", "exact"))
    ]


def label_specific(pairs, guesses):
    """For each version-specific triplet, test recovery under both training references.

    guesses maps a training row id to its model prediction conditional on fitting that row.
    Both references in a pair have the same input text.
    """
    included = excluded = shared = same_common = both_common = 0
    n = 0
    same = []
    other = []
    for a, b in pairs:
        assert a.text == b.text and a.gold != b.gold
        common = set(a.gold) & set(b.gold)
        shared += len(common)
        both_common += len(common & set(guesses[a.uid]) & set(guesses[b.uid]))
        for focal, alt in ((a, b), (b, a)):
            on, off = set(guesses[focal.uid]), set(guesses[alt.uid])
            exclusive = set(focal.gold) - set(alt.gold)
            n += len(exclusive)
            included += len(exclusive & on)
            excluded += len(exclusive & off)
            same_common += len(common & on)
            same.append(row_counts(focal, on))
            other.append(row_counts(focal, off))
    a, b = total(same), total(other)
    assert a.predicted == b.predicted and a.gold == b.gold and a.tp - b.tp == included - excluded
    return (
        dict(
            specific_n=n,
            included=included,
            excluded=excluded,
            shared_n=shared,
            shared_hits_both=both_common,
            shared_hits_sum=same_common,
            recovery_on=100 * included / n,
            recovery_off=100 * excluded / n,
            recovery_gap=100 * (included - excluded) / n,
        ),
        a,
        b,
    )
