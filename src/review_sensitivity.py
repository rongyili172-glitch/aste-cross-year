"""Resample intact source reviews on each later restaurant test set, holding fits fixed."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from corpus import RESULTS, Design, digest, load_data, read_afoe, select, write_csv
from run_study import PLAN
from scoring import row_counts
from verify_runs import predictions, read_csv

SEEDS = PLAN["seeds"][:5]
B = 20_000
TARGETS = ("15res", "16res")
POOL = {
    "transfer": ("filtered", "base"),
    "restoration": ("raw", "filtered"),
    "raw_total": ("raw", "base"),
}
TEXT = {
    "fixed": ("augmented", "base"),
    "matched_visits": ("long_augmented", "base"),
    "fixed_long": ("long_augmented", "long_base"),
    "longer_base": ("long_base", "base"),
    "longer_augmented": ("long_augmented", "augmented"),
}


def review_clusters(d, target):
    """Retain every original evaluation row and flag ambiguity in the text join."""
    rows = select(d.data, "test", target)
    aux = read_afoe()[target, "test"]
    keys = {x["sentence"]: x["id"] for x in aux}
    assert len(keys) == len(aux)
    if target == "15res":
        mapping = {r.uid: d.reviews[r.key] for r in rows}
        ambiguous = {"15res.test.0157"}
        assert len(mapping) == 322 and len(set(mapping.values())) == 91
        assert sum(len(r.gold) for r in rows) == 485
    elif target == "16res":
        assert all(r.text in keys and ":" in keys[r.text] for r in rows)
        freq = Counter(r.text for r in rows)
        ambiguous = {r.uid for r in rows if freq[r.text] > 1}
        assert ambiguous == {"16res.test.0198", "16res.test.0231"}
        assert len({d.data[k].gold for k in ambiguous}) == 1
        mapping = {r.uid: keys[r.text].rsplit(":", 1)[0] for r in rows}
        assert len(mapping) == 326 and len(set(mapping.values())) == 90
        assert sum(len(r.gold) for r in rows) == 514
    else:
        raise ValueError(target)
    return rows, mapping, ambiguous


def files(target, system, seed):
    year = target[:2]
    sid = str(seed)
    result = {
        "base": RESULTS / "runs" / system / (target + "-fixed") / sid,
        "filtered": RESULTS / "years" / system / "clean" / sid,
        "raw": RESULTS / "years" / system / "pool" / sid,
    }
    for code, key in [(year, ""), ("union", "both_")]:
        for long, parent in [(False, "factor"), (True, "exposure")]:
            for add, name in [(False, "base"), (True, "augmented")]:
                if not long and not add and code == year:
                    continue
                token = code + ("-U" if add else "")
                result[key + ("long_" if long else "") + name] = (
                    RESULTS / parent / token / system / "clean" / sid
                )
    assert len(result) == 10
    return result


def table_counts(d, target, rows, system):
    """Return integer counts indexed by row, training policy, seed and count type."""
    table = {}
    for k in SEEDS:
        for name, path in files(target, system, k).items():
            record = json.loads((path / "run.json").read_bytes())
            f = path / "predictions.jsonl"
            assert record["checksums"][f.name] == digest(f)
            assert record["settings"]["seed"] == k and not record["settings"]["pilot"]
            guess = predictions(f, rows if name == "base" else d.test)
            table[name, k] = [row_counts(r, guess[r.uid])[:3] for r in rows]
    names = tuple(files(target, system, SEEDS[0]))
    x = np.asarray([[table[name, k] for k in SEEDS] for name in names], dtype=np.int64)
    return names, x.transpose(2, 0, 1, 3)


def aggregate(counts, labels):
    """Collapse sentences to reviews. Repeat rows remain in their own cluster total."""
    ids = sorted(set(labels))
    tab = {r: j for j, r in enumerate(ids)}
    groups = np.zeros((len(ids), *counts.shape[1:]), dtype=np.int64)
    np.add.at(groups, [tab[r] for r in labels], counts)
    assert np.array_equal(groups.sum(axis=0), counts.sum(axis=0))
    return ids, groups


def weights(n, seed, draws=B):
    """The first row is the observed sample. The next n rows each omit one review."""
    assert n >= 2 and draws > 0
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = rng.integers(n, size=(draws, n))
    freq = np.zeros((draws, n), dtype=np.int64)
    np.add.at(freq, (np.arange(draws)[:, None], samples), 1)
    assert np.all(freq.sum(axis=1) == n)
    return np.concatenate([np.ones((1, n), dtype=np.int64), 1 - np.eye(n, dtype=np.int64), freq])


def scores_by_sample(counts, w):
    """Compute the exact count ratio per sample, policy and fitted model."""
    n = counts.shape[0]
    assert counts.shape[-1] == 3 and w.shape[1] == n
    # Float64 multiplication is exact for the small non-negative integer counts here.
    summed = w.astype("float64") @ counts.reshape(n, -1).astype("float64")
    tp, p, g = np.moveaxis(summed.reshape((len(w), *counts.shape[1:])), -1, 0)
    assert np.all(g > 0) and np.all(tp <= np.minimum(p, g))
    return 200 * tp / (p + g)


def definitions():
    for name, (a, b) in POOL.items():
        yield "pool", name, a, b
    for baseline, prefix in [("single", ""), ("both", "both_")]:
        for name, (a, b) in TEXT.items():
            yield baseline, name, prefix + a, prefix + b


def references(folder):
    ref = {}
    for stem in ("years", "exposure"):
        for v in read_csv(folder / (stem + "_repetitions.csv")):
            key = (
                v["system"],
                v.get("target", v.get("scope")),
                v.get("baseline", "pool"),
                v["metric"],
                int(v["seed"]),
            )
            assert key not in ref
            ref[key] = float(v["value"])
    return ref


def compute(d, source):
    ref = references(source)
    summaries, index, deletions = [], [], []
    for target in TARGETS:
        rows, review, omit = review_clusters(d, target)
        index.extend(
            dict(
                target=target,
                uid=r.uid,
                cluster=review[r.uid],
                omit_in_sensitivity=int(r.uid in omit),
            )
            for r in rows
        )
        cache = {s: table_counts(d, target, rows, s) for s in PLAN["systems"]}
        for reduced in (False, True):
            mode = "unambiguous" if reduced else "all"
            keep = [i for i, r in enumerate(rows) if not reduced or r.uid not in omit]
            labels = [review[rows[i].uid] for i in keep]
            n = len(set(labels))
            rng_seed = 93100 + int(target[:2]) + 1000 * int(reduced)
            w = weights(n, rng_seed)
            for system, (names, raw) in cache.items():
                ids, groups = aggregate(raw[keep], labels)
                values = scores_by_sample(groups, w)
                for baseline, metric, first, second in definitions():
                    gap = values[:, names.index(first), :] - values[:, names.index(second), :]
                    if not reduced:
                        expected = [ref[system, target, baseline, metric, k] for k in SEEDS]
                        np.testing.assert_allclose(gap[0], expected, rtol=0, atol=1.0e-10)
                    avg = gap.mean(axis=-1)
                    low, high = np.quantile(avg[n + 1 :], [0.025, 0.975], method="linear")
                    loo = avg[1 : n + 1]
                    key = dict(
                        system=system,
                        target=target,
                        baseline=baseline,
                        metric=metric,
                        alignment=mode,
                    )
                    summaries.append(
                        dict(
                            **key,
                            rows=len(keep),
                            clusters=n,
                            repetitions=len(SEEDS),
                            resamples=B,
                            sampling_seed=rng_seed,
                            mean=avg[0],
                            lower=low,
                            upper=high,
                            leave_one_min=loo.min(),
                            leave_one_max=loo.max(),
                            max_abs_shift=np.max(np.abs(loo - avg[0])),
                        )
                    )
                    if not reduced:
                        deletions.extend(
                            dict(**key, omitted=rid, value=x) for rid, x in zip(ids, loo)
                        )
    assert len(index) == 648 and len(summaries) == 104 and len(deletions) == 2 * 13 * (91 + 90)
    return summaries, index, deletions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, default=RESULTS / "analysis")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    a = p.parse_args()
    rows, links, omitted = compute(Design(load_data()), a.analysis)
    write_csv(a.out / "review_sensitivity.csv", rows)
    write_csv(a.out / "review_clusters.csv", links)
    write_csv(a.out / "review_deletions.csv", omitted)
    print(
        "Verified 260 paired differences, 648 review assignments and",
        len(omitted),
        "review omissions.",
    )


if __name__ == "__main__":
    main()
