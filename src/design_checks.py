"""Exact balance calculations, review linkage and optional paired randomization test."""

import argparse
from pathlib import Path

import numpy as np

from corpus import (
    POLARITIES,
    RESULTS,
    Design,
    canonical,
    identities,
    load_data,
    read_afoe,
    signature,
    write_csv,
)
from run_study import PLAN
from verify_runs import read_csv


def balance(d):
    result = []
    n = len(d.donors)
    features = [("word_count", lambda x: len(x.words)), ("triplet_count", lambda x: len(x.gold))]
    features.extend((p, lambda x, i=i: signature(x)[i]) for i, p in enumerate(POLARITIES))
    for title, fn in features:
        arr = np.array([fn(a) for a in d.donors])
        vm = sum((fn(a) - fn(b)) ** 2 for a, b in d.pairs)
        vu = ((arr - arr.mean()) ** 2).sum() * n / (n - 1)
        result.append(
            dict(
                feature=title,
                total=arr.sum(),
                paired_rms=np.sqrt(vm),
                unrestricted_rms=np.sqrt(vu),
                rms_ratio=np.sqrt(vm / vu),
            )
        )
    return result


def review_check(d):
    aux = read_afoe()
    ids = set(d.reviews.values())
    clean = identities(d.clean)
    output = []
    for (c, split), rows in aux.items():
        members = [q for q in rows if q["id"].rsplit(":", 1)[0] in ids]
        overlap = [q for q in members if canonical(q["sentence"]) in clean]
        output.append(
            dict(companion_corpus=c, split=split, linked=len(members), found_in_clean=len(overlap))
        )
    assert not sum(x["found_in_clean"] for x in output)
    return output


def randomization(data, permutations=99999, seed=661661):
    """data shape: system, draw, match, observed exposure 0/1, counts (tp, predicted, gold).

    A matched-pair reorientation exchanges both target-specific outputs together.
    Under the sharp null, fitted arm predictions have no assignment dependence.
    """
    vals = np.asarray(data, dtype="float64")
    systems, draws, matches, _, _ = vals.shape
    assert vals.shape[-2:] == (2, 3)
    assert np.array_equal(vals[..., 0, 2], vals[..., 1, 2])
    totals = vals.sum(2).sum(2)
    diff = vals[:, :, :, 1] - vals[:, :, :, 0]

    def statistic(diffs):
        # Integer sums are exactly representable. Totals equal included plus excluded counts.
        included = (totals + diffs) * 0.5
        excluded = (totals - diffs) * 0.5

        def f(x):
            return 200 * x[..., 0] / (x[..., 1] + x[..., 2])

        return np.mean(f(included) - f(excluded), axis=-1)

    observed = statistic(diff.sum(2))
    rng = np.random.default_rng(seed)
    extremes = np.zeros(systems, dtype="int64")
    for z in range(0, permutations, 1000):
        batch = min(1000, permutations - z)
        signs = 2.0 * rng.integers(2, size=(batch, draws, matches), dtype=np.int8) - 1.0
        sums = np.einsum("bdm,sdmc->bsdc", signs, diff, optimize=True)
        values = statistic(sums)
        extremes += (np.abs(values) >= np.abs(observed) - 1.0e-10).sum(axis=0)
    raw = (extremes + 1) / (permutations + 1)
    order = np.argsort(raw)
    holm = np.empty_like(raw)
    holm[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(systems, 0, -1)))
    return [
        dict(observed=obs, permutations=permutations, extreme_draws=r, p_plus_one=p, holm=h)
        for obs, r, p, h in zip(observed, extremes, raw, holm)
    ]


def assemble(d, folder):
    scores = read_csv(folder / "swap_sentence_counts.csv")
    by_key = {
        (r["system"], int(r["seed"]), r["uid"], r["condition"]): np.array(
            [int(r[k]) for k in ("tp", "predicted", "gold")]
        )
        for r in scores
    }
    idx = {r.key: r.uid for r in d.target_hits}
    arr = [
        [
            [
                [
                    by_key[s, k, idx[a.key], m] + by_key[s, k, idx[b.key], m]
                    for m in ("excluded", "included")
                ]
                for a, b in d.pairs
            ]
            for k in PLAN["seeds"]
        ]
        for s in PLAN["systems"]
    ]
    return np.array(arr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--randomization", action="store_true")
    p.add_argument("--analysis", type=Path, default=RESULTS / "analysis")
    args = p.parse_args()
    d = Design(load_data())
    write_csv(RESULTS / "audit" / "balance.csv", balance(d))
    write_csv(RESULTS / "audit" / "review_linkage.csv", review_check(d))
    if args.randomization:
        data = assemble(d, args.analysis)
        effects = read_csv(args.analysis / "effects.csv")
        tests = randomization(data)
        for system, test in zip(PLAN["systems"], tests):
            (ref,) = [
                float(q["mean"])
                for q in effects
                if q["system"] == system
                and q["experiment"] == "swap"
                and q["scope"] == "matched"
                and q["metric"] == "f1"
            ]
            assert abs(ref - test["observed"]) < 1e-10
        write_csv(
            args.analysis / "randomization.csv",
            [{"system": s, **r} for s, r in zip(PLAN["systems"], tests)],
        )


if __name__ == "__main__":
    main()
