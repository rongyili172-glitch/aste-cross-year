"""Compare matched blocks of earlier sentences and exact labeled copies at fixed size."""

from __future__ import annotations

import copy
import gc
import json
import statistics
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from corpus import MAN, RESULTS, Design, identities, load_data, signature, write_csv
from factorial_transfer import SEEDS, make_plans, partition, verify
from run_study import PLAN
from scoring import contributions, interval, score, scores
from verify_runs import check_block, read_csv

ARMS = ("earlier-U", "copies-E")
MANIFEST = MAN / "matched_early.csv"


def matrix(eligible, candidates):
    def attributes(rows):
        return np.array([(len(q.words), len(q.gold), *signature(q)) for q in rows], dtype=np.int64)

    dif = np.abs(attributes(eligible)[:, None, :] - attributes(candidates)[None, :, :])
    return dif[:, :, 0] ** 2 + 64 * dif[:, :, 1] + 16 * dif[:, :, 2:].sum(axis=2)


def pairs(d, create=False):
    item = partition(d)["15res"]
    e = item["E"]
    u = item["U"]
    costs = matrix(e, u)
    a, b = linear_sum_assignment(costs)
    optimum = int(costs[a, b].sum())
    assert a.tolist() == list(range(258)) and len(set(b)) == len(a)

    def records(indices):
        return [
            dict(
                copy=q.uid,
                earlier=u[j].uid,
                words_copy=len(q.words),
                words_earlier=len(u[j].words),
                triplets=len(q.gold),
                same_profile=int(signature(q) == signature(u[j])),
                cost=int(costs[i, j]),
            )
            for i, (q, j) in enumerate(zip(e, indices))
        ]

    if create:
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
        write_csv(MANIFEST, records(b))
    saved = read_csv(MANIFEST)
    pos = {r.uid: i for i, r in enumerate(u)}
    j = [pos[q["earlier"]] for q in saved]
    assert len(saved) == len(set(j)) == 258
    assert saved == [{k: str(x) for k, x in r.items()} for r in records(j)]
    assert int(costs[a, j].sum()) == optimum
    selected = [(x, u[col]) for x, col in zip(e, j)]
    assert all(len(x.gold) == len(y.gold) for x, y in selected)
    assert sum(signature(x) == signature(y) for x, y in selected) == 251
    assert statistics.median(abs(len(x.words) - len(y.words)) for x, y in selected) == 0
    return selected


def build(d):
    chosen = pairs(d)
    by_copy = dict(chosen)
    full = make_plans(d)["15-DRE"]
    earlier = [by_copy.get(r, r) for r in full]
    assert len(set(earlier) & set(full)) == 1202
    assert not identities(earlier) & identities(d.test)
    assert identities(full) & identities(d.test) == d.overlap
    assert len(identities(full) & identities(earlier)) == 718
    for rows in (earlier, full):
        assert len(rows) == len(set(rows)) == 1460 and len(identities(rows)) == 976
        assert sum(len(r.gold) for r in rows) == 2405
    data = dict(zip(ARMS, (earlier, full)))
    assert [(q, r) for q, r in zip(full, earlier) if q != r] == chosen
    return data


def paired(d, arm, plans):
    if arm not in ARMS:
        raise ValueError(arm)
    other = ARMS[1 - ARMS.index(arm)]
    trial = copy.copy(d)
    trial.clean = plans[arm]

    def slots(v, k):
        if v != "clean":
            raise ValueError(v)
        # The second entry affects sorting and padding only.
        return list(zip(plans[arm], plans[other]))

    trial.train_slots = slots
    return trial


def run(d, dest, device="cuda", fp32=False):
    import torch

    from fit import train
    from neural import Cache

    data = build(d)
    for s in PLAN["systems"]:
        enc, head = s.split("_")
        lr = json.loads((RESULTS / "tuning" / (s + ".json")).read_bytes())["rate"]
        opts = Namespace(
            encoder=enc,
            head=head,
            device=device,
            synthetic=False,
            tiny=False,
            steps=PLAN["steps"],
            pilot=False,
            bf16=device == "cuda" and not fp32,
            lr=lr,
            dev_every=0,
            save_weights=None,
        )
        cache = Cache(list(d.data.values()), enc, head, device)
        for k in SEEDS:
            for name in ARMS:
                print("Source replacement", name, s, k, flush=True)
                opts.dest = dest / name
                train(opts, paired(d, name, data), cache, d.reviews, "clean", k)
        del cache
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def summarize(d, dest, out):
    data = build(d)
    meta = []
    rows = []
    by_key = defaultdict(list)
    strata = dict(exposed=d.target_hits, remaining=d.target_other)
    for s in PLAN["systems"]:
        for k in SEEDS:
            _, ref, _ = check_block(d, s, k, ["clean"])
            predictions = {}
            info = {}
            visits = {}
            for name in ARMS:
                guesses, r = verify(d, data, dest, s, k, name, ref[0])
                draws = read_csv(dest / name / s / "clean" / str(k) / "draws.csv")
                by_uid = {x["uid"]: int(x["uses"]) for x in draws}
                counts = [by_uid[q.uid] for q in data[name]]
                t = sum(n * len(q.gold) for q, n in zip(data[name], counts))
                r["triplet_presentations"] = t
                info[name] = r
                visits[name] = counts
                meta.append(r)
                predictions[name] = guesses
            for key in ("initialization", "schedule", "presentations", "triplet_presentations"):
                assert len({v[key] for v in info.values()}) == 1
            assert visits[ARMS[0]] == visits[ARMS[1]]

            def value(q):
                f, g = [scores(score(q, predictions[n]))["f1"] for n in ARMS]
                return dict(earlier=f, copies=g, gap=g - f)

            f0, f1 = [{c: score(q, predictions[n]) for c, q in strata.items()} for n in ARMS]
            parts = contributions(f0, f1)
            assert abs(sum(parts.values()) - value(d.target)["gap"]) < 1e-10
            for scope, q in dict(target=d.target, **strata).items():
                result = value(q)
                if scope in parts:
                    result["component"] = parts[scope]
                for m, v in result.items():
                    rows.append(dict(system=s, seed=k, scope=scope, metric=m, value=v))
                    by_key[s, scope, m].append(v)
    assert len(rows) == 110 and len(meta) == 20 and all(len(v) == 5 for v in by_key.values())
    summary = [dict(system=s, scope=c, metric=m, **interval(v)) for (s, c, m), v in by_key.items()]
    write_csv(out / "replacement_runs.csv", meta)
    write_csv(out / "replacement_repetitions.csv", rows)
    write_csv(out / "replacement_summary.csv", summary)
    print("Verified all 20 replacements, equal visits and equal triplet presentations.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "replacement")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    a = p.parse_args()
    d = Design(load_data())
    if a.train or a.train_only:
        run(d, a.source, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, a.out)


if __name__ == "__main__":
    main()
