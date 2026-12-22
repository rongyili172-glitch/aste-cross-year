"""Budget control for the three restaurant years with the same total number of updates."""

from __future__ import annotations

import gc
import json
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path

from budget import SEEDS, allocate, verify
from corpus import RESULTS, Design, load_data, select, write_csv
from run_study import PLAN
from scoring import interval, score, scores
from verify_runs import check_run
from years import YEARS, restrict


def allocation(d):
    count = Counter(r.corpus for r in d.clean)
    n = allocate({c: count[c] for c in YEARS}, PLAN["steps"])
    assert list(n.values()) == [574, 274, 272]
    return n


def run(d, dest, device="cuda", fp32=False):
    import torch

    from fit import train
    from neural import Cache

    budget = allocation(d)
    for s in PLAN["systems"]:
        enc, head = s.split("_")
        lr = json.loads((RESULTS / "tuning" / (s + ".json")).read_bytes())["rate"]
        opts = Namespace(
            encoder=enc,
            head=head,
            device=device,
            dest=dest,
            synthetic=False,
            tiny=False,
            pilot=False,
            bf16=device == "cuda" and not fp32,
            lr=lr,
            dev_every=0,
            save_weights=None,
        )
        cache = Cache(list(d.data.values()), enc, head, device)
        for k in SEEDS:
            for c, n in budget.items():
                print("Restaurant budget", k, s, c, n, flush=True)
                opts.steps = n
                train(opts, d, cache, d.reviews, c + "-fixed", k)
        del cache
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def summarize(d, dest, out):
    budget = allocation(d)
    sub = restrict(d)
    items = {c: select(d.data, "test", c) for c in YEARS}
    items["restaurants"] = [r for r in d.test if r.corpus in YEARS]
    assert len(items["restaurants"]) == 1140
    reps = []
    groups = defaultdict(list)
    meta = []
    for s in PLAN["systems"]:
        for k in SEEDS:
            pool, initial, *_ = check_run(sub, s, "clean", k, root=RESULTS / "years")
            part = {}
            total = 0
            for c, n in budget.items():
                check_run(d, s, c + "-fixed", k)
                guesses, info = verify(d, dest, s, k, c, n, initial)
                assert not guesses.keys() & part.keys()
                part.update(guesses)
                total += info["presentations"]
                meta.append(info)
            assert total == initial["steps"] * PLAN["batch"] == 35840
            assert part.keys() == {r.uid for r in items["restaurants"]}
            for scope, rows in items.items():
                a, b = [scores(score(rows, pred))["f1"] for pred in (pool, part)]
                result = dict(pooled=a, separate=b, gap=a - b)
                reps.append(dict(system=s, seed=k, scope=scope, **result))
                for key, val in result.items():
                    groups[s, scope, key].append(val)
    assert (
        len(meta) == 30 and len(reps) == 40 and all(len(g) == len(SEEDS) for g in groups.values())
    )
    agg = [dict(system=s, scope=c, outcome=m, **interval(g)) for (s, c, m), g in groups.items()]
    write_csv(out / "restbudget_runs.csv", meta)
    write_csv(out / "restbudget_repetitions.csv", reps)
    write_csv(out / "restbudget_summary.csv", agg)
    print("Checked the total budget and", len(agg), "summaries for the restaurant domain.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "restbudget")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    a = p.parse_args()
    d = Design(load_data())
    if a.train or a.train_only:
        run(d, a.source, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, a.out)


if __name__ == "__main__":
    main()
