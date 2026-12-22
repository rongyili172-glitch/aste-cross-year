"""Separate pooled restaurant years, restored test matches and the addition of laptops."""

from __future__ import annotations

import copy
import gc
import json
import math
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

from corpus import RESULTS, SETS, Design, identities, load_data, select, write_csv
from run_study import PLAN
from scoring import contributions, interval, score, scores
from verify_runs import check_block

CONDITIONS = ["clean", "pool"]
YEARS = tuple(c for c in SETS if c.endswith("res"))
SCOPES = (*YEARS, "restaurants")


def restrict(d):
    sub = copy.copy(d)
    sub.train = [r for r in d.train if r.corpus in YEARS]
    sub.clean = [r for r in d.clean if r.corpus in YEARS]
    assert (len(sub.clean), len(sub.train)) == (2467, 2728)
    assert len(identities(sub.clean)) == 1590
    assert not identities(sub.clean) & identities(d.test)
    assert set(sub.train) - set(sub.clean) == set(d.train) - set(d.clean)
    assert all(r.corpus == "14lap" for r in set(d.train) - set(sub.train))
    return sub


def run(d, dest, seeds, device, fp32):
    import torch

    from fit import train
    from neural import Cache

    sub = restrict(d)
    for k in seeds:
        for s in PLAN["systems"]:
            enc, head = s.split("_")
            lr = json.loads((RESULTS / "tuning" / (s + ".json")).read_bytes())["rate"]
            cfg = Namespace(
                encoder=enc,
                head=head,
                steps=PLAN["steps"],
                device=device,
                dest=dest,
                synthetic=False,
                tiny=False,
                pilot=False,
                bf16=device == "cuda" and not fp32,
                dev_every=0,
                save_weights=None,
                lr=lr,
            )
            print("Restaurant years", s, k, flush=True)
            cache = Cache(list(d.data.values()), enc, head, device)
            for v in CONDITIONS:
                train(cfg, sub, cache, d.reviews, v, k)
            del cache
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()


def contrasts(v):
    s, r0, r1, p0, p1 = [
        v[k] for k in ("separate", "rest_filtered", "rest_raw", "all_filtered", "all_raw")
    ]
    changes = dict(
        transfer=r0 - s,
        restoration=r1 - r0,
        raw_total=r1 - s,
        laptops_filtered=p0 - r0,
        laptops_raw=p1 - r1,
        all_restoration=p1 - p0,
        interaction=(p1 - p0) - (r1 - r0),
        all_transfer=p0 - s,
        all_total=p1 - s,
    )

    def eq(a, b):
        assert math.isclose(a, b, abs_tol=1e-10, rel_tol=0)

    eq(changes["transfer"] + changes["restoration"], changes["raw_total"])
    eq(
        changes["transfer"] + changes["laptops_filtered"] + changes["all_restoration"],
        changes["all_total"],
    )
    eq(changes["interaction"], changes["laptops_raw"] - changes["laptops_filtered"])
    return changes


def summarize(d, dest, seeds, out):
    sub = restrict(d)
    runs = []
    reps = []
    groups = defaultdict(list)
    sets = {c: select(d.data, "test", c) for c in YEARS}
    sets["restaurants"] = [r for r in d.test if r.corpus in YEARS]
    assert (
        len(sets["restaurants"]) == 1140 and sum(len(r.gold) for r in sets["restaurants"]) == 1993
    )
    for k in seeds:
        for s in PLAN["systems"]:
            rest, metadata, _ = check_block(sub, s, k, CONDITIONS, root=dest)
            main, base, _ = check_block(d, s, k, CONDITIONS + [c + "-fixed" for c in YEARS])
            for key in ("parameters", "bf16", "initialization", "steps"):
                assert len({q[key] for q in metadata + base}) == 1
            runs.extend(metadata)
            merged = {u: y for c in YEARS for u, y in main[c + "-fixed"].items()}
            assert merged.keys() == {r.uid for r in sets["restaurants"]}
            guesses = dict(
                separate=merged,
                rest_filtered=rest["clean"],
                rest_raw=rest["pool"],
                all_filtered=main["clean"],
                all_raw=main["pool"],
            )
            for scope, items in sets.items():
                f = {j: scores(score(items, pred))["f1"] for j, pred in guesses.items()}
                result = {**f, **contrasts(f)}
                if scope == "15res":
                    strata = dict(exposed=d.target_hits, remaining=d.target_other)
                    clean, raw = [
                        {name: score(rows, rest[v]) for name, rows in strata.items()}
                        for v in CONDITIONS
                    ]
                    parts = contributions(clean, raw)
                    assert abs(sum(parts.values()) - result["restoration"]) < 1e-10
                    for name, x in parts.items():
                        result["component_" + name] = x
                for metric, value in result.items():
                    reps.append(dict(system=s, scope=scope, seed=k, metric=metric, value=value))
                    groups[s, scope, metric].append(value)
    assert all(len(seq) == len(seeds) for seq in groups.values())
    agg = [
        dict(system=s, scope=scope, metric=m, **interval(seq))
        for (s, scope, m), seq in groups.items()
    ]
    write_csv(out / "years_runs.csv", runs)
    write_csv(out / "years_repetitions.csv", reps)
    write_csv(out / "years_summary.csv", agg)
    print(
        "Verified",
        len(runs),
        "restaurant-only fits and",
        len(agg),
        "within-domain policy summaries.",
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "years")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--draws", type=int, choices=[3, 4, 5], default=5)
    a = p.parse_args()
    d = Design(load_data())
    seeds = PLAN["seeds"][: a.draws]
    if a.train or a.train_only:
        run(d, a.source, seeds, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, seeds, a.out)


if __name__ == "__main__":
    main()
