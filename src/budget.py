"""A pooled fit and four separate fits with the same total number of updates."""

from __future__ import annotations

import gc
import json
import math
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

from corpus import RESULTS, ROOT, SETS, Design, digest, identities, load_data, select, write_csv
from run_study import PLAN
from scoring import interval, score, scores
from verify_runs import check_run, predictions, read_csv

SEEDS = PLAN["seeds"][:5]


def allocate(rows, steps):
    """Integer largest-remainder allocation. Preserve insertion order to break ties."""
    if not rows or min(rows.values()) <= 0 or steps <= 0:
        raise ValueError("Counts must be positive")
    total = sum(rows.values())
    qr = {c: divmod(n * steps, total) for c, n in rows.items()}
    counts = {c: q for c, (q, r) in qr.items()}
    for c in sorted(rows, key=lambda c: -qr[c][1])[: steps - sum(counts.values())]:
        counts[c] += 1
    assert sum(counts.values()) == steps
    return counts


def allocation(d):
    n = Counter(r.corpus for r in d.clean)
    result = allocate({c: n[c] for c in SETS}, PLAN["steps"])
    assert list(result.values()) == [301, 420, 200, 199]
    return result


def run(d, dest, device="cuda", fp32=False):
    import torch

    from fit import train
    from neural import Cache

    budget = allocation(d)
    for system in PLAN["systems"]:
        enc, head = system.split("_")
        lr = json.loads((RESULTS / "tuning" / (system + ".json")).read_bytes())["rate"]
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
        for seed in SEEDS:
            for c, steps in budget.items():
                opts.steps = steps
                train(opts, d, cache, d.reviews, c + "-fixed", seed)
        del cache
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def verify(d, src, system, seed, corpus, steps, initial):
    var = corpus + "-fixed"
    path = src / system / var / str(seed)
    r = json.loads((path / "run.json").read_bytes())
    long = json.loads((RESULTS / "runs" / system / var / str(seed) / "run.json").read_bytes())
    assert r["settings"] == dict(long["settings"], steps=steps)
    s = r["settings"]
    assert (s["variant"], s["seed"], s["batch"]) == (var, seed, PLAN["batch"])
    assert system == s["encoder"] + "_" + s["head"] and not any(
        s[x] for x in ("synthetic", "tiny", "pilot")
    )
    assert s["bf16"] == initial["bf16"]
    assert r["head_initialization"] == initial["initialization"] == long["head_initialization"]
    assert r["parameters"] == initial["parameters"] == long["parameters"]
    assert r["peak_lr"] == long["peak_lr"] and r["peak_lr"][0] == s["lr"]
    assert set(r["checksums"]) == {
        "predictions.jsonl",
        "development.jsonl",
        "draws.csv",
        "training.csv",
    }
    assert set(r["code"]) == {"corpus.py", "fit.py", "neural.py", "review.py"}
    for folder, key in [(path, "checksums"), (ROOT / "src", "code")]:
        for name, sha in r[key].items():
            if digest(folder / name) != sha:
                raise ValueError(f"Checksum mismatch for {folder / name}")
    logs = read_csv(path / "training.csv")
    assert int(logs[-1]["step"]) == steps
    assert all(math.isfinite(float(t[k])) for t in logs for k in ("loss", "gradient_norm"))
    draws = read_csv(path / "draws.csv")
    seen = {x["uid"]: int(x["uses"]) for x in draws}
    ref = {x.uid for x in d.clean if x.corpus == corpus}
    assert len(draws) == len(seen) == s["slots"] and seen.keys() == ref
    assert sum(seen.values()) == steps * s["batch"] and min(seen.values()) > 0
    assert not identities(d.test) & {d.data[i].key for i in seen}
    dev = predictions(path / "development.jsonl", d.development)
    ds = scores(score(d.development, dev))
    assert set(r["final_development"]) == {"precision", "recall", "f1"}
    assert all(abs(ds[k] - v) < 1e-9 for k, v in r["final_development"].items())
    guesses = predictions(path / "predictions.jsonl", select(d.data, "test", corpus))
    info = dict(
        system=system,
        seed=seed,
        corpus=corpus,
        slots=s["slots"],
        steps=steps,
        presentations=sum(seen.values()),
        dev_f1=ds["f1"],
        wall_seconds=r["wall_seconds"],
        train_seconds=r["training_time"],
        initialization=r["head_initialization"],
        schedule=r["schedule"],
    )
    return guesses, info


def summarize(d, dest, out):
    meta = []
    rows = []
    summary = []
    budget = allocation(d)
    for system in PLAN["systems"]:
        for seed in SEEDS:
            combined, initial, *_ = check_run(d, system, "clean", seed)
            separate = {}
            used = 0
            for corpus, steps in budget.items():
                check_run(d, system, corpus + "-fixed", seed)
                y, r = verify(d, dest, system, seed, corpus, steps, initial)
                assert not separate.keys() & y.keys()
                separate.update(y)
                used += r["presentations"]
                meta.append(r)
            assert used == initial["steps"] * PLAN["batch"] and separate.keys() == combined.keys()
            for scope in ["all", *SETS]:
                subset = d.test if scope == "all" else select(d.data, "test", scope)
                a = scores(score(subset, combined))
                b = scores(score(subset, separate))
                rows.append(
                    dict(
                        system=system,
                        seed=seed,
                        scope=scope,
                        pooled=a["f1"],
                        separate=b["f1"],
                        gap=a["f1"] - b["f1"],
                    )
                )
        for scope in ["all", *SETS]:
            for key in ("pooled", "separate", "gap"):
                vals = [r[key] for r in rows if r["system"] == system and r["scope"] == scope]
                assert len(vals) == len(SEEDS)
                summary.append(dict(system=system, scope=scope, outcome=key, **interval(vals)))
    write_csv(out / "budget_runs.csv", meta)
    write_csv(out / "budget_repetitions.csv", rows)
    write_csv(out / "budget_summary.csv", summary)
    print(
        "Verified",
        len(meta),
        "separate fits and",
        len(rows),
        "aggregate and within-corpus comparisons.",
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "budget")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    a = p.parse_args()
    d = Design(load_data())
    if a.train or a.train_only:
        run(d, a.source, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, a.out)


if __name__ == "__main__":
    main()
