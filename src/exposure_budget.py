"""Response to earlier text at two update budgets and approximately equal passes."""

from __future__ import annotations

import copy
import gc
import json
import math
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path

from corpus import RESULTS, ROOT, Design, digest, identities, load_data, select, write_csv
from factorial_transfer import SEEDS, make_plans
from factorial_transfer import verify as verify_fixed
from run_study import PLAN
from scoring import interval, score, scores
from verify_runs import check_block, predictions, read_csv

UPDATES = {"15": 2704, "16": 2719, "union": 1916}
LENGTHS = {"15": 604, "16": 598, "union": 1202}
CELLS = tuple(c + suffix for c in UPDATES for suffix in ("", "-U"))


def budget(c):
    return UPDATES[c.split("-")[0]]


def plan(d):
    fixed = make_plans(d)
    data = {"union": fixed["union"]}
    for c, n in LENGTHS.items():
        if c != "union":
            data[c] = [r for r in d.clean if r.corpus == c + "res"]
        aug = c + "-U"
        data[aug] = fixed[aug]
        assert len(data[c]) == n
        assert len(data[aug]) == n + 854 and data[aug][854:] == data[c]
        assert all(r.corpus == "14res" for r in data[aug][:854])
        assert not identities(data[aug]) & (identities(d.test) | identities(d.development))
        assert round(PLAN["steps"] * (n + 854) / n) == budget(c) == budget(aug)
        assert abs(budget(c) * 32 / (n + 854) - PLAN["steps"] * 32 / n) < 0.02
    assert set(data) == set(CELLS)
    return data


def condition(d, name, data):
    trial = copy.copy(d)
    trial.clean = data[name]
    return trial


def run(d, dest, device="cuda", fp32=False):
    import torch

    from fit import train
    from neural import Cache

    data = plan(d)
    for k in SEEDS:
        for s in PLAN["systems"]:
            enc, head = s.split("_")
            lr = json.loads((RESULTS / "tuning" / (s + ".json")).read_bytes())["rate"]
            opts = Namespace(
                encoder=enc,
                head=head,
                device=device,
                synthetic=False,
                tiny=False,
                pilot=False,
                bf16=device == "cuda" and not fp32,
                lr=lr,
                dev_every=0,
                save_weights=None,
            )
            cache = Cache(list(d.data.values()), enc, head, device)
            for name in CELLS:
                opts.dest = dest / name
                opts.steps = budget(name)
                print("Long schedule", s, k, name, opts.steps, flush=True)
                train(opts, condition(d, name, data), cache, d.reviews, "clean", k)
            del cache
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()


def verify(d, data, dest, s, k, name, initial):
    p = dest / name / s / "clean" / str(k)
    r = json.loads((p / "run.json").read_bytes())
    main = json.loads((RESULTS / "runs" / s / "clean" / str(k) / "run.json").read_bytes())
    n = len(data[name])
    steps = budget(name)
    cfg = r["settings"]
    assert cfg == dict(main["settings"], steps=steps, slots=n)
    assert (
        cfg["variant"] == "clean" and cfg["seed"] == k and s == cfg["encoder"] + "_" + cfg["head"]
    )
    assert not any(cfg[x] for x in ("pilot", "tiny", "synthetic"))
    assert cfg["batch"] == PLAN["batch"] and cfg["bf16"] == initial["bf16"]
    assert r["head_initialization"] == main["head_initialization"] == initial["initialization"]
    assert r["peak_lr"] == main["peak_lr"] and r["peak_lr"][0] == cfg["lr"]
    assert r["parameters"] == main["parameters"] == initial["parameters"]
    assert set(r["checksums"]) == {
        "predictions.jsonl",
        "development.jsonl",
        "draws.csv",
        "training.csv",
    }
    assert set(r["code"]) == {"fit.py", "corpus.py", "neural.py", "review.py"}
    for directory, key in [(ROOT / "src", "code"), (p, "checksums")]:
        for f, h in r[key].items():
            if digest(directory / f) != h:
                raise ValueError("Inconsistent file " + str(directory / f))
    log = read_csv(p / "training.csv")
    assert int(log[-1]["step"]) == steps
    assert all(math.isfinite(float(q[f])) for q in log for f in ("loss", "gradient_norm"))
    draws = read_csv(p / "draws.csv")
    counts = {row["uid"]: int(row["uses"]) for row in draws}
    assert len(counts) == len(draws) == n and counts.keys() == {row.uid for row in data[name]}
    assert min(counts.values()) > 0 and sum(counts.values()) == steps * PLAN["batch"]
    assert not {d.data[i].key for i in counts} & (identities(d.development) | identities(d.test))
    sub = data[name.split("-")[0]]
    realized = sum(counts[row.uid] for row in sub) / len(sub)
    dev = predictions(p / "development.jsonl", d.development)
    stats = scores(score(d.development, dev))
    assert set(r["final_development"]) == {"precision", "recall", "f1"}
    assert all(abs(stats[key] - val) < 1e-9 for key, val in r["final_development"].items())
    guesses = predictions(p / "predictions.jsonl", d.test)
    return guesses, dict(
        system=s,
        seed=k,
        cell=name,
        steps=steps,
        rows=n,
        presentations=sum(counts.values()),
        baseline_rows=len(sub),
        baseline_visits=realized,
        average_visits=sum(counts.values()) / n,
        reference_visits=PLAN["steps"] * PLAN["batch"] / len(sub),
        dev_f1=stats["f1"],
        wall_seconds=r["wall_seconds"],
        initialization=r["head_initialization"],
        schedule=r["schedule"],
    )


def contrasts(a, b, c, d):
    """A(T), B(T), A(L), B(L)."""
    z = dict(
        base=a,
        augmented=b,
        long_base=c,
        long_augmented=d,
        fixed=b - a,
        matched_visits=d - a,
        fixed_long=d - c,
        longer_base=c - a,
        longer_augmented=d - b,
    )
    assert abs(z["matched_visits"] - z["longer_base"] - z["fixed_long"]) < 1e-10
    assert abs(z["matched_visits"] - z["fixed"] - z["longer_augmented"]) < 1e-10
    return z


def summarize(d, dest, out):
    data = plan(d)
    fixed = make_plans(d)
    records = []
    meta = []
    groups = defaultdict(list)
    for k in SEEDS:
        for s in PLAN["systems"]:
            refs, details, _ = check_block(d, s, k, ["clean", "15res-fixed", "16res-fixed"])
            short = {"15": refs["15res-fixed"], "16": refs["16res-fixed"]}
            long = {}
            for name in CELLS:
                if name not in short:
                    short[name], _ = verify_fixed(
                        d, fixed, RESULTS / "factor", s, k, name, details[0]
                    )
                long[name], info = verify(d, data, dest, s, k, name, details[0])
                meta.append(info)
            for target in ("15res", "16res"):
                rows = select(d.data, "test", target)
                for c, baseline in [(target[:2], "single"), ("union", "both")]:
                    f = [
                        scores(score(rows, x[key]))["f1"]
                        for x in (short, long)
                        for key in (c, c + "-U")
                    ]
                    z = contrasts(*f)
                    for m, value in z.items():
                        records.append(
                            dict(
                                system=s,
                                target=target,
                                baseline=baseline,
                                seed=k,
                                metric=m,
                                value=value,
                            )
                        )
                        groups[s, target, baseline, m].append(value)
    assert len(meta) == 60 and len(records) == 360 and all(len(v) == 5 for v in groups.values())
    summary = [
        dict(system=s, target=c, baseline=t, metric=m, **interval(v))
        for (s, c, t, m), v in groups.items()
    ]
    write_csv(out / "exposure_runs.csv", meta)
    write_csv(out / "exposure_repetitions.csv", records)
    write_csv(out / "exposure_summary.csv", summary)
    print("Verified 60 longer fits and", len(summary), "budget-specific estimates.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "exposure")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    d = Design(load_data())
    if a.train or a.train_only:
        run(d, a.source, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, a.out)


if __name__ == "__main__":
    main()
