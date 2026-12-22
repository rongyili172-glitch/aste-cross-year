"""Fit the experimental roster serially on a single device. Completed runs are verified on restart."""

import argparse
import gc
import json
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

from corpus import MAN, RESULTS, ROOT, Design, digest, load_data

PLAN = json.loads((MAN / "plan.json").read_bytes())


def roster(systems=None, stages=None, seeds=None):
    stages = set(stages or [])
    groups = PLAN["strata"]
    if stages - set(g["name"] for g in groups):
        raise ValueError("Unknown experiment.")
    if set(seeds or []) - set(PLAN["seeds"]):
        raise ValueError("Unknown seed")
    for j, seed in enumerate(PLAN["seeds"]):
        if seeds and seed not in seeds:
            continue
        for system in systems or PLAN["systems"]:
            for g in groups:
                if j >= g["n"] or (stages and g["name"] not in stages):
                    continue
                for variant in g["variants"]:
                    yield system, variant, seed, g["name"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems", nargs="+", choices=PLAN["systems"])
    p.add_argument("--stages", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--dest", type=Path, default=RESULTS / "runs")
    p.add_argument(
        "--tuning",
        type=Path,
        default=RESULTS / "tuning",
        help="Directory with verified learning-rate selections.",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--status",
        action="store_true",
        help="Count planned and completed fits without loading a GPU.",
    )
    args = p.parse_args()
    runs = list(roster(args.systems, args.stages, args.seeds))
    paths = [args.dest / s / v / str(z) for s, v, z, g in runs]
    if len(paths) != len(set(paths)) or not paths:
        raise ValueError("Empty or duplicated roster")
    if args.status:
        from collections import Counter

        todo = Counter()
        done = Counter()
        cost = Counter()
        for (s, v, z, g), path in zip(runs, paths):
            todo[s, g] += 1
            if (path / "run.json").exists():
                seen = json.loads((path / "run.json").read_bytes())
                done[s, g] += 1
                cost[s, g] += seen["wall_seconds"]
        for k, v in todo.items():
            print(*k, f"{done[k]}/{v}", f"{cost[k] / 3600:.2f} GPU wall hours")
        print("Total", sum(done.values()), "of", len(runs))
        return
    import torch

    from fit import BATCH, STEPS, train
    from neural import Cache

    assert (STEPS, BATCH) == (PLAN["steps"], PLAN["batch"])
    bf16 = args.device == "cuda" and not args.fp32
    if bf16 and not torch.cuda.is_bf16_supported():
        p.error("Use --fp32 for a GPU that lacks BF16.")
    d = Design(load_data())
    rates = {
        s: json.loads((args.tuning / (s + ".json")).read_bytes())["rate"]
        for s in {v[0] for v in runs}
    }
    active = None
    cache = None
    for number, ((system, variant, seed, g), path) in enumerate(zip(runs, paths), 1):
        print(
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            f"{number}/{len(runs)}",
            system,
            variant,
            seed,
            g,
            flush=True,
        )
        enc, head = system.split("_")
        opts = Namespace(
            encoder=enc,
            head=head,
            steps=STEPS,
            device=args.device,
            dest=args.dest,
            synthetic=False,
            tiny=False,
            pilot=False,
            lr=rates[system],
            bf16=bf16,
            dev_every=0,
            save_weights=None,
        )
        if (path / "run.json").exists():
            prev = json.loads((path / "run.json").read_bytes())
            if any(digest(ROOT / "src" / k) != h for k, h in prev["code"].items()):
                raise ValueError(
                    f"Training code changed since {path}. Select another --dest for new work."
                )
            # train checks the settings and output hashes before skipping a completed fit.
        elif active != system:
            del cache
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
            cache = Cache(list(d.data.values()), enc, head, args.device)
            active = system
        train(opts, d, cache, d.reviews, variant, seed)
    print("Finished", len(runs), "fits", flush=True)


if __name__ == "__main__":
    main()
