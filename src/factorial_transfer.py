"""Partition additions by input provenance and estimate group contributions exactly."""

from __future__ import annotations

import copy
import gc
import json
import math
import statistics
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path

from corpus import RESULTS, ROOT, Design, digest, identities, load_data, select, write_csv
from run_study import PLAN
from scoring import contributions, interval, score, scores
from verify_runs import check_block, predictions, read_csv

TARGETS = ("15res", "16res")
# D adds source sentences absent from target training, R repeats training text,
# E restores labeled test copies, and U adds 14Res text absent from both later releases.
GROUPS = {"15res": "DRE", "16res": "DR"}
SEEDS = PLAN["seeds"][:5]
CELLS = (
    "15-D",
    "15-R",
    "15-E",
    "union",
    "15-DE",
    "15-RE",
    "15-DRE",
    "16-D",
    "16-R",
    "15-U",
    "16-U",
    "union-U",
)


def subsets(groups):
    return ["".join(c) for n in range(len(groups) + 1) for c in combinations(groups, n)]


def lookup(c, token):
    if token == "DR":
        return "union"
    if token == "DRU":
        return "union-U"
    if not token:
        return c + "-fixed"
    name = c[:2] + "-" + token
    if name not in CELLS:
        raise ValueError((c, token))
    return name


def partition(d):
    sets = {c: [r for r in d.clean if r.corpus == c] for c in TARGETS}
    early = [r for r in d.clean if r.corpus == "14res"]
    later = identities(r for r in d.data.values() if r.corpus in TARGETS)
    u = [r for r in early if r.key not in later]
    assert len(early) == 1265 and len(u) == len(identities(u)) == 854
    assert sum(len(r.gold) for r in u) == 1568
    data = {}
    for c, other, size, n, ngold, rgold in [
        ("15res", "16res", 604, 114, 194, 815),
        ("16res", "15res", 598, 120, 192, 820),
    ]:
        target = sets[c]
        assert len(target) == len(identities(target)) == size
        by_key = {r.key: r for r in target}
        src = sets[other]
        novel = [r for r in src if r.key not in by_key]
        repeat = [r for r in src if r.key in by_key]
        assert len(repeat) == 484 and len(novel) == n
        assert (sum(len(r.gold) for r in novel), sum(len(r.gold) for r in repeat)) == (ngold, rgold)
        assert sum(by_key[r.key].gold == r.gold for r in repeat) == 474
        assert all(by_key[r.key].text == r.text for r in repeat)
        dev = {r.key: r for r in select(d.data, "dev", c)}
        hits = [r for r in novel if r.key in dev]
        assert len(hits) == (114 if c == "15res" else 112)
        assert sum(dev[r.key].gold == r.gold for r in hits) == len(hits) - 1
        assert all(dev[r.key].text == r.text for r in hits)
        item = {"base": target, "D": novel, "R": repeat, "U": u}
        if c == "15res":
            item["E"] = d.donors
            matching = {r.key: r for r in d.target}
            assert all(
                (r.text, r.gold) == (matching[r.key].text, matching[r.key].gold) for r in d.donors
            )
            assert len(d.donors) == len(identities(d.donors)) == 258
        data[c] = item
    return data


def make_plans(d):
    groups = partition(d)
    plans = {}
    dev = identities(d.development)
    test = identities(d.test)
    for c, item in groups.items():
        for token in subsets(GROUPS[c]) + ["U", "DRU"]:
            if not token:
                continue
            name = lookup(c, token)
            selected = set(item["base"])
            for letter in token:
                assert selected.isdisjoint(item[letter])
                selected.update(item[letter])
            rows = [r for r in d.train if r in selected]
            assert len(rows) == len(selected)
            assert not dev & identities(rows)
            assert test & identities(rows) == (d.overlap if "E" in token else set())
            if name in plans:
                assert rows == plans[name]
            plans[name] = rows
    assert set(plans) == set(CELLS)
    assert len(plans["union"]) == 1202 and len(identities(plans["union"])) == 718
    assert len(plans["union-U"]) == 2056 and len(identities(plans["union-U"])) == 1572
    assert len(plans["15-DRE"]) == 1460
    return plans


def condition(d, name, plans=None):
    """The frozen fit routine reads the selected slots via the generic 'clean' branch.
    In this experiment, exposure is defined and verified by cell, independently of that branch.
    """
    trial = copy.copy(d)
    trial.clean = (plans if plans is not None else make_plans(d))[name]
    return trial


def bigrams(key):
    tokens = key.split()
    return Counter(zip(tokens, tokens[1:]))


def closest(query, reference):
    """Exact multiset Dice maxima. Candidate ties follow corpus order."""
    postings = defaultdict(list)
    lengths = []
    for j, r in enumerate(reference):
        ctr = bigrams(r.key)
        lengths.append(sum(ctr.values()))
        for g, f in ctr.items():
            postings[g].append((j, f))
    result = []
    for row in query:
        ctr = bigrams(row.key)
        count = sum(ctr.values())
        overlap = Counter()
        for g, f in ctr.items():
            for j, m in postings[g]:
                overlap[j] += min(f, m)
        best = 0.0
        uid = ""
        for j in sorted(overlap):
            val = 2 * overlap[j] / (count + lengths[j])
            if val > best:
                best = val
                uid = reference[j].uid
        result.append(dict(query=row.uid, neighbor=uid, dice=best, close=int(best >= 0.8)))
    return result


def audit(d, out):
    groups = partition(d)
    detail = []
    for c, item in groups.items():
        other = [r for r in d.data.values() if r.corpus == c]
        for letter, rows in item.items():
            if letter == "base":
                continue
            for r in rows:
                links = [p for p in other if p.key == r.key]
                kind = {"D": "dev", "R": "train", "U": "none", "E": "test"}[letter]
                assert all(p.split == kind for p in links)
                detail.append(
                    dict(
                        target=c,
                        group=letter,
                        source=r.uid,
                        triplets=len(r.gold),
                        linked="|".join(p.uid for p in links),
                        target_split=kind if links else "none",
                        verbatim=int(any(p.text == r.text for p in links)),
                        annotations_equal=int(any(p.gold == r.gold for p in links)),
                    )
                )
    write_csv(out / "factor_inputs.csv", detail)
    plans = make_plans(d)
    write_csv(
        out / "factor_cells.csv",
        [
            dict(
                cell=n,
                rows=len(plans[n]),
                keys=len(identities(plans[n])),
                test_matches=len(identities(plans[n]) & identities(d.test)),
                triplets=sum(len(r.gold) for r in plans[n]),
            )
            for n in CELLS
        ],
    )
    u = groups["15res"]["U"]
    ref = [r for r in d.data.values() if r.corpus in TARGETS]
    forward = closest(u, ref)
    back = closest([r for r in ref if r.split == "test"], u)
    write_csv(out / "factor_neighbors.csv", forward + back)
    hold = {v["query"] for v in back if not v["close"]}
    print(f"{len(u)} sentences from 14Res training are absent from both later releases.")
    return hold


def run(d, dest, device="cuda", fp32=False):
    import torch

    from fit import train
    from neural import Cache

    plans = make_plans(d)
    for seed in SEEDS:
        for system in PLAN["systems"]:
            enc, head = system.split("_")
            lr = json.loads((RESULTS / "tuning" / (system + ".json")).read_bytes())["rate"]
            args = Namespace(
                encoder=enc,
                head=head,
                device=device,
                steps=PLAN["steps"],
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
                args.dest = dest / name
                print("Adding source groups", name, system, seed, flush=True)
                train(args, condition(d, name, plans), cache, d.reviews, "clean", seed)
            del cache
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()


def verify(d, plans, path, system, seed, name, initial):
    folder = path / name / system / "clean" / str(seed)
    r = json.loads((folder / "run.json").read_bytes())
    base = json.loads((RESULTS / "runs" / system / "clean" / str(seed) / "run.json").read_bytes())
    rows = plans[name]
    s = r["settings"]
    assert s == dict(base["settings"], slots=len(rows))
    assert (
        s["seed"] == seed and s["variant"] == "clean" and system == s["encoder"] + "_" + s["head"]
    )
    assert (s["batch"], s["steps"]) == (PLAN["batch"], PLAN["steps"])
    assert not any(s[k] for k in ("synthetic", "pilot", "tiny"))
    assert r["parameters"] == initial["parameters"] == base["parameters"]
    assert r["head_initialization"] == initial["initialization"] == base["head_initialization"]
    assert (
        r["peak_lr"] == base["peak_lr"]
        and r["peak_lr"][0] == s["lr"]
        and s["bf16"] == initial["bf16"]
    )
    assert set(r["checksums"]) == {
        "development.jsonl",
        "training.csv",
        "draws.csv",
        "predictions.jsonl",
    }
    assert set(r["code"]) == {"fit.py", "corpus.py", "neural.py", "review.py"}
    for root, key in [(ROOT / "src", "code"), (folder, "checksums")]:
        for f, h in r[key].items():
            if digest(root / f) != h:
                raise ValueError("Invalid checksum " + str(root / f))
    logs = read_csv(folder / "training.csv")
    assert int(logs[-1]["step"]) == s["steps"]
    assert all(math.isfinite(float(t[k])) for t in logs for k in ("loss", "gradient_norm"))
    draws = read_csv(folder / "draws.csv")
    used = {r["uid"]: int(r["uses"]) for r in draws}
    assert len(draws) == len(used) == len(rows) and used.keys() == {q.uid for q in rows}
    assert min(used.values()) > 0 and sum(used.values()) == s["steps"] * s["batch"]
    assert not identities(rows) & identities(d.development)
    hits = identities(rows) & identities(d.test)
    assert hits == (d.overlap if "E" in name else set())
    dev = predictions(folder / "development.jsonl", d.development)
    stats = scores(score(d.development, dev))
    assert set(r["final_development"]) == {"precision", "recall", "f1"}
    assert all(abs(stats[k] - v) < 1e-9 for k, v in r["final_development"].items())
    pred = predictions(folder / "predictions.jsonl", d.test)
    return pred, dict(
        system=system,
        seed=seed,
        cell=name,
        slots=len(rows),
        identities=len(identities(rows)),
        steps=s["steps"],
        presentations=sum(used.values()),
        test_matches=len(hits),
        dev_f1=stats["f1"],
        wall_seconds=r["wall_seconds"],
        train_seconds=r["training_time"],
        initialization=r["head_initialization"],
        schedule=r["schedule"],
    )


def decompose(values, letters):
    """Enumerate every order and keep the actual increments before averaging."""
    assert set(values) == set(subsets(letters))
    changes = defaultdict(list)
    details = []
    for order in permutations(letters):
        previous = ""
        total = 0.0
        for label in order:
            added = "".join(x for x in letters if x in previous + label)
            value = values[added] - values[previous]
            changes[label].append(value)
            total += value
            details.append(
                dict(order="".join(order), group=label, prior=previous or "base", value=value)
            )
            previous = added
        assert abs(total - (values[letters] - values[""])) < 1e-10
    shares = {label: statistics.mean(changes[label]) for label in letters}
    assert abs(sum(shares.values()) - (values[letters] - values[""])) < 1e-10
    return shares, details


def contrasts(c, values):
    letters = GROUPS[c]
    shares, detail = decompose(values, letters)
    result = {"cell_" + (g or "base"): f for g, f in values.items()}
    result.update(
        outside_first=values["D"] - values[""],
        repeat_first=values["R"] - values[""],
        outside_last_filtered=values["DR"] - values["R"],
        repeat_last_filtered=values["DR"] - values["D"],
        filtered=values["DR"] - values[""],
        total=values[letters] - values[""],
    )
    if "E" in letters:
        result.update(restoration=values["DRE"] - values["DR"])
    result.update({"shapley_" + g: x for g, x in shares.items()})
    return result, detail


def summarize(d, dest, out):
    hold = audit(d, out)
    plans = make_plans(d)
    info = []
    reps = []
    orders = []
    aggregates = defaultdict(list)
    summed = defaultdict(list)
    for seed in SEEDS:
        for system in PLAN["systems"]:
            guesses, baseline, _ = check_block(
                d, system, seed, ["clean", "15res-fixed", "16res-fixed"]
            )
            for name in CELLS:
                guesses[name], metadata = verify(d, plans, dest, system, seed, name, baseline[0])
                info.append(metadata)
            for c, letters in GROUPS.items():
                items = select(d.data, "test", c)
                assert len(items) == (322 if c == "15res" else 326)

                def get(key):
                    return guesses[lookup(c, key)]

                def calc(key, rows):
                    return scores(score(rows, get(key)))["f1"]

                values = {key: calc(key, items) for key in subsets(letters)}
                result, detail = contrasts(c, values)
                if c == "15res":
                    strata = dict(exposed=d.target_hits, remaining=d.target_other)
                    f, g = [
                        {n: score(r, get(key)) for n, r in strata.items()} for key in ("DR", "DRE")
                    ]
                    parts = contributions(f, g)
                    assert abs(sum(parts.values()) - result["restoration"]) < 1e-10
                    result.update({"component_" + name: x for name, x in parts.items()})
                for suffix, rows in [
                    ("", items),
                    ("_screened", [r for r in items if r.uid in hold]),
                ]:
                    for before, label in [("", "single"), ("DR", "both")]:
                        aa = calc(before, rows)
                        bb = calc(before + "U", rows)
                        result["before_" + label + suffix] = aa
                        result["with_U_" + label + suffix] = bb
                        result["gain_U_" + label + suffix] = bb - aa
                for t in detail:
                    orders.append(dict(system=system, target=c, seed=seed, **t))
                    summed[system, c, t["order"], t["group"], t["prior"]].append(t["value"])
                for m, v in result.items():
                    reps.append(dict(system=system, target=c, seed=seed, metric=m, value=v))
                    aggregates[system, c, m].append(v)
    assert len(info) == 120 and len(orders) == 220
    assert all(len(q) == 5 for q in [*aggregates.values(), *summed.values()])
    ordermeans = [
        dict(system=s, target=c, order=o, group=g, prior=p, **interval(v))
        for (s, c, o, g, p), v in summed.items()
    ]
    summary = [
        dict(system=s, target=c, metric=m, **interval(v)) for (s, c, m), v in aggregates.items()
    ]
    write_csv(out / "factor_runs.csv", info)
    write_csv(out / "factor_repetitions.csv", reps)
    write_csv(out / "factor_summary.csv", summary)
    write_csv(out / "factor_orders.csv", orders)
    write_csv(out / "factor_order_summary.csv", ordermeans)
    print(
        "Checked",
        len(info),
        "source additions,",
        len(orders),
        "increments and",
        len(summary),
        "summaries.",
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--source", type=Path, default=RESULTS / "factor")
    p.add_argument("--out", type=Path, default=RESULTS / "analysis")
    a = p.parse_args()
    d = Design(load_data())
    if a.audit_only:
        audit(d, a.out)
        return
    if a.train or a.train_only:
        run(d, a.source, a.device, a.fp32)
    if not a.train_only:
        summarize(d, a.source, a.out)


if __name__ == "__main__":
    main()
