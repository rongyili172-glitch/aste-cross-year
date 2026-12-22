"""Replay the training assignment from each seed and validate the predictions and run metadata."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from corpus import RESULTS, ROOT, SETS, Design, digest, identities, load_data, select
from review import factorial
from run_study import PLAN
from scoring import score, scores, validate


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def predictions(path, rows):
    result = {}
    index = {r.uid: r for r in rows}
    with Path(path).open(encoding="utf8") as file:
        for line in file:
            rec = json.loads(line)
            uid = rec["uid"]
            if uid not in index or uid in result:
                raise ValueError(f"Invalid or duplicate prediction row {uid} in {path}")
            guesses = tuple(tuple(t) for t in rec["pred"])
            validate(index[uid], guesses)
            result[uid] = guesses
    if result.keys() != index.keys():
        raise ValueError(f"Incomplete predictions in {path}")
    return result


def expected(d, v, seed):
    index = []
    if v.startswith("review"):
        rows, index = factorial(d, d.reviews, seed)
        slots = rows[v]
    elif v.startswith("labels"):
        rows, index = d.labels(seed)
        slots = rows[v]
    else:
        slots = d.train_slots(v.split("-")[0], seed)
        if v in ["armA", "armB"]:
            index = d.cross_index(seed)
    return slots, index


def check_run(d, system, v, seed, root=RESULTS / "runs", verify_code=True):
    path = root / system / v / str(seed)
    r = json.loads((path / "run.json").read_bytes())
    s = r["settings"]
    assert s["variant"] == v and s["seed"] == seed and system == s["encoder"] + "_" + s["head"]
    assert not (s["tiny"] or s["synthetic"] or s["pilot"])
    assert s["batch"] == PLAN["batch"] and r["parameters"] > 0
    assert r["peak_lr"][0] == s["lr"]
    choice = RESULTS / "tuning" / (system + ".json")
    if choice.exists():
        assert json.loads(choice.read_bytes())["rate"] == s["lr"]
    for file, sha in r["checksums"].items():
        if digest(path / file) != sha:
            raise ValueError(f"Checksum mismatch {path / file}")
    if verify_code:
        for file, sha in r["code"].items():
            if digest(ROOT / "src" / file) != sha:
                raise ValueError(f"Training code mismatch {file}")
    slots, index = expected(d, v, seed)
    assert s["slots"] == len(slots)
    unique = v.split("-")[0] in SETS
    passes = unique and not v.endswith("-fixed")
    steps = round(len(slots) * 10 / s["batch"]) if passes else PLAN["steps"]
    assert s["steps"] == steps
    log = read_csv(path / "training.csv")
    assert int(log[-1]["step"]) == steps and all(
        math.isfinite(float(x[k])) for x in log for k in ("loss", "gradient_norm")
    )
    draws = read_csv(path / "draws.csv")
    seen = {x["uid"]: int(x["uses"]) for x in draws}
    assert sum(seen.values()) == steps * PLAN["batch"] and len(seen) == len(draws)
    assert all(d.data[uid].split == "train" and n > 0 for uid, n in seen.items())
    if v == "uniform":
        keys = Counter()
        for k, n in seen.items():
            keys[d.data[k].key] += n
        assert keys.keys() == d.groups.keys()
    else:
        assert set(seen) == {a.uid for a, b in slots}
    targets = identities(d.test)
    exposures = Counter(d.data[uid].key for uid in seen if d.data[uid].key in targets)
    if v == "pool":
        assert sum(exposures.values()) == 261
    elif v == "add258":
        assert set(exposures) == d.overlap
    elif v in ("armA", "armB"):
        assert len(exposures) == 129 and set(exposures) <= d.overlap
    elif v.startswith("review"):
        assert len(exposures) == 70 and set(exposures) <= d.overlap
    else:
        assert not exposures
    if index:
        actual = read_csv(path / "allocation.csv")
        assert actual == [{k: str(val) for k, val in record.items()} for record in index]
    else:
        assert not (path / "allocation.csv").exists()
    dev = predictions(path / "development.jsonl", d.development)
    devmetrics = scores(score(d.development, dev))
    assert all(abs(devmetrics[k] - v0) < 1e-9 for k, v0 in r["final_development"].items())
    label = v.startswith("labels")
    if label:
        test = [a for a, b in d.label_pairs()]
        filename = "in_sample.jsonl"
        assert not (path / "predictions.jsonl").exists()
    else:
        test = select(d.data, "test", v.split("-")[0]) if unique else d.test
        filename = "predictions.jsonl"
    assert set(r["checksums"]) == {"training.csv", "development.jsonl", "draws.csv", filename} | (
        {"allocation.csv"} if index else set()
    )
    outcomes = predictions(path / filename, test)
    summary = dict(
        system=system,
        variant=v,
        seed=seed,
        steps=steps,
        slots=len(slots),
        distinct_training_rows=len(seen),
        test_matching_training_rows=sum(exposures.values()),
        parameters=r["parameters"],
        seconds=r["wall_seconds"],
        train_seconds=r["training_time"],
        peak_mib=r["peak_allocated_MiB"],
        device=r["device_name"],
        bf16=s["bf16"],
        dev_f1=devmetrics["f1"],
        initialization=r["head_initialization"],
        schedule=r["schedule"],
    )
    return outcomes, summary, seen, slots, index


def check_block(d, system, seed, variants, root=RESULTS / "runs", verify_code=True):
    outcomes = {}
    summaries = []
    slots_used = []
    indices = []
    for v in variants:
        out, summary, seen, slots, index = check_run(d, system, v, seed, root, verify_code)
        outcomes[v] = out
        summaries.append(summary)
        if index:
            indices.append(index)
            slots_used.append([seen[a.uid] for a, b in slots])
    assert all(
        len({s[k] for s in summaries}) == 1 for k in ["initialization", "parameters", "bf16"]
    )
    if indices:
        assert len(indices) == len(variants)
        assert len({s["schedule"] for s in summaries}) == 1
        assert all(counts == slots_used[0] for counts in slots_used)
        assert all(x == indices[0] for x in indices)
    return outcomes, summaries, indices[0] if indices else []


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=PLAN["systems"])
    parser.add_argument("seed", type=int)
    parser.add_argument("variants", nargs="+")
    a = parser.parse_args()
    _, stats, _ = check_block(Design(load_data()), a.system, a.seed, a.variants)
    for line in stats:
        print(line["system"], line["seed"], line["variant"], "passed")
