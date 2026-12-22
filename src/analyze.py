"""Verify and aggregate the study. CPU-only replay from indexed predictions.

Each reported comparison is computed inside a complete repetition. Aggregation
of exact counts precedes micro-F1. No model is trained or selected here.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from audit import surface
from corpus import RESULTS, SETS, Design, load_data, select, signature, write_csv, write_json
from run_study import PLAN
from scoring import (
    cluster_bootstrap,
    contributions,
    interval,
    label_specific,
    row_counts,
    score,
    scores,
)
from verify_runs import check_block, read_csv


def complete(root, s, vv, k):
    return all((root / s / v / str(k) / "run.json").exists() for v in vv)


def summary(rows, keys, values):
    by = defaultdict(dict)
    for line in rows:
        for value in values:
            tag = tuple(line[k] for k in keys) + (value,)
            if line["seed"] in by[tag]:
                raise ValueError(f"Duplicate block {tag}")
            by[tag][line["seed"]] = line[value]
    return [dict(zip(keys + ["metric"], tag)) | interval(list(x.values())) for tag, x in by.items()]


class Study:
    def __init__(self, d, source, dest, systems, allow_partial=False, verify_code=True):
        self.d = d
        self.source = source
        self.dest = dest
        self.systems = systems
        self.groups = {g["name"]: g for g in PLAN["strata"]}
        self.partial = allow_partial
        self.verify_code = verify_code
        self.near = {
            r["uid"]
            for r in read_csv(RESULTS / "audit/near_matches.csv")
            if r["folded"] == "1" or r["edit_one"] == "1"
        }
        assert len(self.near) == 8
        self.matched = {r.key for a, b in d.pairs if signature(a) == signature(b) for r in (a, b)}
        assert len(self.matched) == 232
        self.lexicon = {surface(r, t)[:2] for r in d.clean for t in r.gold}
        self.values = []
        self.contrasts = []
        self.evidence = []
        self.allocations = []
        self.training = []
        self.boot = []
        self.labels = []
        self.parts = []
        self.lexical = []
        self.swap_by_draw = defaultdict(list)
        self.review_coverage = defaultdict(set)
        self.executed = defaultdict(list)
        self.references = {}
        self.heldout = {c: select(d.data, "test", c) for c in SETS}
        self.heldout.update(
            all=d.test,
            exposed=d.target_hits,
            remaining=d.target_other,
            outside=d.background_controls,
            all_strict=self.without_near(d.test),
            target_strict=self.without_near(d.target),
        )

    def without_near(self, rows):
        return [r for r in rows if r.uid not in self.near]

    def append(self, group, scope, condition, c):
        tag = (self.system, self.seed, group, scope, condition)
        if tag in self.references:
            raise ValueError(tag)
        self.references[tag] = scores(c)
        self.values.append(
            dict(
                system=self.system,
                seed=self.seed,
                experiment=group,
                scope=scope,
                condition=condition,
                **c._asdict(),
                **scores(c),
            )
        )

    def compare(self, group, scope, pairs):
        for name, terms in pairs.items():
            assert abs(sum(terms.values())) < 1.0e-10
            for met in ("precision", "recall", "f1", "exact"):
                delta = sum(
                    coeff * self.references[self.system, self.seed, group, scope, cond][met]
                    for cond, coeff in terms.items()
                )
                self.delta(group, scope, name, met, delta)

    def delta(self, group, scope, name, met, value):
        self.contrasts.append(
            dict(
                system=self.system,
                seed=self.seed,
                experiment=group,
                scope=scope,
                contrast=name,
                metric=met,
                value=value,
            )
        )

    def pooled(self, out):
        for scope, rows in self.heldout.items():
            for v, y in out.items():
                self.append("pool", scope, v, score(rows, y))
            tests = {
                "raw-clean": {"pool": 1, "clean": -1},
                "restored-clean": {"add258": 1, "clean": -1},
                "raw-restored": {"pool": 1, "add258": -1},
                "uniform-clean": {"uniform": 1, "clean": -1},
            }
            if "single_fixed" in out:
                tests.update(
                    {
                        "clean-single": {"clean": 1, "single_fixed": -1},
                        "uniform-single": {"uniform": 1, "single_fixed": -1},
                        "raw-single": {"pool": 1, "single_fixed": -1},
                    }
                )
            if "single_passes" in out:
                tests["clean-short"] = {"clean": 1, "single_passes": -1}
            self.compare("pool", scope, tests)
        for v in ("pool", "add258"):
            strata = {
                k: {s: score(self.heldout[s], out[k]) for s in ("exposed", "remaining")}
                for k in ("clean", v)
            }
            parts = contributions(strata["clean"], strata[v])
            self.parts.append(
                dict(
                    system=self.system,
                    seed=self.seed,
                    condition=v,
                    **parts,
                    total=sum(parts.values()),
                )
            )
            for s, p in parts.items():
                self.delta("attribution", s, v + "-clean", "f1_component", p)

    def swap(self, out, allocation):
        d = self.d
        rows = d.target_hits
        y = {"included": {}, "excluded": {}}
        for record in allocation:
            uid = record["target"]
            arm = record["arm"]
            other = "armB" if arm == "armA" else "armA"
            y["included"][uid] = out[arm][uid]
            y["excluded"][uid] = out[other][uid]
        assert set(y["included"]) == {r.uid for r in rows}
        subs = {
            "matched": rows,
            "without_alignment": [r for r in rows if d.reviews[r.key] != "PP#3"],
            "without_near": self.without_near(rows),
            "same_profile": [r for r in rows if r.key in self.matched],
        }
        for scope, subset in subs.items():
            for cell, guesses in y.items():
                self.append("swap", scope, cell, score(subset, guesses))
            self.compare("swap", scope, {"included-excluded": {"included": 1, "excluded": -1}})
        self.swap_by_draw[self.system].append(
            [[row_counts(r, y[k][r.uid]) for r in rows] for k in ("excluded", "included")]
        )
        for r in rows:
            for cond in ("included", "excluded"):
                c = row_counts(r, y[cond][r.uid])
                self.evidence.append(
                    dict(
                        system=self.system,
                        seed=self.seed,
                        uid=r.uid,
                        review=d.reviews[r.key],
                        condition=cond,
                        **c._asdict(),
                    )
                )
        for name, known in [("seen", True), ("unseen", False)]:
            gold = [
                (r, t) for r in rows for t in r.gold if (surface(r, t)[:2] in self.lexicon) == known
            ]
            yes, no = (sum(t in y[k][r.uid] for r, t in gold) for k in ["included", "excluded"])
            m = len(gold)
            assert m == (90 if known else 294)
            self.lexical.append(
                dict(
                    system=self.system,
                    seed=self.seed,
                    lexicon=name,
                    gold=m,
                    included=yes,
                    excluded=no,
                    recall_on=100 * yes / m,
                    recall_off=100 * no / m,
                    gap=100 * (yes - no) / m,
                )
            )
            self.delta("lexical", name, "included-excluded", "recall", 100 * (yes - no) / m)

    def peer(self, out, allocation):
        d = self.d
        rows = [d.data[x["target"]] for x in allocation]
        assert len(rows) == len({r.uid for r in rows}) == 140
        self.review_coverage[self.system].update(r.uid for r in rows)
        for scope, subset in [
            ("eligible_sample", rows),
            ("without_alignment", [r for r in rows if d.reviews[r.key] != "PP#3"]),
        ]:
            for condition in ("00", "01", "10", "11"):
                guesses = {a["target"]: out[a["cell" + condition]][a["target"]] for a in allocation}
                counts = score(subset, guesses)
                self.append("peer", scope, condition, counts)
                if scope == "eligible_sample":
                    for r in subset:
                        c = row_counts(r, guesses[r.uid])
                        self.allocations.append(
                            dict(
                                system=self.system,
                                seed=self.seed,
                                uid=r.uid,
                                review=d.reviews[r.key],
                                cell=condition,
                                **c._asdict(),
                            )
                        )
            self.compare(
                "peer",
                scope,
                {
                    "own": {"10": 1, "00": -1},
                    "peer": {"01": 1, "00": -1},
                    "own-peer": {"10": 1, "01": -1},
                    "peer_if_own": {"11": 1, "10": -1},
                    "own_if_peer": {"11": 1, "01": -1},
                    "interaction": {"11": 1, "10": -1, "01": -1, "00": 1},
                },
            )

    def label(self, out, allocation):
        pairs = self.d.label_pairs()
        y = {record[model]: out[model][record["target"]] for record in allocation for model in out}
        assert len(y) == 230
        stats, on, off = label_specific(pairs, y)
        assert stats["specific_n"] == 216 and stats["shared_n"] == 123
        self.labels.append(dict(system=self.system, seed=self.seed, **stats))
        self.append("label", "in_sample", "same", on)
        self.append("label", "in_sample", "other", off)
        self.compare("label", "in_sample", {"same-other": {"same": 1, "other": -1}})
        self.delta("label", "in_sample", "same-other", "exclusive_recall", stats["recovery_gap"])

    def run(self):
        lookup = {r.text: r.gold for r in self.d.donors}
        out = score(self.d.target, {r.uid: lookup.get(r.text, ()) for r in self.d.target})
        assert out == (384, 384, 485, 258, 322)
        write_json(self.dest / "lookup.json", out._asdict() | scores(out))
        for s in self.systems:
            self.system = s
            for idx, k in enumerate(PLAN["seeds"]):
                self.seed = k
                models = {}
                for name, g in self.groups.items():
                    if idx >= g["n"]:
                        continue
                    vv = g["variants"]
                    if not complete(self.source, s, vv, k):
                        if self.partial:
                            continue
                        raise FileNotFoundError(f"Missing {s}/{name}/{k}")
                    out, meta, allocation = check_block(
                        self.d, s, k, vv, self.source, self.verify_code
                    )
                    self.executed[s + "-" + name].append(k)
                    self.training.extend(meta)
                    if name in ("swap", "peer", "label"):
                        getattr(self, name)(out, allocation)
                    elif name == "pooling":
                        models.update(out)
                    elif name.startswith("single_"):
                        combined = {uid: y for v in out.values() for uid, y in v.items()}
                        assert set(combined) == {r.uid for r in self.d.test}
                        models[name] = combined
                    else:
                        raise KeyError(name)
                if "pool" in models:
                    self.pooled(models)
                rows = [m for m in self.training if m["system"] == s and m["seed"] == k]
                if rows:
                    assert len({m["initialization"] for m in rows}) == 1
            if self.swap_by_draw[s]:
                args = PLAN["resample"]
                reps = cluster_bootstrap(
                    self.swap_by_draw[s],
                    [self.d.reviews[r.key] for r in self.d.target_hits],
                    args["replicates"],
                    args["rng"],
                )
                self.boot.extend([{"system": s, **r} for r in reps])
        self.write()

    def write(self):
        counts = dict(self.executed)
        write_json(
            self.dest / "coverage.json",
            dict(
                by_experiment=counts,
                fit_count=len(self.training),
                peer_unique_targets={k: len(v) for k, v in self.review_coverage.items()},
                partial_mode=self.partial,
            ),
        )
        for item, records in [
            ("repetition_scores", self.values),
            ("repetition_effects", self.contrasts),
            ("training", self.training),
            ("review_bootstrap", self.boot),
            ("swap_sentence_counts", self.evidence),
            ("review_sentence_counts", self.allocations),
            ("decomposition", self.parts),
            ("annotation_recovery", self.labels),
            ("lexical_recall", self.lexical),
        ]:
            if records:
                write_csv(self.dest / (item + ".csv"), records)
        if self.values:
            write_csv(
                self.dest / "scores.csv",
                summary(
                    self.values,
                    ["system", "experiment", "scope", "condition"],
                    ["f1", "precision", "recall", "exact"],
                ),
            )
            by = defaultdict(dict)
            cols = ["system", "experiment", "scope", "contrast", "metric"]
            for line in self.contrasts:
                key = tuple(line[k] for k in cols)
                if line["seed"] in by[key]:
                    raise ValueError(key)
                by[key][line["seed"]] = line["value"]
            write_csv(
                self.dest / "effects.csv",
                [
                    dict(zip(cols, keys)) | interval(list(values.values()))
                    for keys, values in by.items()
                ],
            )
        print("Verified and summarized", len(self.training), "model fits in", self.dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=RESULTS / "runs")
    p.add_argument("--dest", type=Path, default=RESULTS / "analysis")
    p.add_argument("--systems", nargs="+", choices=PLAN["systems"], default=PLAN["systems"])
    p.add_argument(
        "--partial",
        action="store_true",
        help="Only summarize complete blocks in a scratch directory.",
    )
    p.add_argument(
        "--allow-source-changes",
        action="store_true",
        help="Skip exact training source file hash checks.",
    )
    a = p.parse_args()
    if a.partial and a.dest == RESULTS / "analysis":
        p.error("Choose a scratch --dest for partial analyses")
    Study(
        Design(load_data()), a.source, a.dest, a.systems, a.partial, not a.allow_source_changes
    ).run()


if __name__ == "__main__":
    main()
