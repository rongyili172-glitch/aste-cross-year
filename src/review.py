"""Recover document groups from an alternate release and construct a two-factor experiment."""

import random
from collections import Counter, defaultdict
from itertools import product

from corpus import (
    RESULTS,
    SETS,
    Design,
    canonical,
    group_ids,
    load_data,
    read_afoe,
    write_csv,
    write_json,
)


def by_review(d, mapping):
    groups = defaultdict(list)
    for r in d.donors:
        groups[mapping[r.key]].append(r)
    return dict(sorted(groups.items()))


def alternative_audit(d, dest):
    aux = read_afoe()
    counts = []
    for corpus in SETS:
        test = aux[corpus, "test"]
        for split in ("train", "dev"):
            for src in (*SETS, "union"):
                inputs = (
                    aux[src, split] if src != "union" else [r for c in SETS for r in aux[c, split]]
                )
                names = defaultdict(set)
                for r in inputs:
                    names[canonical(r["sentence"])].add(r["id"])
                hits = [r for r in test if canonical(r["sentence"]) in names]
                counts.append(
                    dict(
                        corpus=corpus,
                        source=src,
                        split=split,
                        n_test=len(test),
                        n_source=len(inputs),
                        matching_text=len(hits),
                        also_matching_id=sum(
                            r["id"] in names[canonical(r["sentence"])] for r in hits
                        ),
                    )
                )
    write_csv(dest / "secondary_overlap.csv", counts)
    mapping = group_ids(d, aux)
    groups = by_review(d, mapping)
    write_csv(
        dest / "review_map.csv",
        (
            dict(
                uid=r.uid,
                review=mapping[r.key],
                source_match=int(r.key in d.overlap),
                same_review_sources=len(groups.get(mapping[r.key], [])) - int(r.key in d.overlap),
                direct_alignment=int(r.uid != "15res.test.0157"),
            )
            for r in d.target
        ),
    )
    summary = dict(
        reviews=len(set(mapping.values())),
        with_donors=len(groups),
        multi=sum(len(v) >= 2 for v in groups.values()),
        eligible=sum(len(v) for v in groups.values() if len(v) >= 2),
        donor_free_other=sum(mapping[r.key] not in groups for r in d.target_other),
        group_sizes=Counter(len(v) for v in groups.values()),
    )
    print(f"{len(groups)} of {summary['reviews']} reviews contain a labeled copy.")
    write_json(dest / "review_counts.json", summary)


def factorial(d, mapping, seed):
    """Four matched models, one row per slot and 70 slots in every model.

    For each of 70 reviews, sample two distinct eligible rows in random order.
    Pair reviews after sampling, by their combined triplet count and token length.
    The two row positions in each paired block have independent orientation bits.
    A global two-bit flip enumerates all four exposures for every sampled sentence.
    """
    rng = random.Random(1618033 + int(seed))
    eligible = by_review(d, mapping)
    units = [rng.sample(rs, 2) for rs in eligible.values() if len(rs) >= 2]
    assert len(units) == 70
    rng.shuffle(units)
    units.sort(key=lambda u: (sum(len(r.gold) for r in u), sum(len(r.words) for r in u)))
    orientations = [(rng.getrandbits(1), rng.getrandbits(1)) for _ in range(35)]
    slots = {}
    selected = {}
    material = []
    bykey = {r.key: r for r in d.target}
    for x, y in product((0, 1), repeat=2):
        variant = "review" + str(x) + str(y)
        rows = [(r, r) for r in d.clean]
        active = set()
        for j, (u, v) in enumerate(zip(units[::2], units[1::2])):
            for position, flip in enumerate((x, y)):
                row, opp = u[position], v[position]
                if orientations[j][position] ^ flip:
                    row, opp = opp, row
                rows.append((row, opp))
                active.add(row.key)
        assert len(active) == 70
        slots[variant] = rows
        selected[variant] = active
    for idx, (a, b) in enumerate(units):
        for r, peer in ((a, b), (b, a)):
            cell = {
                "block": idx // 2,
                "target": bykey[r.key].uid,
                "source": r.uid,
                "peer": peer.uid,
                "review": mapping[r.key],
            }
            for variant, active in selected.items():
                name = "cell" + str(int(r.key in active)) + str(int(peer.key in active))
                cell[name] = variant
            assert all(x in cell for x in ("cell00", "cell01", "cell10", "cell11"))
            material.append(dict(sorted(cell.items())))
    return slots, material


if __name__ == "__main__":
    d = Design(load_data())
    alternative_audit(d, RESULTS / "audit")
