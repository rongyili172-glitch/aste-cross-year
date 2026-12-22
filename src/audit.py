"""Produce the split ledger, label agreement checks, pairings, and lexical stress tests."""

import argparse
from collections import Counter, defaultdict
from itertools import chain, combinations
from pathlib import Path
from statistics import mean, median

from rapidfuzz.distance import Levenshtein

from corpus import (
    RESULTS,
    SETS,
    SPLITS,
    Design,
    canonical,
    identities,
    index_by_key,
    load_data,
    select,
    signature,
    write_csv,
    write_json,
)


def alternatives(text):
    text = canonical(text)
    return "".join(c for c in text if c.isalnum())


def counter_stats(rows, test):
    matches = index_by_key(rows)
    hit = [r for r in test if r.key in matches]
    sem = [r for r in hit if any(q.gold == r.gold for q in matches[r.key])]
    exact = [r for r in hit if any(q.text == r.text for q in matches[r.key])]
    return dict(
        n_test=len(test),
        matching_rows=len(hit),
        exact_string=len(exact),
        equal_sets=len(sem),
        gold_triples=sum(len(r.gold) for r in hit),
        shared_triples=sum(
            len(set(r.gold) & set(chain.from_iterable(q.gold for q in matches[r.key]))) for r in hit
        ),
    )


def surface(row, t):
    a, b, c, d, p = t
    return canonical(" ".join(row.words[a : b + 1])), canonical(" ".join(row.words[c : d + 1])), p


def audit(d, out):
    by_file = []
    for src in SETS:
        for split in SPLITS:
            block = select(d.data, split, src)
            by_file.append(
                dict(
                    corpus=src,
                    split=split,
                    rows=len(block),
                    unique_keys=len(identities(block)),
                    annotations=sum(r.annotations for r in block),
                    distinct_per_row=sum(len(r.gold) for r in block),
                    rows_in_test=sum(r.key in identities(d.test) for r in block),
                    rows_in_train=sum(r.key in identities(d.train) for r in block),
                )
            )
    write_csv(out / "inputs.csv", by_file)
    matrix = []
    for ev in SETS:
        test = select(d.data, "test", ev)
        for s in ("train", "dev"):
            for src in (*SETS, "union"):
                source = select(d.data, s, None if src == "union" else src)
                matrix.append(dict(test=ev, source=src, split=s, **counter_stats(source, test)))
    write_csv(out / "overlap.csv", matrix)
    ledger = []
    testidx = index_by_key(d.test)
    trainidx = index_by_key(d.train)
    for row in d.train + d.dev:
        hits = testidx.get(row.key, [])
        for h in hits:
            ledger.append(
                dict(
                    source=row.uid,
                    target=h.uid,
                    exact=int(row.text == h.text),
                    equal_sets=int(row.gold == h.gold),
                    gold=len(h.gold),
                    source_triplets=len(row.gold),
                    shared=len(set(row.gold) & set(h.gold)),
                )
            )
    write_csv(out / "overlap_ledger.csv", ledger)
    write_csv(
        out / "holdout_manifest.csv",
        (
            dict(uid=r.uid, part=part)
            for part, rs in [("fit", d.clean), ("development", d.development), ("test", d.test)]
            for r in rs
        ),
    )
    pair_rows = []
    target = {r.key: r for r in d.target_hits}
    for j, (a, b) in enumerate(d.pairs, 1):
        pair_rows.append(
            dict(
                pair=j,
                source_1=a.uid,
                source_2=b.uid,
                test_1=target[a.key].uid,
                test_2=target[b.key].uid,
                length_1=len(a.words),
                length_2=len(b.words),
                triplets_1=len(a.gold),
                triplets_2=len(b.gold),
                polarity_match=int(signature(a) == signature(b)),
            )
        )
    write_csv(out / "pairs.csv", pair_rows)
    # Sensitivity only. This alternative identity is never used to transfer labels.
    relaxed = defaultdict(list)
    wordtrain = [(r, tuple(r.key.split())) for r in d.clean]
    for r in d.clean:
        relaxed[alternatives(r.text)].append(r)
    nn = []
    for r in d.test:
        w = tuple(r.key.split())
        # At least six tokens on both sides restricts the interpretation of a one-token edit.
        near = {
            p.key: p.uid
            for p, v in wordtrain
            if min(len(w), len(v)) >= 6
            and abs(len(w) - len(v)) <= 1
            and Levenshtein.distance(w, v, score_cutoff=1) == 1
        }
        alt = relaxed.get(alternatives(r.text), [])
        nn.append(
            dict(
                uid=r.uid,
                folded=int(bool(alt)),
                edit_one=int(bool(near)),
                folded_matches=" ".join(p.uid for p in alt),
                edit_matches=" ".join(near.values()),
            )
        )
    write_csv(out / "near_matches.csv", nn)
    seen = Counter(surface(r, t) for r in d.clean for t in r.gold)
    pairs_seen = {v[:2] for v in seen}
    aspects = {x[0] for x in seen}
    opinions = {x[1] for x in seen}
    features = []
    for r in d.test:
        mentions = [surface(r, t) for t in r.gold]
        features.append(
            dict(
                uid=r.uid,
                n_words=len(r.words),
                n_gold=len(mentions),
                train_hit=int(r.key in trainidx),
                new_pair=sum(t[:2] not in pairs_seen for t in mentions),
                new_aspect=sum(t[0] not in aspects for t in mentions),
                new_opinion=sum(t[1] not in opinions for t in mentions),
                new_triple=sum(t not in seen for t in mentions),
                contains_multiword=int(any(a != b or c != e for a, b, c, e, _ in r.gold)),
                shared_span=int(
                    any(t[:2] == q[:2] or t[2:4] == q[2:4] for t, q in combinations(r.gold, 2))
                ),
            )
        )
    write_csv(out / "target_attributes.csv", features)

    def groupstats(groups):
        return dict(
            unique=len(groups),
            multiplicity=dict(sorted(Counter(map(len, groups.values())).items())),
            conflicting=sum(len({r.gold for r in group}) > 1 for group in groups.values()),
        )

    clean_lex = {r.key for r in d.clean}
    assert not clean_lex & identities(d.test)
    tag = dict(
        raw_training=len(d.train),
        dev=len(d.dev),
        test=len(d.test),
        unique_test=len(testidx),
        raw=groupstats(trainidx),
        clean=groupstats(d.groups),
        pooled_training_hits=sum(r.key in testidx for r in d.train),
        pooled_development_hits=sum(r.key in testidx for r in d.dev),
        clean_train=len(d.clean),
        clean_dev=len(d.development),
        rows_by_corpus=Counter(r.corpus for r in d.clean),
        target_exposed=counter_stats(d.train, d.target),
        target_validation=counter_stats(d.dev, d.target),
        remaining_controls=len(d.background_controls),
        residual_relaxed=sum(r["folded"] for r in nn),
        residual_edit_one=sum(r["edit_one"] for r in nn),
        same_polarity=sum(row["polarity_match"] for row in pair_rows),
        mean_length_gap=mean(abs(a["length_1"] - a["length_2"]) for a in pair_rows),
        median_length_gap=median(abs(a["length_1"] - a["length_2"]) for a in pair_rows),
        same_count=sum(a["triplets_1"] == a["triplets_2"] for a in pair_rows),
    )
    write_json(out / "summary.json", tag)
    exposed = counter_stats(select(d.data, "train", "16res"), d.target)
    print(
        f"16Res train contains {exposed['equal_sets']} of {exposed['n_test']} "
        f"15Res test sentences with identical labels ({exposed['shared_triples']} triplets)."
    )
    print(f"Filtered training set: {len(d.clean)} instances. Matched pairs: {len(d.pairs)}.")
    return tag


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", type=Path, default=RESULTS / "audit")
    audit(Design(load_data()), arg.parse_args().out)
