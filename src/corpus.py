"""Data identity, clean training sets and paired assignments. Indices are zero-based inclusive."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import random
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ASTE_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("ASTE_MODELS", ROOT / "models"))
RESULTS = Path(os.environ.get("ASTE_RESULTS", ROOT / "results"))
MAN = ROOT / "manifests"
SETS = ("14lap", "14res", "15res", "16res")
SPLITS = ("train", "dev", "test")
# This polarity order also fixes the class indices of both neural models.
POLARITIES = ("NEG", "NEU", "POS")
Triplet = tuple[int, int, int, int, str]


def digest(path: Path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".incomplete")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows in {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True, slots=True)
class Row:
    uid: str
    corpus: str
    split: str
    text: str
    key: str
    words: tuple[str, ...]
    gold: tuple[Triplet, ...]
    annotations: int


def parse_line(textline, corpus, split, number):
    text, labels = textline.split("####")
    words = tuple(text.split())
    raw = ast.literal_eval(labels)
    triples = set()
    for a, o, c in raw:
        for span in (a, o):
            assert span == list(range(span[0], span[-1] + 1))
            assert 0 <= span[0] <= span[-1] < len(words)
        assert c in POLARITIES
        triples.add((a[0], a[-1], o[0], o[-1], c))
    return Row(
        f"{corpus}.{split}.{number:04d}",
        corpus,
        split,
        text,
        canonical(text),
        words,
        tuple(sorted(triples)),
        len(raw),
    )


def load_data(data: Path = DATA):
    spec = json.loads((MAN / "data.json").read_bytes())
    out = {}
    for corpus in SETS:
        for split in SPLITS:
            rel = f"{corpus}/{split}_triplets.txt"
            path = data / rel
            if digest(path) != spec["files"][rel]["sha256"]:
                raise ValueError(f"Unexpected file digest for {rel}. See manifests/data.json")
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                row = parse_line(line, corpus, split, number)
                out[row.uid] = row
    return out


def select(rows, split, corpus=None):
    return [r for r in rows.values() if r.split == split and (corpus is None or r.corpus == corpus)]


def identities(rows):
    return {r.key for r in rows}


def index_by_key(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.key].append(row)
    return dict(groups)


def signature(row):
    return tuple(sum(t[-1] == p for t in row.gold) for p in POLARITIES)


def read_afoe(data=DATA):
    folder = data / "AFOE"
    meta = json.loads((MAN / "afoe.json").read_bytes())
    out = {}
    for corpus in SETS:
        for split in SPLITS:
            rel = f"{corpus[2:]}{corpus[:2]}/{split}.json"
            path = folder / rel
            if digest(path) != meta["files"][rel]["sha256"]:
                raise ValueError(f"Unexpected file digest for {rel}")
            out[corpus, split] = json.loads(path.read_bytes())
    return out


def group_ids(design, auxiliary):
    """Match by normalized text, allowing a single documented punctuation discrepancy.
    No labels from AFOE enter a model, a metric or a sampling decision.
    """
    ref = auxiliary["15res", "test"]
    source = {canonical(r["sentence"]): r["id"] for r in ref}
    assert len(ref) == len(source) == 325
    exact = set(source) & identities(design.target)
    assert len(exact) == 321
    unmatched = [r for r in design.target if r.key not in exact]
    assert len(unmatched) == 1
    (r,) = unmatched
    assert r.uid == "15res.test.0157" and r.key.count(" - ") == 1
    assert source[r.key.replace(" - ", " = ")] == "PP#3:0"
    source[r.key] = "PP#3:0"
    mapping = {r.key: source[r.key].rsplit(":", 1)[0] for r in design.target}
    assert len(set(mapping.values())) == 91
    return mapping


def match_donors(donors, reviews, recompute=False):
    """Compute or read the fixed minimum-cost perfect matching across reviews.

    Donor labels are official source-training labels. No outcome enters the cost.
    The frozen matching keeps ties identical across NetworkX versions.
    """
    manifest = MAN / "paired_sources.csv"
    idmap = {r.uid: r for r in donors}
    if manifest.exists() and not recompute:
        with manifest.open(encoding="utf8") as fp:
            pairs = [(idmap[r["left"]], idmap[r["right"]]) for r in csv.DictReader(fp)]
    else:
        import networkx as nx

        graph = nx.Graph()
        for i, a in enumerate(donors):
            for j in range(i):
                b = donors[j]
                if reviews[a.key] == reviews[b.key]:
                    continue
                length = (len(a.words) - len(b.words)) ** 2
                count = abs(len(a.gold) - len(b.gold))
                polarity = sum(abs(x - y) for x, y in zip(signature(a), signature(b)))
                graph.add_edge(j, i, weight=length + 64 * count + 16 * polarity)
        edges = nx.min_weight_matching(graph, weight="weight")
        pairs = [
            (donors[i], donors[j]) for i, j in sorted((min(x, y), max(x, y)) for x, y in edges)
        ]
    assert len(pairs) * 2 == len(donors)
    assert set(r for pair in pairs for r in pair) == set(donors)
    assert all(reviews[a.key] != reviews[b.key] for a, b in pairs)
    return pairs


@dataclass
class Design:
    data: dict[str, Row]

    def __post_init__(self):
        self.train = select(self.data, "train")
        self.dev = select(self.data, "dev")
        self.test = select(self.data, "test")
        testkeys = identities(self.test)
        self.clean = [r for r in self.train if r.key not in testkeys]
        trainkeys = identities(self.train)
        self.development = [r for r in self.dev if r.key not in (testkeys | trainkeys)]
        self.development = [v[0] for v in index_by_key(self.development).values()]
        self.groups = index_by_key(self.clean)
        self.target = select(self.data, "test", "15res")
        target_keys = identities(self.target)
        self.donors = [r for r in self.train if r.key in target_keys]
        self.reviews = group_ids(self, read_afoe())
        self.pairs = match_donors(self.donors, self.reviews)
        self.overlap = identities(self.donors)
        self.target_hits = [r for r in self.target if r.key in self.overlap]
        self.target_other = [r for r in self.target if r.key not in self.overlap]
        self.background_controls = [
            r for r in self.test if r.corpus != "15res" and r.key not in trainkeys
        ]
        assert all(r.corpus == "16res" for r in self.donors)
        assert len(self.donors) == len(self.overlap) == len(self.target_hits) == 258
        assert len(self.target_other) == 64
        assert len(self.clean) == 3373 and len(self.groups) == 2490
        assert len(self.development) == 441
        assert not identities(self.clean) & testkeys
        assert not identities(self.development) & (testkeys | identities(self.train))
        assert len(self.test) == 1468

    def assignment(self, seed):
        rng = random.Random(618033 + int(seed))
        return [(b, a) if rng.getrandbits(1) else (a, b) for a, b in self.pairs]

    def train_slots(self, kind, seed):
        """Each slot stores one active row and its length-control reference row."""
        if kind in SETS:
            selected = [r for r in self.clean if r.corpus == kind]
        elif kind == "pool":
            selected = self.train
        elif kind == "clean":
            selected = self.clean
        elif kind == "uniform":
            selected = [group[0] for group in self.groups.values()]
        elif kind in ("armA", "armB"):
            paired = self.assignment(seed)
            return [(r, r) for r in self.clean] + (
                paired if kind == "armA" else [(b, a) for a, b in paired]
            )
        elif kind == "add258":
            selected = self.clean + self.donors
        elif kind == "restaurant":
            selected = [r for r in self.clean if r.corpus != "14lap"]
        else:
            raise KeyError(kind)
        return [(r, r) for r in selected]

    def cross_index(self, seed):
        targetmap = {r.key: r.uid for r in self.target_hits}
        return [
            {"pair": i, "arm": arm, "source": row.uid, "target": targetmap[row.key]}
            for i, pair in enumerate(self.assignment(seed), 1)
            for arm, row in zip(("armA", "armB"), pair)
        ]

    def label_pairs(self):
        """One pair of naturally differing references per conflicting clean-training key.

        Stable source order is SETS, then file line number. Four groups contain three
        distinct references. In every group take the first two distinct versions.
        """
        cases = []
        for g in self.groups.values():
            a = g[0]
            b = next((r for r in g if r.gold != a.gold), None)
            if b is not None:
                assert all(x.text == a.text for x in g)
                cases.append((a, b))
        assert len(cases) == 115
        return cases

    def labels(self, seed):
        """Hold every training input fixed and randomize the reference for each conflict."""
        rng = random.Random(1414213 + int(seed))
        pairs = self.label_pairs()
        keys = {a.key for a, _ in pairs}
        base = [(r, r) for r in self.clean if r.key not in keys]
        assert len(base) == 3073
        choices = [(b, a) if rng.getrandbits(1) else (a, b) for a, b in pairs]
        slots = {"labelsA": base + choices, "labelsB": base + [(b, a) for a, b in choices]}
        table = [
            dict(
                target=first.uid,
                reference1=first.uid,
                reference2=second.uid,
                labelsA=a.uid,
                labelsB=b.uid,
            )
            for (first, second), (a, b) in zip(pairs, choices)
        ]
        return slots, table
