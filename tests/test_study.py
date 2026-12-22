"""Check the paper's matched comparisons and scoring after the data audit."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit import counter_stats
from corpus import Design, identities, load_data, select
from factorial_transfer import decompose, partition
from restaurant_budget import allocation
from run_study import PLAN
from scoring import Counts, contributions, scores, total
from source_replacement import pairs


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Design(load_data())

    def test_overlap_and_filtering(self):
        d = self.data
        counts = counter_stats(select(d.data, "train", "16res"), d.target)
        self.assertEqual(counts["n_test"], 322)
        self.assertEqual(counts["equal_sets"], 258)
        self.assertEqual(counts["shared_triples"], 384)
        self.assertTrue(identities(d.clean).isdisjoint(identities(d.test)))
        self.assertTrue(identities(d.development).isdisjoint(identities(d.test + d.train)))

    def test_complementary_assignments(self):
        d = self.data
        for seed in PLAN["seeds"]:
            a, b = (d.train_slots(arm, seed)[len(d.clean) :] for arm in ("armA", "armB"))
            self.assertEqual(len(a), 129)
            self.assertEqual(a, [(y, x) for x, y in b])
            self.assertEqual({x for pair in a for x in pair}, set(d.donors))
            for first, second in a:
                self.assertNotEqual(d.reviews[first.key], d.reviews[second.key])

    def test_earlier_text_and_budget(self):
        d = self.data
        earlier = partition(d)["15res"]["U"]
        later = [row for row in d.data.values() if row.corpus in ("15res", "16res")]
        self.assertEqual(len(identities(earlier)), 854)
        self.assertTrue(identities(earlier).isdisjoint(identities(later)))
        exchanges = pairs(d)
        self.assertEqual(len(exchanges), 258)
        self.assertTrue(all(len(x.gold) == len(y.gold) for x, y in exchanges))
        self.assertEqual(sum(allocation(d).values()), 1120)

    def test_group_contributions(self):
        shares, _ = decompose({"": 60, "D": 62, "R": 59, "DR": 65}, "DR")
        self.assertEqual(shares, {"D": 4, "R": 1})

    def test_micro_f1_decomposition(self):
        before = {"hit": Counts(2, 3, 4, 0, 2), "other": Counts(1, 1, 1, 1, 1)}
        after = {"hit": Counts(4, 4, 4, 2, 2), "other": Counts(0, 2, 1, 0, 1)}
        delta = scores(total(after.values()))["f1"] - scores(total(before.values()))["f1"]
        self.assertAlmostEqual(delta, 800 / 11 - 600 / 9)
        self.assertAlmostEqual(sum(contributions(before, after).values()), delta)
