"""Small deterministic checks for graph encoding, masking and paired optimization."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from corpus import MODELS, POLARITIES, Design, load_data, parse_line
from fit import FACTORIAL, LABELS, build_slots, init_random, make_schedule, seed_code
from neural import Cache, Extractor, Grid, decode_grid, grid_targets, span_targets, tokenize


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design(load_data())

    def test_multispan(self):
        r = parse_line(
            "the battery life was quite good and reliable and the price reasonable .####[([1,2],[4,5],'POS'),([1,2],[7],'POS'),([10],[11],'NEU')]",
            "x",
            "train",
            1,
        )
        tags, role = grid_targets(r)
        self.assertEqual(sorted(r.gold), decode_grid(tags))
        self.assertEqual(role.tolist(), [0, 1, 1, 0, 4, 4, 0, 4, 0, 0, 1, 3, 0])
        m, rel = span_targets(r)
        self.assertEqual(m[1, 1], 1)
        self.assertTrue((m[-1, 1:] == -1).all())
        self.assertEqual(sorted(rel), [(9, 33, 3), (9, 56, 3), (80, 88, 2)])
        self.assertEqual(len(set(r.gold)), 3)
        self.assertEqual(decode_grid(np.zeros_like(tags)), [])

    def test_schedule(self):
        d = self.design

        class MockCache:
            pass

        c = MockCache()
        c.key = {r.uid: i for i, r in enumerate(d.data.values())}
        c.sizes = [(len(r.text), len(r.words)) for r in d.data.values()]
        for variants in (("armA", "armB"), FACTORIAL, LABELS):
            schedules = []
            for var in variants:
                slots, _ = build_slots(d, var, 17, d.reviews)
                schedule = list(make_schedule(slots, c, 17, d, var, 250))
                self.assertEqual(len(schedule), 250)
                for indices, caps, slots in schedule:
                    self.assertEqual(len(indices), 32)
                    self.assertTrue(
                        all(c.sizes[i][0] <= caps[0] and c.sizes[i][1] <= caps[1] for i in indices)
                    )
                schedules.append([(cap, j) for x, cap, j in schedule])
            self.assertTrue(all(schedules[0] == s for s in schedules))

    def test_grid_equivalent_map(self):
        torch.manual_seed(11)
        model = Grid(15).eval()
        x = torch.randn(3, 7, 15)
        norm = model.norm(x)
        u = norm[:, :, None].expand(3, 7, 7, 15)
        full = torch.cat((u, u.transpose(1, 2)), dim=3)
        naive = model.labels(F.gelu(model.pairnorm(model.pair(full))))
        y = model(x, torch.tensor([7, 7, 7]))
        self.assertTrue(torch.equal(naive.argmax(-1), y))

    def test_sentencepiece(self):
        import sentencepiece as spm

        if not (MODELS / "deb/spm.model").is_file():
            self.skipTest("Install model tokenizer files first")
        tokenizer = spm.SentencePieceProcessor(model_file=str(MODELS / "deb/spm.model"))
        inputs, _ = tokenize(list(self.design.data.values()), "deb")
        mismatch = [
            r.uid
            for r in self.design.data.values()
            if inputs[r.uid][0][1:-1] != tokenizer.encode(r.text)
        ]
        self.assertEqual(mismatch, [])

    def test_reference_tokenizers(self):
        docs = list(self.design.data.values())
        for enc, max_size in [("deb", 92), ("roberta", 98)]:
            with self.subTest(encoder=enc):
                if not (MODELS / enc / "tokenizer_config.json").is_file():
                    self.skipTest("Install model tokenizer files first")
                t = AutoTokenizer.from_pretrained(
                    MODELS / enc,
                    use_fast=False,
                    local_files_only=True,
                    **({"add_prefix_space": True} if enc == "roberta" else {}),
                )
                data, pad = tokenize(docs, enc)
                self.assertEqual(pad, t.pad_token_id)
                self.assertEqual(max(len(v[0]) for v in data.values()), max_size)
                for r in docs:
                    self.assertEqual(
                        t.encode(r.text, add_special_tokens=True), data[r.uid][0], r.uid
                    )
                    self.assertEqual(len(data[r.uid][1]), len(r.words))

    def test_both_heads(self):
        torch.set_num_threads(1)
        d = self.design
        sample = d.clean[:12] + d.test[:2]
        for encoder in ("roberta", "deb"):
            if not (MODELS / encoder / "config.json").exists():
                self.skipTest("Install model configuration files first")
            for head in ("grid", "span"):
                cache = Cache(sample, encoder, head, "cpu")
                with self.assertRaises(ValueError):
                    cache.pack([12, 13], train=True)
                inputs = cache.pack([0, 1, 2, 3], train=True)
                init_random(17)
                model = Extractor(encoder, head, synthetic=True, tiny=True)
                key = seed_code(model)
                loss = model(*inputs).mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(
                    all(
                        torch.isfinite(v.grad).all()
                        for v in model.parameters()
                        if v.grad is not None
                    )
                )
                init_random(17)
                self.assertEqual(seed_code(Extractor(encoder, head, True, True)), key)
                model.eval()
                with torch.inference_mode():
                    y = model(*cache.pack([12, 13]))
                    answers = model.decode(y, [len(t.words) for t in sample[-2:]])
                for idx, answer in enumerate(answers):
                    n = len(sample[12 + idx].words)
                    for a, b, c, f, p in answer:
                        self.assertTrue(0 <= a <= b < n and 0 <= c <= f < n and p in POLARITIES)
                self.assertEqual(len(answers), 2)


if __name__ == "__main__":
    unittest.main()
