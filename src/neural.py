"""Word-aligned span and grid extractors. Both are local reimplementations.

Span: Xu et al. (ACL 2021, doi:10.18653/v1/2021.acl-long.367).
Grid: Sun et al. (EMNLP 2024, doi:10.18653/v1/2024.emnlp-main.165).
Span uses DeBERTaV3-base. Grid operates on the first RoBERTa subword of each word.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json
import re
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from corpus import MAN, MODELS, POLARITIES, digest

WIDTH = 8
HIDDEN = 192
D_FEATURE = 32
D_GRID = 100


def tokenize(rows, encoder):
    if encoder == "deb":
        # Encode the complete sentence: equally scored segmentations of repeated letters
        # can be resolved differently when a word is encoded in isolation.
        import sentencepiece as spm

        tokenizer = spm.SentencePieceProcessor(model_file=str(MODELS / encoder / "spm.model"))
        results = {}
        begin, end = tokenizer.piece_to_id("[CLS]"), tokenizer.piece_to_id("[SEP]")
        assert begin == 1 and end == 2
        for r in rows:
            pieces = tokenizer.encode(r.text, out_type="immutable_proto").pieces
            starts = [i for i, p in enumerate(pieces) if p.piece.startswith("▁")]
            assert len(starts) == len(r.words)
            assert all(
                pieces[i].begin <= w.start() <= pieces[i].end
                for i, w in zip(starts, re.finditer(r"\S+", r.text))
            )
            results[r.uid] = ([begin] + [p.id for p in pieces] + [end], [i + 1 for i in starts])
        return results, 0
    tok = AutoTokenizer.from_pretrained(
        MODELS / encoder,
        local_files_only=True,
        use_fast=True,
        **({"add_prefix_space": True} if encoder == "roberta" else {}),
    )
    batch = tok(
        [list(x.words) for x in rows], is_split_into_words=True, truncation=False, padding=False
    )
    result = {}
    for i, r in enumerate(rows):
        wids = batch.word_ids(i)
        starts = [
            j for j, word in enumerate(wids) if word is not None and (j == 0 or word != wids[j - 1])
        ]
        assert [wids[j] for j in starts] == list(range(len(r.words)))
        result[r.uid] = (batch.input_ids[i], starts)
    return result, tok.pad_token_id


@lru_cache()
def verify_model(encoder):
    files = json.loads((MAN / "models.json").read_bytes())[encoder]["files"]
    for filename, record in files.items():
        if digest(MODELS / encoder / filename) != record["sha256"]:
            raise ValueError(f"Model checksum mismatch for {filename}")


def transformer(encoder, *, synthetic=False, tiny=False):
    path = MODELS / encoder
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if synthetic:
        if tiny:
            config.num_hidden_layers = 2
            config.num_attention_heads = 4
            config.hidden_size = 64
            config.intermediate_size = 192
        return AutoModel.from_config(config)
    verify_model(encoder)
    if encoder == "deb":
        # Only load a verified public state dictionary, with restricted deserialization.
        raw = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        clean = {k.removeprefix("deberta."): v for k, v in raw.items() if k.startswith("deberta.")}
        enc = AutoModel.from_config(config)
        missing, unexpected = enc.load_state_dict(clean, strict=False)
        # The released state also contains the unused absolute position table.
        # With position_biased_input=False, DebertaV2Embeddings has no such layer.
        allowed = (
            {"embeddings.position_embeddings.weight"} if not config.position_biased_input else set()
        )
        bad = [k for k in missing if not k.endswith("position_ids")] + [
            k for k in unexpected if k not in allowed
        ]
        if bad:
            raise ValueError(f"Unexpected DeBERTa state keys {bad}")
        return enc
    enc, info = AutoModel.from_pretrained(
        path,
        add_pooling_layer=False,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Backbone checkpoint problem: {info}")
    return enc


def span_index(a, b):
    return a * WIDTH + b - a


def span_targets(row):
    y = np.zeros((len(row.words), WIDTH), dtype=np.int64)
    for i in range(len(row.words)):
        y[i, len(row.words) - i :] = -1
    valid = []
    for a, b, c, d, p in row.gold:
        if b - a < WIDTH:
            y[a, b - a] = 1
        if d - c < WIDTH:
            y[c, d - c] = 2
        if b - a < WIDTH and d - c < WIDTH:
            valid.append((span_index(a, b), span_index(c, d), POLARITIES.index(p) + 1))
    return y, valid


def grid_targets(row):
    n = len(row.words)
    tags = np.zeros((n, n), dtype=np.int64)
    roles = np.zeros(n, dtype=np.int64)
    for a, b, c, d, p in row.gold:
        tags[a : b + 1, c : d + 1] = 1
        roles[a : b + 1] = 1
        roles[c : d + 1] = 2 + POLARITIES.index(p)
    # Preserve each start cell in preference to a continuation.
    for a, b, c, d, p in row.gold:
        tags[a, c] = 2 + POLARITIES.index(p)
    np.fill_diagonal(tags, -1)
    return tags, roles


def decode_grid(labels):
    n = len(labels)
    out = set()
    for a, c in zip(*np.nonzero(labels >= 2)):
        a, c = int(a), int(c)
        if a == c:
            continue
        b, d = a, c
        while b + 1 < n and labels[b + 1, c] == 1:
            b += 1
        while d + 1 < n and labels[b, d + 1] == 1:
            d += 1
        if b < c or d < a:
            out.add((a, b, c, d, POLARITIES[labels[a, c] - 2]))
    return sorted(out)


class Cache:
    """Small dense input tensors. Evaluation features never include gold labels."""

    def __init__(self, rows, encoder, head, device):
        self.rows = list(rows)
        self.key = {x.uid: i for i, x in enumerate(self.rows)}
        self.head = head
        self.device = device
        tokens, pad = tokenize(self.rows, encoder)
        self.sizes = [(len(tokens[x.uid][0]), len(x.words)) for x in self.rows]
        m = max(n for n, _ in self.sizes)
        n = max(w for _, w in self.sizes)
        assert m <= 512
        r = len(rows)
        ids = np.full((r, m), pad, np.int64)
        first = np.zeros((r, n), np.int64)
        length = np.zeros(r, np.int64)
        attend = np.zeros_like(ids)
        for i, x in enumerate(self.rows):
            toks, loc = tokens[x.uid]
            ids[i, : len(toks)] = toks
            attend[i, : len(toks)] = 1
            first[i, : len(loc)] = loc
            length[i] = len(loc)
        self.ids, self.attend, self.first, self.length = [
            torch.as_tensor(v, device=device) for v in (ids, attend, first, length)
        ]
        # Only official training rows are permitted to enter the loss.
        train_indices = [i for i, x in enumerate(self.rows) if x.split == "train"]
        self.training = set(train_indices)
        depth = WIDTH if head == "span" else n
        y = np.full((r, n, depth), -1, np.int8)
        size = max(len(x.gold) for x in self.rows if x.split == "train")
        if head == "grid":
            aux = np.full((r, n), -1, np.int8)
        else:
            aux = np.full((r, size, 3), -1, np.int64)
        for i in train_indices:
            x = self.rows[i]
            if head == "span":
                z, v = span_targets(x)
                y[i, : len(z)] = z
                if v:
                    aux[i, : len(v)] = v
            else:
                z, v = grid_targets(x)
                y[i, : len(z), : len(z)] = z
                aux[i, : len(v)] = v
        self.labels = torch.as_tensor(y, device=device)
        self.aux = torch.as_tensor(aux, device=device)

    def pack(self, batch, bounds=None, train=False):
        if train and not self.training.issuperset(batch):
            raise ValueError("Only training rows can be used in a loss")
        indices = torch.tensor(batch, device=self.device, dtype=torch.long)
        m, n = (
            bounds
            if bounds
            else (max(self.sizes[i][0] for i in batch), max(self.sizes[i][1] for i in batch))
        )
        fields = [
            self.ids[indices, :m],
            self.attend[indices, :m],
            self.first[indices, :n],
            self.length[indices],
        ]
        if train:
            if self.head == "span":
                fields.extend((self.labels[indices, :n, :].long(), self.aux[indices]))
            else:
                fields.extend((self.labels[indices, :n, :n].long(), self.aux[indices, :n].long()))
        return fields


def masked_focal(logits, targets):
    # Class weights are inside the cross-entropy, following the grid reference code.
    ce = F.cross_entropy(
        logits.float().flatten(0, -2), targets.flatten(), ignore_index=-1, reduction="none"
    ).reshape(targets.shape)
    ce = ce * (1 + (targets > 0).float())
    return 0.99 * (1 - torch.exp(-ce)) ** 4 * ce


class Grid(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.pair = nn.Linear(h * 2, D_GRID)
        self.pairnorm = nn.LayerNorm(D_GRID)
        self.labels = nn.Linear(D_GRID, 5)
        self.existence = nn.Linear(D_GRID, 2)

    def forward(self, x, lens, y=None, roles=None):
        h = x.size(-1)
        u = self.norm(x.float())
        # Splitting a linear layer implements the same map without materializing [x_i;x_j].
        a = F.linear(u, self.pair.weight[:, :h], self.pair.bias)
        b = F.linear(u, self.pair.weight[:, h:])
        features = F.gelu(self.pairnorm(a[:, :, None, :] + b[:, None, :, :]))
        logits = self.labels(features)
        if y is None:
            return logits.float().argmax(-1)
        five = masked_focal(logits, y)
        binary = masked_focal(self.existence(features), y.clamp_max(1))
        z = F.normalize(u, dim=2)
        similarity = torch.bmm(z, z.transpose(1, 2)).float()
        # Align like roles, repel unlike roles. Include each unordered token pair once.
        same = roles[:, :, None] == roles[:, None, :]
        signed = (1.0 - 2 * same.float()) * similarity
        contrast = (signed * torch.triu(y != -1, diagonal=1)).sum((1, 2))
        return ((five + binary).sum((1, 2)) + 0.1 * contrast) / 400.0


def gather_word(x, ind):
    return torch.gather(x, 1, ind.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


class Span(nn.Module):
    """Boundary representations with learned width, dual pruning and a distance feature."""

    def __init__(self, h):
        super().__init__()
        self.width = nn.Embedding(WIDTH, D_FEATURE)
        self.distance = nn.Embedding(33, D_FEATURE)
        self.drop = nn.Dropout(0.2)
        self.mention = nn.Sequential(
            nn.Linear(h * 2 + D_FEATURE, HIDDEN), nn.GELU(), nn.Dropout(0.2), nn.Linear(HIDDEN, 3)
        )
        self.pair = nn.Linear(h * 4 + 3 * D_FEATURE, HIDDEN)
        self.label = nn.Sequential(nn.GELU(), nn.Dropout(0.2), nn.Linear(HIDDEN, 4))

    def forward(self, x, lens, y=None, relations=None):
        b, n, h = x.shape
        x = self.drop(x)
        offsets = torch.arange(WIDTH, device=x.device)
        starts = torch.arange(n, device=x.device)
        ends = (starts[:, None] + offsets).clamp_max(n - 1).flatten()
        # Additive form of the first layer applied to the concatenated boundary vectors.
        linear = self.mention[0]
        f = F.linear(x, linear.weight[:, :h], linear.bias).unsqueeze(2)
        g = F.linear(x, linear.weight[:, h : 2 * h])[:, ends].reshape(b, n, WIDTH, -1)
        w = F.linear(self.width.weight, linear.weight[:, 2 * h :])
        raw = self.mention[3](self.mention[2](self.mention[1](f + g + w))).flatten(1, 2).float()
        proba = raw.detach().softmax(-1)
        good = (starts[:, None] + offsets).flatten()[None, :] < lens[:, None]
        k = (n + 1) // 2
        keep = torch.arange(k, device=x.device)[None, :] < ((lens + 1) // 2)[:, None]

        def candidates(role):
            score = proba[:, :, role].masked_fill(~good, -2.0)
            if y is not None:
                score = score + 2.0 * (y.flatten(1) == role).float()
            idx = score.topk(k, 1).indices
            lo = idx // WIDTH
            hi = (lo + idx % WIDTH).clamp_max(n - 1)
            return (
                idx,
                lo,
                hi,
                torch.cat([gather_word(x, lo), gather_word(x, hi), self.width(idx % WIDTH)], -1),
            )

        ia, al, ar, aspect = candidates(1)
        io, ol, orr, opinion = candidates(2)
        dist = torch.minimum(
            (ar[:, :, None] - ol[:, None, :]).abs(), (al[:, :, None] - orr[:, None, :]).abs()
        ).clamp_max(32)
        d = aspect.size(-1)
        a = F.linear(aspect, self.pair.weight[:, :d], self.pair.bias)
        o = F.linear(opinion, self.pair.weight[:, d : 2 * d])
        rel = F.linear(self.distance.weight, self.pair.weight[:, 2 * d :])
        out = self.label(a[:, :, None, :] + o[:, None, :, :] + rel[dist]).float()
        valid = keep[:, :, None] & keep[:, None, :]
        if y is None:
            return ia, io, out.argmax(-1).masked_fill(~valid, 0)
        # Map the labeled span pairs into the pruned coordinate system without a dense span-pair tensor.
        lhs = ia[:, :, None] == relations[:, None, :, 0]
        rhs = io[:, :, None] == relations[:, None, :, 1]
        match = lhs[:, :, None, :] & rhs[:, None, :, :]
        target = (match.long() * relations[:, None, None, :, 2]).amax(-1).masked_fill(~valid, -1)
        m = F.cross_entropy(
            raw.transpose(1, 2), y.flatten(1), ignore_index=-1, reduction="none"
        ).sum(1)
        t = F.cross_entropy(out.permute(0, 3, 1, 2), target, ignore_index=-1, reduction="none").sum(
            (1, 2)
        )
        return (m + t) / 16.0


class Extractor(nn.Module):
    def __init__(self, encoder, head, synthetic=False, tiny=False):
        super().__init__()
        self.encoder = transformer(encoder, synthetic=synthetic, tiny=tiny)
        self.arch = head
        self.head = (Grid if head == "grid" else Span)(self.encoder.config.hidden_size)

    def forward(self, ids, attend, first, lens, *targets):
        embeddings = self.encoder(
            input_ids=ids, attention_mask=attend, return_dict=True
        ).last_hidden_state
        return self.head(gather_word(embeddings, first), lens, *targets)

    def decode(self, outputs, lengths):
        if self.arch == "grid":
            return [decode_grid(x[:n, :n]) for n, x in zip(lengths, outputs.cpu().numpy())]
        ai, oi, classes = [x.detach().cpu().numpy() for x in outputs]
        answers = []
        for i, n in enumerate(lengths):
            out = set()
            for j, k in zip(*np.nonzero(classes[i])):
                a, c = int(ai[i, j]), int(oi[i, k])
                b, d = a // WIDTH + a % WIDTH, c // WIDTH + c % WIDTH
                if b < n and d < n:
                    out.add((a // WIDTH, b, c // WIDTH, d, POLARITIES[classes[i, j, k] - 1]))
            answers.append(sorted(out))
        return answers
