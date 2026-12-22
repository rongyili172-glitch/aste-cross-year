"""Reproducible training loop. No official test score is computed during optimization."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers
from torch import nn

from corpus import RESULTS, ROOT, SETS, Design, digest, load_data, select, write_csv, write_json
from neural import Cache, Extractor
from review import factorial

BATCH = 32
STEPS = 1120
SEEDS = (17, 31, 47, 71, 89, 107, 137, 163, 197, 229)
MAIN = ("pool", "clean", "uniform", "add258", "armA", "armB")
FACTORIAL = ("review00", "review01", "review10", "review11")
LABELS = ("labelsA", "labelsB")


def init_random(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)


def build_slots(design, variant, seed, mapping):
    if variant in LABELS:
        slots, manifest = design.labels(seed)
        return slots[variant], manifest
    if variant in FACTORIAL:
        slots, manifest = factorial(design, mapping, seed)
        return slots[variant], manifest
    key = variant.split("-")[0]
    return design.train_slots(key, seed), design.cross_index(seed) if variant in (
        "armA",
        "armB",
    ) else []


def make_schedule(slots, cache, seed, design, variant, steps, batch=BATCH):
    """Sort short random pools by paired lengths. Paired models consume identical slot indices,
    shapes and update counts, including when a long batch is split into microbatches."""
    rng = random.Random(48271 + seed)
    choice = random.Random(99173 + seed)
    src = [
        [cache.key[r.uid] for r in design.groups[a.key]]
        if variant == "uniform"
        else [cache.key[a.uid]]
        for a, b in slots
    ]
    caps = [
        tuple(max(cache.sizes[i][j] for i in ids + [cache.key[b.uid]]) for j in range(2))
        for ids, (_, b) in zip(src, slots)
    ]
    n = len(slots)
    buf = []
    done = 0
    while done < steps:
        order = list(range(n))
        rng.shuffle(order)
        buf += order
        usable = (len(buf) // batch) * batch
        chunks = []
        for start in range(0, usable, 12 * batch):
            block = buf[start : min(usable, start + 12 * batch)]
            block.sort(key=lambda i: (caps[i][0], caps[i][1]))
            chunks.extend(block[j : j + batch] for j in range(0, len(block), batch))
        buf = buf[usable:]
        rng.shuffle(chunks)
        for chunk in chunks:
            if done == steps:
                return
            active = [choice.choice(src[i]) if len(src[i]) > 1 else src[i][0] for i in chunk]
            mx = max(caps[i][0] for i in chunk)
            nw = max(caps[i][1] for i in chunk)
            yield active, (mx, nw), chunk
            done += 1


def schedule_lr(step, total):
    warm = max(1, round(total * 0.10))
    if step < warm:
        return (step + 1) / warm
    return (total - step) / max(1, total - warm)


def lrs(model, encoder, head, base_lr):
    base = base_lr or {"deb": 1.2e-5, "roberta": 1.5e-5}[encoder]
    groups = [(list(model.encoder.parameters()), base, 0.01)]
    if head == "grid":
        head_params = list(model.head.labels.parameters()) + list(model.head.existence.parameters())
        cls = {id(x) for x in head_params}
        groups.extend(
            [
                ([x for x in model.head.parameters() if id(x) not in cls], 1e-4, 0.01),
                (head_params, 1e-3, 0.01),
            ]
        )
    else:
        groups.append((list(model.head.parameters()), 6e-4, 0.0))
    return [dict(params=ps, lr=lr, weight_decay=wd) for ps, lr, wd in groups]


def prf(tp, pred, gold):
    return {
        "precision": 100 * tp / max(1, pred),
        "recall": 100 * tp / max(1, gold),
        "f1": 200 * tp / max(1, pred + gold),
    }


@torch.no_grad()
def predict(model, cache, rows, device, bf16, batch=32):
    model.eval()
    ids = sorted([cache.key[r.uid] for r in rows], key=lambda i: cache.sizes[i])
    result = {}
    for offset in range(0, len(ids), batch):
        indices = ids[offset : offset + batch]
        x = cache.pack(indices)
        lengths = [cache.sizes[i][1] for i in indices]
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
            y = model(*x)
        for i, pred in zip(indices, model.decode(y, lengths)):
            result[cache.rows[i].uid] = pred
    assert len(result) == len(rows)
    return result


def dev_score(rows, pred):
    assert all(r.split == "dev" for r in rows)
    return prf(
        sum(len(set(r.gold) & set(pred[r.uid])) for r in rows),
        sum(len(v) for v in pred.values()),
        sum(len(r.gold) for r in rows),
    )


def save_predictions(path, rows, preds):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"uid": r.uid, "pred": preds[r.uid]}, separators=(",", ":")) + "\n")
    temp.replace(path)


def seed_code(model):
    # Include trainable task-specific parameters, which change with initialization.
    sha = hashlib.sha256()
    for p in model.head.parameters():
        sha.update(p.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


def train(args, d, cache, mapping, variant, seed):
    slots, manifest = build_slots(d, variant, seed, mapping)
    single = variant.split("-")[0] in SETS and not variant.endswith("-fixed")
    total = args.steps if not single else max(1, round(len(slots) * 10 / BATCH))
    config = dict(
        encoder=args.encoder,
        head=args.head,
        variant=variant,
        seed=seed,
        steps=total,
        batch=BATCH,
        slots=len(slots),
        bf16=args.bf16,
        lr=args.lr,
        synthetic=args.synthetic,
        tiny=args.tiny,
        pilot=args.pilot,
        device=args.device,
    )
    name = f"{args.encoder}_{args.head}/{variant}/{seed}"
    path = args.dest / name
    path.mkdir(parents=True, exist_ok=True)
    summary = path / "run.json"
    if summary.is_file():
        old = json.loads(summary.read_bytes())
        if old["settings"] != config:
            raise ValueError(
                f"Conflicting settings at {path}. Use --dest for unrelated experiments."
            )
        for k, h in old["checksums"].items():
            if digest(path / k) != h:
                raise ValueError(f"Damaged file {path / k}")
        print("Already complete", name, flush=True)
        return
    print("Starting", name, config, flush=True)
    t0 = time.perf_counter()
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    init_random(seed)
    model = Extractor(args.encoder, args.head, synthetic=args.synthetic, tiny=args.tiny)
    head_hash = seed_code(model)
    model = model.to(args.device)
    groups = lrs(model, args.encoder, args.head, args.lr)
    peak = [v["lr"] for v in groups]
    opt = torch.optim.AdamW(groups, fused=args.device == "cuda")
    number = sum(p.numel() for p in model.parameters() if p.requires_grad)
    schedule = make_schedule(slots, cache, seed, d, variant, total)
    order_hash = hashlib.sha256()
    draw_counter = Counter()
    init_random(seed + 30001)
    if args.device == "cuda":
        torch.cuda.synchronize()
    tic = time.perf_counter()
    losslog = []
    scorelog = []
    time_train = 0.0
    model.train()
    running = torch.zeros((), device=args.device)
    prev = 0
    for step, (indices, bounds, chunk) in enumerate(schedule):
        m, n = bounds
        order_hash.update(np.asarray([m, n, *chunk], dtype="<i4").tobytes())
        draw_counter.update(indices)
        for pg, lr in zip(opt.param_groups, peak):
            pg["lr"] = lr * schedule_lr(step, total)
        opt.zero_grad(set_to_none=True)
        # The cap depends only on matched slot lengths. Every update sees 32 samples.
        micro = 32 if m <= 48 else (16 if m <= 80 else 8)
        for pos in range(0, len(indices), micro):
            batch = cache.pack(indices[pos : pos + micro], bounds=bounds, train=True)
            with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=args.bf16):
                loss = model(*batch).sum() / BATCH
            loss.backward()
            running += loss.detach()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step + 1 in (1, 10, total) or (step + 1) % 100 == 0:
            current = float(running.item()) / (step + 1 - prev)
            norm = float(grad.item())
            if not math.isfinite(current) or not math.isfinite(norm):
                raise FloatingPointError(f"Non-finite optimization value on step {step + 1}")
            prev = step + 1
            running.zero_()
            elapsed = time.perf_counter() - tic
            time_train += elapsed
            losslog.append(
                dict(step=step + 1, loss=current, gradient_norm=norm, seconds=time_train)
            )
            print(
                name,
                step + 1,
                "loss",
                round(current, 5),
                "seconds",
                round(time_train, 1),
                flush=True,
            )
            if args.dev_every and ((step + 1) % args.dev_every == 0 or step + 1 == total):
                y = predict(model, cache, d.development, args.device, args.bf16)
                info = dev_score(d.development, y)
                scorelog.append({"step": step + 1, **info})
                print("disjoint dev", info, flush=True)
                model.train()
            tic = time.perf_counter()
    assert prev == total and sum(draw_counter.values()) == total * BATCH
    mem = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0
    del opt
    selected_files = []
    if not args.synthetic:
        dev_preds = predict(model, cache, d.development, args.device, args.bf16)
        ds = dev_score(d.development, dev_preds)
        print("disjoint dev, last step", name, ds, flush=True)
        save_predictions(path / "development.jsonl", d.development, dev_preds)
        selected_files.append("development.jsonl")
        if not args.pilot:
            if variant in LABELS:
                # This diagnostic concerns recall of training annotations only.
                target = [a for a, b in d.label_pairs()]
                preds = predict(model, cache, target, args.device, args.bf16)
                filename = "in_sample.jsonl"
            else:
                # Use the same inference shapes across all test conditions.
                preds = predict(model, cache, d.test, args.device, args.bf16)
                target = (
                    d.test
                    if variant.split("-")[0] not in SETS
                    else select(d.data, "test", variant.split("-")[0])
                )
                filename = "predictions.jsonl"
            save_predictions(path / filename, target, preds)
            selected_files.append(filename)
        if args.save_weights:
            from safetensors.torch import save_model

            args.save_weights.mkdir(parents=True, exist_ok=True)
            save_model(model, str(args.save_weights / (name.replace("/", "-") + ".safetensors")))
    else:
        ds = None
    if manifest:
        write_csv(path / "allocation.csv", manifest)
        selected_files.append("allocation.csv")
    if scorelog:
        write_csv(path / "development_curve.csv", scorelog)
        selected_files.append("development_curve.csv")
    write_csv(path / "training.csv", losslog)
    write_csv(
        path / "draws.csv",
        ({"uid": cache.rows[i].uid, "uses": v} for i, v in sorted(draw_counter.items())),
    )
    selected_files += ["training.csv", "draws.csv"]
    stats = dict(
        settings=config,
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        device_name=torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
        head_initialization=head_hash,
        schedule=order_hash.hexdigest(),
        training_time=time_train,
        peak_lr=peak,
        wall_seconds=time.perf_counter() - t0,
        peak_allocated_MiB=mem,
        parameters=number,
        final_development=ds,
        checksums={k: digest(path / k) for k in selected_files},
        code={
            p: digest(ROOT / "src" / p) for p in ("corpus.py", "review.py", "neural.py", "fit.py")
        },
    )
    write_json(summary, stats)
    print("Completed", name, "peak MiB", round(mem), flush=True)
    del model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", choices=["deb", "roberta"], required=True)
    p.add_argument("--head", choices=["span", "grid"], required=True)
    p.add_argument("--variants", nargs="+", default=list(MAIN))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--lr", type=float)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--dest", type=Path, default=RESULTS / "runs")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Random initialization for timing only, no test predictions.",
    )
    p.add_argument("--tiny", action="store_true")
    p.add_argument(
        "--pilot", action="store_true", help="Disjoint development only, no test output."
    )
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--dev-every", type=int, default=0)
    p.add_argument("--save-weights", type=Path)
    args = p.parse_args()
    args.bf16 = not args.fp32 and args.device == "cuda"
    if args.tiny and not args.synthetic:
        p.error("Tiny mode is permitted only for software tests.")
    if (args.pilot or args.synthetic) and args.dest == RESULTS / "runs":
        p.error("Use a separate --dest for pilot and timing experiments.")
    if args.bf16 and not torch.cuda.is_bf16_supported():
        p.error("Select --fp32 on a GPU without BF16 support.")
    d = Design(load_data())
    mapping = d.reviews
    cache = Cache(list(d.data.values()), args.encoder, args.head, args.device)
    for seed in args.seeds:
        for variant in args.variants:
            train(args, d, cache, mapping, variant, seed)


if __name__ == "__main__":
    main()
