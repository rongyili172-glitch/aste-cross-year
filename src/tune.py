"""Tune just the peak encoder rate on the disjoint development set, never on a test split."""

from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

from corpus import MAN, RESULTS, ROOT, Design, digest, load_data, write_csv, write_json
from scoring import score, scores

TUNE = json.loads((MAN / "tuning.json").read_bytes())


def summarize(system, d, root, verify_code=True):
    from verify_runs import predictions

    table = []
    for idx, lr in enumerate(TUNE["rates"][system]):
        folder = root / str(idx) / system / TUNE["base"] / str(TUNE["seed"])
        report = json.loads((folder / "run.json").read_bytes())
        cfg = report["settings"]
        assert cfg["pilot"] and not (cfg["synthetic"] or cfg["tiny"])
        assert (
            cfg["seed"] == TUNE["seed"]
            and cfg["steps"] == TUNE["steps"]
            and cfg["variant"] == TUNE["base"]
        )
        assert cfg["encoder"] + "_" + cfg["head"] == system and report["peak_lr"][0] == lr
        assert not (folder / "predictions.jsonl").exists()
        assert set(report["checksums"]) == {
            "training.csv",
            "development_curve.csv",
            "development.jsonl",
            "draws.csv",
        }
        for p, h in report["checksums"].items():
            assert digest(folder / p) == h
        if verify_code:
            for p, h in report["code"].items():
                assert digest(ROOT / "src" / p) == h
        dev = predictions(folder / "development.jsonl", d.development)
        metrics = scores(score(d.development, dev))
        assert abs(report["final_development"]["f1"] - metrics["f1"]) < 1e-10
        table.append(
            dict(
                system=system,
                rate=lr,
                **metrics,
                init=report["head_initialization"],
                schedule=report["schedule"],
            )
        )
    assert len({(r["init"], r["schedule"]) for r in table}) == 1
    best = max(table, key=lambda r: r["f1"])
    write_csv(root / (system + ".csv"), table)
    write_json(root / (system + ".json"), dict(rate=best["rate"], dev_f1=best["f1"]))
    print("Selected", system, best["rate"], "on development", best["f1"], flush=True)
    return best["rate"]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--systems", nargs="+", choices=list(TUNE["rates"]), default=list(TUNE["rates"]))
    p.add_argument("--dest", type=Path, default=RESULTS / "tuning")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    d = Design(load_data())
    for system in a.systems:
        if not a.verify_only:
            from fit import train
            from neural import Cache

            enc, head = system.split("_")
            cache = Cache(list(d.data.values()), enc, head, a.device)
            for idx, lr in enumerate(TUNE["rates"][system]):
                opts = Namespace(
                    encoder=enc,
                    head=head,
                    dest=a.dest / str(idx),
                    steps=TUNE["steps"],
                    pilot=True,
                    device=a.device,
                    bf16=not a.fp32 and a.device == "cuda",
                    lr=lr if idx > 0 else None,
                    dev_every=200,
                    save_weights=None,
                    synthetic=False,
                    tiny=False,
                )
                train(opts, d, cache, d.reviews, TUNE["base"], TUNE["seed"])
            del cache
        summarize(system, d, a.dest)


if __name__ == "__main__":
    main()
