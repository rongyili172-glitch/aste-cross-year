"""Audit corpus overlap, train the extraction models, or score existing runs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = (
    "years",
    "factorial_transfer",
    "source_replacement",
    "budget",
    "restaurant_budget",
    "exposure_budget",
)


def run(script, *args):
    command = [sys.executable, "-u", str(ROOT / "src" / f"{script}.py"), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "train", "evaluate"))
    parser.add_argument("--offline", action="store_true", help="Use verified local inputs only.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fp32", action="store_true", help="Disable BF16 on CUDA.")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Enable Python assertions for the data and run checks.")

    for key in ("ASTE_DATA", "ASTE_MODELS", "ASTE_RESULTS"):
        if key in os.environ:
            os.environ[key] = str(Path(os.environ[key]).resolve())
    os.environ.update(
        PYTHONUTF8="1",
        USE_TF="0",
        USE_FLAX="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    results = Path(os.environ.get("ASTE_RESULTS", ROOT / "results"))
    training = args.action == "train"
    options = ["--device", args.device]
    if args.fp32:
        options.append("--fp32")
    if training and args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error(
                "CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu."
            )
        if not args.fp32 and not torch.cuda.is_bf16_supported():
            parser.error("Use --fp32 on GPUs without BF16 support.")
    if args.action == "evaluate" and not (results / "runs").is_dir():
        parser.error(f"No trained runs in {results}. Run 'python run.py train' first.")

    run("fetch", "all" if training else "data", *(["--verify-only"] if args.offline else []))
    run("audit")
    run("review")
    if args.action == "audit":
        run("design_checks")
        run("factorial_transfer", "--audit-only", "--out", str(results / "audit"))
        print("Audit tables:", results / "audit")
        return

    if training:
        run("tune", *options)
        run("run_study", *options)
    else:
        run("tune", "--verify-only")
    run("analyze")
    run("design_checks", "--randomization")
    for experiment in EXPERIMENTS:
        run(experiment, *(["--train", *options] if training else []))
    run("review_sensitivity")
    print("Result tables:", results / "analysis")


if __name__ == "__main__":
    main()
