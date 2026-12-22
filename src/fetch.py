"""Fetch the two pinned corpus distributions and the pretrained encoder files.

Examples (from the project folder):
  python src/fetch.py data
  python src/fetch.py models
  python src/fetch.py all --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time

import requests

from corpus import DATA, MAN, MODELS, digest


def resources(which):
    items = []
    if which in ("all", "data"):
        for name, root in (("data", DATA), ("afoe", DATA / "AFOE")):
            spec = json.loads((MAN / f"{name}.json").read_bytes())
            repo = spec["repository"].split("github.com/", 1)[1]
            for file, meta in spec["files"].items():
                url = f"https://raw.githubusercontent.com/{repo}/{spec['commit']}/{spec['folder']}/{file}"
                items.append((root / file, meta, url))
    if which in ("all", "models"):
        for encoder, spec in json.loads((MAN / "models.json").read_bytes()).items():
            for file, meta in spec["files"].items():
                url = f"https://huggingface.co/{spec['hf_id']}/resolve/{spec['revision']}/{file}"
                items.append((MODELS / encoder / file, meta, url))
    return items


def confirm(path, meta):
    return path.exists() and path.stat().st_size == meta["bytes"] and digest(path) == meta["sha256"]


def download(item, verify=False):
    path, meta, url = item
    if confirm(path, meta):
        return
    if path.exists():
        raise ValueError(
            f"{path} differs from the pinned release. Move this file aside before retrying."
        )
    if verify:
        raise FileNotFoundError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + ".download")
    size = meta["bytes"]
    with requests.Session() as session:
        for attempt in range(8):
            if confirm(temp, meta):
                temp.replace(path)
                return
            start = temp.stat().st_size if temp.is_file() and temp.stat().st_size < size else 0
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            try:
                with session.get(url, stream=True, headers=headers, timeout=(20, 120)) as r:
                    r.raise_for_status()
                    if r.status_code == 206 and r.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-"
                    ):
                        mode = "ab" if start else "wb"
                    elif r.status_code == 200:
                        mode = "wb"
                    else:
                        raise ValueError("Unexpected content range or response status")
                    with temp.open(mode) as f:
                        for packet in r.iter_content(65536):
                            f.write(packet)
                if confirm(temp, meta):
                    temp.replace(path)
                    return
                raise ValueError("Incomplete or unverified content")
            except (requests.RequestException, ValueError) as exc:
                print(f"Retry {attempt + 1} for {path.name}: {type(exc).__name__}", flush=True)
                if attempt == 7:
                    raise
                time.sleep(min(2**attempt, 20))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("which", nargs="?", default="data", choices=["all", "data", "models"])
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    files = resources(args.which)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda item: download(item, args.verify_only), files))
    print(f"All {len(files)} requested files passed SHA-256 verification.")


if __name__ == "__main__":
    main()
