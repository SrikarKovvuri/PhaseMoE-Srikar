"""Fetch pinned public model shards by verifiable resumable byte ranges."""

import argparse
import concurrent.futures
import hashlib
import os
import time
from pathlib import Path

import requests
from decode_capture import MODEL, REV
from huggingface_hub import HfApi, hf_hub_url, snapshot_download

CHUNK = 8 << 20


def fetch_segment(task):
    path, url, size, offset = task
    stop = min(size, offset + CHUNK) - 1
    expected = f"bytes {offset}-{stop}/{size}"
    for attempt in range(5):
        try:
            with requests.get(
                url,
                params={"range_part": offset, "download": "true"},
                headers={"Range": f"bytes={offset}-{stop}"},
                stream=True,
                timeout=(15, 90),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Wrong range; expected {expected}")
                data = response.content
            if len(data) != stop - offset + 1:
                raise ValueError("Incomplete range")
            with path.open("r+b", buffering=0) as f:
                f.seek(offset)
                f.write(data)
            return path, offset
        except (OSError, requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--shard",
        type=int,
        choices=(1, 2, 3),
        help="Fetch a single shard into a separate staging directory",
    )
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL, revision=REV, local_dir=args.directory, allow_patterns=["*.json"])
    files = HfApi().model_info(MODEL, revision=REV, files_metadata=True).siblings
    for file in (f for f in files if f.rfilename.endswith(".safetensors")):
        if args.shard and not file.rfilename.startswith(f"model-{args.shard:05}-"):
            continue
        out = args.directory / file.rfilename
        tmp = out.with_suffix(".ranges.partial")
        journal = out.with_suffix(".ranges.done")
        if out.exists():
            with out.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != file.lfs.sha256:
                raise RuntimeError(f"Invalid existing shard: {out}")
            continue
        if not tmp.exists():
            with tmp.open("xb") as stream:
                stream.truncate(file.size)
        done = {int(x) for x in journal.read_text().splitlines()} if journal.exists() else set()
        url = hf_hub_url(MODEL, file.rfilename, revision=REV)
        work = [(tmp, url, file.size, o) for o in range(0, file.size, CHUNK) if o not in done]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex, journal.open("a") as log:
            for _, offset in ex.map(fetch_segment, work):
                print(offset, file=log, flush=True)
                done.add(offset)
                if len(done) % 32 == 0:
                    print(file.rfilename, len(done) * CHUNK, file.size, flush=True)
        with tmp.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != file.lfs.sha256:
                raise ValueError(f"Shard hash mismatch: {file.rfilename}")
        os.replace(tmp, out)
        print("verified", file.rfilename, flush=True)


if __name__ == "__main__":
    main()
