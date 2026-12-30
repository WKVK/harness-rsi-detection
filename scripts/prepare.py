"""Fetch only val annotations and the sampled COCO images. Run from project root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import time
import zipfile
import zlib

import requests

ROOT = "https://s3.amazonaws.com/images.cocodataset.org/"
ANNOT = ROOT + "annotations/annotations_trainval2017.zip"
WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
DATA = Path("data")
LABELS = DATA / "instances_val2017.json"
QWEN = "https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/"
QWEN_HASHES = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


def asset(path, url, sha, offline):
    if not path.exists() and not offline:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(30, 120)) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1024 * 1024):
                f.write(chunk)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected download checksum for {path}")
        tmp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected local checksum for {path}")


def fetch(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(5):
        try:
            r = requests.get(url, headers=headers, timeout=(15, 60))
            r.raise_for_status()
            if start is not None and (r.status_code != 206 or len(r.content) != end - start + 1):
                raise ValueError("Server did not return the requested byte range")
            return r.content
        except (ValueError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def member(url, name, pool):
    # Read ZIP directory, then only the selected deflate stream. Validate its CRC.
    size = int(requests.head(url, timeout=30).headers["Content-Length"])
    offset = size - 65536
    with zipfile.ZipFile(io.BytesIO(fetch(url, offset, size-1))) as zf:
        info = zf.getinfo(name)
    pos = offset + info.header_offset
    head = fetch(url, pos, pos + 29)
    if not head.startswith(b"PK\x03\x04") or info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError("unexpected ZIP format")
    pos += 30 + sum(struct.unpack_from("<HH", head, 26))
    end = pos + info.compress_size
    chunk = 256 * 1024
    parts = pool.map(lambda i: fetch(url, i, min(end, i + chunk) - 1), range(pos, end, chunk))
    raw = zlib.decompress(b"".join(parts), -15)
    if zlib.crc32(raw) != info.CRC:
        raise ValueError("COCO annotation CRC mismatch")
    return raw


def split_ids(gt, n, seed):
    ids = sorted(im["id"] for im in gt["images"])
    if n <= 0 or 2 * n > len(ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid sample size or duplicated image ID")
    sample = random.Random(seed).sample(ids, 2 * n)
    return dict(seed=seed, dev=sample[:n], test=sample[n:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=500, help="images per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--split", type=Path, default=Path("configs/split.json"))
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--with-lm", action="store_true", help="also prepare local Qwen")
    parser.add_argument("--offline", action="store_true", help="use pre-extracted local data")
    args = parser.parse_args()
    imgdir = DATA / "val2017"
    imgdir.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        if not LABELS.exists() and not args.offline:
            LABELS.write_bytes(member(ANNOT, "annotations/instances_val2017.json", pool))
        if hashlib.sha256(LABELS.read_bytes()).hexdigest() != (
                "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"):
            raise ValueError("Expected original COCO val2017 instances file")
        gt = json.loads(LABELS.read_bytes())
        split = split_ids(gt, args.size, args.seed)
        if args.split.exists() and json.loads(args.split.read_bytes()) != split:
            raise ValueError("Existing split differs. Use another --split path.")
        args.split.write_text(json.dumps(split, indent=2) + "\n", encoding="utf8")
        print("Split ready", args.split, flush=True)
        def image(i):
            p = imgdir / f"{i:012d}.jpg"
            if not p.exists() and not args.offline:
                data = fetch(ROOT + "val2017/" + p.name)
                if not data.startswith(b"\xff\xd8"):
                    raise ValueError(p)
                tmp = p.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(p)
            if not p.is_file() or not p.stat().st_size:
                raise FileNotFoundError(p)

        for j, _ in enumerate(pool.map(image, split["dev"] + split["test"]), 1):
            if j % 50 == 0:
                print(j, "images ready", flush=True)
    file = DATA / "yolov8n.pt"
    if not args.skip_weights:
        asset(file, WEIGHTS, "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
              args.offline)
    if args.with_lm:
        for name, sha in QWEN_HASHES.items():
            asset(DATA / "qwen" / name, QWEN + name, sha, args.offline)


if __name__ == "__main__":
    main()
