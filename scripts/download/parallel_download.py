"""Multi-connection HTTP range downloader (resumable, stdlib only).

Usage: python -I parallel_download.py <url> <out_file> [--conns 16] [--chunk-mb 64]
Chunks are written into <out_file>.parts/ and concatenated when all are complete.

WARNING: use HTTPS URLs. On the campus network, plain-HTTP responses were intermittently
corrupted in transit (COCO train2017 over http:// had ~100/289 bad 64 MB chunks with correct
sizes). For COCO use https://s3.amazonaws.com/images.cocodataset.org/... and verify archives
(`unzip -tq`) before use.
"""
import argparse
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) visionguide-dataset-downloader"}


def size_of(url):
    try:
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Length"])
    except Exception:  # noqa: BLE001  (presigned S3 redirects reject HEAD)
        req = urllib.request.Request(url, headers=UA | {"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Range"].split("/")[-1])


def fetch(url, start, end, path, retries=8):
    want = end - start + 1
    for i in range(retries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == want:
            return have
        try:
            req = urllib.request.Request(url, headers=UA | {"Range": f"bytes={start + have}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 2 ** i))
    if os.path.getsize(path) != want:
        raise IOError(f"incomplete chunk {path}")
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conns", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=64)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists", a.out)
        return
    total = size_of(a.url)
    cs = a.chunk_mb << 20
    parts_dir = a.out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    jobs = [(s, min(s + cs, total) - 1, os.path.join(parts_dir, f"{k:06d}")) for k, s in enumerate(range(0, total, cs))]
    print(f"{total / 1e9:.2f} GB in {len(jobs)} chunks, {a.conns} connections", flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.conns) as ex:
        futs = [ex.submit(fetch, a.url, s, e, p) for s, e, p in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            done += f.result()
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"{n}/{len(jobs)} chunks  {done / 1e9:.2f} GB  {done / el / 1e6:.1f} MB/s", flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as out:
        for _, _, p in jobs:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    if os.path.getsize(tmp) != total:
        sys.exit("size mismatch after concat")
    os.replace(tmp, a.out)
    shutil.rmtree(parts_dir)  # our own temporary chunk files only
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
