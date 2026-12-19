"""Download a public Mendeley Data dataset by walking its folder tree.

The zip-cache endpoint is 403 for these datasets, so files are fetched one by one
through the public API. Existing files with matching size are skipped (resumable),
and sha256 is verified when the API provides it.

Usage:
    python -I mendeley_download.py <dataset_id> <version> <out_dir> [--workers 16]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://data.mendeley.com/public-api/datasets"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) visionguide-dataset-downloader"}


def _open(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def get_json(url, retries=5):
    for i in range(retries):
        try:
            with _open(url) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 ** i)


def build_tree(ds, ver):
    folders = get_json(f"{API}/{ds}/folders/{ver}")
    by_id = {f["id"]: f for f in folders}

    def path_of(fid):
        parts = []
        while fid:
            f = by_id[fid]
            parts.append(f["name"])
            fid = f.get("parent_id")
        return "/".join(reversed(parts))

    return {"root": ""} | {fid: path_of(fid) for fid in by_id}


def list_files(ds, ver, folder_id):
    return get_json(f"{API}/{ds}/files?folder_id={folder_id}&version={ver}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(item, out_dir, retries=5):
    rel, size, url, digest = item
    dst = os.path.join(out_dir, rel)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for i in range(retries):
        try:
            with _open(url) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if digest and sha256(tmp) != digest:
                raise IOError(f"sha256 mismatch {rel}")
            os.replace(tmp, dst)
            return "ok"
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                return f"fail {rel}: {e}"
            time.sleep(2 ** i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_id")
    ap.add_argument("version")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    tree = build_tree(a.dataset_id, a.version)
    items = []
    with ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(list_files, a.dataset_id, a.version, fid): p for fid, p in tree.items()}
        for fu in as_completed(futs):
            prefix = futs[fu]
            for f in fu.result():
                cd = f["content_details"]
                rel = f"{prefix}/{f['filename']}" if prefix else f["filename"]
                items.append((rel, f["size"], cd["download_url"], cd.get("sha256_hash")))
    total = sum(i[1] for i in items)
    print(f"{len(items)} files, {total / 1e9:.2f} GB", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "_manifest.json"), "w") as f:
        json.dump([{"path": i[0], "size": i[1], "sha256": i[3]} for i in items], f)

    stats = {"ok": 0, "skip": 0, "fail": 0}
    fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(as_completed(ex.submit(download, it, a.out_dir) for it in items), 1):
            res = r.result()
            key = res if res in ("ok", "skip") else "fail"
            stats[key] += 1
            if key == "fail":
                fails.append(res)
            if n % 500 == 0:
                print(n, stats, flush=True)
    print("DONE", stats, flush=True)
    for f in fails:
        print(f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
