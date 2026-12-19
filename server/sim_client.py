"""Phone simulator: streams JPEG frames from a folder/video to the WebSocket server and
measures round-trip latency, dropped frames and stale results (spec §6.2, §10.2).

    python server/sim_client.py --url ws://localhost:8765/ws --input <dir|video> --fps 8 --frames 200
"""
import argparse
import asyncio
import glob
import json
import os
import statistics
import time

import cv2
import websockets


def frame_source(src, width):
    if os.path.isdir(src):
        files = sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(src, f"*.{e}")))
        while True:
            for f in files:
                img = cv2.imread(f)
                if img is not None:
                    yield img
    cap = cv2.VideoCapture(src)
    while True:
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        yield img


async def run(a):
    src = frame_source(a.input, a.width)
    sent, rtt, proc, stale, guidance = {}, [], [], 0, []
    async with websockets.connect(a.url, max_size=2 ** 24) as ws:
        async def receiver():
            nonlocal stale
            async for msg in ws:
                d = json.loads(msg)
                if d.get("type") == "pong":
                    continue
                t = sent.pop(d["frame_id"], None)
                if t is not None:
                    rtt.append((time.time() - t) * 1000)
                proc.append(d["processing_ms"])
                stale += bool(d.get("stale"))
                if d.get("guidance"):
                    guidance.append((d["frame_id"], d["guidance"]["text"]))
                    print(f"[{d['frame_id']}] {d['guidance']['text']}")

        rt = asyncio.create_task(receiver())
        period = 1.0 / a.fps
        for i in range(a.frames):
            t0 = time.time()
            img = next(src)
            s = a.width / img.shape[1]
            img = cv2.resize(img, (a.width, int(img.shape[0] * s)))
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            hdr = {"type": "frame", "frame_id": i, "timestamp_ms": int(t0 * 1000),
                   "width": img.shape[1], "height": img.shape[0], "capabilities": {"sceneDepth": False}}
            sent[i] = t0
            await ws.send(json.dumps(hdr))
            await ws.send(jpg.tobytes())
            await asyncio.sleep(max(0, period - (time.time() - t0)))
        await asyncio.sleep(2)
        rt.cancel()
    n = len(rtt)
    print(json.dumps({
        "frames_sent": a.frames, "responses": n, "dropped_by_server": a.frames - n,
        "stale_results": stale,
        "rtt_ms": {"p50": round(statistics.median(rtt), 1), "p95": round(sorted(rtt)[int(0.95 * n) - 1], 1)} if n else None,
        "processing_ms_p50": round(statistics.median(proc), 1) if proc else None,
        "announcements": len(guidance)}, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8765/ws")
    ap.add_argument("--input", required=True)
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--quality", type=int, default=80)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
