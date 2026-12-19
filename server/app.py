"""FastAPI + WebSocket inference server (spec §6.2 Mode A).

Run (on the GPU server):
    CUDA_VISIBLE_DEVICES=0 python -m uvicorn server.app:app --host 0.0.0.0 --port 8765

Endpoints
  GET  /health            model + config info
  POST /infer             multipart image → result JSON (debug / offline)
  WS   /ws                streaming: header JSON + JPEG binary [+ depth f16 [+ conf u8]]

Stale-frame policy: always process only the newest frame (older queued frames are
dropped), and results older than STALE_MS at send time are flagged so the client
never plays outdated direction guidance.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect

from inference.pipeline import PipelineConfig, VisionGuidePipeline
from navigation.motion import MotionTracker
from navigation.scene_summary import describe
from server.orientation import OrientationTracker, rot_K, rot_vec, unrot_bbox_norm, unrot_point
from server.schemas import ControlMessage, FrameHeader

log = logging.getLogger("visionguide")
logging.basicConfig(level=logging.INFO)

CFG_PATH = os.environ.get("VG_CONFIG", "configs/deployment.yaml")
LOG_DIR = Path(os.environ.get("VG_LOG_DIR", "evaluation/reports/session_logs"))
STALE_MS = int(os.environ.get("VG_STALE_MS", "1200"))
# phone frames saved when the client turns on "수집" (corridor data for evaluation / fine-tuning)
CAPTURE_DIR = Path(os.environ.get("VG_CAPTURE_DIR", "data/raw/phone_capture"))
CAPTURE_EVERY_MS = int(os.environ.get("VG_CAPTURE_EVERY_MS", "1000"))

app = FastAPI(title="VisionGuide")
_pipeline: Optional[VisionGuidePipeline] = None
_lock = asyncio.Lock()


def pipeline() -> VisionGuidePipeline:
    global _pipeline
    if _pipeline is None:
        cfg = PipelineConfig.from_yaml(CFG_PATH) if Path(CFG_PATH).exists() else PipelineConfig()
        _pipeline = VisionGuidePipeline(cfg)
        _warmup(_pipeline)
    return _pipeline


def _warmup(p: VisionGuidePipeline):
    img = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    for i in range(3):
        p.process(img, -1 - i)
    p.safety = type(p.safety)(p.safety.cfg)  # reset debouncer state after warm-up
    p.director.reset()


def decode_jpeg(b: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("invalid jpeg")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def strip(out: dict) -> dict:
    return {k: v for k, v in out.items() if not k.startswith("_")}


@app.on_event("startup")
async def _startup():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    await asyncio.get_running_loop().run_in_executor(None, pipeline)


@app.get("/")
def phone_page():
    """iPhone Safari web client (camera + tilt sensor + Korean TTS). Needs HTTPS for the camera."""
    from fastapi.responses import FileResponse
    return FileResponse(Path(__file__).parent / "static" / "phone.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    p = pipeline()
    return {"ok": True, "config": p.cfg.__dict__, "stale_ms": STALE_MS}


@app.post("/infer")
async def infer(image: UploadFile = File(...)):
    rgb = decode_jpeg(await image.read())
    async with _lock:
        out = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipeline().process(rgb, frame_id=0))
    return strip(out)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = time.strftime("%Y%m%d_%H%M%S")
    logf = open(LOG_DIR / f"session_{session}.jsonl", "a", encoding="utf-8")
    latest: dict = {}
    new_frame = asyncio.Event()
    paused = False
    p = pipeline()
    p.safety = type(p.safety)(p.safety.cfg)  # fresh guidance state for every phone session
    p.director.reset()
    p.aligner.reset()
    cap_dir, last_cap = CAPTURE_DIR / session, 0
    orient = OrientationTracker()
    motion = MotionTracker()
    want_describe = False   # user double-tapped: describe the next frame
    clock_offset = None  # server_ms - client_ms, estimated from first frame

    async def receiver():
        nonlocal paused, want_describe
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("text") is None:
                continue
            data = json.loads(msg["text"])
            if data.get("type", "frame") != "frame":
                c = ControlMessage(**data)
                if c.type == "pause":
                    paused = True
                elif c.type == "resume":
                    paused = False
                elif c.type == "reset":
                    p.safety = type(p.safety)(p.safety.cfg)
                    p.director.reset()
                    p.aligner.reset()
                elif c.type == "describe":
                    want_describe = True
                elif c.type == "ping":
                    await ws.send_json({"type": "pong", "server_ms": int(time.time() * 1000),
                                        "client_ms": c.payload.get("client_ms")})
                continue
            hdr = FrameHeader(**data)
            jpeg = base64.b64decode(hdr.jpeg_b64) if hdr.jpeg_b64 else (await ws.receive_bytes())
            depth = conf = None
            if hdr.depth_shape:
                h, w = hdr.depth_shape
                depth = np.frombuffer(await ws.receive_bytes(), "<f2").reshape(h, w).astype(np.float32)
                if hdr.depth_conf:
                    conf = np.frombuffer(await ws.receive_bytes(), np.uint8).reshape(h, w)
            # newest frame wins: older unprocessed frames are dropped (§6.2 중복 frame drop)
            if "hdr" in latest:
                latest["dropped"] = latest.get("dropped", 0) + 1
            latest.update(hdr=hdr, jpeg=jpeg, depth=depth, conf=conf, recv_ms=int(time.time() * 1000))
            new_frame.set()

    async def worker():
        nonlocal clock_offset, last_cap, want_describe
        loop = asyncio.get_running_loop()
        while True:
            await new_frame.wait()
            new_frame.clear()
            item = dict(latest)
            dropped = latest.pop("dropped", 0)
            latest.pop("hdr", None)
            if paused or "hdr" not in item:
                continue
            hdr: FrameHeader = item["hdr"]
            if clock_offset is None:
                clock_offset = item["recv_ms"] - hdr.timestamp_ms
            rgb = decode_jpeg(item["jpeg"])
            K = None
            if hdr.intrinsics:
                fx, fy, cx, cy = hdr.intrinsics
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            grav = np.array(hdr.gravity, dtype=np.float32) if hdr.gravity else None
            # upright the frame with gravity (phone held sideways → frame arrives rotated 90°)
            k = orient.update(grav)
            h0, w0 = rgb.shape[:2]
            depth, dconf = item["depth"], item["conf"]
            if k:
                rgb = np.ascontiguousarray(np.rot90(rgb, k))
                grav = rot_vec(grav, k) if grav is not None else None
                K = rot_K(K, w0, h0, k) if K is not None else None
                depth = np.ascontiguousarray(np.rot90(depth, k)) if depth is not None else None
                dconf = np.ascontiguousarray(np.rot90(dconf, k)) if dconf is not None else None
            v = hdr.capabilities.get("verbosity")
            if v in ("minimal", "normal", "detailed"):
                p.director.cfg.verbosity = v
            mo = motion.update(hdr.camera_pose, hdr.tracking_state, hdr.timestamp_ms)
            async with _lock:
                out = await loop.run_in_executor(None, lambda: p.process(
                    rgb, hdr.frame_id, item["recv_ms"], depth, dconf, K, grav, motion=mo))
            out = strip(out)
            out["frame_rotation_k"] = k
            if k:   # map overlay geometry back to the frame the phone sent
                if out.get("path") and out["path"].get("centerline"):
                    out["path"]["centerline"] = [[int(round(c)) for c in unrot_point(x, y, w0, h0, k)]
                                                 for x, y in out["path"]["centerline"]]
                for o in out.get("obstacles") or []:
                    o["bbox"] = unrot_bbox_norm(o["bbox"], k)
            now = int(time.time() * 1000)
            if hdr.capabilities.get("record") and now - last_cap >= CAPTURE_EVERY_MS:
                last_cap = now
                cap_dir.mkdir(parents=True, exist_ok=True)
                stem = cap_dir / f"{hdr.frame_id:06d}"
                stem.with_suffix(".jpg").write_bytes(item["jpeg"])
                meta = {"header": hdr.model_dump(exclude={"jpeg_b64"}), "path": out.get("path"),
                        "stairs": out.get("stairs"), "guidance": out.get("guidance"),
                        "label": hdr.capabilities.get("label"), "frame_rotation_k": k}
                stem.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                out["captured"] = True
            out["server_latency_ms"] = now - item["recv_ms"]
            out["client_timestamp_ms"] = hdr.timestamp_ms
            out["dropped_frames"] = dropped
            out["stale"] = now - item["recv_ms"] > STALE_MS
            if out["stale"] and out.get("guidance"):
                out["guidance"] = None  # never send outdated guidance
            if want_describe:
                want_describe = False
                text = describe(out)
                out["guidance"] = {"event_type": "SCENE_SUMMARY", "text": text, "source": "scene_summary",
                                   "urgency": "MEDIUM", "requires_stop": False, "on_request": True}
                p.director.note_spoken(item["recv_ms"], text)
            await ws.send_text(json.dumps(out, ensure_ascii=False))
            logf.write(json.dumps({k: out.get(k) for k in ("frame_id", "processing_ms", "timings",
                                                       "server_latency_ms", "dropped_frames", "stale",
                                                       "guidance", "active_events", "cue")},
                                  ensure_ascii=False) + "\n")
            logf.flush()

    tasks = [asyncio.create_task(receiver()), asyncio.create_task(worker())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in done:
            if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                log.exception("ws task failed", exc_info=t.exception())
    finally:
        for t in tasks:
            t.cancel()
        logf.close()
