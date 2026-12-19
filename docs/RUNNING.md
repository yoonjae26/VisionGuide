# Running VisionGuide v2

VisionGuide v2 has two parts: a **GPU server** that runs the models, and a **phone client**
(the iOS app, or the Safari web page at `/`) that streams camera frames to it and speaks the result.

## 1. Install

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Download `stair_v3.pt` from the [v1.0 release](https://github.com/yoonjae26/VisionGuide/releases/tag/v1.0) into `weights/`.
The other models (YOLO11n, SegFormer-B0 ADE20K, Depth Anything V2) download automatically on first run.
Our fine-tuned segmentation model and Korean LLM adapter are not distributed (dataset and model licenses).

## 2. Try it without a phone

```bash
python -m pytest -q tests                                                     # safety rules
python scripts/run_pipeline_offline.py --input <img_dir|video> --out runs/demo   # overlays + JSONL
```

## 3. Start the server

```bash
# plain WebSocket (for the simulator / a desktop client)
python -m uvicorn server.app:app --host 0.0.0.0 --port 8765
python server/sim_client.py --url ws://localhost:8765/ws --input <img_dir>      # fake phone

# HTTPS + WSS (needed by the iPhone)
bash scripts/demo/run_server_https.sh            # PORT=8443 by default
```

Environment variables: `VG_CONFIG` (default `configs/deployment.yaml`), `VG_LOG_DIR`,
`VG_STALE_MS` (drop results older than this, default 1200), `VG_CAPTURE_DIR`
(frames are saved only when the client turns recording on; get consent from everyone filmed first, see `docs/safety.md`).

## 4. Connect the phone

The phone and the server must reach each other, for example on the same Wi-Fi or hotspot.
If the GPU server is not reachable from the phone, forward the port through a laptop that is:

```bash
ssh -N -L 0.0.0.0:8443:127.0.0.1:8443 <user>@<gpu-server>   # run on the laptop
```

Then enter `wss://<laptop-or-server-ip>:8443/ws` in the app (or open `https://<ip>:8443/` in Safari).

## WebSocket protocol (`/ws`)

The client sends a JSON header (`server/schemas.py: FrameHeader`) followed by a binary JPEG
[+ float16 depth (h×w) [+ uint8 confidence]]. Control messages: `pause`, `resume`, `reset`,
`ping`. The server always processes the newest frame (older ones are dropped) and returns
the guidance JSON plus `timings`, `server_latency_ms` and `stale`. Stale results never carry guidance.
