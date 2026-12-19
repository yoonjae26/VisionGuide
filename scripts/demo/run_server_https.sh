#!/usr/bin/env bash
# HTTPS/WSS inference server for the iPhone app and the Safari web demo.
# iOS only connects to wss://, so a self-signed certificate is created once under ./certs
# (accept it once in Safari: open https://<server-ip>:<port>/ on the phone).
set -e
PORT=${PORT:-8443}
HOST=${HOST:-0.0.0.0}
mkdir -p certs
if [ ! -f certs/vg.crt ]; then
  openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=visionguide-demo" \
    -keyout certs/vg.key -out certs/vg.crt
fi
exec python -m uvicorn server.app:app --host "$HOST" --port "$PORT" \
  --ssl-keyfile certs/vg.key --ssl-certfile certs/vg.crt --ws-max-size 8388608
