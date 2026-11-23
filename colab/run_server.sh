#!/bin/bash
set -e

# Stop any older process and clear stale endpoint
pkill -f vlm_server.py || true
rm -f /content/vlm_endpoint.txt

# Ensure cloudflared is present
which cloudflared || (curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o /tmp/cf.deb && dpkg -i /tmp/cf.deb)

# Ensure dependencies are current
pip install -q -U fastapi uvicorn qwen-vl-utils transformers accelerate pydantic python-multipart

# Launch VLM server in background
nohup python3 /content/vlm_server.py --tunnel > /content/server.log 2>&1 &

echo "VLM Server process spawned successfully."
