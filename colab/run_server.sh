#!/bin/bash
set -e

# Stop any older process and clear stale endpoint
pkill -f vlm_server.py || true
rm -f /content/vlm_endpoint.txt /content/server.log

# Model choice and HF token, written by launch_vlm.py (VLM_MODEL_ID, HF_TOKEN). Never printed.
if [ -f /content/vlm_env.sh ]; then
    source /content/vlm_env.sh
fi
VLM_MODEL_ID="${VLM_MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
export VLM_MODEL_ID
echo "[run_server] Model: $VLM_MODEL_ID"

# Ensure cloudflared is present
which cloudflared || (curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o /tmp/cf.deb && dpkg -i /tmp/cf.deb)

# Ensure dependencies are current (Qwen3.5 needs a recent transformers). Colab's preinstalled packages
# (google-adk, opentelemetry) often trigger resolver conflict messages that do not affect the server.
pip install -q -U fastapi uvicorn qwen-vl-utils transformers accelerate pydantic python-multipart \
    || echo "[run_server] pip reported a problem; continuing."

# Fast kernels for Qwen3.5's linear-attention layers; other models do not use them. Without them Qwen3.5 still
# works, much more slowly. launch_vlm.py --no-fast-kernels sets VLM_FAST_KERNELS=0 when they misbehave.
if [ "${VLM_FAST_KERNELS:-1}" != "0" ] && [[ "$VLM_MODEL_ID" == *Qwen3.5* ]]; then
    pip install -q flash-linear-attention \
        || echo "[run_server] flash-linear-attention did not install; the server uses the PyTorch path."
fi

# Unbuffered output, so server.log is current when launch_vlm.py prints its tail after a failure
export PYTHONUNBUFFERED=1

# Launch VLM server in its own session, fully detached from ssh (stdin included),
# so the ssh call returns as soon as this script exits.
setsid -f nohup python3 /content/vlm_server.py --tunnel > /content/server.log 2>&1 < /dev/null

# Fail loudly if the server died on startup instead of leaving the launcher to poll for nothing.
sleep 5
if ! pgrep -f "python3 /content/vlm_server.py" > /dev/null; then
    echo "[run_server] vlm_server.py exited right after starting. server.log:"
    cat /content/server.log 2>/dev/null || echo "(no server.log)"
    exit 1
fi

echo "VLM Server process spawned successfully."
