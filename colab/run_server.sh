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

# Ensure dependencies are current. Colab's preinstalled packages (google-adk, opentelemetry) often
# trigger resolver conflict messages that do not affect the server, so do not abort on them.
# Molmo 2's remote code is pinned to transformers 4.57.1 (model card), which also has SAM 2 and Qwen3-VL.
case "${VLM_MODEL_ID,,}" in
    *molmo*)
        pip install -q fastapi uvicorn transformers==4.57.1 accelerate pydantic python-multipart einops molmo_utils \
            || echo "[run_server] pip reported a problem; continuing."
        ;;
    *)
        pip install -q -U fastapi uvicorn qwen-vl-utils transformers accelerate pydantic python-multipart \
            || echo "[run_server] pip reported a problem; continuing."
        ;;
esac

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
