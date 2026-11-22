"""
colab/launch_vlm.py

One-command orchestrator for provisioning, setting up, and launching the
Qwen2.5-VL-7B-Instruct server on Google Colab Pro via google-colab-cli.

Usage:
  python colab/launch_vlm.py          # Starts session, installs packages, runs server & prints tunnel URL
  python colab/launch_vlm.py --status # Checks session status and GPU VRAM
  python colab/launch_vlm.py --stop   # Terminates the session to halt compute unit consumption
"""

import sys
import os
import re
import time
import argparse
import subprocess


SESSION_NAME = "vlm-node"
LOCAL_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "vlm_server.py")
REMOTE_SERVER_SCRIPT = "/content/vlm_server.py"
REMOTE_LOG_FILE = "/content/server.log"
REMOTE_ENDPOINT_FILE = "/content/vlm_endpoint.txt"


def run_cmd(cmd, check=True, capture=True):
    """Executes a command and returns stripped output."""
    if isinstance(cmd, list):
        cmd_str = " ".join(cmd)
    else:
        cmd_str = cmd
    res = subprocess.run(
        cmd_str,
        shell=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )
    if check and res.returncode != 0:
        err = res.stderr.strip() if res.stderr else f"Exit code {res.returncode}"
        raise RuntimeError(f"Command failed: {cmd_str}\nError: {err}")
    return res.stdout.strip() if capture and res.stdout else ""


def is_session_active():
    out = run_cmd("colab sessions", check=False)
    return SESSION_NAME in out


def stop_session():
    print(f"[Colab Manager] Stopping session '{SESSION_NAME}'...")
    run_cmd(f"colab stop -s {SESSION_NAME}", check=False)
    print(f"[Colab Manager] Session stopped. Compute unit consumption halted.")


def get_status():
    if not is_session_active():
        print(f"[Colab Manager] No active session named '{SESSION_NAME}'.")
        return
    print(f"[Colab Manager] Session '{SESSION_NAME}' is active. Querying GPU...")
    out = run_cmd(f"colab ssh -s {SESSION_NAME} -- nvidia-smi", check=False)
    print(out)


def launch():
    print("=" * 65)
    print(f"  Colab VLM Foundation Server Manager ({SESSION_NAME})")
    print("=" * 65)

    # 1. Check or create session
    if not is_session_active():
        print(f"[Step 1/5] Creating new Google Colab session '{SESSION_NAME}' with NVIDIA L4 GPU...")
        run_cmd(f"colab new -s {SESSION_NAME} --gpu L4")
        print(f"[Step 1/5] Session ready.")
    else:
        print(f"[Step 1/5] Session '{SESSION_NAME}' already active.")

    # 2. Check if server process is already running
    check_proc = run_cmd(f"colab ssh -s {SESSION_NAME} -- \"ps aux | grep vlm_server | grep -v grep\"", check=False)
    if "vlm_server.py" in check_proc:
        print(f"[Step 2/5] Server process already running on remote node!")
    else:
        print(f"[Step 2/5] Installing remote dependencies on Colab L4 instance...")
        install_cmd = (
            f"colab ssh -s {SESSION_NAME} -- "
            "\"pip install -q fastapi uvicorn qwen-vl-utils 'transformers>=4.48.0' accelerate pydantic python-multipart && "
            "which cloudflared || (curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o /tmp/cf.deb && dpkg -i /tmp/cf.deb)\""
        )
        run_cmd(install_cmd)
        print(f"[Step 2/5] Remote dependencies and cloudflared verified.")

        # 3. Upload server file
        print(f"[Step 3/5] Uploading {LOCAL_SERVER_SCRIPT} to Colab VM...")
        run_cmd(f"colab upload {LOCAL_SERVER_SCRIPT} {REMOTE_SERVER_SCRIPT} -s {SESSION_NAME}")

        # 4. Launch server with tunnel
        print(f"[Step 4/5] Launching VLM server and Cloudflare tunnel in background...")
        launch_cmd = f"colab ssh -s {SESSION_NAME} -- \"nohup python3 {REMOTE_SERVER_SCRIPT} --tunnel > {REMOTE_LOG_FILE} 2>&1 &\""
        run_cmd(launch_cmd)

    # 5. Retrieve tunnel URL
    print(f"[Step 5/5] Waiting for public Cloudflare tunnel endpoint...")
    tunnel_url = None
    for attempt in range(40):
        time.sleep(3.0)
        out = run_cmd(f"colab ssh -s {SESSION_NAME} -- \"cat {REMOTE_ENDPOINT_FILE} 2>/dev/null\"", check=False)
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", out)
        if match:
            tunnel_url = match.group(0)
            break
        # Print progress from log if available
        log_snippet = run_cmd(f"colab ssh -s {SESSION_NAME} -- \"tail -n 3 {REMOTE_LOG_FILE} 2>/dev/null\"", check=False)
        if log_snippet:
            print(f"  [Startup progress]: {log_snippet.strip()[:100]}...")

    if not tunnel_url:
        print(f"\n[Warning] Could not automatically retrieve tunnel URL. Check logs via:\n  colab ssh -s {SESSION_NAME} -- tail -n 30 {REMOTE_LOG_FILE}")
        return

    print("\n" + "=" * 65)
    print(f"  SUCCESS! Remote Colab VLM Server is LIVE on NVIDIA L4")
    print(f"  Tunnel URL: {tunnel_url}")
    print("=" * 65)
    print("\nTo run the simulation using this endpoint:")
    print(f"  python src/test_so101_interactive_planner.py --backend colab --colab_url {tunnel_url} --perception vlm --decision_backend laya --env multi --auto\n")
    print("To stop the session and preserve compute units:")
    print("  python colab/launch_vlm.py --stop\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Google Colab VLM Server Manager")
    parser.add_argument("--stop", action="store_true", help="Stop session to save compute units")
    parser.add_argument("--status", action="store_true", help="Check session and GPU status")
    args = parser.parse_args()

    if args.stop:
        stop_session()
    elif args.status:
        get_status()
    else:
        launch()
