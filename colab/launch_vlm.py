"""
colab/launch_vlm.py

One-command orchestrator for provisioning, setting up, and launching the
Qwen VLM server (colab/vlm_server.py) on Google Colab Pro via google-colab-cli.

Usage:
  python colab/launch_vlm.py          # Starts session, installs packages, runs server & prints tunnel URL
  python colab/launch_vlm.py --status # Checks session status and GPU VRAM
  python colab/launch_vlm.py --stop   # Terminates the session to halt compute unit consumption
"""

import sys
import os
import re
import time
import shutil
import argparse
import tempfile
import subprocess


SESSION_NAME = "vlm-node"
LOCAL_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "vlm_server.py")
REMOTE_SERVER_SCRIPT = "/content/vlm_server.py"
REMOTE_LOG_FILE = "/content/server.log"
REMOTE_ENDPOINT_FILE = "/content/vlm_endpoint.txt"


LOCAL_RUN_SCRIPT = os.path.join(os.path.dirname(__file__), "run_server.sh")
REMOTE_RUN_SCRIPT = "/content/run_server.sh"

# Colab reclaims a runtime once its Jupyter kernel has been idle for roughly 15-40 minutes. The server
# runs as a plain process started over ssh, and neither ssh nor tunnel traffic counts as kernel activity,
# so without this the VM (and the tunnel) vanished mid-session. This cell keeps the kernel busy and
# printing while vlm_server.py is alive, then returns so a dead server does not hold the VM.
# While it runs, any other `colab exec` on this session queues behind it; `colab ssh` is unaffected.
KEEPALIVE_CODE = """
import subprocess, time, datetime
while subprocess.run(["pgrep", "-f", "[v]lm_server.py"], capture_output=True).returncode == 0:
    print("keepalive", datetime.datetime.utcnow().strftime("%H:%M:%S UTC"), flush=True)
    time.sleep(60)
print("vlm_server.py is no longer running; keepalive exiting.", flush=True)
"""
KEEPALIVE_CODE_FILE = os.path.join(tempfile.gettempdir(), "vlm_keepalive.py")
KEEPALIVE_LOG = os.path.join(tempfile.gettempdir(), "vlm_keepalive.log")

# `colab ssh` hands OpenSSH a Windows-path ProxyCommand. Under Git Bash, Git's own ssh comes first on PATH,
# runs that command through bash, and strips its backslashes, so the remote step fails. Prefer Windows OpenSSH.
if sys.platform == "win32":
    _win_ssh = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH")
    if os.path.isfile(os.path.join(_win_ssh, "ssh.exe")):
        os.environ["PATH"] = _win_ssh + os.pathsep + os.environ.get("PATH", "")


def run_cmd(cmd, check=True, capture=True, timeout=30):
    """Executes a command and returns stripped output."""
    if isinstance(cmd, list):
        cmd_str = " ".join(cmd)
    else:
        cmd_str = cmd
    try:
        res = subprocess.run(
            cmd_str,
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(f"Command timed out after {timeout}s: {cmd_str}")
        return ""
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


def start_keepalive():
    """Starts the kernel heartbeat cell through a detached local `colab exec` and confirms it is running.

    The local process may exit later (laptop sleep, network drop); the cell keeps running in the kernel.
    """
    with open(KEEPALIVE_CODE_FILE, "w") as f:
        f.write(KEEPALIVE_CODE)
    colab_exe = shutil.which("colab") or "colab"
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    with open(KEEPALIVE_LOG, "w") as log:
        subprocess.Popen(
            [colab_exe, "exec", "-s", SESSION_NAME, "-f", KEEPALIVE_CODE_FILE, "--timeout", "0"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            start_new_session=(sys.platform != "win32"),
        )
    for _ in range(30):
        time.sleep(2.0)
        with open(KEEPALIVE_LOG, errors="replace") as f:
            text = f.read()
        if "keepalive" in text:
            print(f"  Kernel keep-alive running (local log: {KEEPALIVE_LOG}).")
            return True
    print(f"  [Warning] Keep-alive did not confirm within 60 s; Colab may reclaim the VM after ~20 min idle.\n"
          f"  Local log: {KEEPALIVE_LOG}")
    return False


def launch():
    print("=" * 65)
    print(f"  Colab VLM Foundation Server Manager ({SESSION_NAME})")
    print(f"  Models: Qwen/Qwen3-VL-8B-Instruct + SAM 2.1 (facebook/sam2.1-hiera-large)")
    print("=" * 65)

    # Each `colab` call pays a few seconds of auth/handshake (a bare `colab ssh -- echo` takes ~7 s),
    # so the 30 s default in run_cmd is too short for anything but `colab sessions`.

    # 1. Check or create session
    if not is_session_active():
        print(f"[Step 1/4] Creating new Google Colab session '{SESSION_NAME}' with NVIDIA L4 GPU...")
        run_cmd(f"colab new -s {SESSION_NAME} --gpu L4", timeout=600)
        print(f"[Step 1/4] Session ready.")
    else:
        print(f"[Step 1/4] Session '{SESSION_NAME}' already active.")

    # 2. Upload server script and runner
    print(f"[Step 2/4] Uploading server files to Colab VM...")
    run_cmd(f'colab upload "{LOCAL_SERVER_SCRIPT}" {REMOTE_SERVER_SCRIPT} -s {SESSION_NAME}', timeout=180)
    run_cmd(f'colab upload "{LOCAL_RUN_SCRIPT}" {REMOTE_RUN_SCRIPT} -s {SESSION_NAME}', timeout=180)
    time.sleep(2.0)

    # 3. Launch runner script on remote node. It pip-installs and may fetch cloudflared before
    # spawning the server, which takes minutes, so stream its output instead of capturing it.
    print(f"[Step 3/4] Launching Qwen3-VL + SAM 2 and Cloudflare tunnel on remote node...")
    run_cmd(f"colab ssh -s {SESSION_NAME} -- bash {REMOTE_RUN_SCRIPT}", capture=False, timeout=900)
    start_keepalive()

    # 4. Retrieve tunnel URL
    print(f"[Step 4/4] Waiting for public Cloudflare tunnel endpoint...")
    tunnel_url = None
    # Each poll also reports whether the server process is alive, so a crash ends the wait at once.
    # "[v]lm" keeps pgrep from matching the remote shell running this very command line.
    poll_cmd = (
        f'colab ssh -s {SESSION_NAME} -- "cat {REMOTE_ENDPOINT_FILE} 2>/dev/null; '
        f'pgrep -f [v]lm_server.py > /dev/null && echo __ALIVE__ || echo __DEAD__"'
    )
    server_died = False
    for attempt in range(60):
        time.sleep(4.0)
        out = run_cmd(poll_cmd, check=False, timeout=45)
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", out)
        if match:
            tunnel_url = match.group(0)
            break
        if "__DEAD__" in out:
            server_died = True
            break
        print(f"  [Waiting for weights & tunnel]: attempt {attempt+1}/60...")

    if not tunnel_url:
        reason = "The server process exited." if server_died else "Timed out waiting for the tunnel URL."
        print(f"\n[Error] {reason} Last lines of {REMOTE_LOG_FILE}:\n")
        print(run_cmd(f"colab ssh -s {SESSION_NAME} -- tail -n 40 {REMOTE_LOG_FILE}", check=False, timeout=45)
              or "(could not read the log)")
        return

    print("\n" + "=" * 65)
    print(f"  SUCCESS! Remote Colab VLM Server is LIVE on NVIDIA L4")
    print(f"  Models: Qwen/Qwen3-VL-8B-Instruct + SAM 2.1 (facebook/sam2.1-hiera-large)")
    print(f"  Tunnel URL: {tunnel_url}")
    print("=" * 65)
    print("\nTo run the simulation using this endpoint:")
    print(f"  python src/so101_interactive_planner.py --backend colab --colab_url {tunnel_url} --perception vlm --decision_backend laya --env multi --auto\n")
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
