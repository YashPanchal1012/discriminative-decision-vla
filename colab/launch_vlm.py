"""
colab/launch_vlm.py

One-command orchestrator for provisioning, setting up, and launching the
Qwen VLM server (colab/vlm_server.py) on Google Colab Pro via google-colab-cli.

Usage:
  python colab/launch_vlm.py          # Starts session, installs packages, runs server & prints tunnel URL
  python colab/launch_vlm.py --gpu A100  # Same on an A100 (faster VLM for long data collection)
  python colab/launch_vlm.py --model nvidia/Cosmos-Reason2-8B   # Another VLM (restarts the server in place
                                                                # when the session is already up)
  python colab/launch_vlm.py --keepalive # Re-attach the keep-alive loop if its terminal was closed
  python colab/launch_vlm.py --status # Checks session status and GPU VRAM
  python colab/launch_vlm.py --stop   # Terminates the session to halt compute unit consumption

Gated models (nvidia/Cosmos-Reason2-*) need HF_TOKEN, read from the environment or the repo's .env.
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
REMOTE_ENV_FILE = "/content/vlm_env.sh"   # sourced by run_server.sh: VLM_MODEL_ID and HF_TOKEN
REPO_ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
# Candidates for the backbone comparison (src/evaluation/replay_vlm.py); any HF id also works
KNOWN_MODELS = [
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "nvidia/Cosmos-Reason2-8B",
    "allenai/Molmo2-4B",
]

# Colab reclaims a runtime once its Jupyter kernel has been idle for roughly 15-40 minutes. The server
# runs as a plain process started over ssh, and neither ssh nor tunnel traffic counts as kernel activity.
# Each heartbeat below is a short cell run through `colab exec`, which does count. They come from a loop in
# the launcher's own terminal rather than from one long detached cell: on 2026-11-25 that detached
# `colab exec` stopped after its first beat with nothing on screen, and the VM was reclaimed 22 minutes
# later in the middle of a benchmark run (log.md Ch. 55).
HEARTBEAT_CODE = """
import subprocess, datetime
alive = subprocess.run(["pgrep", "-f", "[v]lm_server.py"], capture_output=True).returncode == 0
print("heartbeat", datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC"),
      "__ALIVE__" if alive else "__DEAD__", flush=True)
"""
HEARTBEAT_CODE_FILE = os.path.join(tempfile.gettempdir(), "vlm_heartbeat.py")
HEARTBEAT_INTERVAL_S = 240   # well inside the ~15 min idle limit, so one or two failed beats are harmless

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


def heartbeat() -> str:
    """Runs one short cell on the kernel. Returns "alive", "dead" (VM up, server not running) or "failed"."""
    with open(HEARTBEAT_CODE_FILE, "w") as f:
        f.write(HEARTBEAT_CODE)
    colab_exe = shutil.which("colab") or "colab"
    try:
        res = subprocess.run(
            [colab_exe, "exec", "-s", SESSION_NAME, "-f", HEARTBEAT_CODE_FILE, "--timeout", "90"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=150,
        )
        out = (res.stdout or "") + (res.stderr or "")
    except subprocess.TimeoutExpired:
        return "failed"
    if "__ALIVE__" in out:
        return "alive"
    if "__DEAD__" in out:
        return "dead"
    return "failed"


def keepalive_loop():
    """Keeps the Colab kernel busy until the server dies, the session ends, or Ctrl+C."""
    print("\n" + "-" * 65)
    print("  Keep-alive running: KEEP THIS TERMINAL OPEN (and the laptop awake) while you use the server.")
    print("  Run the planner or the replay in a second terminal. Ctrl+C stops the keep-alive only;")
    print("  the session keeps running until `python colab/launch_vlm.py --stop`.")
    print("-" * 65)
    failures = 0
    try:
        while True:
            state = heartbeat()
            stamp = time.strftime("%H:%M:%S")
            if state == "alive":
                failures = 0
                print(f"[keep-alive {stamp}] VM and server alive")
            elif state == "dead":
                print(f"[keep-alive {stamp}] The VM is up but vlm_server.py is not running. Last lines of "
                      f"{REMOTE_LOG_FILE}:\n")
                print(run_cmd(f"colab ssh -s {SESSION_NAME} -- tail -n 30 {REMOTE_LOG_FILE}", check=False, timeout=60)
                      or "(could not read the log)")
                print("\nRelaunch with the same command to restart the server. Stop the session if you are done.")
                return
            else:
                failures += 1
                if not is_session_active():
                    print(f"[keep-alive {stamp}] Session '{SESSION_NAME}' no longer exists (Colab reclaimed it "
                          f"or it was stopped). Relaunch to get a new one.")
                    return
                print(f"[keep-alive {stamp}] Heartbeat failed ({failures} in a row); session still listed, retrying.")
            time.sleep(HEARTBEAT_INTERVAL_S if state == "alive" else 30)
    except KeyboardInterrupt:
        print("\n[keep-alive] Stopped. Colab may reclaim the VM after ~20 idle minutes. Resume with "
              "`python colab/launch_vlm.py --keepalive`, or end it with --stop.")


def read_hf_token() -> str:
    """HF_TOKEN from the environment, else from the repo's .env (gitignored). '' when absent."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token or not os.path.exists(REPO_ENV_FILE):
        return token
    with open(REPO_ENV_FILE, encoding="utf-8") as f:
        for line in f:
            key, _, value = line.strip().partition("=")
            if key.strip() == "HF_TOKEN":
                return value.strip().strip("'\"")
    return ""


def upload_env(model: str):
    """Writes VLM_MODEL_ID (and HF_TOKEN when set) to the VM through a local temp file that is deleted
    right after upload, so the token never appears on a command line or in the repo."""
    token = read_hf_token()
    if not token and "cosmos" in model.lower():
        print("  [Warning] No HF_TOKEN found (environment or .env); the gated Cosmos download will fail.")
    fd, path = tempfile.mkstemp(suffix=".sh")
    try:
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(f"export VLM_MODEL_ID='{model}'\n")
            if token:
                f.write(f"export HF_TOKEN='{token}'\n")
        run_cmd(f'colab upload "{path}" {REMOTE_ENV_FILE} -s {SESSION_NAME}', timeout=180)
    finally:
        os.remove(path)
    run_cmd(f"colab ssh -s {SESSION_NAME} -- chmod 600 {REMOTE_ENV_FILE}", check=False, timeout=60)


def launch(gpu: str = "L4", high_mem: bool = False, model: str = DEFAULT_MODEL, keepalive: bool = True):
    print("=" * 65)
    print(f"  Colab VLM Foundation Server Manager ({SESSION_NAME})")
    print(f"  Models: {model} + SAM 2.1 (facebook/sam2.1-hiera-large)")
    print("=" * 65)

    # Each `colab` call pays a few seconds of auth/handshake (a bare `colab ssh -- echo` takes ~7 s),
    # so the 30 s default in run_cmd is too short for anything but `colab sessions`.

    # 1. Check or create session
    if not is_session_active():
        print(f"[Step 1/4] Creating new Google Colab session '{SESSION_NAME}' with NVIDIA {gpu} GPU"
              + (" (high RAM)" if high_mem else "") + "...")
        run_cmd(f"colab new -s {SESSION_NAME} --gpu {gpu}" + (" --high-mem" if high_mem else ""), timeout=600)
        print(f"[Step 1/4] Session ready.")
    else:
        print(f"[Step 1/4] Session '{SESSION_NAME}' already active (it keeps the GPU it was created with; "
              f"stop it first to switch to {gpu}).")

    # 2. Upload server script and runner
    print(f"[Step 2/4] Uploading server files to Colab VM...")
    run_cmd(f'colab upload "{LOCAL_SERVER_SCRIPT}" {REMOTE_SERVER_SCRIPT} -s {SESSION_NAME}', timeout=180)
    run_cmd(f'colab upload "{LOCAL_RUN_SCRIPT}" {REMOTE_RUN_SCRIPT} -s {SESSION_NAME}', timeout=180)
    upload_env(model)
    time.sleep(2.0)

    # 3. Launch runner script on remote node. It pip-installs and may fetch cloudflared before
    # spawning the server, which takes minutes, so stream its output instead of capturing it.
    print(f"[Step 3/4] Launching {model} + SAM 2 and Cloudflare tunnel on remote node...")
    run_cmd(f"colab ssh -s {SESSION_NAME} -- bash {REMOTE_RUN_SCRIPT}", capture=False, timeout=900)
    heartbeat()
    last_beat = time.time()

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
    # A model not yet on this VM downloads 10 to 20 GB before the tunnel opens, so allow ~20 minutes
    for attempt in range(120):
        time.sleep(4.0)
        out = run_cmd(poll_cmd, check=False, timeout=45)
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", out)
        if match:
            tunnel_url = match.group(0)
            break
        if "__DEAD__" in out:
            server_died = True
            break
        print(f"  [Waiting for weights & tunnel]: attempt {attempt+1}/120...")
        if time.time() - last_beat > HEARTBEAT_INTERVAL_S:   # a long download must not leave the kernel idle
            heartbeat()
            last_beat = time.time()

    if not tunnel_url:
        reason = "The server process exited." if server_died else "Timed out waiting for the tunnel URL."
        print(f"\n[Error] {reason} Last lines of {REMOTE_LOG_FILE}:\n")
        print(run_cmd(f"colab ssh -s {SESSION_NAME} -- tail -n 40 {REMOTE_LOG_FILE}", check=False, timeout=45)
              or "(could not read the log)")
        return

    print("\n" + "=" * 65)
    print(f"  SUCCESS! Remote Colab VLM Server is LIVE (requested GPU: {gpu})")
    print(f"  Models: {model} + SAM 2.1 (facebook/sam2.1-hiera-large)")
    print(f"  Tunnel URL: {tunnel_url}")
    print("=" * 65)
    print("\nTo run the simulation using this endpoint:")
    print(f"  python src/so101_interactive_planner.py --backend colab --colab_url {tunnel_url} --perception vlm --decision_backend laya --env multi --auto\n")
    print("Headless Laya training-data collection (see README, 'Collecting Laya Training Data'):")
    print(f"  python src/so101_interactive_planner.py --backend colab --colab_url {tunnel_url} --perception vlm "
          "--decision_backend none --headless --auto --episodes 500 --random_instructions --seed 1000 "
          "--max_cycles 25 --perturb 1.0 --perturb_max 12 --perturb_per_step 2 --snapshots jpg --tags train\n")
    print("Replay saved frames through this model for the backbone comparison:")
    print(f"  python src/evaluation/replay_vlm.py run --colab_url {tunnel_url} --tag <benchmark tag>\n")
    print("To stop the session and preserve compute units:")
    print("  python colab/launch_vlm.py --stop\n")
    if keepalive:
        keepalive_loop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Google Colab VLM Server Manager")
    parser.add_argument("--stop", action="store_true", help="Stop session to save compute units")
    parser.add_argument("--status", action="store_true", help="Check session and GPU status")
    parser.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "A100", "H100"],
                        help="GPU for a new session (default L4; A100 for long data collection)")
    parser.add_argument("--high-mem", action="store_true", help="Request a high-RAM machine shape (Colab Pro)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"HF model id to serve (default {DEFAULT_MODEL}). Compared so far: "
                             + ", ".join(KNOWN_MODELS))
    parser.add_argument("--keepalive", action="store_true",
                        help="Only run the keep-alive loop for the existing session (after closing its terminal)")
    parser.add_argument("--no-keepalive", action="store_true",
                        help="Return after launch instead of keeping the VM alive from this terminal")
    args = parser.parse_args()

    if args.stop:
        stop_session()
    elif args.status:
        get_status()
    elif args.keepalive:
        if is_session_active():
            keepalive_loop()
        else:
            print(f"[Colab Manager] No active session named '{SESSION_NAME}'.")
    else:
        launch(args.gpu, args.high_mem, args.model, keepalive=not args.no_keepalive)
