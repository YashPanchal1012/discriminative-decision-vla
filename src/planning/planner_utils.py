"""
src/planning/planner_utils.py

Helper utilities for interactive VLA planning:
  - Canonical natural language task instruction formatting
  - Dual-camera visual snapshot stitching and saving (Side + Top views)
  - Workspace environment variable resolution
"""

import os
from typing import Optional
from PIL import Image


def load_environment_variables(repo_root: Optional[str] = None):
    """Loads variables from the workspace .env file with explicit path resolution and manual parsing fallback."""
    if repo_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_file = os.path.join(repo_root, ".env")

    # 1. Try python-dotenv
    try:
        from dotenv import load_dotenv
        if os.path.exists(env_file):
            load_dotenv(dotenv_path=env_file, override=True)
    except ImportError:
        pass

    # 2. Manual fallback parser to guarantee .env is loaded regardless of package installation
    if os.path.exists(env_file):
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'").strip('"')
                        if k and (k not in os.environ or not os.environ[k]):
                            os.environ[k] = v
        except Exception:
            pass


def format_instruction(target_desc: str) -> str:
    """Formats natural language manipulation commands for the detected target object."""
    t = target_desc.lower()
    if "pen" in t or "yellow" in t:
        return "Pick up the yellow pen and lift it up"
    elif "can" in t or "soda" in t or "coke" in t:
        return "Pick up the soda can and lift it up"
    elif "green" in t:
        return "Pick up the green cube and lift it up"
    elif "blue" in t:
        return "Pick up the blue cube and lift it up"
    else:
        return "Pick up the red cube and lift it up"


def save_dual_camera_snapshot(
    img_side: Image.Image,
    img_top: Image.Image,
    query_id: int,
    plans_dir: Optional[str] = None,
    kind: str = "plan",
    fmt: str = "png",
) -> str:
    """
    Stitches sideview and birdview camera frames into a 1024x512 canvas
    and writes it to disk for inspection and logging.
    `kind` labels the query ("plan", "decision" or "probe") in the filename.
    `fmt` is "png" (lossless, ~500 KB) or "jpg" (quality 85, much smaller for long runs).
    Returns the absolute path to the saved file.
    """
    if plans_dir is None:
        plans_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "data", "interactive_plans")
        )
    os.makedirs(plans_dir, exist_ok=True)

    canvas = Image.new("RGB", (1024, 512))
    canvas.paste(img_side, (0, 0))
    canvas.paste(img_top, (512, 0))
    ext = "jpg" if fmt == "jpg" else "png"
    dual_path = os.path.join(plans_dir, f"{query_id:03d}_{kind}_dual.{ext}")
    if ext == "jpg":
        canvas.save(dual_path, quality=85)
    else:
        canvas.save(dual_path)
    return dual_path
