"""Terminal output for a session: the session log file, camera snapshots, and the printed banners."""
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


class TeeLogger:
    """Copies everything printed to stdout/stderr into a session log file as well."""

    def __init__(self, filepath: str):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")
        self.log_file.write(f"===== Session started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        self.log_file.write(f"Command: python {' '.join(sys.argv)}\n\n")
        print(f"[Logger] Exporting session terminal logs to: {os.path.abspath(filepath)}")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    # Libraries (tqdm, transformers, input()) query these on sys.stdout / sys.stderr
    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def close(self):
        try:
            self.log_file.close()
        except Exception:
            pass


def redact_argv(argv: List[str], secret_flags: Tuple[str, ...]) -> List[str]:
    """Copy of argv with the values of `secret_flags` hidden (handles '--flag value' and '--flag=value')."""
    out, hide_next = [], False
    for a in argv:
        if hide_next:
            out.append("<redacted>")
            hide_next = False
        elif a in secret_flags:
            out.append(a)
            hide_next = True
        elif a.split("=", 1)[0] in secret_flags and "=" in a:
            out.append(a.split("=", 1)[0] + "=<redacted>")
        else:
            out.append(a)
    return out


def save_dual_snapshot(img_side: Image.Image, img_top: Image.Image, query_id: int, out_dir: str,
                       kind: str = "decision", fmt: str = "png") -> str:
    """
    Stitches the side and top views into one 1024x512 image, NNN_<kind>_dual.<fmt>, and returns its path.
    kind: "plan", "decision" or "probe". fmt: "png" (lossless, about 500 KB) or "jpg" (quality 85).
    """
    os.makedirs(out_dir, exist_ok=True)
    canvas = Image.new("RGB", (1024, 512))
    canvas.paste(img_side, (0, 0))
    canvas.paste(img_top, (512, 0))
    ext = "jpg" if fmt == "jpg" else "png"
    path = os.path.join(out_dir, f"{query_id:03d}_{kind}_dual.{ext}")
    if ext == "jpg":
        canvas.save(path, quality=85)
    else:
        canvas.save(path)
    return path


def print_session_banner():
    print("\n" + "=" * 70)
    print("  INTERACTIVE SESSION READY")
    print("=" * 70)
    print("Numpad keys work while the 3D window has focus:")
    print("  Joint 1 shoulder pan:  Numpad 4 / 6        Joint 2 shoulder lift: Numpad 8 / 2")
    print("  Joint 3 elbow flex:    Numpad 7 / 1        Joint 4 wrist flex:    Numpad 9 / 3")
    print("  Joint 5 wrist roll:    Numpad - / *        Gripper toggle:        Numpad 0")
    print("  Plan or decide:        Numpad 5 or P       Run the proposed step: Numpad +, X or Enter")
    print("  Type an instruction:   T                   Reset the scene:       Numpad . or Q")
    print("Target keys set a pick-and-lift instruction: 1 red, 2 green, 3 blue, 4 pen, 5 can")
    print("With the terminal focused: arrows, A/D, W/S, E/R move the joints; Space or G toggles the gripper.")
    print("Mouse in the 3D window: left-drag rotates, right-drag pans, scroll zooms;")
    print("double-click an object, then Ctrl+drag to push it.")
    print("=" * 70 + "\n")


def print_task_plan(plan, reasoning: str = ""):
    print("\n" + "=" * 70)
    print(f"  TASK PLAN: {plan.summary()}")
    print("=" * 70)
    if reasoning:
        print(f"  VLM reasoning: {reasoning}")
    for i, st in enumerate(plan.steps):
        extra = f"  -> place at ({st.place_xy[0]:+.3f}, {st.place_xy[1]:+.3f})" if st.place_xy else ""
        print(f"    {i:2d}. {st.key}{extra}")
    for w in plan.warnings:
        print(f"  [Plan Warning] {w}")
    print("=" * 70 + "\n")


def print_decision_banner(perception: Dict[str, Any], laya_result: Optional[Dict[str, Any]], elapsed: float,
                          query_id: int):
    """The VLM perception and Laya's probabilities for one decision cycle."""
    print("\n" + "=" * 70)
    print(f"  QUERY #{query_id}: VLM PERCEPTION -> LAYA DECISION (Latency: {elapsed:.2f}s)")
    print("=" * 70)
    reasoning = perception.get("reasoning", {})
    if isinstance(reasoning, dict):
        print("  [VLM Camera Observations]:")
        for k, v in reasoning.items():
            print(f"    - {k.replace('_', ' ').title()}: {v}")
    else:
        print(f"  Observations: {reasoning}")

    print("  [VLM Visual State]:")
    for k, v in (perception.get("visual_state") or {}).items():
        print(f"    - {k}: {v}")

    if isinstance(laya_result, dict) and not laya_result.get("success"):
        print(f"\n  [Laya] Decision failed: {laya_result.get('error')}")
    elif isinstance(laya_result, dict):
        print("\n  [Laya]")
        print(f"  Latency: {laya_result.get('latency_ms', 0):.1f} ms")
        print(f"  Choice: >>> {laya_result.get('choice')} <<< (confidence {laya_result.get('confidence', 0):.2%})")
        for option, p in laya_result.get("probabilities", {}).items():
            bar = "#" * int(p * 25)
            marker = "  <- chosen" if option == laya_result.get("choice") else ""
            print(f"    {option:<20} {p:>6.2%} | {bar}{marker}")
    print("=" * 70 + "\n")
