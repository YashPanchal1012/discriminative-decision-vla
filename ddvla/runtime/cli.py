"""
Command line for a live session:  python -m ddvla.run --help

  python -m ddvla.run --auto                                   # step mode: VLM every cycle, Laya picks the step
  python -m ddvla.run --auto --decider rules                   # step mode, rule fallback only
  python -m ddvla.run --auto --mode direction                  # setup C: VLM once, Laya picks each move
  python -m ddvla.run --auto --mode direction --decider rules  # setup D: VLM once, the rule picks each move
  python -m ddvla.run --auto --mode direction --decider vlm    # setup B: the VLM picks every move
  python -m ddvla.run --vlm mock --auto --episodes 3 --seed 0 --headless   # offline, no GPU needed
"""
import argparse
import os
import sys

from ..paths import DATA_DIR, REPO_ROOT, RESULTS_DIR


def load_env_file(path: str):
    """Reads KEY=value lines from .env into os.environ. Variables already set in the shell win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                key, value = key.strip(), value.strip().strip("'").strip('"')
                if key and not os.environ.get(key):
                    os.environ[key] = value


def build_parser() -> argparse.ArgumentParser:
    from ..evaluation.probes import FAULTS

    p = argparse.ArgumentParser(description="Live SO-101 session: VLM plans and perceives, Laya decides, the arm executes.")

    g = p.add_argument_group("models")
    g.add_argument("--mode", choices=["step", "direction"], default="step",
                   help="step: the VLM perceives every cycle and the decider picks a plan step (setup A); "
                        "direction: the VLM plans and grounds once and the decider picks one small move at a "
                        "time (setups B, C and D, decision/direction.py)")
    g.add_argument("--vlm", choices=["remote", "mock", "none"], default="remote",
                   help="remote: the server in colab/ (default); mock: offline stand-in for testing; "
                        "none: teleoperation only")
    g.add_argument("--vlm_url", default=os.environ.get("VLM_URL") or os.environ.get("COLAB_VLM_URL"),
                   help="VLM server URL printed by colab/launch_vlm.py (default: VLM_URL from .env)")
    g.add_argument("--decider", choices=["laya", "rules", "vlm"], default="laya",
                   help="laya: Laya chooses (step mode falls back to the rule when Laya is unsure); "
                        "rules: the rule decides every cycle; vlm: direction mode only, the VLM picks every move "
                        "from both views and the record Laya reads (setup B)")
    g.add_argument("--laya_checkpoint", default=None,
                   help="Fine-tuned Laya checkpoint: a local directory or a Hugging Face repo id, e.g. "
                        "yashpanchal1012/so101-laya-moves for setup C (default: the published zero-shot model)")
    g.add_argument("--perception", choices=["hsv", "vlm", "hybrid"], default=None,
                   help="Object grounding: hsv color masks (cubes only), vlm boxes + SAM 2 masks, or hybrid "
                        "(default: vlm with a remote VLM, hsv otherwise)")

    g = p.add_argument_group("task")
    g.add_argument("--instruction", action="append", default=None,
                   help="Task instruction; repeat the flag to cycle through several across episodes")
    g.add_argument("--target", choices=["red", "green", "blue", "yellow", "pen", "can", "soda"], default="red",
                   help="Object for the default pick-and-lift instruction when --instruction is not given")
    g.add_argument("--random_instructions", action="store_true",
                   help="A new random pick or pick-and-place task every episode, the same sequence per --seed")
    g.add_argument("--place_fraction", type=float, default=0.6,
                   help="Share of pick-and-place tasks among random instructions")
    g.add_argument("--auto", action="store_true", help="Run each verified step automatically")

    g = p.add_argument_group("episodes and logging")
    g.add_argument("--episodes", type=int, default=0,
                   help="Run this many episodes unattended, resetting the scene after each, then exit "
                        "(needs --auto; 0 = interactive session)")
    g.add_argument("--max_cycles", type=int, default=0,
                   help="End an episode as a timeout after this many decision cycles (0 = no limit)")
    g.add_argument("--seed", type=int, default=None,
                   help="Placement seed: the k-th scene of a session is the same in every run")
    g.add_argument("--headless", action="store_true",
                   help="No viewer window and no keyboard; cameras still render offscreen (needs --auto --episodes)")
    g.add_argument("--no_keyboard", action="store_true",
                   help="Do not listen to the keyboard (the listener hears keys typed in every window)")
    g.add_argument("--run_name", default=None, help="Label appended to the run folder name")
    g.add_argument("--tags", default="", help="Comma-separated labels for grouping results, e.g. 'eval,step-mode'")
    g.add_argument("--notes", default="", help="Free-text note stored with the run")
    g.add_argument("--snapshots", choices=["png", "jpg", "none"], default="png",
                   help="Camera snapshot per query: png (~500 KB), jpg (~70 KB) or none")
    g.add_argument("--no_log", action="store_true", help="Do not copy terminal output to session.txt")
    g.add_argument("--max_errors", type=int, default=10,
                   help="Unattended runs retry failed VLM queries with a growing pause; stop after this many in a row")
    g.add_argument("--data_dir", default=DATA_DIR, help="Where snapshots and session.txt go (default: data/)")
    g.add_argument("--results_dir", default=RESULTS_DIR, help="Where run.json and events.jsonl go (default: results/)")

    g = p.add_argument_group("probes for eval and training data (evaluation/probes.py)")
    g.add_argument("--perturb", type=float, default=0.0,
                   help="Chance per decision cycle to inject one fault, log that decision, and restore the scene")
    g.add_argument("--perturb_max", type=int, default=3, help="Max probes per episode")
    g.add_argument("--perturb_per_step", type=int, default=1, help="Max probes per plan step per episode")
    g.add_argument("--perturb_faults", default="",
                   help=f"Comma-separated subset of faults (default all: {', '.join(FAULTS)})")
    g.add_argument("--explore", type=float, default=0.0,
                   help="Direction mode: chance per decision to execute a random other move instead, which "
                        "visits off-nominal states for Laya training data (the logged label is unchanged)")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    load_env_file(os.path.join(REPO_ROOT, ".env"))
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.episodes and not args.auto:
        parser.error("--episodes needs --auto")
    if args.headless:
        if not (args.auto and args.episodes):
            parser.error("--headless needs --auto and --episodes (there is no window or keyboard to drive it)")
        args.no_keyboard = True
    if args.vlm == "remote" and not args.vlm_url:
        parser.error("no VLM server URL: pass --vlm_url, set VLM_URL in .env, or use --vlm mock to test offline")

    if args.decider == "vlm" and args.mode != "direction":
        parser.error("--decider vlm is setup B and needs --mode direction; in step mode the VLM already looks "
                     "before every step")
    if args.decider == "vlm" and args.vlm == "none":
        parser.error("--decider vlm needs a VLM: use --vlm remote, or --vlm mock to test offline")
    if args.mode == "direction" and args.perturb > 0:
        parser.error("--perturb probes are for step mode; direction mode uses --explore")
    if args.mode == "step" and args.explore > 0:
        parser.error("--explore is for direction mode")

    from ..evaluation.probes import FAULTS
    unknown = [f.strip() for f in args.perturb_faults.split(",") if f.strip() and f.strip() not in FAULTS]
    if unknown:
        parser.error(f"unknown fault(s) {unknown}; choose from {list(FAULTS)}")

    if args.perception is None:
        args.perception = "vlm" if args.vlm == "remote" else "hsv"
    elif args.perception == "vlm" and args.vlm != "remote":
        print("[Args] VLM grounding needs a remote VLM; using HSV grounding (cubes only).")
        args.perception = "hsv"
    return args


def main(argv=None):
    args = parse_args(argv)
    # Redirected output on Windows is cp1252, so unusual characters must not crash an unattended run
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    # Heavy imports after argument parsing, so --help stays fast
    if args.mode == "direction":
        from .direction_session import DirectionSession as SessionClass
    else:
        from .session import Session as SessionClass
    SessionClass(args).run()


if __name__ == "__main__":
    main()
