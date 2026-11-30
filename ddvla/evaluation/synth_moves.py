"""
Synthetic training rows for direction-mode Laya: random MoveStates labelled by rule() and written as the exact
text Laya reads in a live run (decision/direction.py). No simulator and no VLM are involved, so thousands of
rows take seconds.

  python -m ddvla.evaluation.synth_moves --n 4000 --out results/train/moves_synth.jsonl

The rule and the record are pure functions of the MoveState, so a synthetic row is the same kind of example a
live run logs. Sampling puts extra weight near the decision thresholds (lined up within 5 mm, at grasp height
within 12 mm) so Laya learns where they are, and the labels are balanced. Live rows from label_moves.py are
the held-out test of whether this carries over to real states.
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np

from ..catalog import OBJECT_CATALOG, OBJECT_NAMES
from ..config import CONFIG
from ..decision.direction import (OPTIONS, QUESTION_ID, MoveState, build_move_questions, low_and_travel_z,
                                  move_record, rule)
from ..planning.plan import parse_instruction, random_instruction
from .summarize import DEFAULT_RESULTS_DIR, REPO_ROOT

ALIGN = CONFIG.DIRECTION_ALIGN_TOL_M


def sample_point(rng: random.Random):
    """A point in the reach sector around the base, where objects and placement spots live."""
    r = rng.uniform(*CONFIG.REACH_RADIUS_M)
    b = np.radians(rng.uniform(-CONFIG.REACH_BEARING_MAX_DEG, CONFIG.REACH_BEARING_MAX_DEG))
    return CONFIG.ROBOT_BASE_XY[0] + r * np.cos(b), CONFIG.ROBOT_BASE_XY[1] + r * np.sin(b)


def sample_offset(rng: random.Random) -> float:
    """Signed target-minus-gripper offset on one axis, weighted toward the alignment threshold."""
    kind = rng.random()
    if kind < 0.35:
        d = rng.uniform(0.0, ALIGN * 0.9)               # lined up
    elif kind < 0.50:
        d = rng.uniform(ALIGN * 0.6, ALIGN * 2.0)       # around the threshold
    elif kind < 0.70:
        d = rng.uniform(ALIGN * 2.0, 0.03)              # small
    else:
        d = rng.uniform(0.03, 0.25)                     # far
    return d if rng.random() < 0.5 else -d


def sample_height(rng: random.Random, low: float, travel: float) -> float:
    kind = rng.random()
    if kind < 0.30:
        return low + rng.uniform(-0.002, CONFIG.DIRECTION_LOW_Z_TOL_M * 1.6)    # at or near the low height
    if kind < 0.60:
        return rng.uniform(low, travel)                                          # between
    if kind < 0.90:
        return travel + rng.uniform(-CONFIG.DIRECTION_TRAVEL_Z_TOL_M * 1.6, CONFIG.DIRECTION_TRAVEL_Z_TOL_M)
    return travel + rng.uniform(0.015, 0.05)                                     # above


def sample_state(rng: random.Random) -> MoveState:
    instruction = random_instruction(rng, OBJECT_NAMES, place_fraction=0.6)
    task = parse_instruction(instruction)
    obj, n_skills = task["object"], 2 if task["skill"] == "PLACE" else 1
    roll = rng.random()
    goal = "done" if roll < 0.12 else ("place" if n_skills == 2 and roll < 0.55 else "pick")
    # A live place releases relative to the grip height measured after the grasp, which sits 0 to 15 mm above the
    # nominal grasp height depending on the object and how the jaw closed on it (log.md Challenge 60)
    grip_z = OBJECT_CATALOG[obj]["grasp_z"] + rng.uniform(0.0, 0.015) if goal == "place" else None
    low, travel = low_and_travel_z("place" if goal == "place" else "pick", obj, grip_z)
    if goal == "pick":
        jaws = rng.choices(["open", "empty", "holding"], weights=[0.63, 0.12, 0.25])[0]
    elif goal == "place":
        jaws = "holding" if rng.random() < 0.95 else "open"
    else:
        jaws = rng.choice(["open", "holding"])
    tx, ty = sample_point(rng)
    dx, dy = sample_offset(rng), sample_offset(rng)
    if goal == "pick" and jaws == "holding":
        # Just closed on the object, as in a live run: lined up within grounding error and mostly at the grasp
        # height. Never as high as the lift height, or the pick would be over. A few rows keep a large offset,
        # so the jaws line alone has to decide.
        if rng.random() < 0.8:
            dx, dy = rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006)
        if rng.random() < 0.7:
            z = low + rng.uniform(-0.002, CONFIG.DIRECTION_LOW_Z_TOL_M)
        else:
            z = rng.uniform(low, CONFIG.ELEVATION_LIFT_MIN - 0.002)
    elif goal == "place" and jaws == "holding" and rng.random() < 0.3:
        # Lined up over the spot near the release height, where every live place ends. Without this branch only
        # about one OPEN row in ten was a release; the rest were reopening after an empty grasp.
        dx, dy = rng.uniform(-0.004, 0.004), rng.uniform(-0.004, 0.004)
        z = low + rng.uniform(-0.002, CONFIG.DIRECTION_LOW_Z_TOL_M * 1.6)
    else:
        z = sample_height(rng, low, travel)
    return MoveState(
        goal=goal, obj=obj, jaws=jaws, eef=(tx - dx, ty - dy, z),
        target_xy=None if goal == "done" else (tx, ty), low_z=low, travel_z=travel, instruction=instruction,
        reference=task.get("reference") if goal != "pick" else None,
        relation=task.get("relation") if goal != "pick" else None,
        skill=0 if goal == "pick" else (1 if goal == "place" else n_skills), n_skills=n_skills,
    )


def generate(n: int, seed: int) -> List[Dict[str, Any]]:
    """n rows with labels as balanced as the rule allows: at most n // len(OPTIONS) rows per label."""
    rng = random.Random(seed)
    per_label = max(1, n // len(OPTIONS))
    buckets: Dict[str, List[MoveState]] = defaultdict(list)
    tries = 0
    while sum(len(b) for b in buckets.values()) < n and tries < n * 200:
        tries += 1
        s = sample_state(rng)
        label = rule(s)
        if len(buckets[label]) < per_label or len(buckets) == len(OPTIONS) and all(
                len(b) >= per_label for b in buckets.values()):
            buckets[label].append(s)
    rows = []
    for label, states in buckets.items():
        for s in states:
            rows.append({
                "id": f"synth{seed}#{len(rows)}",
                "state": move_record(s),
                "questions": build_move_questions(),
                "expected": {QUESTION_ID: label},
                "tags": [f"goal:{s.goal}", f"label:{label}", "synthetic"],
                "meta": {"goal": s.goal, "object": s.obj, "label": label, "source": "synthetic"},
            })
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Synthetic labelled move rows for Laya fine-tuning.")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "train", "moves_synth.jsonl"))
    args = ap.parse_args()
    rows = generate(args.n, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {os.path.relpath(args.out, REPO_ROOT)}")
    print("labels:", dict(Counter(r["expected"][QUESTION_ID] for r in rows).most_common()))


if __name__ == "__main__":
    main()
