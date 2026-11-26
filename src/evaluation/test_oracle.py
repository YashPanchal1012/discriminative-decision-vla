"""
Regression tests for evaluation/oracle.py on ground-truth snapshots recorded from scripted sim episodes
(nominal pick-and-place for cube, can and pen, plus injected faults: jaws reopened, object dropped,
empty close, object moved, wrong object picked, reference knocked off the table).

  python -m pytest src/evaluation/test_oracle.py
"""
import json
import os
import sys

import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from evaluation.oracle import label_decision, perception_truth  # noqa: E402
from planning.task_plan import Skill, expand_plan  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "oracle_cases.jsonl")

with open(FIXTURES, encoding="utf-8") as f:
    CASES = [json.loads(line) for line in f if line.strip()]


def rebuild(case):
    skills = [Skill(**s) for s in case["skills"]]
    return expand_plan(case["instruction"], skills, {k: (v[0], v[1]) for k, v in case["rest"].items()})


@pytest.mark.parametrize("case", CASES, ids=[c["note"][:50] for c in CASES])
def test_label(case):
    plan = rebuild(case)
    lab = label_decision(plan, case["pointer"], case["ground_truth"], case["rest"])
    assert lab.target == case["expect"], lab.reason


def test_covers_every_class():
    keys = {c["expect"] for c in CASES}
    assert "RECOVER" in keys and "REPLAN" in keys
    assert any(c["expect"].startswith("GRASP") and c["pointer"] == 3 for c in CASES)  # redo previous step


def test_reference_missing_during_pick_is_replan():
    """The PLACE reference knocked off the table while still picking: the plan can no longer finish."""
    case = next(c for c in CASES if c["note"] == "before LIFT_SODA_CAN")
    objects = dict(case["ground_truth"]["objects"], green_cube=[2.0, 2.0, 0.05])
    gt = dict(case["ground_truth"], objects=objects)
    assert label_decision(rebuild(case), case["pointer"], gt, case["rest"]).target == "REPLAN"


def test_preshaped_jaws_touching_cube_are_not_a_clamp():
    """After DESCEND the pre-shaped jaws (0.785 rad) can touch a cube on both sides; that is not a grasp."""
    case = next(c for c in CASES if c["note"] == "before GRASP_SODA_CAN")
    gt = dict(case["ground_truth"], held=["soda_can"], gripper_qpos=0.785)
    plan = rebuild(case)
    assert label_decision(plan, case["pointer"], gt, case["rest"]).target == "GRASP_SODA_CAN"
    assert perception_truth(plan, case["pointer"], gt, case["rest"])["gripper_status"] == "OPEN"
