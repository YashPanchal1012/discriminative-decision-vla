"""
Direction mode (setups C and D): the rule, move geometry, plan progress, the text Laya reads, and the truth
labeller. Pure Python, no simulator.

  python -m pytest tests/test_direction.py
"""
import dataclasses
from collections import Counter

import pytest

from ddvla.config import CONFIG
from ddvla.decision.direction import (OPTIONS, GoalTracker, MoveState, move_record, move_target, needs_preshape,
                                      rule)
from ddvla.evaluation.label_moves import label_run
from ddvla.evaluation.synth_moves import generate
from ddvla.planning.plan import Skill, expand_plan

HOVER, CARRY = CONFIG.ELEVATION_HOVER, CONFIG.ELEVATION_CARRY
GRASP = CONFIG.ELEVATION_GRASP_CUBE
RELEASE = GRASP + CONFIG.PLACE_RELEASE_CLEARANCE_M


def pick(eef, target=(-0.30, -0.10), jaws="open"):
    return MoveState(goal="pick", obj="red_cube", jaws=jaws, eef=eef, target_xy=target, low_z=GRASP,
                     travel_z=HOVER, instruction="Pick up the red cube")


def place(eef, target=(-0.25, 0.05), jaws="holding"):
    return MoveState(goal="place", obj="red_cube", jaws=jaws, eef=eef, target_xy=target, low_z=RELEASE,
                     travel_z=CARRY, instruction="Put the red cube to the left of the blue cube",
                     reference="blue_cube", relation="left_of", skill=1, n_skills=2)


@pytest.mark.parametrize("state, expected", [
    (pick((-0.27, 0.00, HOVER)), "MOVE_RIGHT"),                 # larger offset is to the right
    (pick((-0.27, -0.09, HOVER)), "MOVE_BACK"),                 # then toward the base
    (pick((-0.30, -0.10, HOVER)), "MOVE_DOWN"),                 # lined up: go down
    (pick((-0.30, -0.10, GRASP + 0.004)), "CLOSE"),             # at grasp height
    (pick((-0.33, -0.10, GRASP + 0.004)), "MOVE_UP"),           # 3 cm off at grasp height: rise first
    (pick((-0.306, -0.10, GRASP + 0.004)), "MOVE_FORWARD"),     # 6 mm off at grasp height: fix it in place
    (pick((-0.30, -0.10, GRASP), jaws="empty"), "OPEN"),        # closed on nothing
    (pick((-0.30, -0.10, GRASP), jaws="holding"), "MOVE_UP"),   # lift
    (place((-0.30, -0.10, HOVER)), "MOVE_UP"),                  # up to carry height before moving across
    (place((-0.30, -0.10, CARRY)), "MOVE_LEFT"),
    (place((-0.25, 0.05, CARRY)), "MOVE_DOWN"),
    (place((-0.25, 0.05, RELEASE + 0.005)), "OPEN"),
    (dataclasses.replace(place((-0.25, 0.05, CARRY)), goal="done"), "DONE"),
])
def test_rule(state, expected):
    assert rule(state) == expected


def test_move_target_heads_for_the_target_and_caps_the_step():
    s = pick((-0.27, 0.00, HOVER))
    assert move_target(s, "MOVE_RIGHT") == pytest.approx((-0.27, -CONFIG.DIRECTION_MAX_STEP_M, HOVER))
    assert move_target(s, "MOVE_BACK") == pytest.approx((-0.30, 0.00, HOVER))          # stops lined up
    assert move_target(s, "MOVE_LEFT") == pytest.approx((-0.27, CONFIG.DIRECTION_MIN_STEP_M, HOVER))  # wrong way
    low = pick((-0.30, -0.10, GRASP))
    assert move_target(low, "MOVE_DOWN")[2] == pytest.approx(GRASP)                     # never below grasp height


def test_preshape_only_before_the_first_move_down():
    s = pick((-0.30, -0.10, HOVER))
    assert needs_preshape(s, "MOVE_DOWN", 1.745)
    assert not needs_preshape(s, "MOVE_DOWN", 0.785)        # already pre-shaped
    assert not needs_preshape(s, "MOVE_LEFT", 1.745)


def test_tracker_follows_pick_place_and_a_drop():
    plan = expand_plan("Put the red cube to the left of the blue cube",
                       [Skill("PICK", "red_cube"), Skill("PLACE", "red_cube", "blue_cube", "left_of")],
                       {"red_cube": (-0.30, -0.10), "blue_cube": (-0.25, 0.00)})
    tr = GoalTracker(plan)
    tr.update("holding", GRASP)
    assert tr.goal() == "pick"                    # held but not lifted yet
    tr.update("holding", HOVER)
    assert tr.goal() == "place"
    tr.update("open", CARRY)                      # dropped on the way: back to picking it up
    assert tr.goal() == "pick"
    tr.update("holding", HOVER)
    tr.mark_placed(True)
    tr.update("open", RELEASE)
    assert tr.goal() == "done" and tr.done


def test_record_states_the_facts_the_rule_uses():
    text = move_record(place((-0.27, 0.07, CARRY - 0.02)))
    assert "Goal: put the red cube to the left of the blue cube, skill 2 of 2." in text
    assert "Jaws: closed on the red cube." in text
    assert "2.0 cm below the carry height" in text
    assert "the target is 2.0 cm farther from the robot" in text
    assert "to the robot's right" in text
    assert "lined up" in move_record(pick((-0.30, -0.10, HOVER)))


def test_options_cover_every_rule_output():
    assert set(OPTIONS) == {"MOVE_FORWARD", "MOVE_BACK", "MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN",
                            "CLOSE", "OPEN", "DONE"}


def test_labeller_uses_simulator_truth():
    """The rule saw the gripper lined up over the grounded cube; the true cube is 2 cm away, so the truth
    label is a move, and the row is tagged perception-limited."""
    state = pick((-0.30, -0.10, HOVER))
    rest = {"red_cube": [-0.30, -0.12, 0.82], "blue_cube": [-0.25, 0.0, 0.82]}
    events = [
        {"event": "episode_start", "instruction": "Pick up the red cube", "seed": 1, "scene_index": 0},
        {"event": "grounding", "ground_truth": rest},
        {"event": "plan", "valid": True, "instruction": "Pick up the red cube",
         "plan": {"skills": [{"name": "PICK", "obj": "red_cube", "reference": None, "relation": None}]}},
        {"event": "decision", "mode": "direction", "query": 3, "move_state": dataclasses.asdict(state),
         "anchor_xy": [-0.30, -0.10], "criteria": OPTIONS, "state_record": move_record(state),
         "chosen": "MOVE_DOWN", "final": "MOVE_DOWN", "source": "rule",
         "ground_truth": {"eef_xyz": [-0.30, -0.10, HOVER], "gripper_qpos": 1.745, "held": [],
                          "objects": rest}},
    ]
    rows = label_run({"run_id": "test", "setup": "D"}, events, Counter(), labels="oracle")
    assert len(rows) == 1
    meta = rows[0]["meta"]
    assert meta["rule_label"] == "MOVE_DOWN" and meta["oracle_label"] == "MOVE_RIGHT"
    assert rows[0]["expected"] == {"next_move": "MOVE_RIGHT"} and "perception-limited" in rows[0]["tags"]


def test_synthetic_grasp_states_look_like_live_ones():
    """Right after a grasp the gripper is lined up at grasp height. Synthetic rows that drew this state with large
    offsets taught Laya to answer CLOSE again instead of lifting (log.md Challenge 59)."""
    rows = generate(900, seed=3)
    grasps = [r for r in rows if r["meta"]["goal"] == "pick" and "Jaws: closed on the" in r["state"]]
    assert len(grasps) >= 20 and all(r["expected"]["next_move"] == "MOVE_UP" for r in grasps)
    near = [r for r in grasps if float(r["state"].split("Planar distance to the target: ")[1].split(" cm")[0]) <= 1.0]
    assert len(near) >= 0.6 * len(grasps)
