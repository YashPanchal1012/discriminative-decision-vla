"""
Tests for ddvla/evaluation/task_check.py, using end states from the 20261125_165112 benchmark run, and for how
summarize.py counts tasks refused as unreachable.

  python -m pytest tests/test_task_check.py
"""
import json

import pytest

from ddvla.evaluation.results_log import RunLogger
from ddvla.evaluation.summarize import summarize_group
from ddvla.evaluation.task_check import check_episode
from ddvla.planning.plan import parse_instruction

REST = {"red_cube": [-0.25, -0.06, 0.8199], "green_cube": [-0.35, -0.16, 0.8199],
        "blue_cube": [-0.34, 0.22, 0.8199], "yellow_pen": [-0.25, 0.10, 0.8092],
        "soda_can": [-0.26, -0.15, 0.8379]}


def truth(objects, held=()):
    return {"eef_xyz": [-0.3, 0.0, 0.96], "gripper_qpos": 0.3, "objects": {**REST, **objects}, "held": list(held)}


@pytest.mark.parametrize("text,expect", [
    ("Pick up the red cube", {"skill": "PICK", "object": "red_cube"}),
    ("Grab the yellow pen and lift it", {"skill": "PICK", "object": "yellow_pen"}),
    ("Put the soda can to the right of the yellow pen",
     {"skill": "PLACE", "object": "soda_can", "reference": "yellow_pen", "relation": "right_of"}),
    ("Move the green cube behind the yellow pen",
     {"skill": "PLACE", "object": "green_cube", "reference": "yellow_pen", "relation": "behind"}),
    ("Place the blue cube next to the red cube",
     {"skill": "PLACE", "object": "blue_cube", "reference": "red_cube", "relation": "near"}),
    ("Do something clever", None),
])
def test_parse_instruction(text, expect):
    assert parse_instruction(text) == expect


def test_pick_lifted_and_held():
    gt = truth({"red_cube": [-0.25, -0.06, 0.8909]}, held=["red_cube"])
    assert check_episode("Pick up the red cube", None, gt, REST)["ok"] is True


def test_pick_not_held_fails():
    gt = truth({"red_cube": [-0.25, -0.06, 0.8909]})
    assert check_episode("Pick up the red cube", None, gt, REST)["ok"] is False


def test_place_correct_side():
    # episode 8: pen 66 mm behind the can, 3 mm sideways
    gt = truth({"yellow_pen": [-0.194, -0.153, 0.8092]})
    assert check_episode("Move the yellow pen behind the soda can", None, gt, REST)["ok"] is True


def test_place_tipped_can_fails():
    # episode 6: can at the right spot but lying on its side, 21 mm low
    gt = truth({"soda_can": [-0.25, 0.04, 0.8166]})
    res = check_episode("Put the soda can to the right of the yellow pen", None, gt, REST)
    assert res["ok"] is False and "tipped" in res["reason"]


def test_place_leaning_can_fails():
    # episode 18: can leaning on the green cube, 6.5 mm low
    gt = truth({"soda_can": [-0.35, -0.22, 0.8314]})
    assert check_episode("Place the soda can to the right of the green cube", None, gt, REST)["ok"] is False


def test_place_wrong_side_fails():
    gt = truth({"red_cube": [-0.35, -0.10, 0.8199]})   # left of the green cube, asked for right
    assert check_episode("Move the red cube to the right of the green cube", None, gt, REST)["ok"] is False


def test_place_still_held_fails():
    gt = truth({"blue_cube": [-0.35, -0.23, 0.8279]}, held=["blue_cube"])
    assert check_episode("Put the blue cube to the right of the green cube", None, gt, REST)["ok"] is False


def test_falls_back_to_plan_and_handles_missing_truth():
    plan = {"skills": [{"name": "PICK", "obj": "red_cube", "reference": None, "relation": None}]}
    gt = truth({"red_cube": [-0.25, -0.06, 0.8909]}, held=["red_cube"])
    assert check_episode("Do the thing", plan, gt, REST)["ok"] is True
    assert check_episode("Pick up the red cube", None, None, REST)["ok"] is None


def test_refused_tasks_are_counted_and_listed(tmp_path):
    """A task refused as unreachable runs no action, so it is not attempted, but summarize still counts it and
    lists it next to the simulator check (log.md Challenge 63)."""
    log = RunLogger(str(tmp_path / "r1"), {"mode": "direction", "setup": "D"})
    log.start_episode("Put the red cube behind the blue cube")
    log.log("grounding", query=1, ground_truth=REST)
    log.log("plan", query=1, valid=False, unreachable=True, error="the spot behind the blue cube is out of reach")
    log.final_truth_fn = lambda: truth({})
    log.end_episode("unreachable", reason="the spot behind the blue cube is out of reach")
    log.start_episode("Pick up the red cube")
    log.log("grounding", query=2, ground_truth=REST)
    log.log("execution", action="move", move="CLOSE", success=True)
    log.final_truth_fn = lambda: truth({"red_cube": [-0.25, -0.06, 0.8909]}, held=["red_cube"])
    log.end_episode("success")
    log.close()

    with open(tmp_path / "r1" / "events.jsonl", encoding="utf-8") as f:
        events = [json.loads(line) for line in f]
    s = summarize_group([({"run_id": "r1"}, events)])
    assert s["unreachable"] == 1
    assert (s["episodes"], s["successes"]) == (1, 1)   # only the pick was attempted
    assert [e["outcome"] for e in s["_episodes"]] == ["unreachable", "success"]
    assert s["_episodes"][0]["check"]["ok"] is False   # the red cube never moved
