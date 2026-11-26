"""
Tests for evaluation/task_check.py, using end states from the 20261125_165112 benchmark run.

  python -m pytest src/evaluation/test_task_check.py
"""
import os
import sys

import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from evaluation.task_check import check_episode, parse_instruction  # noqa: E402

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
