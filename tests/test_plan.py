"""
Plan validation, expansion, placement geometry and the step-mode option window. Pure Python, no simulator.

  python -m pytest tests/test_plan.py
"""
import pytest

from ddvla.config import CONFIG
from ddvla.decision import guard
from ddvla.decision.step_options import RECOVER_KEY, REPLAN_KEY, build_step_options
from ddvla.planning.plan import PlanError, Skill, expand_plan, parse_skills
from ddvla.vlm.mock import MockVLM

POSITIONS = {"red_cube": (-0.25, 0.05), "blue_cube": (-0.30, -0.06), "green_cube": (-0.33, 0.15)}
OBJECTS = list(POSITIONS)


def test_pick_and_place_expands_in_order():
    skills = parse_skills({"steps": [{"skill": "PICK", "object": "red_cube"},
                                     {"skill": "PLACE", "object": "red_cube", "reference": "blue_cube",
                                      "relation": "left of"}]}, OBJECTS)
    plan = expand_plan("Put the red cube to the left of the blue cube", skills, POSITIONS)
    assert [st.kind for st in plan.steps] == ["APPROACH", "DESCEND", "GRASP", "LIFT",
                                              "TRANSPORT", "LOWER", "RELEASE", "DONE"]
    assert plan.steps[0].key == "APPROACH_RED_CUBE" and plan.steps[-1].key == "DONE"
    # "left of" is the robot's left, +Y, at half extents + gap from the reference
    x, y = plan.steps[4].place_xy
    assert x == pytest.approx(-0.30)
    assert y == pytest.approx(-0.06 + 0.020 + 0.020 + CONFIG.PLACE_GAP_M)


@pytest.mark.parametrize("data, reason", [
    ({"steps": []}, "no 'steps'"),
    ({"steps": [{"skill": "PICK", "object": "purple_cube"}]}, "not one of the available objects"),
    ({"steps": [{"skill": "PLACE", "object": "red_cube", "reference": "blue_cube", "relation": "near"}]},
     "held object is nothing"),
    ({"steps": [{"skill": "PICK", "object": "red_cube"}, {"skill": "PICK", "object": "blue_cube"}]},
     "already holding"),
    ({"feasible": False, "reason": "no such object", "steps": []}, "infeasible"),
])
def test_bad_plans_are_rejected(data, reason):
    with pytest.raises(PlanError, match=reason):
        parse_skills(data, OBJECTS)


def test_skills_written_as_text_are_read():
    """Small models sometimes write steps as strings; the Qwen3.5-2B local test did exactly this."""
    skills = parse_skills({"steps": ["PICK green_cube", "PLACE green_cube left_of blue_cube"]},
                          OBJECTS + ["green_cube"])
    assert [s.describe() for s in skills] == ["PICK(green_cube)", "PLACE(green_cube left_of blue_cube)"]
    skills = parse_skills({"steps": ["PICK(red_cube)", "PLACE(red_cube, blue_cube, in front of)"]}, OBJECTS)
    assert skills[1].relation == "in_front_of" and skills[1].reference == "blue_cube"
    with pytest.raises(PlanError, match="not an object"):
        parse_skills({"steps": ["grab the cube"]}, OBJECTS)


def test_option_window_and_guard():
    plan = expand_plan("Pick up the red cube", [Skill("PICK", "red_cube")], POSITIONS)
    criteria, actions = build_step_options(plan, pointer=1)
    assert list(criteria) == ["APPROACH_RED_CUBE", "DESCEND_RED_CUBE", "GRASP_RED_CUBE", RECOVER_KEY, REPLAN_KEY]
    # DESCEND chosen while the gripper is far from the cube: the guard sends the arm back to APPROACH
    far = guard.verify_step(plan, actions["DESCEND_RED_CUBE"], [-0.40, 0.20, 0.96], 1.745, POSITIONS, 0.0)
    assert far == actions["APPROACH_RED_CUBE"]
    # Aligned above the cube with open jaws: DESCEND stands
    above = guard.verify_step(plan, actions["DESCEND_RED_CUBE"], [-0.25, 0.05, 0.96], 1.745, POSITIONS, 0.0)
    assert above == actions["DESCEND_RED_CUBE"]


def test_rule_fallback_recovers_on_visible_failure():
    assert guard.rule_fallback({"gripper_status": "CLOSED", "object_grasped": False}, 3) == ("recover", -1)
    assert guard.rule_fallback({"gripper_status": "OPEN"}, 3) == ("step", 3)


def test_mock_vlm_plans_from_the_instruction():
    data = MockVLM().plan_task(None, None, "Move the blue cube behind the red cube", OBJECTS)
    skills = parse_skills(data, OBJECTS)
    assert [s.describe() for s in skills] == ["PICK(blue_cube)", "PLACE(blue_cube behind red_cube)"]
