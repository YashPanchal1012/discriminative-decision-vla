"""
Step mode: the options Laya chooses between each cycle, written from the current plan.

Options: redo the previous step, the current step, the next step, RECOVER, REPLAN. Each option is described
by the state in which it is the right next action (its precondition), so one Laya model serves any task
without fixed labels (log.md Challenge 43).

The option texts are logged with every decision, so a labelled row can be replayed through any Laya
checkpoint (evaluation/label_decisions.py).
"""
from typing import Any, Dict, Tuple

from ..catalog import OBJECT_CATALOG, display
from ..config import CONFIG
from ..planning.plan import RELATION_PHRASES, Step, TaskPlan

Action = Tuple[str, int]   # ("step", index) | ("recover", -1) | ("replan", -1)

RECOVER_KEY = "RECOVER"
REPLAN_KEY = "REPLAN"
# Laya cuts each option to whatever fits its 192-token question budget: 35 tokens each with five options.
# The texts below lead with the facts that tell neighbouring steps apart and stay under that cut; the longer
# texts used before Challenge 59 lost their numeric conditions to it (tests/test_step_options.py checks this).
RECOVER_CRITERION = "Failure: the jaws closed on nothing, or the object was dropped, slipped out or knocked away."
REPLAN_CRITERION = "The scene does not match the plan: wrong object in the jaws, or a needed object is missing."

QUESTION_ID = "action_primitive"
QUESTION_INSTRUCTIONS = (
    "Using the measured gripper height, gripper servo state, planar errors to the target points, "
    "and the camera observations, choose the option whose description matches the current "
    "state of the robot and scene."
)


def precondition(step: Step) -> str:
    """The state in which `step` is the right one to run next, in words (the Laya criterion)."""
    o = f"the {display(step.obj)}"
    tol = f"{CONFIG.ALIGN_TOLERANCE_M * 1000:.0f} mm"
    lift = f"{CONFIG.ELEVATION_LIFT_MIN:.3f} m"
    if step.kind == "APPROACH":
        return f"Jaws open and empty, gripper not above {o}: planar error over {tol}, or arm parked."
    if step.kind == "DESCEND":
        return f"Jaws open and empty, gripper hovering above {o}: planar error under {tol}, Z near {CONFIG.ELEVATION_HOVER:.2f} m."
    if step.kind == "GRASP":
        return f"Open jaws lowered around {o} at grasp height, Z near {OBJECT_CATALOG[step.obj]['grasp_z']:.3f} m."
    if step.kind == "LIFT":
        return f"Jaws clamped on {o}, which still rests on the table: Z below {lift}."
    if step.kind == "TRANSPORT":
        return f"Clamped and lifted, Z at or above {lift}, not yet above {step.place_desc}."
    if step.kind == "LOWER":
        return f"Clamped and lifted, right above {step.place_desc}: planar error under {tol}."
    if step.kind == "RELEASE":
        return f"Clamped and lowered so the object touches the table at {step.place_desc}."
    if step.kind == "DONE":
        if step.final_skill == "PLACE":
            return (f"{o.capitalize()} rests {RELATION_PHRASES[step.relation]} the {display(step.reference)}, "
                    f"jaws open and away. Task complete.")
        return f"Jaws clamped on {o}, held up at Z {lift} or more. Task complete."
    raise ValueError(f"unknown step kind {step.kind}")


def build_step_options(plan: TaskPlan, pointer: int) -> Tuple[Dict[str, str], Dict[str, Action]]:
    """
    Options for the step at `pointer`: previous step (redo), current step, next step, RECOVER, REPLAN.
    Returns (criteria: key -> precondition text, actions: key -> Action).
    """
    criteria: Dict[str, str] = {}
    actions: Dict[str, Action] = {}
    for idx in (pointer - 1, pointer, pointer + 1):
        if 0 <= idx < len(plan.steps):
            st = plan.steps[idx]
            criteria[st.key] = precondition(st)
            actions[st.key] = ("step", idx)
    criteria[RECOVER_KEY] = RECOVER_CRITERION
    actions[RECOVER_KEY] = ("recover", -1)
    criteria[REPLAN_KEY] = REPLAN_CRITERION
    actions[REPLAN_KEY] = ("replan", -1)
    return criteria, actions


def build_questions(criteria: Dict[str, str]) -> Dict[str, Any]:
    """Laya question block for one decision. Shared with the eval set (evaluation/label_decisions.py)."""
    return {QUESTION_ID: {"type": "choice", "instructions": QUESTION_INSTRUCTIONS, "criteria": criteria}}
