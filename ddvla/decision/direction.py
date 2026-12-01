"""
Direction mode, setups C and D: the decision layer picks one small move at a time instead of a plan step.

The VLM plans the task and grounds the objects once, then only at checkpoints: after a release to check the
placement, and after a missed grasp or a drop to find the object again. Between checkpoints every decision is
made from telemetry and that cached scene, so no decision waits for the VLM.

  MoveState    what a decision may use: the goal from the plan, the jaws, the gripper position, the target
  rule()       setup D: a hand-written controller over a MoveState
  move_record  setup C: the same MoveState as the text Laya reads
  OPTIONS      the nine moves Laya chooses from. Laya cuts every option to 48 tokens and fits all of them
               into a 192-token budget, so the texts stay short enough that nothing is cut.
  GoalTracker  which skill of the plan is in progress, from telemetry and checkpoint results

The labeller (evaluation/label_moves.py) applies rule() to a MoveState built from simulator truth, which
gives every logged decision a label without anyone looking at it.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..catalog import OBJECT_CATALOG, display
from ..config import CONFIG
from ..planning.plan import RELATION_PHRASES, Skill, TaskPlan
from .guard import is_clamped, is_open

TABLE_Z = 0.80

# Unit direction in the world frame. Forward is away from the robot base (+X); left is the robot's left (+Y).
MOVES: Dict[str, Tuple[float, float, float]] = {
    "MOVE_FORWARD": (1.0, 0.0, 0.0),
    "MOVE_BACK": (-1.0, 0.0, 0.0),
    "MOVE_LEFT": (0.0, 1.0, 0.0),
    "MOVE_RIGHT": (0.0, -1.0, 0.0),
    "MOVE_UP": (0.0, 0.0, 1.0),
    "MOVE_DOWN": (0.0, 0.0, -1.0),
}

# Option key -> the situation in which it is the right move (Laya criteria). Each one uses the words of the
# record lines it depends on (move_record below): a fine-tuned Laya never learned MOVE_UP while its text shared
# no words with "closed on the red cube" or "below the hover height" (log.md Challenge 59).
OPTIONS: Dict[str, str] = {
    "MOVE_FORWARD": "the target is mostly farther from the robot",
    "MOVE_BACK": "the target is mostly closer to the robot",
    "MOVE_LEFT": "the target is mostly to the robot's left",
    "MOVE_RIGHT": "the target is mostly to the robot's right",
    "MOVE_UP": "the jaws are closed on the object to pick up, or the gripper is below the hover or carry height "
               f"and over {CONFIG.DIRECTION_NUDGE_M * 100:g} cm from the target",
    "MOVE_DOWN": "the gripper is lined up over the target and must go lower",
    "CLOSE": "the open jaws are around the object at grasp height",
    "OPEN": "the held object is at release height, or the jaws closed on nothing",
    "DONE": "every skill in the plan is done",
}

QUESTION_ID = "next_move"
QUESTION_INSTRUCTIONS = "Choose the gripper's next move from the goal, the jaws, its height and the offset to the target."


def build_move_questions(criteria: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Laya question block for one move decision. Shared with the labelled data (evaluation/label_moves.py)."""
    return {QUESTION_ID: {"type": "choice", "instructions": QUESTION_INSTRUCTIONS, "criteria": criteria or OPTIONS}}


@dataclass
class MoveState:
    goal: str                                   # "pick", "place" or "done"
    obj: str                                    # object of the current skill
    jaws: str                                   # "open", "empty" (closed on nothing) or "holding"
    eef: Tuple[float, float, float]             # gripper position, metres
    target_xy: Optional[Tuple[float, float]]    # where grip_site must line up: the object's or the spot's grip point
    low_z: float                                # grasp height (pick) or release height (place)
    travel_z: float                             # hover height (pick) or carry height (place)
    instruction: str = ""
    reference: Optional[str] = None             # place goal only
    relation: Optional[str] = None              # place goal only
    skill: int = 0
    n_skills: int = 1

    def offset(self) -> Tuple[float, float]:
        """Target minus gripper in the plane: (forward, left), metres."""
        if self.target_xy is None:
            return 0.0, 0.0
        return float(self.target_xy[0] - self.eef[0]), float(self.target_xy[1] - self.eef[1])


def jaw_state(gripper_qpos: float, gripper_load: Optional[float] = None) -> str:
    """'open', 'holding' or 'empty' from the servo angle and load, the same tests the step-mode guard uses."""
    if is_open(gripper_qpos):
        return "open"
    return "holding" if is_clamped(gripper_qpos, gripper_load) else "empty"


# ------------------------------------------------------------------------------
# Setup D: the rule
# ------------------------------------------------------------------------------

def axis_move(dx: float, dy: float) -> str:
    """The horizontal move along the larger offset."""
    if abs(dx) >= abs(dy):
        return "MOVE_FORWARD" if dx > 0 else "MOVE_BACK"
    return "MOVE_LEFT" if dy > 0 else "MOVE_RIGHT"


def rule(s: MoveState) -> str:
    """
    Pick: line up over the object at hover height, go down with open jaws, close, lift.
    Place: lift to carry height, line up over the spot, go down, open.
    Sideways moves happen at travel height, except small corrections near the target.
    """
    if s.goal == "done":
        return "DONE"
    if s.goal == "pick":
        if s.jaws == "holding":
            return "MOVE_UP"        # lift; the tracker ends the pick once the object is up
        if s.jaws == "empty":
            return "OPEN"           # closed on nothing
    elif s.jaws != "holding":
        return "MOVE_UP"            # the tracker normally switches goals before this can happen

    tol = CONFIG.DIRECTION_ALIGN_TOL_M
    dx, dy = s.offset()
    z = s.eef[2]
    if abs(dx) > tol or abs(dy) > tol:
        below_travel = z < s.travel_z - CONFIG.DIRECTION_TRAVEL_Z_TOL_M
        if below_travel and float(np.hypot(dx, dy)) > CONFIG.DIRECTION_NUDGE_M:
            return "MOVE_UP"
        return axis_move(dx if abs(dx) > tol else 0.0, dy if abs(dy) > tol else 0.0)
    if z > s.low_z + CONFIG.DIRECTION_LOW_Z_TOL_M:
        return "MOVE_DOWN"
    return "CLOSE" if s.goal == "pick" else "OPEN"


# ------------------------------------------------------------------------------
# Move geometry, shared by C and D
# ------------------------------------------------------------------------------

def move_target(s: MoveState, move: str) -> Tuple[float, float, float]:
    """
    Where a move ends: lined up with the target on its axis, or at the travel or low height, at most
    DIRECTION_MAX_STEP_M away. A move that does not head toward the target still goes DIRECTION_MIN_STEP_M,
    so a wrong choice costs a short detour, not a crash. Moves down never go below the low height.
    Moves while holding go up to DIRECTION_CARRY_MAX_STEP_M at a time.
    """
    x, y, z = s.eef
    d = MOVES[move]
    holding = s.jaws == "holding"
    if d[2] > 0:
        ahead = s.travel_z - z
    elif d[2] < 0:
        ahead = z - s.low_z
    else:
        axis = 0 if d[0] else 1
        ahead = (s.target_xy[axis] - s.eef[axis]) * d[axis] if s.target_xy is not None else 0.0
    cap = CONFIG.DIRECTION_CARRY_MAX_STEP_M if holding else CONFIG.DIRECTION_MAX_STEP_M
    step = min(cap, ahead) if ahead > 0.002 else CONFIG.DIRECTION_MIN_STEP_M
    tx, ty, tz = x + d[0] * step, y + d[1] * step, z + d[2] * step
    if d[2] < 0:
        tz = max(tz, s.low_z)
    return float(tx), float(ty), float(tz)


def needs_preshape(s: MoveState, move: str, gripper_qpos: float) -> bool:
    """The first move down toward an object pre-shapes the wide-open swing jaw (log.md Challenge 45)."""
    return (move == "MOVE_DOWN" and s.goal == "pick" and s.jaws == "open"
            and gripper_qpos > CONFIG.DIRECTION_PRESHAPE_ABOVE_RAD)


# ------------------------------------------------------------------------------
# Setup C: the text Laya reads
# ------------------------------------------------------------------------------

def _axis_text(d: float, positive: str, negative: str) -> str:
    if abs(d) <= CONFIG.DIRECTION_ALIGN_TOL_M:
        return "lined up"
    return f"the target is {abs(d) * 100:.1f} cm {positive if d > 0 else negative}"


def goal_text(s: MoveState) -> str:
    if s.goal == "done":
        return "every skill in the plan is done"
    step = f"skill {s.skill + 1} of {s.n_skills}"
    if s.goal == "pick":
        return f"pick up the {display(s.obj)}, {step}"
    return f"put the {display(s.obj)} {RELATION_PHRASES[s.relation]} the {display(s.reference)}, {step}"


def height_text(s: MoveState) -> str:
    z = s.eef[2]
    travel, low = ("hover", "grasp") if s.goal == "pick" else ("carry", "release")
    dt = z - s.travel_z
    if abs(dt) <= CONFIG.DIRECTION_TRAVEL_Z_TOL_M:
        parts = [f"at the {travel} height"]
    else:
        parts = [f"{abs(dt) * 100:.1f} cm {'above' if dt > 0 else 'below'} the {travel} height"]
    dl = z - s.low_z
    parts.append(f"at the {low} height" if dl <= CONFIG.DIRECTION_LOW_Z_TOL_M else f"{dl * 100:.1f} cm above the {low} height")
    return ", ".join(parts)


def move_record(s: MoveState) -> str:
    """The MoveState as the short text record Laya reads in direction mode."""
    jaws = {"open": "open, holding nothing", "empty": "closed on nothing"}.get(s.jaws, f"closed on the {display(s.obj)}")
    lines = [
        f"Task: {s.instruction}",
        f"Goal: {goal_text(s)}.",
        f"Jaws: {jaws}.",
    ]
    z_cm = (s.eef[2] - TABLE_Z) * 100
    if s.goal == "done":
        lines.append(f"Gripper height: {z_cm:.1f} cm above the table.")
        return "\n".join(lines)
    dx, dy = s.offset()
    target = f"the {display(s.obj)}" if s.goal == "pick" else \
        f"the spot {RELATION_PHRASES[s.relation]} the {display(s.reference)}"
    forward_back = _axis_text(dx, "farther from the robot", "closer to the robot")
    left_right = _axis_text(dy, "to the robot's left", "to the robot's right")
    lines += [
        f"Gripper height: {z_cm:.1f} cm above the table, {height_text(s)}.",
        f"Target: {target}.",
        f"Forward or back: {forward_back}.",
        f"Left or right: {left_right}.",
        f"Planar distance to the target: {float(np.hypot(dx, dy)) * 100:.1f} cm.",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# Plan progress
# ------------------------------------------------------------------------------

class GoalTracker:
    """
    Which skill of the plan is in progress. A pick ends once the object is held at lift height; a place ends
    once the placement checkpoint saw the object at the spot. Losing the object during a place goes back to
    the pick of the same object.
    """

    def __init__(self, plan: TaskPlan):
        self.plan = plan
        self.skill = 0
        self.placed = False

    @property
    def done(self) -> bool:
        return self.skill >= len(self.plan.skills)

    def current(self) -> Optional[Skill]:
        return None if self.done else self.plan.skills[self.skill]

    def goal(self) -> str:
        sk = self.current()
        return "done" if sk is None else ("pick" if sk.name == "PICK" else "place")

    def mark_placed(self, ok: bool):
        self.placed = ok

    def update(self, jaws: str, eef_z: float):
        while not self.done:
            sk = self.plan.skills[self.skill]
            if sk.name == "PICK":
                if jaws == "holding" and eef_z >= CONFIG.ELEVATION_LIFT_MIN:
                    self.skill += 1
                    self.placed = False
                    continue
            elif self.placed:
                self.skill += 1
                self.placed = False
                continue
            elif jaws != "holding":
                self.skill -= 1   # PLACE always follows the PICK of the same object (planning.plan.parse_skills)
            break


def low_and_travel_z(goal: str, obj: str, grip_z: Optional[float] = None) -> Tuple[float, float]:
    """(low_z, travel_z) for a goal: grasp and hover height for a pick, release and carry height for a place.
    grip_z: the grip-site height measured when the jaws closed on the object (controller.grip_z). The release
    height is set from it when known, since the object can sit lower in the jaws than the grasp height implies."""
    grasp_z = OBJECT_CATALOG[obj]["grasp_z"]
    if goal == "place":
        base = grip_z if grip_z is not None else grasp_z
        return base + CONFIG.PLACE_RELEASE_CLEARANCE_M, CONFIG.ELEVATION_CARRY
    return grasp_z, CONFIG.ELEVATION_HOVER
