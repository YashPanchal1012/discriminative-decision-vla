"""
src/planning/task_plan.py

Task-level planning structures for multi-task manipulation.

Flow:
  1. System 2 (VLM) turns the instruction + camera views into a short list of SKILLS
     with object arguments, e.g.  [PICK(red_cube), PLACE(red_cube, blue_cube, left_of)].
  2. expand_plan() turns skills into an ordered list of executable STEPS
     (PICK -> APPROACH, DESCEND, GRASP, LIFT;  PLACE -> TRANSPORT, LOWER, RELEASE;  then DONE),
     computing placement points geometrically from grounded object positions.
  3. build_decision_options() generates, for the current step pointer, a small set of
     Laya choice options whose criteria are written from each step's precondition.
     Laya (System 1) therefore works on any task without fixed primitive labels.

Spatial relations are interpreted in the ROBOT'S frame: the robot base sits at X = -0.52 m
looking along +X over the table, so its left is +Y, its right is -Y, "in front of" is closer
to the robot (-X), and "behind" is farther from the robot (+X).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

try:
    from config import CONFIG, clamp_to_reach
except ImportError:
    from src.config import CONFIG, clamp_to_reach


# ------------------------------------------------------------------------------
# Object catalog (names the VLM must use) and spatial relations
# ------------------------------------------------------------------------------

OBJECT_CATALOG: Dict[str, Dict[str, Any]] = {
    "red_cube":   {"color": "red",    "display": "red cube",    "half_extent": 0.020, "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "green_cube": {"color": "green",  "display": "green cube",  "half_extent": 0.020, "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "blue_cube":  {"color": "blue",   "display": "blue cube",   "half_extent": 0.020, "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "yellow_pen": {"color": "yellow", "display": "yellow pen",  "half_extent": 0.0605, "grasp_z": CONFIG.ELEVATION_GRASP_PEN},  # 121 mm marker mesh
    "soda_can":   {"color": "soda",   "display": "soda can",    "half_extent": 0.017, "grasp_z": CONFIG.ELEVATION_GRASP_CAN},   # 34 mm can mesh
}

ENV_OBJECTS: Dict[str, List[str]] = {
    "single": ["red_cube"],
    "multi": list(OBJECT_CATALOG.keys()),
}

# Unit direction (dx, dy) in world frame; None = "near" (side of the reference facing the moved object)
RELATIONS: Dict[str, Optional[Tuple[float, float]]] = {
    "near": None,
    "left_of": (0.0, 1.0),
    "right_of": (0.0, -1.0),
    "in_front_of": (-1.0, 0.0),
    "behind": (1.0, 0.0),
}

RELATION_PHRASES: Dict[str, str] = {
    "near": "next to",
    "left_of": "to the left of",
    "right_of": "to the right of",
    "in_front_of": "in front of",
    "behind": "behind",
}

_RELATION_SYNONYMS: Dict[str, str] = {
    "next_to": "near", "close_to": "near", "beside": "near", "by": "near", "adjacent_to": "near",
    "left": "left_of", "to_the_left_of": "left_of",
    "right": "right_of", "to_the_right_of": "right_of",
    "front": "in_front_of", "front_of": "in_front_of",
    "back": "behind", "back_of": "behind", "behind_of": "behind",
}

PICK_STEP_KINDS = ["APPROACH", "DESCEND", "GRASP", "LIFT"]
PLACE_STEP_KINDS = ["TRANSPORT", "LOWER", "RELEASE"]


class PlanError(ValueError):
    """Raised when a VLM task plan is malformed or not executable."""


def display(obj: str) -> str:
    return OBJECT_CATALOG[obj]["display"]


def random_instruction(rng, objects: List[str], place_fraction: float = 0.6) -> str:
    """A pick or pick-and-place instruction over `objects` with varied wording, for training episodes."""
    obj = rng.choice(objects)
    others = [o for o in objects if o != obj]
    if others and rng.random() < place_fraction:
        ref, rel = rng.choice(others), rng.choice(list(RELATION_PHRASES))
        template = rng.choice(["Put the {o} {r} the {f}", "Place the {o} {r} the {f}", "Move the {o} {r} the {f}"])
        return template.format(o=display(obj), r=RELATION_PHRASES[rel], f=display(ref))
    return rng.choice(["Pick up the {o}", "Lift the {o}", "Grab the {o} and lift it"]).format(o=display(obj))


def normalize_relation(rel: Any) -> str:
    r = str(rel or "").strip().lower().replace(" ", "_").replace("-", "_")
    r = _RELATION_SYNONYMS.get(r, r)
    if r not in RELATIONS:
        raise PlanError(f"unknown spatial relation '{rel}' (allowed: {', '.join(RELATIONS)})")
    return r


# ------------------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------------------

@dataclass
class Skill:
    name: str                          # "PICK" | "PLACE"
    obj: str
    reference: Optional[str] = None    # PLACE only
    relation: Optional[str] = None     # PLACE only

    def describe(self) -> str:
        if self.name == "PICK":
            return f"PICK({self.obj})"
        return f"PLACE({self.obj} {self.relation} {self.reference})"


@dataclass
class Step:
    kind: str                                  # APPROACH ... RELEASE | DONE
    obj: str
    reference: Optional[str] = None
    relation: Optional[str] = None
    place_xy: Optional[Tuple[float, float]] = None
    final_skill: Optional[str] = None          # DONE only: "PICK" or "PLACE"
    key: str = ""

    @property
    def place_desc(self) -> str:
        return f"the spot {RELATION_PHRASES[self.relation]} the {display(self.reference)}"

    @property
    def target_desc(self) -> str:
        """What the planar-error telemetry for this step is measured against."""
        if self.kind in PLACE_STEP_KINDS:
            return self.place_desc
        return f"the {display(self.obj)}"

    def target_xy(self, positions: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if self.kind in PLACE_STEP_KINDS:
            return self.place_xy
        return positions.get(self.obj)

    def precondition(self) -> str:
        """Natural-language state in which this step is the right one to execute next (Laya criterion)."""
        o = f"the {display(self.obj)}"
        tol_mm = CONFIG.ALIGN_TOLERANCE_M * 1000
        if self.kind == "APPROACH":
            return (f"The jaws are open and hold nothing, and the gripper is not yet positioned above {o} "
                    f"(planar error to {o} above {tol_mm:.0f} mm, or the arm is parked).")
        if self.kind == "DESCEND":
            return (f"The jaws are open and hold nothing, and the gripper hovers directly above {o} "
                    f"(planar error under {tol_mm:.0f} mm, EEF Z near {CONFIG.ELEVATION_HOVER:.2f} m).")
        if self.kind == "GRASP":
            return (f"The open jaws are lowered to grasp height around {o} "
                    f"(EEF Z near {OBJECT_CATALOG[self.obj]['grasp_z']:.3f} m), with {o} between them.")
        if self.kind == "LIFT":
            return (f"The jaws are clamped on {o}, which still rests on the table "
                    f"(EEF Z below {CONFIG.ELEVATION_LIFT_MIN:.3f} m).")
        if self.kind == "TRANSPORT":
            return (f"{o.capitalize()} is clamped in the jaws and lifted off the table "
                    f"(EEF Z at or above {CONFIG.ELEVATION_LIFT_MIN:.3f} m), but the gripper is not yet above "
                    f"{self.place_desc} (planar error to it above {tol_mm:.0f} mm).")
        if self.kind == "LOWER":
            return (f"{o.capitalize()} is clamped in the jaws, lifted in the air, and positioned directly above "
                    f"{self.place_desc} (planar error to it under {tol_mm:.0f} mm).")
        if self.kind == "RELEASE":
            return (f"{o.capitalize()} is clamped in the jaws and lowered so it touches the table at "
                    f"{self.place_desc}.")
        if self.kind == "DONE":
            if self.final_skill == "PLACE":
                return (f"{o.capitalize()} rests on the table {RELATION_PHRASES[self.relation]} the "
                        f"{display(self.reference)}, and the jaws are open and away from it. The task is complete.")
            return (f"The jaws are clamped on {o}, which is held lifted off the table "
                    f"(EEF Z at or above {CONFIG.ELEVATION_LIFT_MIN:.3f} m). The task is complete.")
        raise ValueError(f"unknown step kind {self.kind}")


RECOVER_KEY = "RECOVER"
REPLAN_KEY = "REPLAN"
RECOVER_CRITERION = (
    "A failure occurred: the jaws are closed with nothing between them, or the object being manipulated "
    "was dropped, slipped out of the jaws, or was knocked away."
)
REPLAN_CRITERION = (
    "The scene does not match the plan: a different object than planned is in the jaws, or an object "
    "the plan needs is missing from the table."
)


@dataclass
class TaskPlan:
    instruction: str
    skills: List[Skill]
    steps: List[Step]
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return " -> ".join(s.describe() for s in self.skills)


# ------------------------------------------------------------------------------
# Parsing, validation, expansion
# ------------------------------------------------------------------------------

def parse_skills(data: Dict[str, Any], available_objects: List[str]) -> List[Skill]:
    """Validates the VLM's skill list. Raises PlanError with a human-readable reason."""
    if not isinstance(data, dict):
        raise PlanError("planner output is not a JSON object")
    if data.get("feasible") is False:
        raise PlanError(f"planner judged the task infeasible: {data.get('reason', 'no reason given')}")
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise PlanError("planner output has no 'steps' list")
    if len(raw_steps) > 8:
        raise PlanError(f"plan has {len(raw_steps)} skills; at most 8 are allowed")

    def _obj(value: Any, field_name: str) -> str:
        o = str(value or "").strip().lower().replace(" ", "_")
        if o not in available_objects:
            raise PlanError(f"{field_name} '{value}' is not one of the available objects {available_objects}")
        return o

    skills: List[Skill] = []
    held: Optional[str] = None
    for i, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            raise PlanError(f"skill #{i + 1} is not an object")
        name = str(raw.get("skill", "")).strip().upper()
        if name == "PICK":
            obj = _obj(raw.get("object"), f"skill #{i + 1} object")
            if held is not None:
                raise PlanError(f"skill #{i + 1} PICK({obj}) while already holding {held}")
            skills.append(Skill("PICK", obj))
            held = obj
        elif name == "PLACE":
            obj = _obj(raw.get("object"), f"skill #{i + 1} object")
            ref = _obj(raw.get("reference"), f"skill #{i + 1} reference")
            if held != obj:
                raise PlanError(f"skill #{i + 1} PLACE({obj}) but the held object is {held or 'nothing'}")
            if ref == obj:
                raise PlanError(f"skill #{i + 1} places {obj} relative to itself")
            skills.append(Skill("PLACE", obj, ref, normalize_relation(raw.get("relation"))))
            held = None
        else:
            raise PlanError(f"skill #{i + 1} has unknown skill '{raw.get('skill')}' (allowed: PICK, PLACE)")
    return skills


def compute_place_xy(
    obj: str,
    reference: str,
    relation: str,
    positions: Dict[str, Tuple[float, float]],
) -> Tuple[Tuple[float, float], List[str]]:
    """
    Placement point for `obj` relative to `reference`.
    Center distance = half-extent(reference) + half-extent(obj) + PLACE_GAP_M along the relation direction.
    "near" uses the side of the reference that faces the object's current position.
    """
    warnings: List[str] = []
    if reference not in positions:
        raise PlanError(f"reference object '{reference}' has not been located on the table")
    ref_xy = np.array(positions[reference], dtype=float)

    vec = RELATIONS[relation]
    if vec is None:
        obj_xy = positions.get(obj)
        d = (np.array(obj_xy, dtype=float) - ref_xy) if obj_xy is not None else np.array([-1.0, 0.0])
        n = float(np.linalg.norm(d))
        direction = d / n if n > 1e-3 else np.array([-1.0, 0.0])
    else:
        direction = np.array(vec, dtype=float)

    dist = OBJECT_CATALOG[reference]["half_extent"] + OBJECT_CATALOG[obj]["half_extent"] + CONFIG.PLACE_GAP_M
    xy = ref_xy + direction * dist

    clamped = np.array(clamp_to_reach(float(xy[0]), float(xy[1])))
    if np.linalg.norm(clamped - xy) > 1e-6:
        warnings.append(
            f"placement point ({xy[0]:.3f}, {xy[1]:.3f}) is outside the reliable reach region; "
            f"clamped to ({clamped[0]:.3f}, {clamped[1]:.3f})"
        )
        xy = clamped

    for other, oxy in positions.items():
        if other in (obj,):
            continue
        min_sep = OBJECT_CATALOG[other]["half_extent"] + OBJECT_CATALOG[obj]["half_extent"] + 0.010
        sep = float(np.linalg.norm(np.array(oxy) - xy))
        if sep < min_sep:
            warnings.append(f"placement point is only {sep * 1000:.0f} mm from the {display(other)} (may collide)")

    return (float(xy[0]), float(xy[1])), warnings


def expand_plan(
    instruction: str,
    skills: List[Skill],
    positions: Dict[str, Tuple[float, float]],
) -> TaskPlan:
    """Expands skills into executable steps, computing placement points from grounded positions."""
    steps: List[Step] = []
    warnings: List[str] = []
    sim_positions = dict(positions)  # track where placed objects will end up for later skills
    for sk in skills:
        if sk.obj not in sim_positions:
            raise PlanError(f"object '{sk.obj}' has not been located on the table")
        if sk.name == "PICK":
            steps += [Step(kind, sk.obj) for kind in PICK_STEP_KINDS]
        else:
            place_xy, w = compute_place_xy(sk.obj, sk.reference, sk.relation, sim_positions)
            warnings += w
            steps += [Step(kind, sk.obj, sk.reference, sk.relation, place_xy) for kind in PLACE_STEP_KINDS]
            sim_positions[sk.obj] = place_xy

    last = skills[-1]
    steps.append(Step("DONE", last.obj, last.reference, last.relation, final_skill=last.name))

    # Unique, descriptive Laya option keys
    seen: Dict[str, int] = {}
    for st in steps:
        base = "DONE" if st.kind == "DONE" else f"{st.kind}_{st.obj.upper()}"
        seen[base] = seen.get(base, 0) + 1
        st.key = base if seen[base] == 1 else f"{base}_{seen[base]}"

    return TaskPlan(instruction=instruction, skills=skills, steps=steps, warnings=warnings)


# ------------------------------------------------------------------------------
# Laya option window
# ------------------------------------------------------------------------------

def build_decision_options(plan: TaskPlan, pointer: int) -> Tuple[Dict[str, str], Dict[str, Tuple[str, int]]]:
    """
    Builds Laya choice criteria for the current step pointer.

    Options: previous step (redo), current step, next step, RECOVER, REPLAN.
    Returns (criteria: key -> precondition text, actions: key -> ("step", index) | ("recover", -1) | ("replan", -1)).
    """
    criteria: Dict[str, str] = {}
    actions: Dict[str, Tuple[str, int]] = {}
    for idx in (pointer - 1, pointer, pointer + 1):
        if 0 <= idx < len(plan.steps):
            st = plan.steps[idx]
            criteria[st.key] = st.precondition()
            actions[st.key] = ("step", idx)
    criteria[RECOVER_KEY] = RECOVER_CRITERION
    actions[RECOVER_KEY] = ("recover", -1)
    criteria[REPLAN_KEY] = REPLAN_CRITERION
    actions[REPLAN_KEY] = ("replan", -1)
    return criteria, actions


# ------------------------------------------------------------------------------
# VLM task-planning prompt
# ------------------------------------------------------------------------------

def build_task_planning_prompt(instruction: str, available_objects: List[str]) -> str:
    objs = "\n".join(f'- "{o}": {display(o)}' for o in available_objects)
    rels = ", ".join(f'"{r}"' for r in RELATIONS)
    return f"""You are the task planner for an SO-101 robotic arm working on a tabletop.
You are given two camera views of the table (Camera View 1: side profile, Camera View 2: overhead birdview)
and a task instruction. Break the task into a short sequence of skills the robot can execute.

Objects on the table (use these exact names):
{objs}

Available skills:
- {{"skill": "PICK", "object": <name>}}
    Grasp the object from the table and lift it. The gripper must be empty.
- {{"skill": "PLACE", "object": <name>, "reference": <name>, "relation": <relation>}}
    Put the currently held object down on the table relative to the reference object.
    Relations: {rels}.
    Relations are from the ROBOT'S point of view: "left_of"/"right_of" are the robot's left/right,
    "in_front_of" is closer to the robot, "behind" is farther from the robot, "near" is simply next to it.

Rules:
- The robot holds at most one object; every PLACE must follow a PICK of the same object.
- A task that only asks to pick up / lift an object is a single PICK.
- "Move X close to / next to Y" is PICK X, then PLACE X near Y.
- If the task cannot be done with these skills and objects, set "feasible" to false and explain in "reason".

Task Instruction: "{instruction}"

Respond with valid JSON only:
{{
  "reasoning": "<one or two sentences on how the task decomposes>",
  "feasible": true,
  "reason": "",
  "steps": [ <skill objects in execution order> ]
}}
"""
