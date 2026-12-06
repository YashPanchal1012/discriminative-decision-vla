"""
Task plans: what the robot should do, as a list of skills expanded into executable steps.

  1. The VLM turns the instruction into SKILLS with object arguments, e.g.
     [PICK(red_cube), PLACE(red_cube, blue_cube, left_of)]. parse_skills() validates them.
  2. expand_plan() turns skills into ordered STEPS:
       PICK  -> APPROACH, DESCEND, GRASP, LIFT
       PLACE -> TRANSPORT, LOWER, RELEASE
     then DONE. Placement points are computed from the grounded object positions. A point outside the arm's
     reach moves to the nearest reachable point, unless the object would overlap another one there; then the
     task is refused with UnreachablePlacement instead of placing the object somewhere the instruction did
     not ask for.

Spatial relations use the ROBOT'S frame: the base sits at X = -0.52 m looking along +X over the table, so
its left is +Y, its right is -Y, "in front of" is closer to the robot (-X) and "behind" is farther (+X).
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..catalog import OBJECT_CATALOG, display
from ..config import CONFIG, clamp_to_reach

# Unit direction (dx, dy) in the world frame; None = "near" (the side of the reference facing the object)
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
    """A VLM task plan that is malformed or cannot be executed."""


class UnreachablePlacement(PlanError):
    """A placement spot outside the arm's reach whose nearest reachable point would overlap another object.
    The plan itself is fine; the task cannot be done as asked, so asking the VLM again would not help."""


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
    key: str = ""                              # unique name, e.g. "GRASP_RED_CUBE"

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


@dataclass
class TaskPlan:
    instruction: str
    skills: List[Skill]
    steps: List[Step]
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return " -> ".join(s.describe() for s in self.skills)


# ------------------------------------------------------------------------------
# Validation and expansion
# ------------------------------------------------------------------------------

def normalize_relation(rel: Any) -> str:
    r = str(rel or "").strip().lower().replace(" ", "_").replace("-", "_")
    r = _RELATION_SYNONYMS.get(r, r)
    if r not in RELATIONS:
        raise PlanError(f"unknown spatial relation '{rel}' (allowed: {', '.join(RELATIONS)})")
    return r


def _skill_from_text(text: str, available_objects: List[str]) -> Optional[Dict[str, Any]]:
    """
    Reads a skill written as text instead of a JSON object, which smaller models do:
    "PICK red_cube", "PICK(red_cube)", "PLACE red_cube left_of blue_cube", "PLACE(red_cube, blue_cube, left_of)".
    The first object named is the one moved, the second is the reference. None if it does not read cleanly.
    """
    tokens = re.findall(r"[A-Za-z_]+", text)
    if not tokens:
        return None
    name = tokens[0].upper()
    objs = [t.lower() for t in tokens[1:] if t.lower() in available_objects]
    if name == "PICK" and len(objs) == 1:
        return {"skill": "PICK", "object": objs[0]}
    if name == "PLACE" and len(objs) == 2:
        for t in tokens[1:]:
            if t.lower() not in available_objects:
                try:
                    return {"skill": "PLACE", "object": objs[0], "reference": objs[1],
                            "relation": normalize_relation(t)}
                except PlanError:
                    continue
    return None


def parse_skills(data: Dict[str, Any], available_objects: List[str]) -> List[Skill]:
    """Validates the VLM's skill list. Raises PlanError with a readable reason."""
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
        if isinstance(raw, str):
            raw = _skill_from_text(raw, available_objects) or raw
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
    refuse_unreachable: bool = True,
) -> Tuple[Tuple[float, float], List[str]]:
    """
    Placement point for `obj` relative to `reference`.
    Center distance = half-extent(reference) + half-extent(obj) + PLACE_GAP_M along the relation direction.
    "near" uses the side of the reference that faces the object's current position.

    A point outside the reach region moves to the nearest reachable point. If the object would overlap another
    object there, which is how a spot "behind" a cube at the far edge of reach ended up on that cube
    (log.md Challenges 60, 62 and 63), raises UnreachablePlacement instead. refuse_unreachable=False keeps the
    clamped point, for offline labelling that rebuilds a plan a run actually executed.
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
    shift = float(np.linalg.norm(clamped - xy))
    if shift > 1e-6:
        blocker = next((other for other, oxy in positions.items() if other != obj and
                        float(np.linalg.norm(np.array(oxy, dtype=float) - clamped))
                        < OBJECT_CATALOG[other]["half_extent"] + OBJECT_CATALOG[obj]["half_extent"]), None)
        if blocker is not None and refuse_unreachable:
            raise UnreachablePlacement(
                f"the spot {RELATION_PHRASES[relation]} the {display(reference)} is {shift * 1000:.0f} mm "
                f"outside the arm's reach, and the nearest reachable spot would overlap the {display(blocker)}"
            )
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
    refuse_unreachable: bool = True,
) -> TaskPlan:
    """Expands skills into executable steps, computing placement points from grounded positions.
    refuse_unreachable: see compute_place_xy; offline labelling passes False."""
    steps: List[Step] = []
    warnings: List[str] = []
    sim_positions = dict(positions)  # where placed objects will end up, for later skills
    for sk in skills:
        if sk.obj not in sim_positions:
            raise PlanError(f"object '{sk.obj}' has not been located on the table")
        if sk.name == "PICK":
            steps += [Step(kind, sk.obj) for kind in PICK_STEP_KINDS]
        else:
            place_xy, w = compute_place_xy(sk.obj, sk.reference, sk.relation, sim_positions, refuse_unreachable)
            warnings += w
            steps += [Step(kind, sk.obj, sk.reference, sk.relation, place_xy) for kind in PLACE_STEP_KINDS]
            sim_positions[sk.obj] = place_xy

    last = skills[-1]
    steps.append(Step("DONE", last.obj, last.reference, last.relation, final_skill=last.name))

    # Unique, descriptive step keys (they double as Laya option labels)
    seen: Dict[str, int] = {}
    for st in steps:
        base = "DONE" if st.kind == "DONE" else f"{st.kind}_{st.obj.upper()}"
        seen[base] = seen.get(base, 0) + 1
        st.key = base if seen[base] == 1 else f"{base}_{seen[base]}"

    return TaskPlan(instruction=instruction, skills=skills, steps=steps, warnings=warnings)


def sibling_step(plan: TaskPlan, idx: int, kind: str) -> Optional[int]:
    """Index of the nearest step of `kind` at or before idx for the same object."""
    obj = plan.steps[idx].obj
    for j in range(idx, -1, -1):
        if plan.steps[j].kind == kind and plan.steps[j].obj == obj:
            return j
    return None


# ------------------------------------------------------------------------------
# Instructions
# ------------------------------------------------------------------------------

def default_instruction(target: str) -> str:
    """Pick-and-lift instruction for a target named by color or object word ("red", "pen", "soda")."""
    t = target.lower()
    if "pen" in t or "yellow" in t:
        return "Pick up the yellow pen and lift it up"
    if "can" in t or "soda" in t or "coke" in t:
        return "Pick up the soda can and lift it up"
    if "green" in t:
        return "Pick up the green cube and lift it up"
    if "blue" in t:
        return "Pick up the blue cube and lift it up"
    return "Pick up the red cube and lift it up"


def random_instruction(rng, objects: List[str], place_fraction: float = 0.6) -> str:
    """A pick or pick-and-place instruction over `objects` with varied wording, for training episodes."""
    obj = rng.choice(objects)
    others = [o for o in objects if o != obj]
    if others and rng.random() < place_fraction:
        ref, rel = rng.choice(others), rng.choice(list(RELATION_PHRASES))
        template = rng.choice(["Put the {o} {r} the {f}", "Place the {o} {r} the {f}", "Move the {o} {r} the {f}"])
        return template.format(o=display(obj), r=RELATION_PHRASES[rel], f=display(ref))
    return rng.choice(["Pick up the {o}", "Lift the {o}", "Grab the {o} and lift it"]).format(o=display(obj))


def parse_instruction(text: str) -> Optional[Dict[str, Any]]:
    """
    Reads the task from instruction text written with the catalog's display names:
    {"skill": "PICK", "object"} or {"skill": "PLACE", "object", "reference", "relation"}; None if unclear.
    Used by the mock VLM and by the episode success check, never by the live pipeline's real VLM path.
    """
    t = " ".join(str(text or "").lower().split())
    found = sorted((m.start(), name) for name, spec in OBJECT_CATALOG.items()
                   for m in re.finditer(re.escape(spec["display"]), t))
    objects = [name for _, name in found]
    relation = None
    for rel, phrase in sorted(RELATION_PHRASES.items(), key=lambda kv: -len(kv[1])):
        if re.search(r"\b" + re.escape(phrase) + r"\b", t):
            relation = rel
            break
    if relation and len(objects) == 2 and objects[0] != objects[1]:
        return {"skill": "PLACE", "object": objects[0], "reference": objects[1], "relation": relation}
    if relation is None and len(set(objects)) == 1:
        return {"skill": "PICK", "object": objects[0]}
    return None
