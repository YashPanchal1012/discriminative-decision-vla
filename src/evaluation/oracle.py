"""
src/evaluation/oracle.py

Labels a logged decision from simulator truth: which of the options shown to Laya was actually
the right next action. Used to build the labelled eval set (label_decisions.py).

Inputs per decision:
  plan     TaskPlan rebuilt from the logged skills with TRUE object positions at planning time,
           so placement targets come from where the reference really was, not where grounding put it
  pointer  the plan pointer when the decision was made (the option window is pointer-1 .. pointer+1)
  gt       ground_truth logged with the decision (evaluation/sim_truth.py)
  rest     true object positions at planning time (resting heights for the lift test)

The oracle works out which skill is in progress (scanning back from the last skill for the latest one
whose end state holds), then which step of that skill matches the scene. Facts that sit within a small
margin of a threshold are recorded in `ambiguous`, so borderline states can be scored separately.

Thresholds were measured with scripted episodes (log.md Challenge 50):
  servo angle   open 1.745, pre-shaped 0.785, clamped cube 0.36-0.48, can -0.04, pen -0.173,
                shut empty -0.174 rad. The pre-shaped jaws can already touch a cube on both sides,
                so "clamped" needs both jaw contacts AND an angle below CLAMP_Q_MAX.
  object height a clamped cube sits up to 10 mm above its resting height before LIFT; lifted
                objects are 60-90 mm up. LIFT_DZ_M = 25 mm separates them. A cube clamped by an edge
                can ride 44 mm up in the jaws, so at the release height it is still "lifted" and the
                label is LOWER, not RELEASE: the precondition text says the object touches the table.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from config import CONFIG
    from planning.task_plan import TaskPlan, OBJECT_CATALOG, RECOVER_KEY, REPLAN_KEY
except ImportError:
    from src.config import CONFIG
    from src.planning.task_plan import TaskPlan, OBJECT_CATALOG, RECOVER_KEY, REPLAN_KEY

CLAMP_Q_MAX = 0.65            # rad: both jaws touching and servo below this = clamped
LIFT_DZ_M = 0.025             # object this far above its resting height = lifted
MISSING_DZ_M = 0.05           # object this far below its resting height = fell off the table
GRASP_BAND_M = 0.030          # EEF within this above the object's grasp height = at grasp height
HOVER_BAND_M = CONFIG.HOVER_ELEVATION_TOLERANCE_M
ALIGN_TOL_M = CONFIG.ALIGN_TOLERANCE_M
PLACE_TOL_M = CONFIG.PLACE_TOLERANCE_M
NEAR_OBJECT_M = 0.040         # gripper this close (planar) to the object counts as "at it" (perception labels)

# A fact this close to its threshold makes the label ambiguous
ALIGN_MARGIN_M = 0.005
Z_MARGIN_M = 0.008
Q_MARGIN = 0.05


@dataclass
class Label:
    target: Optional[str]       # option key Laya should pick; None when out of window
    outcome: str                # "step" | "recover" | "replan" | "out_of_window"
    true_step: Optional[int]    # plan step index matching the scene (None for recover/replan)
    reason: str
    ambiguous: List[str] = field(default_factory=list)


class Scene:
    """Facts about one ground-truth snapshot. Each test notes when it was close to its threshold."""

    def __init__(self, gt: Dict[str, Any], rest: Dict[str, List[float]]):
        self.eef = np.asarray(gt["eef_xyz"], dtype=float)
        self.q = float(gt["gripper_qpos"])
        self.objects = {k: np.asarray(v, dtype=float) for k, v in gt["objects"].items()}
        self.touching_both = set(gt.get("held") or [])
        self.rest = {k: np.asarray(v, dtype=float) for k, v in rest.items()}
        self.ambiguous: List[str] = []

    def _flag(self, value: float, threshold: float, margin: float, what: str) -> None:
        if abs(value - threshold) < margin:
            note = f"{what} ({value:.3f} vs {threshold:.3f})"
            if note not in self.ambiguous:
                self.ambiguous.append(note)

    def clamped(self, o: str) -> bool:
        if o not in self.touching_both:
            return False
        self._flag(self.q, CLAMP_Q_MAX, Q_MARGIN, "servo angle near the clamp cutoff")
        return self.q < CLAMP_Q_MAX

    def clamped_objects(self) -> List[str]:
        return [o for o in self.touching_both if self.clamped(o)]

    def jaws_open(self) -> bool:
        self._flag(self.q, CLAMP_Q_MAX, Q_MARGIN, "servo angle near the clamp cutoff")
        return self.q >= CLAMP_Q_MAX

    def dz(self, o: str) -> float:
        return float(self.objects[o][2] - self.rest[o][2])

    def lifted(self, o: str) -> bool:
        d = self.dz(o)
        self._flag(d, LIFT_DZ_M, Z_MARGIN_M, f"{o} height near the lift cutoff")
        return d > LIFT_DZ_M

    def missing(self, o: str) -> bool:
        return o not in self.objects or o not in self.rest or self.dz(o) < -MISSING_DZ_M

    def eef_nearer_target_than_rest(self, o: str, xy) -> bool:
        """Gripper closer to the placement spot than to where `o` started: tells RELEASE from LIFT.
        Uses the gripper, not the object origin, which can sit ~30 mm from the grasp point (pen)."""
        to_target = float(np.linalg.norm(self.eef[:2] - np.asarray(xy, dtype=float)))
        return to_target < float(np.linalg.norm(self.eef[:2] - self.rest[o][:2]))

    def eef_aligned(self, xy, what: str) -> bool:
        d = float(np.linalg.norm(self.eef[:2] - np.asarray(xy, dtype=float)))
        self._flag(d, ALIGN_TOL_M, ALIGN_MARGIN_M, f"planar error to {what} near tolerance")
        return d < ALIGN_TOL_M

    def object_at(self, o: str, xy) -> bool:
        d = float(np.linalg.norm(self.objects[o][:2] - np.asarray(xy, dtype=float)))
        self._flag(d, PLACE_TOL_M, ALIGN_MARGIN_M, f"{o} distance to the placement spot near tolerance")
        return d < PLACE_TOL_M

    def eef_z(self) -> float:
        return float(self.eef[2])


def skill_spans(plan: TaskPlan) -> List[List[int]]:
    """Step indices of each skill, in order (expand_plan emits PICK = 4 steps, PLACE = 3, then DONE)."""
    spans, i = [], 0
    for sk in plan.skills:
        n = 4 if sk.name == "PICK" else 3
        spans.append(list(range(i, i + n)))
        i += n
    return spans


def _true_state(plan: TaskPlan, s: Scene) -> Tuple[str, Optional[int], str]:
    """(kind, step index, reason) for the scene, ignoring the option window."""
    skills, spans = plan.skills, skill_spans(plan)
    n = len(skills)

    def target(k: int):
        return plan.steps[spans[k][0]].place_xy

    def done(k: int) -> bool:
        sk = skills[k]
        if s.missing(sk.obj):
            return False
        if sk.name == "PICK":
            return s.clamped(sk.obj) and s.lifted(sk.obj)
        return not s.clamped(sk.obj) and not s.lifted(sk.obj) and s.object_at(sk.obj, target(k))

    current = 0
    for k in range(n - 1, -1, -1):
        if done(k):
            current = k + 1
            break

    if current == n:
        last = skills[-1]
        if last.name == "PLACE":
            o = last.obj
            d = float(np.linalg.norm(s.eef[:2] - s.objects[o][:2]))
            if d < NEAR_OBJECT_M and s.eef_z() < CONFIG.ELEVATION_HOVER - HOVER_BAND_M:
                s.ambiguous.append("placed, but the gripper is still down at the object")
        return "step", len(plan.steps) - 1, "the final skill's end state holds"

    sk, idx = skills[current], spans[current]
    o = sk.obj
    others = [x for x in s.clamped_objects() if x != o]
    if others:
        return "replan", None, f"holding {others[0]} instead of {o}"
    # REPLAN criterion: "an object the plan needs is missing from the table", for the rest of the plan,
    # not just the current skill (a reference knocked off during PICK already makes the plan unfinishable)
    for later in skills[current:]:
        for needed in (later.obj, later.reference):
            if needed and s.missing(needed):
                return "replan", None, f"{needed} is off the table"

    if sk.name == "PICK":
        if s.clamped(o):
            nxt = current + 1
            if (nxt < n and skills[nxt].name == "PLACE" and skills[nxt].obj == o
                    and s.eef_nearer_target_than_rest(o, target(nxt))):
                return "step", spans[nxt][2], f"{o} clamped and lowered at the placement spot"
            return "step", idx[3], f"{o} clamped, not lifted"
        if not s.jaws_open():
            return "recover", None, "jaws closed with nothing between them"
        if not s.eef_aligned(s.objects[o][:2], o):
            return "step", idx[0], f"jaws open, not above {o}"
        z, grasp_z, hover = s.eef_z(), OBJECT_CATALOG[o]["grasp_z"], CONFIG.ELEVATION_HOVER
        s._flag(z, grasp_z + GRASP_BAND_M, Z_MARGIN_M, "EEF height near the grasp band")
        if z <= grasp_z + GRASP_BAND_M:
            return "step", idx[2], f"jaws open around {o} at grasp height"
        s._flag(z, hover - HOVER_BAND_M, Z_MARGIN_M, "EEF height near the hover band")
        s._flag(z, hover + HOVER_BAND_M, Z_MARGIN_M, "EEF height near the hover band")
        if abs(z - hover) < HOVER_BAND_M:
            return "step", idx[1], f"jaws open, hovering above {o}"
        if z > hover + HOVER_BAND_M:
            return "step", idx[0], f"jaws open above {o} but higher than hover"
        s.ambiguous.append(f"EEF between grasp and hover height (Z={z:.3f})")
        return "step", idx[1], f"jaws open above {o}, part-way down"

    # PLACE in progress: the PICK before it is done, so the object should be clamped and lifted
    if not (s.clamped(o) and s.lifted(o)):
        return "recover", None, f"{o} not held during placement"
    if s.eef_aligned(target(current), "the placement spot"):
        return "step", idx[1], f"{o} lifted above the placement spot"
    return "step", idx[0], f"{o} lifted, not above the placement spot"


def label_decision(plan: TaskPlan, pointer: int, gt: Dict[str, Any], rest: Dict[str, List[float]]) -> Label:
    """Maps the true state onto the option window shown to Laya (previous, current, next, RECOVER, REPLAN)."""
    s = Scene(gt, rest)
    kind, idx, reason = _true_state(plan, s)
    if kind == "recover":
        return Label(RECOVER_KEY, "recover", None, reason, s.ambiguous)
    if kind == "replan":
        return Label(REPLAN_KEY, "replan", None, reason, s.ambiguous)

    window = [i for i in (pointer - 1, pointer, pointer + 1) if 0 <= i < len(plan.steps)]
    if idx in window:
        return Label(plan.steps[idx].key, "step", idx, reason, s.ambiguous)
    focus = plan.steps[min(pointer, len(plan.steps) - 1)]
    if idx < window[0]:
        if plan.steps[idx].obj == focus.obj:
            return Label(RECOVER_KEY, "recover", idx,
                         f"{reason}; regressed past the window (RECOVER restarts at APPROACH)", s.ambiguous)
        return Label(REPLAN_KEY, "replan", idx, f"{reason}; an earlier object's skill was undone", s.ambiguous)
    return Label(None, "out_of_window", idx, f"{reason}; true step {plan.steps[idx].key} is past the window",
                 s.ambiguous)


def perception_truth(plan: TaskPlan, pointer: int, gt: Dict[str, Any], rest: Dict[str, List[float]]) -> Dict[str, Any]:
    """True values of the VLM's visual_state fields for the focus object (vlm_planner_engine schema)."""
    s = Scene(gt, rest)
    o = plan.steps[min(pointer, len(plan.steps) - 1)].obj
    if o not in s.objects or o not in s.rest:
        return {}
    clamped_any = bool(s.clamped_objects())
    held = s.clamped(o)
    lifted = s.lifted(o)
    if clamped_any:
        gripper = "CLAMPED"
    elif s.jaws_open():
        gripper = "OPEN"
    else:
        gripper = "CLOSED"

    d = float(np.linalg.norm(s.eef[:2] - s.objects[o][:2]))
    z, grasp_z = s.eef_z(), OBJECT_CATALOG[o]["grasp_z"]
    if held and lifted:
        relation = "LIFTED_WITH_OBJECT"
    elif gripper == "CLOSED" and d < NEAR_OBJECT_M and z < CONFIG.ELEVATION_HOVER - HOVER_BAND_M:
        relation = "MISSED_OBJECT"
    elif d < ALIGN_TOL_M and z <= grasp_z + GRASP_BAND_M:
        relation = "AT_OBJECT_LEVEL"
    elif d < ALIGN_TOL_M:
        relation = "HOVERING_ABOVE_OBJECT"
    else:
        relation = "AWAY_FROM_OBJECT"
    return {
        "focus_object": o,
        "gripper_status": gripper,
        "arm_relation_to_object": relation,
        "object_grasped": held,
        "object_on_table": not lifted,
        "ambiguous": s.ambiguous,
    }
