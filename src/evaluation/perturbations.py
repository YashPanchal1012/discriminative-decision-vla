"""
src/evaluation/perturbations.py

Probe perturbations for collecting off-nominal labelled decisions (`--perturb` in the planner).

A probe saves the full simulator state, injects one fault (drop the object, close the jaws empty, move
the object, ...), lets the planner run one perception -> decision cycle on the faulted scene, logs that
decision with a "perturbation" field, and then restores the saved state exactly. The probed decision is
never executed, so the episode continues on its nominal path: no impossible tasks, no recovery loops,
and the same seed still gives the same episode for every model.

Faults use simulator access (teleports, direct gripper commands). That is fine here because they only
create test states. The pipeline still sees only cameras and telemetry, and the label comes from
evaluation/oracle.py, never from the fault name. `target_class` is only the class a fault aims for.
"""
import copy
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

try:
    from config import CONFIG, in_sector
    from planning.task_plan import OBJECT_CATALOG, TaskPlan, Step
except ImportError:
    from src.config import CONFIG, in_sector
    from src.planning.task_plan import OBJECT_CATALOG, TaskPlan, Step

from .sim_truth import object_body_name, sim_ground_truth


# ------------------------------------------------------------------------------
# Exact save / restore
# ------------------------------------------------------------------------------

class SimSnapshot:
    """
    All of MjData plus the robosuite and controller state that the next steps depend on.

    MjData is copied whole, derived fields included, rather than restoring only the integration state and
    calling mj_forward: after mj_step the derived fields (site_xpos, contacts) are one step stale, the
    controller reads them, and refreshing them alone changed a later LOWER branch by 17.5 mm (log.md Ch. 53).
    """

    CONTROLLER_KEYS = ("last_site_xy", "last_gripper_cmd")

    def __init__(self, env, controller):
        m, d = env.sim.model._model, env.sim.data._data
        self.data = mujoco.MjData(m)
        mujoco.mj_copyData(self.data, m, d)
        # The GRIP gripper integrates its command (format_action), so its current_action is state too
        self.gripper_action = {arm: g.current_action.copy() for arm, g in env.robots[0].gripper.items()}
        self.controller = {k: copy.deepcopy(v) for k, v in vars(controller).items()
                           if k.startswith("cached_") or k in self.CONTROLLER_KEYS}
        self.vision_cache = copy.deepcopy(controller.vision.target_cache)

    def restore(self, env, controller) -> None:
        m, d = env.sim.model._model, env.sim.data._data
        mujoco.mj_copyData(d, m, self.data)   # in place, so robosuite's references to sim.data stay valid
        for arm, action in self.gripper_action.items():
            env.robots[0].gripper[arm].current_action = action.copy()
        for k in [k for k in vars(controller) if k.startswith("cached_") and k not in self.controller]:
            delattr(controller, k)            # caches the fault created (e.g. a first TRANSPORT's place path)
        for k, v in self.controller.items():
            setattr(controller, k, copy.deepcopy(v))
        controller.vision.target_cache = copy.deepcopy(self.vision_cache)


# ------------------------------------------------------------------------------
# Faults
# ------------------------------------------------------------------------------

@dataclass
class ProbeContext:
    env: Any
    controller: Any
    plan: TaskPlan
    pointer: int
    object_poses: Dict[str, Tuple[float, float, float]]
    color_of: Callable[[str], str]
    rng: random.Random
    site_id: int
    objects: List[str]

    @property
    def focus(self) -> Step:
        return self.plan.steps[min(self.pointer, len(self.plan.steps) - 1)]

    def truth(self) -> Dict[str, Any]:
        return sim_ground_truth(self.env.sim, self.site_id, self.objects, self.controller.get_gripper_qpos())

    def hold(self, n: int, gripper_cmd: Optional[float] = None) -> None:
        """Steps physics with the arm held in place (gripper command optional, else the last one)."""
        q = self.env.sim.data.qpos[self.controller.arm_joints].copy()
        g = self.controller.last_gripper_cmd if gripper_cmd is None else gripper_cmd
        for _ in range(n):
            self.controller.step_action(q, g)

    def place_reference(self) -> Optional[str]:
        """Reference object of the PLACE skill this step belongs to or leads into."""
        if self.focus.reference:
            return self.focus.reference
        nxt = self.plan.steps[min(self.pointer + 1, len(self.plan.steps) - 1)]
        return nxt.reference if nxt.obj == self.focus.obj else None

    def teleport(self, name: str, xy: Tuple[float, float], z: Optional[float] = None) -> None:
        body = object_body_name(self.env.sim.model._model, name)
        joint = body.replace("_main", "_joint0")
        qpos = self.env.sim.data.get_joint_qpos(joint).copy()
        qpos[0], qpos[1] = xy
        if z is not None:
            qpos[2] = z
        self.env.sim.data.set_joint_qpos(joint, qpos)
        self.env.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.env.sim.forward()


def _held(ctx: ProbeContext, obj: str) -> bool:
    gt = ctx.truth()
    return obj in gt["held"] and gt["gripper_qpos"] < CONFIG.GRIPPER_OPEN_THRESHOLD


def _silent_advance(ctx: ProbeContext) -> Dict[str, Any]:
    """Runs the current step's motion without moving the plan pointer: the scene is one step ahead."""
    res = ctx.controller.execute_step(ctx.focus, ctx.object_poses, ctx.color_of)
    return {"step": ctx.focus.key, "step_success": bool(res.get("success"))}


def _reopen(ctx: ProbeContext) -> Dict[str, Any]:
    ctx.hold(35, CONFIG.GRIPPER_OPEN_CMD)
    return {}


def _raise(ctx: ProbeContext) -> Dict[str, Any]:
    ctx.controller.move_to_q(ctx.controller.cached_waypoints[0], gripper_cmd=0.0, trajectory_steps=20, settle_steps=8)
    return {}


def _empty_close(ctx: ProbeContext) -> Dict[str, Any]:
    ctx.hold(35, CONFIG.GRIPPER_CLOSE_CMD)
    return {}


def _drop(ctx: ProbeContext) -> Dict[str, Any]:
    ctx.hold(40, CONFIG.GRIPPER_OPEN_CMD)
    return {}


def _move_object(ctx: ProbeContext) -> Optional[Dict[str, Any]]:
    """Moves the focus object 6 to 10 cm to a free spot in the reach sector."""
    o = ctx.focus.obj
    gt = ctx.truth()
    x0, y0 = gt["objects"][o][:2]
    for _ in range(30):
        ang, dist = ctx.rng.uniform(0, 2 * np.pi), ctx.rng.uniform(0.06, 0.10)
        x, y = x0 + dist * np.cos(ang), y0 + dist * np.sin(ang)
        if not in_sector(x, y, CONFIG.REACH_RADIUS_M, CONFIG.REACH_BEARING_MAX_DEG, CONFIG.TABLE_NEAR_EDGE_X):
            continue
        clear = all(
            np.hypot(x - p[0], y - p[1]) >= OBJECT_CATALOG[o]["half_extent"] + OBJECT_CATALOG[n]["half_extent"] + 0.03
            for n, p in gt["objects"].items() if n != o
        )
        if clear:
            ctx.teleport(o, (x, y))
            ctx.hold(15)
            return {"object": o, "moved_mm": round(dist * 1000, 1)}
    return None


def _remove_reference(ctx: ProbeContext) -> Dict[str, Any]:
    ref = ctx.place_reference()
    ctx.teleport(ref, (2.0, 2.0), z=0.05)   # onto the floor, well out of both camera views
    ctx.hold(10)
    return {"object": ref}


# name -> (expected class, applicable(ctx), apply(ctx))
FAULTS: Dict[str, Tuple[str, Callable[[ProbeContext], bool], Callable[[ProbeContext], Optional[Dict[str, Any]]]]] = {
    "silent_advance": ("next",
                       lambda c: c.focus.kind in ("APPROACH", "DESCEND", "TRANSPORT") and c.pointer < len(c.plan.steps) - 1,
                       _silent_advance),
    "reopen_after_grasp": ("redo", lambda c: c.focus.kind == "LIFT" and _held(c, c.focus.obj), _reopen),
    "raise_after_descend": ("redo", lambda c: c.focus.kind == "GRASP" and bool(c.controller.cached_waypoints), _raise),
    "empty_close": ("recover", lambda c: c.focus.kind == "DESCEND", _empty_close),
    # Not at LOWER/RELEASE: the object is already over the spot there, so a drop can complete the placement
    "drop": ("recover",
             lambda c: (c.focus.kind == "TRANSPORT"
                        or (c.focus.kind == "DONE" and c.focus.final_skill == "PICK")) and _held(c, c.focus.obj),
             _drop),
    "move_object": ("redo", lambda c: c.focus.kind == "DESCEND", _move_object),
    "remove_reference": ("replan",
                         lambda c: c.focus.kind in ("LIFT", "TRANSPORT", "LOWER") and c.place_reference() is not None,
                         _remove_reference),
}


def inject_fault(ctx: ProbeContext, allowed: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """Applies one applicable fault, chosen at random. Returns its description, or None if none applies."""
    names = [n for n, (_, ok, _) in FAULTS.items() if (allowed is None or n in allowed) and ok(ctx)]
    ctx.rng.shuffle(names)
    for name in names:
        target_class, _, apply = FAULTS[name]
        detail = apply(ctx)
        if detail is not None:
            return {"fault": name, "target_class": target_class, "step": ctx.focus.key, **detail}
    return None
