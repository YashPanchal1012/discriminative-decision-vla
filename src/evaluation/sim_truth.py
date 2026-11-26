"""
src/evaluation/sim_truth.py

Simulator ground truth for the results log: object and EEF poses, the gripper angle, and which
objects touch each jaw and the table. Used ONLY for scoring and offline labelling
(label_decisions.py). It is never passed to the VLM, Laya, the guard or the controller.
"""
from typing import Any, Dict, Iterable, Optional

import mujoco

# The SO-101 fixed jaw is part of the gripper base body; the moving jaw is its own body.
FIXED_JAW_BODY = "gripper0_right_right_gripper"
MOVING_JAW_BODY = "gripper0_right_moving_jaw"
TABLE_BODY = "table"


def _body_id(model, name: str) -> Optional[int]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return bid if bid >= 0 else None


def object_body_name(model, name: str) -> Optional[str]:
    """Body of a catalog object ('red_cube' -> 'red_cube_main'; the single-cube Lift scene uses 'cube_main')."""
    for body in (f"{name}_main", "cube_main"):
        if _body_id(model, body) is not None:
            return body
    return None


def sim_ground_truth(sim, site_id: int, object_names: Iterable[str], gripper_qpos: float) -> Dict[str, Any]:
    """
    {
      "eef_xyz": [x, y, z],
      "gripper_qpos": rad,
      "objects": {name: [x, y, z]},
      "contacts": {name: {"fixed_jaw": bool, "moving_jaw": bool, "table": bool}},
      "held": [names touching both jaws],
    }
    """
    model, data = sim.model._model, sim.data._data
    fixed, moving, table = (_body_id(model, n) for n in (FIXED_JAW_BODY, MOVING_JAW_BODY, TABLE_BODY))

    body_of: Dict[int, str] = {}
    objects: Dict[str, Any] = {}
    for name in object_names:
        body = object_body_name(model, name)
        if body is None:
            continue
        bid = _body_id(model, body)
        body_of[bid] = name
        objects[name] = [round(float(v), 4) for v in data.xpos[bid]]

    contacts = {name: {"fixed_jaw": False, "moving_jaw": False, "table": False} for name in objects}
    part = {fixed: "fixed_jaw", moving: "moving_jaw", table: "table"}
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        for ob, other in ((b1, b2), (b2, b1)):
            if ob in body_of and other in part:
                contacts[body_of[ob]][part[other]] = True

    eef = data.site_xpos[site_id]
    return {
        "eef_xyz": [round(float(v), 4) for v in eef],
        "gripper_qpos": round(float(gripper_qpos), 4),
        "objects": objects,
        "contacts": contacts,
        "held": [n for n, c in contacts.items() if c["fixed_jaw"] and c["moving_jaw"]],
    }
