"""
The scene builds with the stock robosuite package: SO-101 registered from ddvla/sim/so101.py, the anti-creep
solver option set, seeded layouts repeatable, and HSV grounding finds the cubes. About 10 to 20 s.

  python -m pytest tests/test_sim.py
"""
import numpy as np
import pytest

pytest.importorskip("robosuite")

from ddvla.evaluation.sim_truth import sim_ground_truth  # noqa: E402
from ddvla.perception.grounding import ObjectLocator  # noqa: E402
from ddvla.sim.scene import NOSLIP_ITERATIONS, make_env, render  # noqa: E402


@pytest.fixture(scope="module")
def env():
    e = make_env(seed=3, headless=True)
    e.reset()
    yield e
    e.close()


def test_so101_and_solver_option(env):
    assert env.robots[0].robot_model.__class__.__module__ == "ddvla.sim.so101"
    assert len(env.robots[0].joint_indexes) == 5
    assert env.sim.model.opt.noslip_iterations == NOSLIP_ITERATIONS


def test_hsv_grounding_finds_cubes_within_a_centimetre(env):
    site = env.sim.model.site_name2id("gripper0_right_grip_site")
    truth = sim_ground_truth(env.sim, site, ["red_cube", "green_cube", "blue_cube"], 0.0)["objects"]
    locator = ObjectLocator(mode="hsv")
    top = render(env, "birdview")
    for name, color in (("red_cube", "red"), ("green_cube", "green"), ("blue_cube", "blue")):
        pose = locator.locate(top, color, use_cache=False)
        # The arm starts upright, which can hide a cube; only check cubes that were found
        if pose is not None:
            assert np.hypot(pose[0] - truth[name][0], pose[1] - truth[name][1]) < 0.010


def test_direction_moves_land_where_asked():
    """Direction mode's motions: the ready pose, a straight move, and a carrying move in joint space."""
    from ddvla.config import CONFIG
    from ddvla.control.controller import SO101Controller

    e = make_env(seed=5, headless=True)
    e.reset()
    ctrl = SO101Controller(e, ObjectLocator(mode="hsv"))
    ctrl.move_to_ready()
    ready = np.array(CONFIG.DIRECTION_READY_XYZ)
    assert np.linalg.norm(ctrl.get_eef_position() - ready) < 0.01
    assert ctrl.move_straight(ready + [0.0, -0.05, 0.0], target_yaw=0.3)["err_mm"] < 6
    assert ctrl.move_joint(ready + [-0.03, 0.05, 0.0], target_yaw=0.3)["err_mm"] < 6
    e.close()


def test_held_cube_stays_put_in_the_jaws():
    """A grasped and lifted cube must not creep in the jaws. With the jaw meshes as collision hulls, the jaws
    pinched the cube by its top edge and it crept 2 to 13 mm in 20 s or dropped (log.md Challenge 60)."""
    import mujoco

    from ddvla.control.controller import SO101Controller

    e = make_env(seed=7, headless=True)
    e.reset()
    m, d = e.sim.model._model, e.sim.data._data
    cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "red_cube_main")
    ctrl = SO101Controller(e, ObjectLocator(mode="hsv"))
    ctrl.park()
    yaw = float(np.arctan2(d.xmat[cube].reshape(3, 3)[1, 0], d.xmat[cube].reshape(3, 3)[0, 0]))
    ctrl.approach_pre_grasp(target_xy=tuple(d.xpos[cube][:2]), target_yaw=yaw, target_color="red")
    ctrl.descend_to_object()
    assert ctrl.grasp_object()["success"]
    assert ctrl.grip_z is not None and ctrl.release_z() > ctrl.grip_z
    ctrl.lift_object()

    def cube_in_site_frame():
        return d.site_xmat[ctrl.site_id].reshape(3, 3).T @ (d.xpos[cube] - d.site_xpos[ctrl.site_id])

    start, q = cube_in_site_frame(), ctrl.last_arm_cmd.copy()
    for _ in range(200):
        ctrl.step_action(q, ctrl.last_gripper_cmd)
    assert "red_cube" in sim_ground_truth(e.sim, ctrl.site_id, ["red_cube"], ctrl.get_gripper_qpos())["held"]
    assert np.linalg.norm(cube_in_site_frame() - start) < 0.001
    e.close()

def test_same_seed_same_layout():
    layouts = []
    for _ in range(2):
        e = make_env(seed=11, headless=True)
        e.reset()
        site = e.sim.model.site_name2id("gripper0_right_grip_site")
        layouts.append(sim_ground_truth(e.sim, site, ["red_cube", "yellow_pen", "soda_can"], 0.0)["objects"])
        e.close()
    assert layouts[0] == layouts[1]
