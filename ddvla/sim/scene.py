"""
The simulated tabletop: the SO-101 on a robosuite table with five objects, and make_env() to build it.

  - three 4 cm cubes (red, green, blue)
  - a pen: YCB marker scan, 121 mm long, 19 mm across
  - a soda can, 76 mm tall, 34 mm across

Two cameras feed the VLM: "sideview" (height above the table) and "birdview" (overhead, also used for
grounding object positions).
"""
from typing import Optional

import numpy as np
from robosuite.controllers import load_part_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import find_elements

from ..config import CONFIG
from . import so101  # noqa: F401  (registers the SO-101 arm and gripper with robosuite)
from .objects import PenObject, SodaCanObject
from .placement import SpacedSectorSampler

CUBE_HALF = 0.02
CAMERAS = ("sideview", "birdview")
CAMERA_SIZE = 512
CONTROL_FREQ = 20

# Extra solver passes that stop held objects creeping out of the swing jaw. This used to be patched into
# robosuite's own base.xml; held-out lift rate went from 9/16 to 11/16 with it (log.md Challenge 45).
NOSLIP_ITERATIONS = 5


class MultiObjectLift(Lift):
    """
    robosuite Lift with five objects instead of one cube.

    Objects spawn in a polar sector around the robot base (config REACH_*) where the IK keeps the overhand
    grasp pitch, with at least SPAWN_MIN_GAP_M edge to edge between any two objects and STAND_CLEARANCE_M
    between any object and the robot stand.
    """

    def __init__(self, placement_seed=None, **kwargs):
        # robosuite samplers default to an unseeded np.random.default_rng(), so np.random.seed() does NOT
        # make scenes reproducible. With placement_seed the k-th reset gives the same layout in every run.
        self._placement_rng = np.random.default_rng(placement_seed)
        if "horizon" not in kwargs:
            kwargs["horizon"] = 2000
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()

        self.red_cube = BoxObject(name="red_cube", size=[CUBE_HALF] * 3, rgba=[1.0, 0.05, 0.05, 1.0])
        self.green_cube = BoxObject(name="green_cube", size=[CUBE_HALF] * 3, rgba=[0.05, 0.95, 0.1, 1.0])
        self.blue_cube = BoxObject(name="blue_cube", size=[CUBE_HALF] * 3, rgba=[0.1, 0.4, 1.0, 1.0])
        self.yellow_pen = PenObject(name="yellow_pen")
        self.soda_can = SodaCanObject(name="soda_can")

        self.objects = [self.red_cube, self.green_cube, self.blue_cube, self.yellow_pen, self.soda_can]
        self.cube = self.red_cube  # the base Lift class refers to self.cube

        # Footprints are capsules: cubes use their corner radius since they spawn at random yaw;
        # the pen is a segment along its long axis.
        cube_fp = (0.0, float(np.hypot(CUBE_HALF, CUBE_HALF)))
        footprints = {
            "red_cube": cube_fp, "green_cube": cube_fp, "blue_cube": cube_fp,
            "yellow_pen": PenObject.FOOTPRINT, "soda_can": SodaCanObject.FOOTPRINT,
        }
        self.placement_initializer = SpacedSectorSampler(
            name="ObjectSampler",
            mujoco_objects=self.objects,
            footprints=footprints,
            base_xy=CONFIG.ROBOT_BASE_XY,
            radius_range=CONFIG.REACH_RADIUS_M,
            bearing_max_deg=CONFIG.REACH_BEARING_MAX_DEG,
            min_x=CONFIG.TABLE_NEAR_EDGE_X,
            min_gap=CONFIG.SPAWN_MIN_GAP_M,
            stand=(CONFIG.STAND_RADIUS_M, CONFIG.STAND_TAB_RADIUS_M, CONFIG.STAND_TAB_HALF_DEG,
                   CONFIG.STAND_CLEARANCE_M),
            reference_pos=self.table_offset,
            z_offset=0.002,
            rng=self._placement_rng,
        )

        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )
        option = find_elements(root=self.model.root, tags="option", attribs=None, return_first=True)
        option.set("noslip_iterations", str(NOSLIP_ITERATIONS))

    def _reset_internal(self):
        """Retries the reset in the rare case the placement sampler fails."""
        for attempt in range(5):
            try:
                super()._reset_internal()
                return
            except Exception:
                if attempt == 4:
                    raise


def render(env, camera: str) -> np.ndarray:
    """One RGB frame from `camera` ("sideview" or "birdview"), flipped right side up."""
    return env.sim.render(camera_name=camera, height=CAMERA_SIZE, width=CAMERA_SIZE)[::-1, :, :]


def make_env(seed: Optional[int] = None, headless: bool = False) -> MultiObjectLift:
    """
    Builds the scene with the SO-101 under absolute joint-position control at 20 Hz.

    seed      placement seed: the k-th reset of a session gives the same layout in every run, so
              different setups can be compared on paired scenes
    headless  no viewer window; the cameras still render offscreen for the VLM
    """
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [CONFIG.KP_MIN, CONFIG.KP_MAX]
    joint_config["kp"] = CONFIG.KP_DEFAULT
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    print("[Sim] Five-object tabletop scene"
          + (f" with placement seed {seed}" if seed is not None else " with unseeded layouts"))
    return MultiObjectLift(
        placement_seed=seed,
        robots="SO101",
        has_renderer=not headless,     # onscreen viewer window
        has_offscreen_renderer=True,   # camera images for the VLM and grounding
        use_camera_obs=False,          # cameras are rendered on demand, which keeps the 20 Hz loop fast
        camera_names=list(CAMERAS),
        camera_heights=CAMERA_SIZE,
        camera_widths=CAMERA_SIZE,
        render_camera=None,            # free camera for mouse navigation
        control_freq=CONTROL_FREQ,
        horizon=10_000_000,            # one continuous session; episodes are tracked by the run logger
        controller_configs=controller_configs,
        # Lift adds 0.02 rad of unseeded noise to the arm's start joints by default, so the same seed gave
        # different trajectories. Off, same-seed runs repeat exactly (log.md Challenge 53).
        initialization_noise=None,
    )
