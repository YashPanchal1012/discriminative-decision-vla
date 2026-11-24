import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

try:
    from config import CONFIG
except ImportError:
    from src.config import CONFIG
try:
    from environments.objects import PenObject, SodaCanObject, SpacedSectorSampler
except ImportError:
    from src.environments.objects import PenObject, SodaCanObject, SpacedSectorSampler

CUBE_HALF = 0.02


class MultiObjectLift(Lift):
    """
    Lift environment with 5 distinct tabletop objects:
    - 3 color-coded 4cm cubes (Red, Green, Blue)
    - 1 pen: YCB dry-erase marker scan with its original texture, 121 mm long, 19 mm diameter, random yaw
    - 1 soda can: robosuite can mesh with its original red label, 76 mm tall, 34 mm diameter

    Objects spawn in a polar sector around the robot base (config REACH_*) where the IK keeps the
    overhand grasp pitch, with at least SPAWN_MIN_GAP_M edge-to-edge between any two objects and
    STAND_CLEARANCE_M between any object and the robot stand.
    """

    def __init__(self, placement_seed=None, **kwargs):
        # robosuite samplers default to an unseeded np.random.default_rng(), so
        # np.random.seed() does NOT make scenes reproducible. Pass placement_seed for repeatable layouts.
        self._placement_rng = np.random.default_rng(placement_seed)
        if "horizon" not in kwargs:
            kwargs["horizon"] = 2000
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()

        # 1. Define 3 colored 4cm cubes
        self.red_cube = BoxObject(
            name="red_cube",
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=[1.0, 0.05, 0.05, 1.0],
        )
        self.green_cube = BoxObject(
            name="green_cube",
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=[0.05, 0.95, 0.1, 1.0],
        )
        self.blue_cube = BoxObject(
            name="blue_cube",
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=[0.1, 0.4, 1.0, 1.0],
        )
        # 2. Pen (YCB marker mesh) and soda can (robosuite can mesh), original textures; see environments/objects.py
        self.yellow_pen = PenObject(name="yellow_pen")
        self.soda_can = SodaCanObject(name="soda_can")

        self.objects = [self.red_cube, self.green_cube, self.blue_cube, self.yellow_pen, self.soda_can]
        self.cube = self.red_cube  # Keeps base Lift class reference happy

        # 3. Spaced placement in the reach sector. Footprints are capsules: cubes use their corner radius
        #    since they spawn at random yaw; the pen is a segment along its long axis.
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
            stand=(CONFIG.STAND_RADIUS_M, CONFIG.STAND_TAB_RADIUS_M, CONFIG.STAND_TAB_HALF_DEG, CONFIG.STAND_CLEARANCE_M),
            reference_pos=self.table_offset,
            z_offset=0.002,
            rng=self._placement_rng,
        )

        # 4. Register all objects into the MuJoCo task
        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )

    def _reset_internal(self):
        """Robust reset with retry in the rare case of random sampling collision."""
        for attempt in range(5):
            try:
                super()._reset_internal()
                return
            except Exception:
                if attempt == 4:
                    raise

    @staticmethod
    def resolve_target_object(prompt: str, env) -> dict:
        """Identifies the requested object and extracts its ground coordinates and orientation."""
        prompt_lower = prompt.lower()
        if "pen" in prompt_lower or "yellow" in prompt_lower:
            target_name = "yellow_pen"
        elif "can" in prompt_lower or "soda" in prompt_lower or "coke" in prompt_lower:
            target_name = "soda_can"
        elif "green" in prompt_lower:
            target_name = "green_cube"
        elif "blue" in prompt_lower:
            target_name = "blue_cube"
        else:
            target_name = "red_cube"

        # Get body position from MuJoCo simulation data
        body_id = env.sim.model.body_name2id(f"{target_name}_main")
        target_pos = env.sim.data.body_xpos[body_id].copy()

        # Extract horizontal yaw angle for slender objects
        mat = env.sim.data.body_xmat[body_id].reshape(3, 3)
        if target_name == "yellow_pen":
            # The pen mesh's long axis is local +Y (column 1)
            long_axis = mat[:, 1]
            target_yaw = float(np.arctan2(long_axis[1], long_axis[0]))
        else:
            target_yaw = 0.0

        return {
            "target_name": target_name,
            "target_pos": target_pos.tolist(),
            "target_yaw": target_yaw,
        }
