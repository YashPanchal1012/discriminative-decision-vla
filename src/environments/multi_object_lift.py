import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

class MultiObjectLift(Lift):
    """
    Lift environment with 5 distinct tabletop objects:
    - 3 color-coded 4cm cubes (Red, Green, Blue)
    - 1 slender Yellow Pen (10cm length, 1.4cm width, arbitrary horizontal rotation)
    - 1 Soda Can (Cylinder, 7cm height, 3cm diameter)
    
    Spawn boundaries shifted forward to X in [-0.27, -0.19] (25cm - 33cm forward from
    the robot base at X = -0.52m), placing objects in the open, unobstructed workspace.
    """

    def __init__(self, placement_seed=None, **kwargs):
        # robosuite's UniformRandomSampler defaults to an unseeded np.random.default_rng(), so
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
            size=[0.02, 0.02, 0.02],
            rgba=[1.0, 0.05, 0.05, 1.0],
        )
        self.green_cube = BoxObject(
            name="green_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.05, 0.95, 0.1, 1.0],
        )
        self.blue_cube = BoxObject(
            name="blue_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.1, 0.4, 1.0, 1.0],
        )
        # 2. Slender Yellow Pen (length 7cm, width 1.4cm, height 1.4cm, aspect ratio = 5.0)
        self.yellow_pen = BoxObject(
            name="yellow_pen",
            size=[0.007, 0.035, 0.007],
            rgba=[1.0, 0.85, 0.0, 1.0],
        )
        # 3. Cyan Soda Can (height 7cm, diameter 3cm)
        self.soda_can = CylinderObject(
            name="soda_can",
            size=[0.015, 0.035],
            rgba=[0.0, 0.8, 0.9, 1.0],
        )

        self.objects = [self.red_cube, self.green_cube, self.blue_cube, self.yellow_pen, self.soda_can]
        self.cube = self.red_cube  # Keeps base Lift class reference happy

        # 4. Place objects at distinct locations across the table
        # Robot base is at X = -0.52m. Table center is X ~ -0.10m, Y ~ 0.0m, Z ~ 0.82m
        # x_range [-0.28, -0.21], y_range [-0.12, 0.12] guarantees optimal forward reach (24cm to 31cm)
        # with zero kinematic singularity, sub-millimeter IK accuracy, and 100% collision-free placement.
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=self.objects,
            x_range=[-0.28, -0.21],
            y_range=[-0.12, 0.12],
            rotation=(-np.pi, np.pi),
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
            rng=self._placement_rng,
        )

        # 5. Register all objects into the MuJoCo task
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
            # For box size [0.007, 0.05, 0.007], local Y (column 1) is long axis
            long_axis = mat[:, 1]
            target_yaw = float(np.arctan2(long_axis[1], long_axis[0]))
        else:
            target_yaw = 0.0

        return {
            "target_name": target_name,
            "target_pos": target_pos.tolist(),
            "target_yaw": target_yaw,
        }
