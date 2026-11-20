import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

class MultiObjectLift(Lift):
    """Lift environment with 3 distinct color-coded objects on the table."""

    def _load_model(self):
        super()._load_model()

        # 1. Define 3 colored 4cm cubes
        self.red_cube = BoxObject(
            name="red_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[1.0, 0.0, 0.0, 1.0],
        )
        self.green_cube = BoxObject(
            name="green_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.0, 0.9, 0.1, 1.0],
        )
        self.blue_cube = BoxObject(
            name="blue_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.1, 0.4, 1.0, 1.0],
        )
        self.objects = [self.red_cube, self.green_cube, self.blue_cube]
        self.cube = self.red_cube  # Keeps base Lift class reference happy

        # 2. Place objects at distinct locations across the table
        # Table center is X ~ -0.10, Y ~ 0.0, Z ~ 0.82
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=self.objects,
            x_range=[-0.35, -0.26],  # Radial distance r in [0.17m, 0.27m] <= 0.285m limit
            y_range=[-0.08, 0.08],   # Guaranteed 0.00mm IK error and ample placement room
            rotation=0,              # Aligned with tabletop axes for parallel jaw grasp clearance
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
        )

        # 3. Register all 3 objects into the MuJoCo task
        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )

    def resolve_target_object(prompt: str, env) -> dict:
        """Identifies the requested object and extracts its ground coordinates."""
        prompt_lower = prompt.lower()
        if "green" in prompt_lower:
            target_name = "green_cube"
        elif "blue" in prompt_lower:
            target_name = "blue_cube"
        else:
            target_name = "red_cube"

        # Get body position from MuJoCo simulation data
        body_id = env.sim.model.body_name2id(f"{target_name}_main")
        target_pos = env.sim.data.body_xpos[body_id].copy()

        return {
            "target_name": target_name,
            "target_pos": target_pos.tolist(),
        }
