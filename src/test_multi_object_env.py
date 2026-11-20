"""
Interactive Multi-Object Environment Test Script for SO-101 in Robosuite.
Spawns 3 distinct color-coded objects (Red, Green, Blue cubes) on the table.
Allows interactive teleoperation via conflict-free Numpad controls to verify:
  1. Multi-object placement and physics collisions.
  2. SO-101 reachability to each object across the table.
  3. Camera views (Sideview & Birdview) visibility for VLM perception.

Controls (Numpad recommended):
  - Joint 1 (Shoulder Pan):   Numpad 4 (Left) / Numpad 6 (Right)
  - Joint 2 (Shoulder Lift):  Numpad 8 (Up)   / Numpad 2 (Down)
  - Joint 3 (Elbow Flex):     Numpad 7 (Bend) / Numpad 1 (Extend)
  - Joint 4 (Wrist Flex):     Numpad 9 (Up)   / Numpad 3 (Down)
  - Joint 5 (Wrist Roll):     Numpad - (CCW)  / Numpad + (CW)
  - Gripper:                  Numpad 0 (Toggle Open / Close)
  - Reset Scene:              Numpad .
  - Capture Snapshot:         Numpad 5 (or 'C') -> Saves dual-camera frame & prints object telemetry
  - Exit:                     Ctrl+C in terminal
"""
import os
import sys
import time
import numpy as np
from PIL import Image

# Import Robosuite
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "robosuite")))
import robosuite as suite
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.controllers import load_part_controller_config

# Import keyboard teleop device from test_so101
from test_so101 import SO101JointKeyboard


class MultiObjectLift(Lift):
    """Lift environment with 3 distinct color-coded objects on the table."""

    def _load_model(self):
        super()._load_model()

        # 1. Define 3 colored 4cm cubes
        self.red_cube = BoxObject(
            name="red_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[1.0, 0.1, 0.1, 1.0],  # Red
        )
        self.green_cube = BoxObject(
            name="green_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.1, 0.9, 0.1, 1.0],  # Green
        )
        self.blue_cube = BoxObject(
            name="blue_cube",
            size=[0.02, 0.02, 0.02],
            rgba=[0.1, 0.4, 1.0, 1.0],  # Blue
        )
        self.objects = [self.red_cube, self.green_cube, self.blue_cube]
        self.cube = self.red_cube  # Keeps base Lift class reference happy

        # 2. Place objects at distinct spread locations across the table
        # Table reference: X ~ -0.10, Y ~ 0.0, Z ~ 0.82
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

        # 3. Register all 3 objects into the MuJoCo manipulation task
        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )


def main():
    print("\n" + "=" * 70)
    print("  LAUNCHING MULTI-OBJECT ROBOSUITE ENVIRONMENT (SO-101 ARM)")
    print("=" * 70)

    # 1. Configure Controller
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 150
    joint_config["output_max"] = 0.08
    joint_config["output_min"] = -0.08
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    # 2. Instantiate MultiObjectLift Environment
    env = MultiObjectLift(
        robots="SO101",
        has_renderer=True,            # Onscreen interactive GLFW 3D window
        has_offscreen_renderer=True, # Offscreen renderer for dual cameras
        use_camera_obs=False,        # Keeps high-speed 20 FPS step loop
        camera_names=["sideview", "birdview"],
        camera_heights=512,
        camera_widths=512,
        render_camera=None,          # Free camera for mouse navigation
        control_freq=20,
        horizon=10_000_000,          # Infinite interactive session
        controller_configs=controller_configs,
    )

    site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
    device = SO101JointKeyboard(speed=1.0)
    obs = env.reset()

    # Retrieve body IDs for telemetry
    red_id = env.sim.model.body_name2id("red_cube_main")
    green_id = env.sim.model.body_name2id("green_cube_main")
    blue_id = env.sim.model.body_name2id("blue_cube_main")

    def print_object_status():
        eef_pos = env.sim.data.site_xpos[site_id]
        p_red = env.sim.data.body_xpos[red_id]
        p_green = env.sim.data.body_xpos[green_id]
        p_blue = env.sim.data.body_xpos[blue_id]

        d_red = np.linalg.norm(eef_pos - p_red)
        d_green = np.linalg.norm(eef_pos - p_green)
        d_blue = np.linalg.norm(eef_pos - p_blue)

        print("\n" + "-" * 60)
        print("  TABLE OBJECT TELEMETRY:")
        print(f"  - Arm EEF Position:   [X={eef_pos[0]:.3f}, Y={eef_pos[1]:.3f}, Z={eef_pos[2]:.3f}]")
        print(f"  - 🔴 Red Cube:         [X={p_red[0]:.3f}, Y={p_red[1]:.3f}, Z={p_red[2]:.3f}] | Distance: {d_red:.3f}m")
        print(f"  - 🟢 Green Cube:       [X={p_green[0]:.3f}, Y={p_green[1]:.3f}, Z={p_green[2]:.3f}] | Distance: {d_green:.3f}m")
        print(f"  - 🔵 Blue Cube:        [X={p_blue[0]:.3f}, Y={p_blue[1]:.3f}, Z={p_blue[2]:.3f}] | Distance: {d_blue:.3f}m")
        print("-" * 60 + "\n")

    print_object_status()

    print("NUMPAD TELEOP CONTROLS (Active):")
    print("  - Joint 1 (Shoulder Pan):   Numpad 4 (Left) / Numpad 6 (Right)")
    print("  - Joint 2 (Shoulder Lift):  Numpad 8 (Up)   / Numpad 2 (Down)")
    print("  - Joint 3 (Elbow Flex):     Numpad 7 (Bend) / Numpad 1 (Extend)")
    print("  - Joint 4 (Wrist Flex):     Numpad 9 (Up)   / Numpad 3 (Down)")
    print("  - Joint 5 (Wrist Roll):     Numpad - (CCW)  / Numpad + (CW)")
    print("  - Gripper (Toggle):         Numpad 0")
    print("  - Reset Scene:              Numpad .")
    print("  - Capture Snapshot:         Numpad 5 (or 'C')")
    print("\nMuJoCo 3D Viewer (Mouse):")
    print("  - Left-Click + Drag: Rotate camera | Right-Click + Drag: Pan | Scroll: Zoom")
    print("=" * 70 + "\n")

    snap_count = 0
    try:
        while True:
            start_time = time.time()
            action = device.get_action()

            # Handle Reset
            if action is None:
                print("\n[Simulator] Resetting environment with newly sampled cube positions...")
                obs = env.reset()
                device.reset_state()
                print_object_status()
                continue

            # Check snapshot trigger ('C' or 'num_5')
            if "c" in device._pressed_keys or "num_5" in device._pressed_keys:
                device._pressed_keys.discard("c")
                device._pressed_keys.discard("num_5")
                snap_count += 1

                # Capture dual camera frames
                side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
                top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]

                img_side = Image.fromarray(side_arr)
                img_top = Image.fromarray(top_arr)

                # Stitch side-by-side
                canvas = Image.new("RGB", (1024, 512))
                canvas.paste(img_side, (0, 0))
                canvas.paste(img_top, (512, 0))

                out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "multi_object_captures"))
                os.makedirs(out_dir, exist_ok=True)
                snap_path = os.path.join(out_dir, f"snapshot_{snap_count}_dual.png")
                canvas.save(snap_path)

                print(f"[Snapshot #{snap_count}] Captured dual-camera view (Side + Top) -> {snap_path}")
                print_object_status()

            # Step physics simulation
            obs, reward, done, info = env.step(action)

            # Render 3D onscreen window
            env.render()

            # Maintain 20 FPS
            elapsed = time.time() - start_time
            sleep_time = (1.0 / 20.0) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nExiting multi-object session...")

    finally:
        device.stop()
        env.close()
        print("Environment closed cleanly.")


if __name__ == "__main__":
    main()
