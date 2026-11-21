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
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
import robosuite as suite
from environments.multi_object_lift import MultiObjectLift
from robosuite.controllers import load_part_controller_config

# Import keyboard teleop device from test_so101
from test_so101 import SO101JointKeyboard


def main():
    print("\n" + "=" * 70)
    print("  LAUNCHING MULTI-OBJECT ROBOSUITE ENVIRONMENT (SO-101 ARM)")
    print("  Objects: Red Cube, Green Cube, Blue Cube, Yellow Pen, Soda Can")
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
    pen_id = env.sim.model.body_name2id("yellow_pen_main")
    can_id = env.sim.model.body_name2id("soda_can_main")

    def print_object_status():
        eef_pos = env.sim.data.site_xpos[site_id]
        p_red = env.sim.data.body_xpos[red_id]
        p_green = env.sim.data.body_xpos[green_id]
        p_blue = env.sim.data.body_xpos[blue_id]
        p_pen = env.sim.data.body_xpos[pen_id]
        p_can = env.sim.data.body_xpos[can_id]

        d_red = np.linalg.norm(eef_pos - p_red)
        d_green = np.linalg.norm(eef_pos - p_green)
        d_blue = np.linalg.norm(eef_pos - p_blue)
        d_pen = np.linalg.norm(eef_pos - p_pen)
        d_can = np.linalg.norm(eef_pos - p_can)

        # Pen yaw
        pen_mat = env.sim.data.body_xmat[pen_id].reshape(3, 3)
        pen_long = pen_mat[:, 1]
        pen_yaw_deg = np.degrees(np.arctan2(pen_long[1], pen_long[0]))

        print("\n" + "-" * 65)
        print("  TABLE OBJECT TELEMETRY:")
        print(f"  - Arm EEF Position:   [X={eef_pos[0]:.3f}, Y={eef_pos[1]:.3f}, Z={eef_pos[2]:.3f}]")
        print(f"  - 🔴 Red Cube:         [X={p_red[0]:.3f}, Y={p_red[1]:.3f}, Z={p_red[2]:.3f}] | Distance: {d_red:.3f}m")
        print(f"  - 🟢 Green Cube:       [X={p_green[0]:.3f}, Y={p_green[1]:.3f}, Z={p_green[2]:.3f}] | Distance: {d_green:.3f}m")
        print(f"  - 🔵 Blue Cube:        [X={p_blue[0]:.3f}, Y={p_blue[1]:.3f}, Z={p_blue[2]:.3f}] | Distance: {d_blue:.3f}m")
        print(f"  - 🟡 Yellow Pen:       [X={p_pen[0]:.3f}, Y={p_pen[1]:.3f}, Z={p_pen[2]:.3f}] | Yaw: {pen_yaw_deg:+.1f}° | Dist: {d_pen:.3f}m")
        print(f"  - 🥤 Soda Can:         [X={p_can[0]:.3f}, Y={p_can[1]:.3f}, Z={p_can[2]:.3f}] | Distance: {d_can:.3f}m")
        print("-" * 65 + "\n")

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
