"""
Interactive verification and teleoperation script for SO-101 (SO-ARM100) robot arm in Robosuite.
Opens a single continuous simulation window (no automatic episode resets) and lets you interact directly:
  1. Keyboard teleoperation (arrow keys, vertical movement, gripper toggle)
  2. 3D physics interaction (mouse drag, camera controls, force perturbations)
Press Ctrl+C in the terminal to exit.
"""
import time
import numpy as np
import robosuite as suite
# pyrefly: ignore[missing-import]
from robosuite.devices import Keyboard


def main():
    print("=" * 65)
    print("Initializing Single Interactive Simulation with SO-101 Robot...")
    print("=" * 65)

    # 1. Create environment instance with free camera and infinite horizon
    env = suite.make(
        env_name="Lift",
        robots="SO101",
        has_renderer=True,             # Interactive MuJoCo GUI window
        has_offscreen_renderer=False,  
        use_camera_obs=False,
        render_camera=None,            # Crucial: None enables FREE 3D camera for mouse orbit/pan/zoom
        control_freq=20,               # 20 FPS real-time
        horizon=10_000_000,            # Single continuous session (no episode time limit)
    )

    # 2. Attach keyboard teleoperation device with snappy sensitivity
    device = Keyboard(env=env, pos_sensitivity=1.5, rot_sensitivity=1.5)

    obs = env.reset()
    device.start_control()

    print("\n" + "=" * 65)
    print("INTERACTIVE SIMULATION RUNNING (Single Continuous Session)")
    print("=" * 65)
    print("Arm & Gripper Controls (via Keyboard):")
    print("  - Arrow Keys:               Move arm horizontally (X-Y plane)")
    print("  - '.' / ';':                Move arm vertically down / up (Z axis)")
    print("  - 'o' / 'p':                Rotate wrist yaw")
    print("  - 'y' / 'h':                Rotate wrist pitch")
    print("  - 'e' / 'r':                Rotate wrist roll")
    print("  - Spacebar:                 Toggle gripper (Open / Close)")
    print("  - 'q':                      Reset arm and cube to initial pose")
    print("\nMuJoCo 3D Viewer Controls (via Mouse):")
    print("  - Left-Click + Drag:        Rotate 3D camera around scene")
    print("  - Right-Click + Drag:       Pan / translate camera")
    print("  - Scroll Wheel:             Zoom in / out")
    print("  - Double-Click body +       Apply direct physics forces / pull")
    print("    Ctrl + Right-Click Drag:  on robot links or the cube in real time")
    print("  - Spacebar (in viewer):     Pause / resume simulation")
    print("  - Press Ctrl+C in terminal: Exit cleanly")
    print("=" * 65 + "\n")

    step = 0
    last_gripper = None
    try:
        while True:
            start_time = time.time()
            step += 1

            # Get teleoperation action from keyboard
            action_dict = device.input2action()

            # If user pressed 'q' on keyboard to reset
            if action_dict is None:
                print("Manual reset requested via keyboard...")
                obs = env.reset()
                device.start_control()
                continue

            # Unpack 7D action vector: [dx, dy, dz, droll, dpitch, dyaw, gripper]
            action = np.zeros(7)
            if "right_delta" in action_dict:
                action[:6] = action_dict["right_delta"]
            elif "right" in action_dict:
                action[:6] = action_dict["right"]

            if "right_gripper" in action_dict:
                action[6] = action_dict["right_gripper"][0]

            # Print feedback when user commands arm motion or gripper change
            if np.any(np.abs(action[:6]) > 0.01):
                print(f"  [Arm Move] dpos={np.round(action[:3], 2)}, drot={np.round(action[3:6], 2)}")

            if last_gripper is not None and action[6] != last_gripper:
                print(f"  [Gripper Command] {'CLOSE' if action[6] > 0 else 'OPEN'} (action: {action[6]})")
            last_gripper = action[6]

            # Step simulation physics
            obs, reward, done, info = env.step(action)

            # Render frame in the viewer window
            env.render()

            # Periodically print state
            if step % 200 == 0:
                print(f"[Step {step:05d}] EEF: {np.round(obs['robot0_eef_pos'], 3)} | Gripper: {obs['robot0_gripper_qpos']:.3f}")

            # Maintain real-time 20 FPS playback
            elapsed = time.time() - start_time
            time_to_sleep = (1.0 / 20.0) - elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    except KeyboardInterrupt:
        print("\nStopping interactive simulation...")

    finally:
        env.close()
        print("Environment closed cleanly.")


if __name__ == "__main__":
    main()
