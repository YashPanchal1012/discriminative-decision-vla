"""
Interactive verification and teleoperation script for SO-101 (SO-ARM100) robot arm in Robosuite.
Provides direct joint-level keyboard teleoperation with 5-DOF joint control and gripper toggle:
  - Joint 1 (shoulder pan):  Left / Right Arrow
  - Joint 2 (shoulder lift): Up / Down Arrow
  - Joint 3 (elbow flex):    A / D
  - Joint 4 (wrist flex):    W / S
  - Joint 5 (wrist roll):    E / R
  - Gripper:                 Spacebar (Toggle Open / Close)
  - Reset:                   Q
Press Ctrl+C in the terminal to exit.
"""
import time
from typing import Optional
import numpy as np
from pynput.keyboard import Key, Listener
import robosuite as suite

from robosuite.controllers import load_part_controller_config


class SO101JointKeyboard:
    """
    Direct joint-level keyboard teleoperation device for SO-101 5-DOF arm.
    Tracks held keys for smooth, continuous joint movement.
    """

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self._pressed_keys = set()
        self._reset_requested = False
        self.gripper_closed = False

        self.listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()

    @staticmethod
    def _normalize_key(key):
        if hasattr(key, "char") and key.char is not None:
            return key.char.lower()
        return key

    def _on_press(self, key):
        norm_key = self._normalize_key(key)
        if norm_key == "q":
            self._reset_requested = True
        elif key == Key.space:
            self.gripper_closed = not self.gripper_closed
        else:
            self._pressed_keys.add(norm_key)

    def _on_release(self, key):
        norm_key = self._normalize_key(key)
        self._pressed_keys.discard(norm_key)

    def reset_state(self):
        self._reset_requested = False
        self._pressed_keys.clear()

    def get_action(self) -> Optional[np.ndarray]:
        """
        Computes 6D action vector: [dj1, dj2, dj3, dj4, dj5, gripper]
        Returns None if reset was requested.
        """
        if self._reset_requested:
            self._reset_requested = False
            return None

        # Joint 1: Left / Right Arrow (shoulder pan)
        dj1 = 0.0
        if Key.left in self._pressed_keys:
            dj1 += self.speed
        if Key.right in self._pressed_keys:
            dj1 -= self.speed

        # Joint 2: Up / Down Arrow (shoulder lift - Up lifts, Down lowers)
        dj2 = 0.0
        if Key.up in self._pressed_keys:
            dj2 -= self.speed
        if Key.down in self._pressed_keys:
            dj2 += self.speed

        # Joint 3: A / D (elbow flex)
        dj3 = 0.0
        if "a" in self._pressed_keys:
            dj3 -= self.speed
        if "d" in self._pressed_keys:
            dj3 += self.speed

        # Joint 4: W / S (wrist flex)
        dj4 = 0.0
        if "w" in self._pressed_keys:
            dj4 -= self.speed
        if "s" in self._pressed_keys:
            dj4 += self.speed

        # Joint 5: E / R (wrist roll)
        dj5 = 0.0
        if "e" in self._pressed_keys:
            dj5 -= self.speed
        if "r" in self._pressed_keys:
            dj5 += self.speed

        gripper_action = 1.0 if self.gripper_closed else -1.0
        return np.array([dj1, dj2, dj3, dj4, dj5, gripper_action])

    def stop(self):
        self.listener.stop()


def main():
    print("=" * 65)
    print("Initializing SO-101 Direct Joint Teleoperation in Robosuite...")
    print("=" * 65)

    # 1. Configure responsive joint position controller
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 150
    joint_config["output_max"] = 0.08  # Radians per step increment
    joint_config["output_min"] = -0.08
    controller_configs = {
        "type": "BASIC",
        "body_parts": {"right": joint_config},
    }

    # 2. Create environment instance with free camera and infinite horizon
    env = suite.make(
        env_name="Lift",
        robots="SO101",
        has_renderer=True,             # Interactive MuJoCo GUI window
        has_offscreen_renderer=False,  
        use_camera_obs=False,
        render_camera=None,            # None enables FREE 3D camera for mouse orbit/pan/zoom
        control_freq=20,               # 20 FPS real-time
        horizon=10_000_000,            # Single continuous session (no episode time limit)
        controller_configs=controller_configs,
    )

    # 3. Attach custom joint teleoperation keyboard listener
    device = SO101JointKeyboard(speed=1.0)
    obs = env.reset()

    print("\n" + "=" * 65)
    print("INTERACTIVE JOINT TELEOPERATION RUNNING")
    print("=" * 65)
    print("Arm Joint Controls (Keyboard):")
    print("  - Joint 1 (Shoulder Pan):   Left / Right Arrow keys")
    print("  - Joint 2 (Shoulder Lift):  Up / Down Arrow keys")
    print("  - Joint 3 (Elbow Flex):     'a' / 'd' keys")
    print("  - Joint 4 (Wrist Flex):     'w' / 's' keys")
    print("  - Joint 5 (Wrist Roll):     'e' / 'r' keys")
    print("  - Gripper:                  Spacebar (Toggle Open / Close)")
    print("  - Reset:                    'q' (Reset arm and cube to initial pose)")
    print("\nMuJoCo 3D Viewer Controls (Mouse):")
    print("  - Left-Click + Drag:        Rotate 3D camera around scene")
    print("  - Right-Click + Drag:       Pan / translate camera")
    print("  - Scroll Wheel:             Zoom in / out")
    print("  - Double-Click body +       Apply direct physics forces / pull")
    print("    Ctrl + Right-Click Drag:  on robot links or cube in real time")
    print("  - Spacebar (in viewer):     Pause / resume simulation")
    print("  - Press Ctrl+C in terminal: Exit cleanly")
    print("=" * 65 + "\n")

    step = 0
    last_gripper = None
    try:
        while True:
            start_time = time.time()
            step += 1

            action = device.get_action()

            # Handle reset if requested
            if action is None:
                print("Manual reset requested via keyboard...")
                obs = env.reset()
                device.reset_state()
                continue

            # Print feedback when joints are actuated
            active_joints = [
                f"J{i+1}: {'+' if a > 0 else ''}{a:.1f}"
                for i, a in enumerate(action[:5])
                if abs(a) > 0.01
            ]
            if active_joints:
                print(f"  [Joint Command] {', '.join(active_joints)}")

            if last_gripper is not None and action[5] != last_gripper:
                print(f"  [Gripper Command] {'CLOSE' if action[5] > 0 else 'OPEN'} (action: {action[5]})")
            last_gripper = action[5]

            # Step simulation physics
            obs, reward, done, info = env.step(action)

            # Render frame in the viewer window
            env.render()

            # Periodically print joint states
            if step % 200 == 0:
                j_pos = np.round(obs["robot0_joint_pos"], 3)
                print(f"[Step {step:05d}] Joints (rad): {j_pos} | Gripper: {obs['robot0_gripper_qpos']:.3f}")

            # Maintain real-time 20 FPS playback
            elapsed = time.time() - start_time
            time_to_sleep = (1.0 / 20.0) - elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    except KeyboardInterrupt:
        print("\nStopping interactive simulation...")

    finally:
        device.stop()
        env.close()
        print("Environment closed cleanly.")


if __name__ == "__main__":
    main()
