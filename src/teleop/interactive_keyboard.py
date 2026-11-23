"""
src/teleop/interactive_keyboard.py

Real-time keyboard teleoperation listener for the SO-101 6-DOF robotic arm.
Supports dual control schemes:
  1. Standard keyboard controls (terminal focused)
  2. Windows Numpad controls (operates without interfering with the MuJoCo 3D viewer)

Also handles interactive event triggers:
  - Planner query ('P' / Numpad 5)
  - Custom instruction prompt ('T')
  - Manual primitive execution ('X' / Enter / Numpad +)
  - Target object switching ('1' - '5', 'Y', 'C')
  - Gripper toggle ('G' / Spacebar / Numpad 0)
  - Simulation reset ('Q' / Numpad .)
"""

from typing import Optional, Set
import numpy as np
from pynput.keyboard import Key, Listener


class SO101InteractiveKeyboard:
    """Teleoperation keyboard listener with Planner trigger keys."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self._pressed_keys: Set = set()
        self._reset_requested = False
        self._plan_requested = False
        self._custom_prompt_requested = False
        self._execute_requested = False
        self.pending_target: Optional[str] = None
        self.gripper_closed = False
        self.target_qpos = np.array([0.80, -0.30, 0.80, -0.30, 0.0], dtype=float)
        self.joint_limits = [
            (-1.9199, 1.9199),  # J0: Shoulder Pan
            (-0.5, 1.5),        # J1: Shoulder Lift
            (-0.5, 1.5),        # J2: Elbow Flex
            (-0.2, 1.6),        # J3: Wrist Flex
            (-2.7, 2.8),        # J4: Wrist Roll
        ]

        self.listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()

    def sync_qpos(self, qpos: np.ndarray, gripper_closed: Optional[bool] = None):
        """Synchronizes internal target joint positions with actual physical robot pose."""
        self.target_qpos = np.array(qpos[:5], dtype=float).copy()
        if gripper_closed is not None:
            self.gripper_closed = gripper_closed

    @staticmethod
    def _normalize_key(key):
        """Normalizes Windows virtual keycodes, character literals, and numpad navigation keys."""
        # 1. Windows Numpad virtual key codes
        if hasattr(key, "vk") and key.vk is not None:
            vk_map = {
                96: "num_0", 97: "num_1", 98: "num_2", 99: "num_3",
                100: "num_4", 101: "num_5", 102: "num_6", 103: "num_7",
                104: "num_8", 105: "num_9", 106: "num_mul", 107: "num_add",
                109: "num_sub", 110: "num_dot", 111: "num_div"
            }
            if key.vk in vk_map:
                return vk_map[key.vk]

        # 2. Key character matching
        if hasattr(key, "char") and key.char is not None:
            char_map = {
                "0": "num_0", "1": "num_1", "2": "num_2", "3": "num_3",
                "4": "num_4", "5": "num_5", "6": "num_6", "7": "num_7",
                "8": "num_8", "9": "num_9", "+": "num_add", "-": "num_sub",
                "*": "num_mul", "/": "num_div", ".": "num_dot"
            }
            if key.char in char_map:
                return char_map[key.char]
            return key.char.lower()

        # 3. Special keys when NumLock is off
        numlock_off_map = {
            Key.insert: "num_0",
            Key.end: "num_1",
            Key.down: "num_2",
            Key.page_down: "num_3",
            Key.left: "num_4",
            Key.right: "num_6",
            Key.home: "num_7",
            Key.up: "num_8",
            Key.page_up: "num_9",
            Key.delete: "num_dot",
        }
        if key in numlock_off_map:
            return numlock_off_map[key]

        return key

    def _on_press(self, key):
        norm_key = self._normalize_key(key)
        if norm_key in ("q", "num_dot"):
            self._reset_requested = True
        elif norm_key in ("p", "num_5"):
            self._plan_requested = True
        elif norm_key == "t":
            self._custom_prompt_requested = True
        elif norm_key in ("x", "num_add") or key == Key.enter:
            self._execute_requested = True
        elif norm_key in ("num_0", "g") or key == Key.space:
            self.gripper_closed = not self.gripper_closed
        elif norm_key == "1":
            self.pending_target = "red"
        elif norm_key == "2":
            self.pending_target = "green"
        elif norm_key == "3":
            self.pending_target = "blue"
        elif norm_key in ("4", "y"):
            self.pending_target = "yellow"
        elif norm_key in ("5", "c"):
            self.pending_target = "soda"
        else:
            self._pressed_keys.add(norm_key)

    def _on_release(self, key):
        norm_key = self._normalize_key(key)
        self._pressed_keys.discard(norm_key)

    def check_target_switch(self) -> Optional[str]:
        """Returns the pending switched target object name if a number key was pressed."""
        if self.pending_target is not None:
            t = self.pending_target
            self.pending_target = None
            return t
        return None

    def check_plan_trigger(self) -> bool:
        """Checks and clears the high-level semantic plan trigger flag ('P' or Numpad 5)."""
        if self._plan_requested:
            self._plan_requested = False
            return True
        return False

    def check_prompt_trigger(self) -> bool:
        """Checks and clears the custom user prompt trigger flag ('T')."""
        if self._custom_prompt_requested:
            self._custom_prompt_requested = False
            return True
        return False

    def check_execute_trigger(self) -> bool:
        """Checks and clears the primitive manual execution trigger flag ('X', Enter, or Numpad +)."""
        if self._execute_requested:
            self._execute_requested = False
            return True
        return False

    def reset_state(self):
        """Resets pending request flags and clears the key set."""
        self._reset_requested = False
        self._pressed_keys.clear()

    def get_action(self) -> Optional[np.ndarray]:
        """
        Polls pressed keys, updates joint positions subject to limits,
        and returns a 6D action vector [j0, j1, j2, j3, j4, gripper_action].
        Returns None if a simulation reset was requested.
        """
        if self._reset_requested:
            self._reset_requested = False
            return None

        step_size = 0.02 * self.speed

        # J1: Shoulder pan (Numpad 4/6 or Left/Right Arrow)
        if Key.left in self._pressed_keys or "num_4" in self._pressed_keys:
            self.target_qpos[0] += step_size
        if Key.right in self._pressed_keys or "num_6" in self._pressed_keys:
            self.target_qpos[0] -= step_size

        # J2: Shoulder lift (Numpad 8/2 or Up/Down Arrow)
        if Key.up in self._pressed_keys or "num_8" in self._pressed_keys:
            self.target_qpos[1] -= step_size
        if Key.down in self._pressed_keys or "num_2" in self._pressed_keys:
            self.target_qpos[1] += step_size

        # J3: Elbow flex (Numpad 7/1 or A/D)
        if "a" in self._pressed_keys or "num_7" in self._pressed_keys:
            self.target_qpos[2] -= step_size
        if "d" in self._pressed_keys or "num_1" in self._pressed_keys:
            self.target_qpos[2] += step_size

        # J4: Wrist flex (Numpad 9/3 or W/S)
        if "w" in self._pressed_keys or "num_9" in self._pressed_keys:
            self.target_qpos[3] -= step_size
        if "s" in self._pressed_keys or "num_3" in self._pressed_keys:
            self.target_qpos[3] += step_size

        # J5: Wrist roll (Numpad -/+ or / / * or E/R)
        if "e" in self._pressed_keys or "num_div" in self._pressed_keys or "num_sub" in self._pressed_keys:
            self.target_qpos[4] -= step_size
        if "r" in self._pressed_keys or "num_mul" in self._pressed_keys or "num_add" in self._pressed_keys:
            self.target_qpos[4] += step_size

        # Enforce joint limits
        for i in range(5):
            self.target_qpos[i] = float(
                np.clip(self.target_qpos[i], self.joint_limits[i][0], self.joint_limits[i][1])
            )

        # SO-101 gripper: -1.0 is closed, 1.0 is open
        gripper_action = -1.0 if self.gripper_closed else 1.0
        return np.array([*self.target_qpos, gripper_action])

    def stop(self):
        """Stops the keyboard listener thread."""
        self.listener.stop()
