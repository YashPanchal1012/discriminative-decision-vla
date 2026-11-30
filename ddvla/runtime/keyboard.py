"""
Keyboard teleoperation and session keys for interactive runs.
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

from contextlib import contextmanager
from typing import Optional, Set
import numpy as np
from pynput.keyboard import Key, Listener


class SO101Keyboard:
    """Joint teleoperation plus the session keys (plan, execute, prompt, target, reset)."""

    def __init__(self, speed: float = 1.0, listen: bool = True):
        self.speed = speed
        self._pressed_keys: Set = set()
        self._reset_requested = False
        self._plan_requested = False
        self._custom_prompt_requested = False
        self._execute_requested = False
        self.pending_target: Optional[str] = None
        self.typing = False      # True while an instruction is typed at the terminal prompt: every key is ignored
        self.gripper_cmd = 1.0   # +1 open, -1 close, 0 hold (keeps a pre-shaped jaw where the controller left it)
        self.target_qpos = np.array([0.80, -0.30, 0.80, -0.30, 0.0], dtype=float)
        self.joint_limits = [
            (-1.9199, 1.9199),  # J0: Shoulder Pan
            (-0.5, 1.5),        # J1: Shoulder Lift
            (-0.5, 1.5),        # J2: Elbow Flex
            (-0.2, 1.6),        # J3: Wrist Flex
            (-2.7, 2.8),        # J4: Wrist Roll
        ]

        # The pynput listener is global: it hears keys typed in any window. Unattended runs pass
        # listen=False so typing elsewhere cannot reset the scene or open the prompt.
        self.listener = None
        if listen:
            self.listener = Listener(on_press=self._on_press, on_release=self._on_release)
            self.listener.start()

    @property
    def gripper_closed(self) -> bool:
        return self.gripper_cmd < 0

    def sync_qpos(self, qpos: np.ndarray, gripper_closed: Optional[bool] = None,
                  gripper_cmd: Optional[float] = None):
        """Synchronizes target joints with the robot pose, and the gripper with the controller's last command."""
        self.target_qpos = np.array(qpos[:5], dtype=float).copy()
        if gripper_cmd is not None:
            self.gripper_cmd = float(gripper_cmd)
        elif gripper_closed is not None:
            self.gripper_cmd = -1.0 if gripper_closed else 1.0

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

    @contextmanager
    def paused(self):
        """Ignores every key while the user types an instruction at the terminal prompt. The listener is global,
        so otherwise the letters, spaces and digits of the instruction would plan, execute, reset the scene,
        reopen the prompt or toggle the gripper. Anything requested while typing is dropped afterwards."""
        self.typing = True
        try:
            yield
        finally:
            self.typing = False
            self._reset_requested = self._plan_requested = False
            self._custom_prompt_requested = self._execute_requested = False
            self.pending_target = None
            self._pressed_keys.clear()

    def _on_press(self, key):
        if self.typing:
            return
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
            self.gripper_cmd = 1.0 if self.gripper_closed else -1.0
        elif norm_key == "1":
            self.pending_target = "red"
        elif norm_key == "2":
            self.pending_target = "green"
        elif norm_key == "3":
            self.pending_target = "blue"
        elif norm_key in ("4",):
            self.pending_target = "yellow"
        elif norm_key in ("5",):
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

    def consume_reset(self) -> bool:
        """True once after the reset key was pressed."""
        if self._reset_requested:
            self._reset_requested = False
            return True
        return False

    def get_action(self) -> np.ndarray:
        """
        Polls the held keys, moves the joint targets within limits, and returns the 6D action
        [j0, j1, j2, j3, j4, gripper].
        """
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

        # SO-101 gripper: -1.0 closes, 1.0 opens, 0.0 holds the current jaw angle
        return np.array([*self.target_qpos, self.gripper_cmd])

    def stop(self):
        """Stops the keyboard listener thread."""
        if self.listener is not None:
            self.listener.stop()
