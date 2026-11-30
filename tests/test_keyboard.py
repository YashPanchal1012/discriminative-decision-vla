"""
Interactive keys: typing an instruction at the T prompt must not fire session commands. The pynput listener hears
every key in every window, so without the pause the letters of "put the green cube..." planned, reopened the
prompt and toggled the gripper.

  python -m pytest tests/test_keyboard.py
"""
import pytest

keyboard = pytest.importorskip("pynput.keyboard")

from ddvla.runtime.keyboard import SO101Keyboard  # noqa: E402


def press_text(kb, text):
    for ch in text:
        kb._on_press(keyboard.Key.space if ch == " " else keyboard.KeyCode.from_char(ch))


def test_keys_act_as_commands_outside_the_prompt():
    kb = SO101Keyboard(listen=False)
    press_text(kb, "pt")
    assert kb.check_plan_trigger() and kb.check_prompt_trigger()


def test_typing_at_the_prompt_fires_nothing():
    kb = SO101Keyboard(listen=False)
    gripper = kb.gripper_cmd
    with kb.paused():
        press_text(kb, "put the green cube to the left of the blue cube 1 q x")
        kb._on_press(keyboard.Key.enter)
    assert not kb.check_plan_trigger() and not kb.check_prompt_trigger() and not kb.check_execute_trigger()
    assert kb.check_target_switch() is None and not kb._reset_requested and kb.gripper_cmd == gripper
