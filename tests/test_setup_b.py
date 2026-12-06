"""
Setup B: the VLM picks every move in direction mode. Reading its answers, the prompt it gets, the command line,
what the session does with each kind of answer, and the summary columns. No simulator and no VLM server.

  python -m pytest tests/test_setup_b.py
"""
import argparse

import pytest

from ddvla.config import CONFIG
from ddvla.decision.direction import OPTIONS, QUESTION_INSTRUCTIONS, GoalTracker, MoveState, move_record
from ddvla.evaluation.summarize import COMPACT_COLUMNS, summarize_group
from ddvla.planning.plan import Skill, expand_plan
from ddvla.vlm import CountingVLM, MockVLM
from ddvla.vlm.parsing import parse_move_choice
from ddvla.vlm.prompts import move_choice_prompt

HOVER, GRASP = CONFIG.ELEVATION_HOVER, CONFIG.ELEVATION_GRASP_CUBE


@pytest.mark.parametrize("text, expected", [
    ("MOVE_DOWN", ("MOVE_DOWN", "exact")),
    (" move_down.\n", ("MOVE_DOWN", "exact")),
    ("`CLOSE`", ("CLOSE", "exact")),
    ("**OPEN**", ("OPEN", "exact")),
    ('{"move": "MOVE_LEFT"}', ("MOVE_LEFT", "contained")),
    ("The next move is MOVE_UP, since the jaws are closed on the cube", ("MOVE_UP", "contained")),
    ("MOVE_UP or MOVE_DOWN", (None, "ambiguous")),
    ("Move down", (None, "none")),          # not an option name as written
    ("MOVE_FORWARDS", (None, "none")),
    ("UP", (None, "none")),
    ("", (None, "none")),
])
def test_answers_are_read_strictly(text, expected):
    assert parse_move_choice(text, OPTIONS) == expected


def pick_state(eef=(-0.30, -0.10, HOVER), jaws="open"):
    return MoveState(goal="pick", obj="red_cube", jaws=jaws, eef=eef, target_xy=(-0.30, -0.10), low_z=GRASP,
                     travel_z=HOVER, instruction="Pick up the red cube")


def test_prompt_carries_the_record_and_every_option_laya_sees():
    record = move_record(pick_state())
    prompt = move_choice_prompt(record, OPTIONS, QUESTION_INSTRUCTIONS)
    assert record in prompt and QUESTION_INSTRUCTIONS in prompt
    for key, text in OPTIONS.items():
        assert f"- {key}: {text}" in prompt


def test_mock_answers_with_the_hint_and_every_move_query_is_counted():
    vlm = CountingVLM(MockVLM())
    assert vlm.choose_move(None, None, "prompt", hint="MOVE_DOWN")["text"] == "MOVE_DOWN"
    assert vlm.calls["move"] == 1


def test_command_line_allows_setup_b_only_in_direction_mode(monkeypatch):
    from ddvla.runtime import cli
    monkeypatch.setattr(cli, "load_env_file", lambda path: None)
    args = cli.parse_args(["--mode", "direction", "--decider", "vlm", "--vlm", "mock"])
    assert args.decider == "vlm"
    with pytest.raises(SystemExit):
        cli.parse_args(["--decider", "vlm", "--vlm", "mock"])                       # step mode
    with pytest.raises(SystemExit):
        cli.parse_args(["--mode", "direction", "--decider", "vlm", "--vlm", "none"])


# ------------------------------------------------------------------------------
# What the session does with each kind of answer
# ------------------------------------------------------------------------------

class FakeResults:
    def __init__(self):
        self.events, self.ended = [], []

    def log(self, event, **fields):
        self.events.append(dict(fields, event=event))

    def end_episode(self, outcome, **fields):
        self.ended.append(outcome)


def bare_session(monkeypatch, episodes=1, max_errors=3):
    """A DirectionSession with just the state on_decision uses, no simulator."""
    from ddvla.runtime import direction_session
    monkeypatch.setattr(direction_session.time, "sleep", lambda s: None)
    s = direction_session.DirectionSession.__new__(direction_session.DirectionSession)
    s.args = argparse.Namespace(decider="vlm", auto=False, episodes=episodes, explore=0.0, max_errors=max_errors)
    plan = expand_plan("Pick up the red cube", [Skill("PICK", "red_cube")], {"red_cube": (-0.30, -0.10)})
    s.tracker, s.results, s.laya = GoalTracker(plan), FakeResults(), None
    s.idle_actions = s.consecutive_errors = s.episodes_done = 0
    s.auto_trigger = s.stop_requested = s.pending_reset = False
    s.pending_action = None
    return s


def decide(s, result, rule_choice="MOVE_DOWN"):
    s.on_decision(pick_state(), result, 1.0, {"query": 1, "rule_choice": rule_choice})
    return s.results.events[-1]


def test_a_valid_answer_is_the_move(monkeypatch):
    s = bare_session(monkeypatch)
    ev = decide(s, {"ok": True, "text": "MOVE_DOWN", "latency_s": 1.2, "server_ms": 900.0})
    assert (ev["source"], ev["chosen"], ev["final"]) == ("vlm", "MOVE_DOWN", "MOVE_DOWN")
    assert ev["vlm"]["parse"] == "exact" and ev["vlm"]["latency_s"] == 1.2 and ev["laya"] is None
    assert s.pending_action[0] == "MOVE_DOWN"


def test_an_answer_that_is_not_a_move_is_no_move_never_the_rule(monkeypatch):
    s = bare_session(monkeypatch)
    for k in range(3):
        ev = decide(s, {"ok": True, "text": "Move down", "latency_s": 1.0})
        assert (ev["source"], ev["chosen"], ev["final"]) == ("vlm_invalid", None, None)
    assert s.results.ended == ["abandoned"] and s.pending_action is None   # three idle actions end the episode


def test_done_before_the_plan_is_finished_is_rejected(monkeypatch):
    s = bare_session(monkeypatch)
    ev = decide(s, {"ok": True, "text": "DONE", "latency_s": 1.0})
    assert (ev["chosen"], ev["final"], ev["guard_override"]) == ("DONE", None, True)
    assert s.idle_actions == 1


def test_no_answer_at_all_is_retried_not_counted_as_idle(monkeypatch):
    s = bare_session(monkeypatch, max_errors=3)
    for k in range(3):
        ev = decide(s, {"ok": False, "error": "no answer from the VLM server", "latency_s": 60.0})
        assert ev["source"] is None and "parse" not in ev["vlm"]
    assert s.idle_actions == 0 and s.results.ended == []
    assert s.consecutive_errors == 3 and s.stop_requested


# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------

def test_summary_reports_valid_answers_agreement_and_wait():
    def move(text, choice, parse, rule_choice, latency):
        return {"event": "decision", "episode": 1, "mode": "direction", "rule_choice": rule_choice,
                "vlm": {"text": text, "choice": choice, "parse": parse, "latency_s": latency},
                "source": "vlm" if choice else "vlm_invalid", "chosen": choice, "final": choice}

    events = [
        {"event": "episode_start", "episode": 1, "instruction": "Pick up the red cube"},
        move("MOVE_DOWN", "MOVE_DOWN", "exact", "MOVE_DOWN", 1.0),
        move("MOVE_LEFT", "MOVE_LEFT", "exact", "MOVE_RIGHT", 2.0),
        move("Move down", None, "none", "MOVE_DOWN", 3.0),
        {"event": "decision", "episode": 1, "mode": "direction", "rule_choice": "MOVE_DOWN",
         "vlm": {"error": "no answer", "latency_s": 60.0}, "source": None, "chosen": None, "final": None},
        {"event": "execution", "episode": 1, "action": "move", "move": "MOVE_DOWN", "success": True},
        {"event": "episode_end", "episode": 1, "outcome": "abandoned", "instruction": "Pick up the red cube",
         "vlm_calls": {"plan": 1, "ground": 5, "move": 4}, "duration_s": 40.0},
    ]
    s = summarize_group([({"run_id": "e1", "mode": "direction", "setup": "B"}, events)])
    assert s["vlm_move_answers"] == 3                       # the unanswered query is a server problem
    assert s["vlm_move_valid_rate"] == pytest.approx(2 / 3)
    assert s["vlm_rule_agreement"] == pytest.approx(1 / 2)
    assert s["vlm_move_latency_p50_s"] == pytest.approx(2.0)
    assert s["vlm_calls_per_ep"] == 10
    cells = {header: fn(s) for header, fn in COMPACT_COLUMNS}
    assert (cells["Decider = rule"], cells["VLM wait p50 (s)"], cells["Invalid answers"]) == ("50%", "2.0", "33%")
