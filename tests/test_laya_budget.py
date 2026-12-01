"""
Laya fits every option of a question into a 192-token budget and cuts each option short when they do not fit:
35 tokens each with five options. These tests check, with Laya's own tokenizer, that no step-mode option window
and no direction option is cut, so Laya always sees the facts that tell the options apart.

Skipped when laya or its cached checkpoint is not available.  python -m pytest tests/test_laya_budget.py
"""
import os

import pytest

pytest.importorskip("laya")

from laya.common import build_head  # noqa: E402
from laya.train import to_internal  # noqa: E402

from ddvla.decision.direction import build_move_questions  # noqa: E402
from ddvla.decision.step_options import build_questions, build_step_options  # noqa: E402
from ddvla.planning.plan import Skill, expand_plan  # noqa: E402

HEAD_BUDGET = 192


@pytest.fixture(scope="module")
def tokenizer():
    from laya.train import resolve_checkpoint_dir
    from transformers import AutoTokenizer
    old = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"   # use the cached checkpoint only; never download in a test
    try:
        path = resolve_checkpoint_dir("english")
    except Exception as e:
        pytest.skip(f"Laya checkpoint not cached: {e}")
    finally:
        if old is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old
    return AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))


def head_stats(tokenizer, questions):
    (qid, q), = questions.items()
    _ids, _markers, stats = build_head(tokenizer, to_internal(qid, q), HEAD_BUDGET)
    return stats


def test_direction_options_are_not_cut(tokenizer):
    stats = head_stats(tokenizer, build_move_questions())
    assert stats["tokens_per_option"] is None and stats["options_distinct"] == 9


POSITIONS = {"red_cube": (-0.24, 0.05), "green_cube": (-0.33, 0.15), "blue_cube": (-0.25, -0.06),
             "yellow_pen": (-0.30, 0.20), "soda_can": (-0.26, -0.15)}
PLANS = [
    [Skill("PICK", o)] for o in POSITIONS
] + [
    [Skill("PICK", "yellow_pen"), Skill("PLACE", "yellow_pen", "soda_can", "in_front_of")],
    [Skill("PICK", "soda_can"), Skill("PLACE", "soda_can", "yellow_pen", "right_of")],
    [Skill("PICK", "green_cube"), Skill("PLACE", "green_cube", "blue_cube", "near")],
]


@pytest.mark.parametrize("skills", PLANS, ids=lambda s: "->".join(k.describe() for k in s))
def test_step_options_are_not_cut(tokenizer, skills):
    plan = expand_plan("test", skills, POSITIONS)
    for pointer in range(len(plan.steps)):
        criteria, _ = build_step_options(plan, pointer)
        stats = head_stats(tokenizer, build_questions(criteria))
        assert stats["tokens_per_option"] is None, (pointer, criteria)
