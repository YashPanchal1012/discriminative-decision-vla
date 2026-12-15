"""
Labels direction-mode decisions (setups C and D) and writes them as Laya training or evaluation rows.

Every logged decision carries the MoveState the decider saw. Two labels come from rule() in
decision/direction.py:

  rule    rule() on that same perceived MoveState, which is what setup D does. Training on these teaches
          Laya to reproduce setup D, so setup C can at best match it.
  oracle  rule() on a MoveState rebuilt from simulator truth: the true jaw state, the true gripper position,
          and the true object or placement spot with the same grip offset. Where the two labels differ,
          perception or grounding was off, and no decider reading the perceived state could have known.

  python -m ddvla.evaluation.label_moves --tag train --out results/train/moves.jsonl
  python -m ddvla.evaluation.label_moves --tag eval-dir --labels oracle --out results/eval/moves.jsonl

Rows use Laya's {state, questions, expected} format, so laya.train.finetune (decision/finetune.py) and
evaluation/score_laya.py read them directly. Prints the label balance and how often each decider agreed.
"""
import argparse
import dataclasses
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from ..decision.direction import QUESTION_ID, MoveState, build_move_questions, rule
from ..planning.plan import PlanError, Skill, expand_plan
from .oracle import CLAMP_Q_MAX, skill_spans
from .summarize import DEFAULT_RESULTS_DIR, REPO_ROOT, load_runs, wilson


def truth_jaws(gt: Dict[str, Any]) -> str:
    """Jaw state from simulator truth: both jaws on an object with the servo below the clamp cutoff = holding."""
    if float(gt["gripper_qpos"]) >= CLAMP_Q_MAX:
        return "open"
    return "holding" if gt.get("held") else "empty"


def move_state_from_log(ms: Dict[str, Any]) -> MoveState:
    ms = dict(ms)
    ms["eef"] = tuple(ms["eef"])
    ms["target_xy"] = tuple(ms["target_xy"]) if ms.get("target_xy") is not None else None
    return MoveState(**ms)


def truth_state(state: MoveState, ev: Dict[str, Any], true_plan) -> Optional[MoveState]:
    """The logged MoveState with the jaws, the gripper and the target replaced by simulator truth."""
    gt = ev["ground_truth"]
    target = None
    if state.target_xy is not None:
        anchor = ev.get("anchor_xy")
        if anchor is None:
            return None
        if state.goal == "pick":
            if state.obj not in gt["objects"]:
                return None
            true_anchor = gt["objects"][state.obj][:2]
        else:
            if true_plan is None:
                return None
            true_anchor = true_plan.steps[skill_spans(true_plan)[state.skill][0]].place_xy
        target = (true_anchor[0] + state.target_xy[0] - anchor[0], true_anchor[1] + state.target_xy[1] - anchor[1])
    return dataclasses.replace(state, jaws=truth_jaws(gt), eef=tuple(gt["eef_xyz"]), target_xy=target)


def label_run(meta: Dict[str, Any], events: List[Dict[str, Any]], skipped: Counter,
              labels: str = "rule", current_options: bool = False) -> List[Dict[str, Any]]:
    """current_options: give each row today's option texts instead of the ones the run logged, to score a
    checkpoint trained after the options changed. The record text is unchanged either way."""
    rows = []
    run_id = meta.get("run_id")
    rest, true_plan, episode_fields, instruction = None, None, {}, None
    for ev in events:
        kind = ev.get("event")
        if kind == "episode_start":
            instruction = ev.get("instruction")
            episode_fields = {"seed": ev.get("seed"), "scene_index": ev.get("scene_index")}
        elif kind == "grounding" and not ev.get("checkpoint"):
            rest = ev.get("ground_truth")
        elif kind == "plan" and ev.get("valid"):
            true_plan = None
            rec = ev.get("plan")
            if rec and rest:
                try:
                    skills = [Skill(**s) for s in rec["skills"]]
                    # The plan this run executed: keep clamped spots, as the live loop did before it refused overlapping spots
                    true_plan = expand_plan(ev.get("instruction", ""), skills,
                                            {k: (v[0], v[1]) for k, v in rest.items()}, refuse_unreachable=False)
                except (PlanError, KeyError, TypeError):
                    true_plan = None
        elif kind == "decision" and ev.get("mode") == "direction":
            state = move_state_from_log(ev["move_state"])
            truth = truth_state(state, ev, true_plan)
            if truth is None:
                skipped["no simulator truth for the target"] += 1
                continue
            rule_label, oracle_label = rule(state), rule(truth)
            expected = rule_label if labels == "rule" else oracle_label
            laya = ev.get("laya") or {}
            rows.append({
                "id": f"{run_id}#m{ev.get('query')}",
                "state": ev["state_record"],
                "questions": build_move_questions(None if current_options else ev.get("criteria")),
                "expected": {QUESTION_ID: expected},
                "tags": [f"goal:{state.goal}", f"label:{expected}"]
                        + (["perception-limited"] if rule_label != oracle_label else [])
                        + (["explore"] if ev.get("explore") else []),
                "meta": {
                    "run": run_id, "episode": ev.get("episode"), **episode_fields, "instruction": instruction,
                    "setup": meta.get("setup"), "goal": state.goal, "object": state.obj,
                    "rule_label": rule_label, "oracle_label": oracle_label,
                    "chosen": ev.get("chosen"), "final": ev.get("final"), "source": ev.get("source"),
                    "explore": bool(ev.get("explore")), "laya_confidence": laya.get("confidence"),
                },
            })
    return rows


def pct(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def report(rows: List[Dict[str, Any]], skipped: Counter) -> None:
    print(f"\n## Labelled move decisions: {len(rows)} rows")
    for why, n in skipped.most_common():
        print(f"- skipped {n:4d}  {why}")
    by_label = Counter(r["expected"][QUESTION_ID] for r in rows)
    print("\n### Label balance\n| label | rows |\n|---|---|")
    for label, n in by_label.most_common():
        print(f"| {label} | {n} |")
    n = len(rows)
    print("\n### Agreement (95% Wilson)")
    print(f"- rule on perception vs. rule on truth: {pct(sum(r['meta']['rule_label'] == r['meta']['oracle_label'] for r in rows), n)}"
          "  (the rest are perception-limited)")
    for setup in sorted({r["meta"]["setup"] for r in rows if r["meta"]["setup"]}):
        sel = [r for r in rows if r["meta"]["setup"] == setup and r["meta"]["chosen"]]
        if not sel:
            continue
        print(f"- setup {setup}, decider's choice vs. rule label: "
              f"{pct(sum(r['meta']['chosen'] == r['meta']['rule_label'] for r in sel), len(sel))}")
        print(f"- setup {setup}, decider's choice vs. truth label: "
              f"{pct(sum(r['meta']['chosen'] == r['meta']['oracle_label'] for r in sel), len(sel))}")
    goals = defaultdict(int)
    for r in rows:
        goals[r["meta"]["goal"]] += 1
    print(f"- rows by goal: {dict(goals)}; explore moves: {sum(r['meta']['explore'] for r in rows)}")


def main():
    ap = argparse.ArgumentParser(description="Label direction-mode decisions for Laya training and evaluation.")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--runs", default=None, help="Glob on run folder names")
    ap.add_argument("--tag", default=None, help="Only runs with this tag")
    ap.add_argument("--labels", choices=["rule", "oracle"], default="rule",
                    help="rule: what setup D does on the same input (consistent, the default for training); "
                         "oracle: the rule on simulator truth")
    ap.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "train", "moves.jsonl"))
    ap.add_argument("--disjoint-from", default=None,
                    help="Another labelled JSONL: drop rows from any scene it uses, so training and evaluation "
                         "never share a layout")
    ap.add_argument("--current-options", action="store_true",
                    help="Use today's option texts instead of the ones each run logged, e.g. to score a checkpoint "
                         "trained after the options changed")
    args = ap.parse_args()

    skipped: Counter = Counter()
    rows: List[Dict[str, Any]] = []
    for meta, events in load_runs(args.results_dir, args.runs, args.tag):
        if meta.get("mode") == "direction":
            rows += label_run(meta, events, skipped, args.labels, args.current_options)
    if args.disjoint_from:
        with open(args.disjoint_from, encoding="utf-8") as f:
            other = {(r["meta"]["seed"], r["meta"]["scene_index"]) for r in map(json.loads, f) if r.get("meta")}
        before = len(rows)
        rows = [r for r in rows if (r["meta"]["seed"], r["meta"]["scene_index"]) not in other]
        if before - len(rows):
            skipped[f"scene also used in {os.path.basename(args.disjoint_from)}"] += before - len(rows)

    report(rows, skipped)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(rows)} rows to {os.path.relpath(args.out, REPO_ROOT)}")


if __name__ == "__main__":
    main()
