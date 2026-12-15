"""
Builds the labelled decision eval set from logged runs (results/runs/*/events.jsonl).

Each `decision` event becomes one row: the exact state record and options Laya saw, labelled with the
option that simulator truth says was right (evaluation/oracle.py). Rows use Laya's
{state, questions, expected, tags} JSONL format, so the same file scores zero-shot Laya, a fine-tuned
checkpoint (laya.train TrainConfig.eval_data) or the rule fallback. Extra fields go under "meta".

  python -m ddvla.evaluation.label_decisions                      # all runs -> results/eval/decisions.jsonl
  python -m ddvla.evaluation.label_decisions --tag eval-live --out results/eval/live.jsonl
  python -m ddvla.evaluation.label_decisions --exclude-ambiguous

Prints the class balance, why rows were skipped, how often the logged decisions matched the labels,
and per-field VLM perception accuracy against truth.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from ..decision.step_options import QUESTION_ID, RECOVER_KEY, REPLAN_KEY, build_questions
from ..planning.plan import PlanError, Skill, expand_plan
from .oracle import label_decision, perception_truth
from .summarize import DEFAULT_RESULTS_DIR, REPO_ROOT, load_runs, wilson

PERCEPTION_FIELDS = ("gripper_status", "arm_relation_to_object", "object_grasped", "object_on_table")
CLASSES = ("redo", "current", "next", "recover", "replan")


def option_class(target: str, pointer: int, plan) -> str:
    """Where the right answer sits relative to the plan pointer: the class balance that matters."""
    if target == RECOVER_KEY:
        return "recover"
    if target == REPLAN_KEY:
        return "replan"
    idx = next(i for i, st in enumerate(plan.steps) if st.key == target)
    return {pointer - 1: "redo", pointer: "current", pointer + 1: "next"}[idx]


def label_run(meta: Dict[str, Any], events: List[Dict[str, Any]], skipped: Counter) -> List[Dict[str, Any]]:
    rows = []
    run_id = meta.get("run_id")
    rest: Optional[Dict[str, List[float]]] = None       # true object poses at the last grounding
    plan = None                                         # plan rebuilt from true positions
    logged_steps: Dict[str, Any] = {}                   # key -> logged step (grounded place_xy)
    instruction, episode_fields = None, {}

    for ev in events:
        kind = ev.get("event")
        if kind == "episode_start":
            instruction = ev.get("instruction")
            episode_fields = {"seed": ev.get("seed"), "scene_index": ev.get("scene_index")}
        elif kind == "grounding" and not ev.get("checkpoint"):
            rest = ev.get("ground_truth")
        elif kind == "plan":
            plan, logged_steps = None, {}
            if not ev.get("valid"):
                continue
            rec = ev.get("plan")
            if not rec or rest is None:
                continue   # decisions under this plan are counted as skipped below
            try:
                skills = [Skill(**s) for s in rec["skills"]]
                # The plan this run executed: keep clamped spots, as the live loop did before it refused overlapping spots
                plan = expand_plan(ev.get("instruction", ""), skills, {k: (v[0], v[1]) for k, v in rest.items()},
                                   refuse_unreachable=False)
            except (PlanError, KeyError, TypeError) as e:
                print(f"[label] {run_id}: could not rebuild plan for query {ev.get('query')}: {e}")
                continue
            logged_steps = {s["key"]: s for s in rec["steps"]}
            plan_rest = dict(rest)
        elif kind == "decision":
            if ev.get("mode") == "direction":
                skipped["direction-mode decision (label_moves.py labels these)"] += 1
                continue
            gt = ev.get("ground_truth") or {}
            if plan is None:
                skipped["no rebuildable plan (old run or plan without grounding)"] += 1
                continue
            if "held" not in gt:
                skipped["ground truth without contacts (old run)"] += 1
                continue
            if not ev.get("state_record") or not ev.get("criteria"):
                skipped["no state record (perception failed or old run)"] += 1
                continue
            pointer = int(ev["pointer"])
            lab = label_decision(plan, pointer, gt, plan_rest)
            if lab.target is None:
                skipped[f"out of window ({lab.reason})"] += 1
                continue
            if lab.target not in ev["criteria"]:
                skipped["label not among the logged options"] += 1
                continue

            focus = plan.steps[min(pointer, len(plan.steps) - 1)]
            offset_mm = None
            if focus.place_xy is not None and focus.key in logged_steps and logged_steps[focus.key].get("place_xy"):
                gx, gy = logged_steps[focus.key]["place_xy"]
                offset_mm = round(((gx - focus.place_xy[0]) ** 2 + (gy - focus.place_xy[1]) ** 2) ** 0.5 * 1000, 1)

            cls = option_class(lab.target, pointer, plan)
            source = "perturbed" if ev.get("perturbation") else "live"
            laya = ev.get("laya") or {}
            vlm_state = (ev.get("perception") or {}).get("visual_state") or {}
            tags = [f"source:{source}", f"class:{cls}"] + (["ambiguous"] if lab.ambiguous else [])
            rows.append({
                "id": f"{run_id}#q{ev.get('query')}",
                "state": ev["state_record"],
                "questions": build_questions(ev["criteria"]),
                "expected": {QUESTION_ID: lab.target},
                "tags": tags,
                "meta": {
                    "run": run_id,
                    "episode": ev.get("episode"),
                    **episode_fields,
                    "instruction": instruction,
                    "vlm": (meta.get("vlm") or {}).get("model"),
                    "pointer": pointer,
                    "plan_step": ev.get("expected_step"),
                    "focus_object": focus.obj,               # the objects the perception prompt named,
                    "reference_object": focus.reference,     # enough to rebuild that prompt offline
                    "class": cls,
                    "source": source,
                    "perturbation": ev.get("perturbation"),
                    "label_reason": lab.reason,
                    "true_step": plan.steps[lab.true_step].key if lab.true_step is not None else None,
                    "ambiguous": lab.ambiguous,
                    "placement_offset_mm": offset_mm,
                    "logged": {"laya_choice": laya.get("choice"), "laya_confidence": laya.get("confidence"),
                               "source": ev.get("source"), "final": ev.get("final")},
                    "perception": {"vlm": {k: vlm_state.get(k) for k in PERCEPTION_FIELDS},
                                   "truth": perception_truth(plan, pointer, gt, plan_rest)},
                    "snapshot": ev.get("snapshot"),
                },
            })
    return rows


def pct(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def report(rows: List[Dict[str, Any]], skipped: Counter) -> None:
    print(f"\n## Labelled decisions: {len(rows)} rows")
    clean = [r for r in rows if not r["meta"]["ambiguous"]]
    print(f"   {len(rows) - len(clean)} ambiguous (a fact within its margin of a threshold)")
    if skipped:
        print("\n### Skipped")
        for why, n in skipped.most_common():
            print(f"- {n:4d}  {why}")

    print("\n### Class balance (where the right option sits relative to the plan pointer)")
    print("| class | all | live | perturbed |\n|---|---|---|---|")
    for c in CLASSES:
        sel = [r for r in rows if r["meta"]["class"] == c]
        live = sum(r["meta"]["source"] == "live" for r in sel)
        print(f"| {c} | {len(sel)} | {live} | {len(sel) - live} |")

    probes = [r for r in rows if r["meta"]["perturbation"]]
    if probes:
        print("\n### Probes: does each fault produce the state it aims for?")
        print("| fault | aims for | rows | label classes |\n|---|---|---|---|")
        by_fault: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in probes:
            by_fault[r["meta"]["perturbation"].get("fault", "?")].append(r)
        for fault, sel in sorted(by_fault.items()):
            aim = sel[0]["meta"]["perturbation"].get("target_class", "?")
            classes = Counter(r["meta"]["class"] for r in sel)
            print(f"| {fault} | {aim} | {len(sel)} | {', '.join(f'{c} {n}' for c, n in classes.most_common())} |")

    print("\n### Logged decisions vs. labels (non-ambiguous rows, 95% Wilson)")
    n = len(clean)
    print(f"- Follow the plan (always the current step): {pct(sum(r['meta']['class'] == 'current' for r in clean), n)}")
    laya = [r for r in clean if r["meta"]["logged"]["laya_choice"]]
    print(f"- Laya choice:                               "
          f"{pct(sum(r['meta']['logged']['laya_choice'] == r['expected'][QUESTION_ID] for r in laya), len(laya))}")
    final = [r for r in clean if r["meta"]["logged"]["final"]]
    print(f"- Final action after the guard:              "
          f"{pct(sum(r['meta']['logged']['final'] == r['expected'][QUESTION_ID] for r in final), len(final))}")
    print("  (the final action can legitimately differ: the guard may advance past an already-done step)")

    print("\n### VLM perception vs. truth (focus object, non-ambiguous rows)")
    for f in PERCEPTION_FIELDS:
        pairs = [(r["meta"]["perception"]["vlm"].get(f), r["meta"]["perception"]["truth"].get(f)) for r in clean
                 if r["meta"]["perception"]["vlm"].get(f) is not None and r["meta"]["perception"]["truth"]]
        print(f"- {f:24s} {pct(sum(a == b for a, b in pairs), len(pairs))}")

    offsets = [r["meta"]["placement_offset_mm"] for r in rows if r["meta"]["placement_offset_mm"] is not None]
    if offsets:
        big = sum(o >= 25.0 for o in offsets)
        print(f"\n- Grounded vs. true placement spot: median {sorted(offsets)[len(offsets) // 2]:.1f} mm, "
              f"{big}/{len(offsets)} rows off by >= 25 mm (Laya's planar error was misleading there)")

    seeds = sorted({(r["meta"]["seed"], r["meta"]["scene_index"]) for r in rows}, key=str)
    print(f"\n- Scenes used (seed, scene_index): {len(seeds)}. Keep these out of training data.")


def main():
    ap = argparse.ArgumentParser(description="Label logged decisions from simulator truth.")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--runs", default=None, help="Glob on run folder names")
    ap.add_argument("--tag", default=None, help="Only runs with this tag")
    ap.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "eval", "decisions.jsonl"))
    ap.add_argument("--exclude-ambiguous", action="store_true", help="Leave borderline states out of the file")
    ap.add_argument("--disjoint-from", default=None,
                    help="Another labelled JSONL (e.g. the eval set): drop rows from any scene it uses, so training "
                         "and evaluation never share a layout")
    args = ap.parse_args()

    skipped: Counter = Counter()
    rows: List[Dict[str, Any]] = []
    for meta, events in load_runs(args.results_dir, args.runs, args.tag):
        rows += label_run(meta, events, skipped)
    if args.disjoint_from:
        with open(args.disjoint_from, encoding="utf-8") as f:
            other = {(r["meta"]["seed"], r["meta"]["scene_index"]) for r in map(json.loads, f) if r.get("meta")}
        before = len(rows)
        rows = [r for r in rows if (r["meta"]["seed"], r["meta"]["scene_index"]) not in other]
        if before - len(rows):
            skipped[f"scene also used in {os.path.basename(args.disjoint_from)}"] += before - len(rows)

    report(rows, skipped)
    if args.exclude_ambiguous:
        rows = [r for r in rows if not r["meta"]["ambiguous"]]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(rows)} rows to {os.path.relpath(args.out, REPO_ROOT)}")


if __name__ == "__main__":
    main()
