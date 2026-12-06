"""
Aggregates results/runs/*/ (written by RunLogger) into comparison tables for the report.

  python -m ddvla.evaluation.summarize                                 # group by VLM x decision model
  python -m ddvla.evaluation.summarize --tag baseline                  # only runs tagged "baseline"
  python -m ddvla.evaluation.summarize --group-by vlm,decision,perception
  python -m ddvla.evaluation.summarize --runs "20261125_*"             # glob on run folder names
  python -m ddvla.evaluation.summarize --tag compare --group-by setup   # setups A, B, C and D side by side

Prints a Markdown table and writes results/summary.csv (all metrics) and results/summary.tex
(booktabs table for the report).

Episode success rate = verified successes / attempted episodes, where an attempted episode executed
at least one action. A success is verified when the live loop reported it AND the simulator's final
state does what the instruction asked (evaluation/task_check.py: object lifted, or placed upright on
the requested side). Reported successes that fail the check are counted as false successes.
Episodes that end in reset, timeout, abandoned or interrupted count as failures. Tasks refused at planning
because their placement spot is out of reach end as "unreachable" before any action, so like other episodes
without an action they are not attempted; the Refused column counts them so they stay visible.

Decider columns: "Decider = rule" is how often the decider's own choice matched the rule's on the same input,
Laya's in setup C and the VLM's in setup B. "VLM wait p50" is the median time one decision waited for the VLM:
the perception query in step mode, the move query in setup B, and nothing in setups C and D. "Invalid answers"
is the share of setup B's move answers that were not one of the nine moves; those count as no move.
"""
import argparse
import csv
import fnmatch
import glob
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from ..paths import REPO_ROOT, RESULTS_DIR as DEFAULT_RESULTS_DIR
from .task_check import check_episode

GROUP_KEYS = {
    "vlm": lambda m: (m.get("vlm") or {}).get("model") or (m.get("vlm") or {}).get("backend") or "none",
    "decision": lambda m: (m.get("decision") or {}).get("model") if (m.get("decision") or {}).get("active") else "rules-only",
    "mode": lambda m: m.get("mode") or "step",   # runs logged before modes existed were all step mode
    "setup": lambda m: m.get("setup") if m.get("mode") == "direction" else "A",
    "perception": lambda m: m.get("perception") or "?",
    "env": lambda m: m.get("env") or "?",
    "tags": lambda m: ",".join(m.get("tags") or []) or "-",
    "run_name": lambda m: m.get("run_name") or "-",
    "commit": lambda m: (m.get("git") or {}).get("commit") or "?",
    "run": lambda m: m.get("run_id"),
}


# ------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------

def load_runs(results_dir: str, run_glob: Optional[str], tag: Optional[str]) -> List[Tuple[Dict, List[Dict]]]:
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(results_dir, "runs", "*", "run.json"))):
        run_dir = os.path.dirname(meta_path)
        if run_glob and not fnmatch.fnmatch(os.path.basename(run_dir), run_glob):
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if tag and tag not in (meta.get("tags") or []):
            continue
        events = []
        ev_path = os.path.join(run_dir, "events.jsonl")
        if os.path.exists(ev_path):
            with open(ev_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass  # a crash can leave a truncated last line
        runs.append((meta, events))
    return runs


# ------------------------------------------------------------------------------
# Statistics helpers
# ------------------------------------------------------------------------------

def mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def percentile(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def rate(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def wilson(successes: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    """95% Wilson score interval; behaves sensibly for small n and 0% / 100% rates."""
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# ------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------

def summarize_group(runs: List[Tuple[Dict, List[Dict]]]) -> Dict[str, Any]:
    episodes: Dict[Tuple[str, int], Dict[str, Any]] = {}
    plans, decisions, executions, groundings = [], [], [], []
    probes = 0

    for meta, events in runs:
        rid = meta.get("run_id")
        for ev in events:
            key = (rid, ev.get("episode"))
            kind = ev.get("event")
            if ev.get("episode") is not None:
                ep = episodes.setdefault(key, {"outcome": None, "executions": 0, "recover": 0, "replan": 0,
                                               "instruction": None, "plan": None, "rest": None, "final": None,
                                               "decisions": 0, "vlm_calls": None, "duration_s": None})
            if kind == "episode_end":
                ep["outcome"] = ev.get("outcome")
                ep["duration_s"] = ev.get("duration_s")
                ep["instruction"] = ev.get("instruction")
                if ev.get("vlm_calls") is not None:
                    ep["vlm_calls"] = sum(ev["vlm_calls"].values())
                if ev.get("final_truth"):
                    ep["final"] = ev["final_truth"]
            elif kind == "plan":
                plans.append(ev)
                if ev.get("episode") is not None and ev.get("valid"):
                    ep["plan"] = ev.get("plan")
            elif kind == "decision":
                if ev.get("perturbation"):
                    probes += 1   # probe decisions are never executed; keep them out of the episode metrics
                else:
                    decisions.append(ev)
                    if ev.get("episode") is not None:
                        ep["decisions"] += 1
            elif kind == "grounding":
                groundings.append(ev)
                if ev.get("episode") is not None and ep["rest"] is None:
                    ep["rest"] = ev.get("ground_truth")   # resting positions at the first plan
            elif kind == "execution":
                executions.append(ev)
                if ev.get("episode") is not None:
                    if ev.get("ground_truth"):
                        ep["last_truth"] = ev["ground_truth"]   # runs before episode_end logged final_truth
                    ep["executions"] += 1
                    if ev.get("action") in ("recover", "replan"):
                        ep[ev["action"]] += 1

    attempted = [e for e in episodes.values() if e["executions"] > 0]
    refused = [e for e in episodes.values() if e["outcome"] == "unreachable"]
    listed = [e for e in episodes.values() if e["executions"] > 0 or e["outcome"] == "unreachable"]
    for e in listed:
        e["check"] = check_episode(e["instruction"] or "", e["plan"], e["final"] or e.get("last_truth"), e["rest"])
    claimed = [e for e in attempted if e["outcome"] == "success"]
    # A reported success whose final state could not be checked (no ground truth logged) still counts
    succ = [e for e in claimed if e["check"].get("ok") is not False]
    lo, hi = wilson(len(succ), len(attempted))

    # Decision layer
    with_laya = [d for d in decisions if d.get("laya")]
    laya_ok = [d for d in with_laya if d["laya"].get("success")]
    with_perception = [d for d in decisions if "perception" in d]   # direction mode has no per-step perception
    perceived = [d for d in with_perception if (d.get("perception") or {}).get("ok")]
    by_laya = [d for d in decisions if d.get("source") == "laya" and d.get("rule_choice")]
    decided = [d for d in decisions if d.get("final")]
    labelled = [d for d in decided if d.get("label")]
    # Setup B: answers to the move question. A query that got no answer at all has no "parse" and stays out.
    vlm_answers = [d for d in decisions if (d.get("vlm") or {}).get("parse")]
    vlm_valid = [d for d in vlm_answers if d["vlm"].get("choice")]
    by_vlm = [d for d in decisions if d.get("source") == "vlm" and d.get("rule_choice")]

    def latencies(rows, getter):
        out = []
        for r in rows:
            try:
                v = getter(r)
            except (KeyError, TypeError):
                v = None
            if isinstance(v, (int, float)):
                out.append(float(v))
        return out

    laya_ms = latencies(laya_ok, lambda d: d["laya"]["latency_ms"])
    perc_s = latencies(perceived, lambda d: d["perception"]["latency_s"])
    vlm_move_s = latencies(vlm_answers, lambda d: d["vlm"]["latency_s"])
    cycle_s = latencies(decisions, lambda d: d["cycle_latency_s"])
    plan_s = latencies(plans, lambda p: p["latency_s"])
    ground_mm = [v for g in groundings for v in (g.get("error_mm") or {}).values() if isinstance(v, (int, float))]
    step_exec = [e for e in executions if e.get("action") == "step"]

    return {
        "runs": len(runs),
        "episodes": len(attempted),
        "successes": len(succ),
        "success_rate": rate(len(succ), len(attempted)),
        "success_ci_lo": lo,
        "success_ci_hi": hi,
        "claimed_successes": len(claimed),
        "false_successes": len(claimed) - len(succ),
        "unchecked_successes": sum(1 for e in claimed if e["check"].get("ok") is None),
        "task_done_unclaimed": sum(1 for e in attempted if e["outcome"] != "success" and e["check"].get("ok")),
        "timeouts": sum(1 for e in attempted if e["outcome"] == "timeout"),
        "unreachable": len(refused),
        "exec_per_success": mean([e["executions"] for e in succ]),
        "recover_per_ep": mean([e["recover"] for e in attempted]),
        "replan_per_ep": mean([e["replan"] for e in attempted]),
        "step_success_rate": rate(sum(1 for e in step_exec if e.get("success")), len(step_exec)),
        "plans": len(plans),
        "plan_valid_rate": rate(sum(1 for p in plans if p.get("valid")), len(plans)),
        "plan_latency_p50_s": percentile(plan_s, 0.5),
        "grounding_err_mean_mm": mean(ground_mm),
        "grounding_missed": sum(len(g.get("missing") or []) for g in groundings),
        "decisions": len(decisions),
        "probe_decisions": probes,
        "perception_fail_rate": rate(len(with_perception) - len(perceived), len(with_perception)),
        "perception_latency_p50_s": percentile(perc_s, 0.5),
        "laya_error_rate": rate(len(with_laya) - len(laya_ok), len(with_laya)),
        "laya_conf_mean": mean(latencies(laya_ok, lambda d: d["laya"]["confidence"])),
        # None, shown as "-", when Laya never answered, as in rule-only runs
        "laya_accept_rate": rate(sum(1 for d in decisions if d.get("source") == "laya"), len(decided)) if with_laya else None,
        "fallback_rate": rate(sum(1 for d in decisions if str(d.get("source", "")).startswith("fallback")), len(decided)),
        "guard_override_rate": rate(sum(1 for d in decided if d.get("guard_override")), len(decided)),
        "laya_latency_p50_ms": percentile(laya_ms, 0.5),
        "laya_latency_p95_ms": percentile(laya_ms, 0.95),
        "cycle_latency_p50_s": percentile(cycle_s, 0.5),
        "decisions_per_ep": mean([e["decisions"] for e in attempted]),
        "vlm_calls_per_ep": mean([e["vlm_calls"] for e in attempted if e["vlm_calls"] is not None]),
        "ep_time_mean_s": mean([e["duration_s"] for e in attempted if isinstance(e["duration_s"], (int, float))]),
        "laya_rule_agreement": rate(sum(1 for d in by_laya if d.get("chosen") == d["rule_choice"]), len(by_laya)),
        "vlm_move_answers": len(vlm_answers),
        "vlm_move_valid_rate": rate(len(vlm_valid), len(vlm_answers)),
        "vlm_move_exact_rate": rate(sum(1 for d in vlm_answers if d["vlm"]["parse"] == "exact"), len(vlm_answers)),
        "vlm_rule_agreement": rate(sum(1 for d in by_vlm if d.get("chosen") == d["rule_choice"]), len(by_vlm)),
        "vlm_move_latency_p50_s": percentile(vlm_move_s, 0.5),
        "vlm_move_latency_p95_s": percentile(vlm_move_s, 0.95),
        "explore_rate": rate(sum(1 for d in decisions if d.get("explore")), len(decisions)),
        "labelled_decisions": len(labelled),
        "laya_label_acc": rate(sum(1 for d in labelled if (d.get("laya") or {}).get("choice") == d["label"]), len(labelled)),
        "final_label_acc": rate(sum(1 for d in labelled if d["final"] == d["label"]), len(labelled)),
        "_episodes": [{"run": k[0], "episode": k[1], "instruction": e["instruction"], "outcome": e["outcome"],
                       "check": e["check"]} for k, e in sorted(episodes.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0))
                      if e in listed],
    }


# ------------------------------------------------------------------------------
# Output
# ------------------------------------------------------------------------------

def fmt_pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{100 * v:.0f}%"


def fmt_num(v: Optional[float], digits: int = 2) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def first_set(*values: Optional[float]) -> Optional[float]:
    """The first value that is not None: a column shared by setups that measure it in different places."""
    return next((v for v in values if v is not None), None)


def success_cell(s: Dict[str, Any]) -> str:
    if not s["episodes"]:
        return "-"
    return (f"{s['successes']}/{s['episodes']} ({100 * s['success_rate']:.0f}%, "
            f"95% CI {100 * s['success_ci_lo']:.0f}-{100 * s['success_ci_hi']:.0f})")


# (header, formatter) for the compact Markdown / LaTeX tables; formatters return plain text
COMPACT_COLUMNS = [
    ("Success", success_cell),
    ("False success", lambda s: str(s["false_successes"]) if s["episodes"] else "-"),
    ("Refused", lambda s: str(s["unreachable"])),
    ("Decisions/ep", lambda s: fmt_num(s["decisions_per_ep"], 1)),
    ("VLM calls/ep", lambda s: fmt_num(s["vlm_calls_per_ep"], 1)),
    ("Time/ep (s)", lambda s: fmt_num(s["ep_time_mean_s"], 0)),
    ("Laya accepted", lambda s: fmt_pct(s["laya_accept_rate"])),
    ("Decider = rule", lambda s: fmt_pct(first_set(s["laya_rule_agreement"], s["vlm_rule_agreement"]))),
    ("Laya p50 (ms)", lambda s: fmt_num(s["laya_latency_p50_ms"], 0)),
    ("VLM wait p50 (s)", lambda s: fmt_num(first_set(s["perception_latency_p50_s"], s["vlm_move_latency_p50_s"]), 1)),
    ("Invalid answers", lambda s: fmt_pct(None if s["vlm_move_valid_rate"] is None else 1 - s["vlm_move_valid_rate"])),
    ("Guard override", lambda s: fmt_pct(s["guard_override_rate"])),
]


def latex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def write_outputs(rows: List[Tuple[Tuple[str, ...], Dict[str, Any]]], group_by: List[str], out_dir: str) -> None:
    metric_names = list(rows[0][1].keys())

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(group_by + metric_names)
        for key, s in rows:
            w.writerow(list(key) + ["" if s[m] is None else (round(s[m], 4) if isinstance(s[m], float) else s[m])
                                    for m in metric_names])

    tex_path = os.path.join(out_dir, "summary.tex")
    headers = [g.capitalize() for g in group_by] + [h for h, _ in COMPACT_COLUMNS]
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Generated by ddvla/evaluation/summarize.py -- do not edit by hand\n")
        f.write("\\begin{tabular}{" + "l" * len(group_by) + "r" * len(COMPACT_COLUMNS) + "}\n\\toprule\n")
        f.write(" & ".join(latex_escape(h) for h in headers) + " \\\\\n\\midrule\n")
        for key, s in rows:
            cells = [latex_escape(k) for k in key] + [latex_escape(fn(s)) for _, fn in COMPACT_COLUMNS]
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for key, s in rows:
        print("| " + " | ".join(list(key) + [fn(s) for _, fn in COMPACT_COLUMNS]) + " |")
    print(f"\nWrote {os.path.relpath(csv_path, REPO_ROOT)} (all metrics) and {os.path.relpath(tex_path, REPO_ROOT)}")


def print_episodes(rows: List[Tuple[Tuple[str, ...], Dict[str, Any]]]) -> None:
    for key, s in rows:
        print("\n" + " / ".join(key))
        print("| Run | Ep | Instruction | Reported | Sim check |")
        print("|---|---|---|---|---|")
        for e in s["_episodes"]:
            ok = {True: "ok", False: "FAIL", None: "?"}[e["check"].get("ok")]
            print(f"| {e['run']} | {e['episode']} | {e['instruction']} | {e['outcome']} | "
                  f"{ok}: {e['check'].get('reason')} |")
    print()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize logged runs into model-comparison tables.")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--group-by", default="vlm,decision",
                    help=f"Comma-separated keys from: {', '.join(GROUP_KEYS)}")
    ap.add_argument("--tag", default=None, help="Only include runs with this tag")
    ap.add_argument("--runs", default=None, help="Glob on run folder names, e.g. '20261125_*'")
    ap.add_argument("--per-episode", action="store_true",
                    help="Also print every episode's reported outcome next to the simulator check")
    args = ap.parse_args(argv)

    group_by = [g.strip() for g in args.group_by.split(",") if g.strip()]
    unknown = [g for g in group_by if g not in GROUP_KEYS]
    if unknown:
        ap.error(f"unknown --group-by key(s): {unknown}; choose from {list(GROUP_KEYS)}")

    runs = load_runs(args.results_dir, args.runs, args.tag)
    if not runs:
        print(f"No runs found under {os.path.join(args.results_dir, 'runs')}")
        return 1

    groups: Dict[Tuple[str, ...], List] = defaultdict(list)
    for meta, events in runs:
        groups[tuple(str(GROUP_KEYS[g](meta)) for g in group_by)].append((meta, events))

    rows = [(key, summarize_group(groups[key])) for key in sorted(groups)]
    if args.per_episode:
        print_episodes(rows)
    rows = [(key, {k: v for k, v in s.items() if not k.startswith("_")}) for key, s in rows]
    write_outputs(rows, group_by, args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
