"""
src/evaluation/replay_vlm.py

Compares VLM backbones offline on frames saved by a logged run, so every model sees the same states and the
arm never has to run again. Two tasks, both scored against simulator truth:

  perception  each labelled decision (label_decisions.label_run): the saved side + top views and the same
              prompt the live loop sent (VLMPlannerEngine.perceive, same focus and reference object),
              scored per visual_state field against oracle.perception_truth
  grounding   each planning query: the overhead view with the arm parked, one /ground call per object
              through the live grounding path (OverheadVisualGrounding.ground_target_vlm: workspace zoom,
              box or point, SAM 2 mask, contour centroid), scored as planar error to the true position

Workflow (one model per Colab server; restart it with `colab/launch_vlm.py --model <id>`):

  python src/evaluation/replay_vlm.py run --colab_url https://....trycloudflare.com --tag bench
  python src/evaluation/replay_vlm.py report                      # Markdown tables over all replayed models
  python src/evaluation/replay_vlm.py report --md results/vlm_bench/report.md

Results go to results/vlm_bench/<model>/ (meta.json, perception.jsonl, grounding.jsonl). Rows are appended as
they finish, so an interrupted run resumes where it stopped. The report scores every model on the rows all of
them finished, and leaves ambiguous states (a fact near its threshold) out unless --include-ambiguous.

Record the benchmark run with `--snapshots png`: JPEG frames are slightly different from what the live model
saw. The "live" row in the report (the logged perception on the raw frames) shows how much that matters.
"""
import argparse
import datetime
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from evaluation.summarize import DEFAULT_RESULTS_DIR, REPO_ROOT, load_runs, wilson  # noqa: E402
from evaluation.label_decisions import label_run, PERCEPTION_FIELDS  # noqa: E402
from planning.task_plan import OBJECT_CATALOG  # noqa: E402

BENCH_DIR = os.path.join(DEFAULT_RESULTS_DIR, "vlm_bench")
LIVE = "live"   # pseudo-model in the report: the perception logged during the run itself


# ------------------------------------------------------------------------------
# Inputs from logged runs
# ------------------------------------------------------------------------------

def resolve_path(rel: Optional[str]) -> Optional[str]:
    """Logged paths are repo-relative and may use Windows separators."""
    if not rel:
        return None
    path = os.path.join(REPO_ROOT, *re.split(r"[\\/]", rel))
    return path if os.path.exists(path) else None


def split_dual(path: str) -> Tuple[Image.Image, Image.Image]:
    """The 1024x512 dual snapshot back into the side and top 512x512 views (planner_utils.save_dual_camera_snapshot)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return im.crop((0, 0, w // 2, h)), im.crop((w // 2, 0, w, h))


def perception_items(runs) -> Tuple[List[Dict[str, Any]], Counter]:
    """One item per labelled decision whose snapshot is on disk."""
    items, skipped = [], Counter()
    for meta, events in runs:
        by_query = {ev.get("query"): ev for ev in events if ev.get("event") == "decision"}
        for row in label_run(meta, events, skipped):
            m = row["meta"]
            truth = m["perception"]["truth"]
            if not truth:
                skipped["focus object missing from the truth record"] += 1
                continue
            snap = resolve_path(m.get("snapshot"))
            if snap is None:
                skipped["snapshot file not found"] += 1
                continue
            ev = by_query.get(int(row["id"].rsplit("#q", 1)[1]), {})
            items.append({
                "id": row["id"],
                "run": m["run"],
                "snapshot": snap,
                "focus_object": m["focus_object"],
                "reference_object": m["reference_object"],
                "truth": {k: truth.get(k) for k in PERCEPTION_FIELDS},
                "ambiguous": bool(m["ambiguous"]),
                "class": m["class"],
                "source": m["source"],
                "instruction": m["instruction"],
                "live": m["perception"]["vlm"],
                "live_latency_s": (ev.get("perception") or {}).get("latency_s"),
                "telemetry": ev.get("telemetry"),
            })
    return items, skipped


def grounding_items(runs) -> Tuple[List[Dict[str, Any]], Counter]:
    """One item per (planning query, object): the parked-arm overhead view saved with the plan, and the
    true positions logged by the grounding event of the same query."""
    items, skipped = [], Counter()
    for meta, events in runs:
        snap_dir = meta.get("snapshots_dir")
        for ev in events:
            if ev.get("event") != "grounding" or not ev.get("ground_truth"):
                continue
            q = int(ev["query"])
            snap = None
            for ext in ("png", "jpg"):
                snap = resolve_path(os.path.join(snap_dir, f"{q:03d}_plan_dual.{ext}")) if snap_dir else None
                if snap:
                    break
            if snap is None:
                skipped["plan snapshot not found"] += 1
                continue
            for obj, xyz in ev["ground_truth"].items():
                if obj not in OBJECT_CATALOG:
                    continue
                items.append({
                    "id": f"{meta.get('run_id')}#g{q}#{obj}",
                    "run": meta.get("run_id"),
                    "snapshot": snap,
                    "object": obj,
                    "truth_xy": [float(xyz[0]), float(xyz[1])],
                    "live_error_mm": (ev.get("error_mm") or {}).get(obj),
                    "live_perception": (meta.get("args") or {}).get("perception"),
                })
    return items, skipped


# ------------------------------------------------------------------------------
# Running one model
# ------------------------------------------------------------------------------

def model_dir_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_id)


def done_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass   # a crash can leave a truncated last line
    return ids


class ServerDown(RuntimeError):
    pass


def check_alive(client) -> None:
    health = client.check_health()
    if health.get("status") != "ready":
        raise ServerDown(f"VLM server not ready: {health}")


def run_perception(engine, items, out_path: str, limit: Optional[int]) -> None:
    from planning.state_record import build_state_record
    done = done_ids(out_path)
    todo = [it for it in items if it["id"] not in done][:limit]
    print(f"\n[perception] {len(done)} rows already done, {len(todo)} to go -> {os.path.relpath(out_path, REPO_ROOT)}")
    with open(out_path, "a", encoding="utf-8") as f:
        for k, it in enumerate(todo, 1):
            side, top = split_dual(it["snapshot"])
            focus = OBJECT_CATALOG[it["focus_object"]]["display"]
            ref = OBJECT_CATALOG[it["reference_object"]]["display"] if it["reference_object"] else None
            t0 = time.time()
            out = engine.perceive(side, top, "", focus, ref)
            latency = time.time() - t0
            if not out:
                check_alive(engine._colab_client)   # empty because the server is gone, not the model: stop here
            vs = out.get("visual_state") or {}
            pred = {f: vs.get(f) for f in PERCEPTION_FIELDS}
            row = {
                "id": it["id"], "run": it["run"],
                "focus_object": it["focus_object"], "reference_object": it["reference_object"],
                "class": it["class"], "source": it["source"], "instruction": it["instruction"],
                "ambiguous": it["ambiguous"],
                "truth": it["truth"], "pred": pred, "live": it["live"],
                "parsed": all(v is not None for v in pred.values()),
                "latency_s": round(latency, 3), "live_latency_s": it["live_latency_s"],
                "reasoning": out.get("reasoning"),
                # the record Laya would read with this model's perception, so Laya can be scored per backbone
                "state_record": build_state_record(vs, out.get("reasoning") or {}, it["telemetry"])
                if vs and it["telemetry"] else None,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            hits = sum(pred[x] == it["truth"][x] for x in PERCEPTION_FIELDS)
            print(f"  [{k}/{len(todo)}] {it['id']}  {hits}/4 fields  {latency:.1f}s")


def run_grounding(client_url: str, items, out_path: str, limit: Optional[int]) -> None:
    from controllers.primitive_controller import OverheadVisualGrounding
    from planning.colab_vlm_client import ColabVLMClient
    # ground_target_vlm falls back to Gemini when Colab fails; a replay must only ever measure the Colab model
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        os.environ.pop(key, None)
    vision = OverheadVisualGrounding(perception_mode="vlm", colab_url=client_url, api_key=None)
    client = ColabVLMClient(endpoint_url=client_url)
    done = done_ids(out_path)
    todo = [it for it in items if it["id"] not in done][:limit]
    print(f"\n[grounding] {len(done)} rows already done, {len(todo)} to go -> {os.path.relpath(out_path, REPO_ROOT)}")
    with open(out_path, "a", encoding="utf-8") as f:
        for k, it in enumerate(todo, 1):
            _, top = split_dual(it["snapshot"])
            t0 = time.time()
            pose = vision.ground_target_vlm(np.asarray(top), OBJECT_CATALOG[it["object"]]["color"])
            latency = time.time() - t0
            if pose is None:
                check_alive(client)
            err = None
            if pose is not None:
                err = float(np.hypot(pose[0] - it["truth_xy"][0], pose[1] - it["truth_xy"][1])) * 1000.0
            row = {
                "id": it["id"], "run": it["run"], "object": it["object"],
                "truth_xy": it["truth_xy"],
                "pred_xy": [round(pose[0], 4), round(pose[1], 4)] if pose is not None else None,
                "found": pose is not None,
                "error_mm": round(err, 1) if err is not None else None,
                "latency_s": round(latency, 3),
                "live_error_mm": it["live_error_mm"], "live_perception": it["live_perception"],
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  [{k}/{len(todo)}] {it['id']}  "
                  + (f"{err:.1f} mm" if err is not None else "not found") + f"  {latency:.1f}s")


def cmd_run(args) -> None:
    from planning.vlm_planner_engine import VLMPlannerEngine
    url = args.colab_url or os.environ.get("COLAB_VLM_URL")
    if not url:
        sys.exit("Pass --colab_url (the tunnel URL printed by colab/launch_vlm.py) or set COLAB_VLM_URL.")
    engine = VLMPlannerEngine(backend="colab", colab_url=url)
    health = engine._colab_client.check_health()
    if health.get("status") != "ready":
        sys.exit(f"VLM server not ready: {health}")
    model_id = health.get("model_id") or "unknown"
    name = args.name or model_dir_name(model_id)
    out_dir = os.path.join(args.out_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("model_id") != model_id:
            sys.exit(f"{out_dir} holds results for {old.get('model_id')}, but the server runs {model_id}. "
                     f"Pass --name to keep them apart.")
    runs = load_runs(args.results_dir, args.runs, args.tag)
    if not runs:
        sys.exit("No logged runs match --runs / --tag.")
    meta = {
        "model_id": model_id,
        "model_family": health.get("model_family"),
        "sam_model_id": health.get("sam_model_id"),
        "gpu": (health.get("gpu") or {}).get("device_name"),
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_runs": [m.get("run_id") for m, _ in runs],
        "tag": args.tag,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[replay] {model_id} on {meta['gpu']} | {len(runs)} source run(s) | output {os.path.relpath(out_dir, REPO_ROOT)}")

    try:
        if not args.skip_perception:
            items, skipped = perception_items(runs)
            for why, n in skipped.most_common():
                print(f"  skipped {n:4d}  {why}")
            run_perception(engine, items, os.path.join(out_dir, "perception.jsonl"), args.limit)
        if not args.skip_grounding:
            items, skipped = grounding_items(runs)
            for why, n in skipped.most_common():
                print(f"  skipped {n:4d}  {why}")
            run_grounding(url, items, os.path.join(out_dir, "grounding.jsonl"), args.limit)
    except ServerDown as e:
        print(f"\n[replay] Stopped: {e}\nFinished rows are saved; rerun the same command once the server is back "
              f"(a new tunnel URL is fine) to continue.")
        sys.exit(1)
    print("\n[replay] Done. Compare models with: python src/evaluation/replay_vlm.py report")


# ------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def pct(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def median(xs: List[float]) -> Optional[float]:
    return statistics.median(xs) if xs else None


def p90(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]


def fmt(x: Optional[float], spec: str = ".1f") -> str:
    return "-" if x is None else format(x, spec)


def cmd_report(args) -> str:
    models = {}
    for name in sorted(os.listdir(args.out_dir)) if os.path.isdir(args.out_dir) else []:
        if args.names and name not in args.names.split(","):
            continue
        d = os.path.join(args.out_dir, name)
        meta_path = os.path.join(d, "meta.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        models[name] = {"meta": meta,
                        "perception": {r["id"]: r for r in read_jsonl(os.path.join(d, "perception.jsonl"))},
                        "grounding": {r["id"]: r for r in read_jsonl(os.path.join(d, "grounding.jsonl"))}}
    if not models:
        sys.exit(f"No replayed models in {args.out_dir}. Run `replay_vlm.py run` first.")

    out: List[str] = []
    out.append("## VLM backbone comparison (replayed frames, scored against simulator truth)\n")
    out.append("| model | GPU | perception rows | grounding rows |\n|---|---|---|---|")
    for name, m in models.items():
        out.append(f"| {m['meta']['model_id']} | {m['meta'].get('gpu') or '-'} | {len(m['perception'])} | "
                   f"{len(m['grounding'])} |")

    # ---- perception: only rows every model finished, so all are scored on the same states
    with_p = [m for m in models.values() if m["perception"]]
    if with_p:
        common = set.intersection(*(set(m["perception"]) for m in with_p))
        any_rows = next(iter(with_p))["perception"]
        ids = sorted(i for i in common if args.include_ambiguous or not any_rows[i]["ambiguous"])
        n = len(ids)
        out.append(f"\n### Perception: {n} states seen by every model"
                   + ("" if args.include_ambiguous else " (ambiguous states left out)") + "\n")
        out.append("Field accuracy with 95% Wilson intervals. *All 4* = every field right. "
                   "*Parsed* = all four fields present in the output. Latency is per query, network included.\n")
        cols = list(PERCEPTION_FIELDS) + ["all 4", "parsed", "median s", "p90 s"]
        out.append("| model | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))

        def perception_line(label: str, pick) -> str:
            cells = []
            preds = [pick(i) for i in ids]
            for f in PERCEPTION_FIELDS:
                cells.append(pct(sum(p[f] == any_rows[i]["truth"][f] for i, p in zip(ids, preds)), n))
            cells.append(pct(sum(all(p[f] == any_rows[i]["truth"][f] for f in PERCEPTION_FIELDS)
                                 for i, p in zip(ids, preds)), n))
            cells.append(pct(sum(all(p.get(f) is not None for f in PERCEPTION_FIELDS) for p in preds), n))
            return f"| {label} | " + " | ".join(cells)

        for name, m in models.items():
            if not m["perception"]:
                continue
            lat = [m["perception"][i]["latency_s"] for i in ids]
            out.append(perception_line(m["meta"]["model_id"], lambda i, m=m: m["perception"][i]["pred"])
                       + f" | {fmt(median(lat))} | {fmt(p90(lat))} |")
        live_lat = [any_rows[i]["live_latency_s"] for i in ids if any_rows[i].get("live_latency_s") is not None]
        out.append(perception_line(f"{LIVE} (logged in the run)", lambda i: any_rows[i]["live"])
                   + f" | {fmt(median(live_lat))} | {fmt(p90(live_lat))} |")

        # Accuracy by true value of the two fields the VLM finds hardest
        for f in ("gripper_status", "arm_relation_to_object"):
            classes = Counter(any_rows[i]["truth"][f] for i in ids)
            names = [nm for nm, m in models.items() if m["perception"]]
            out.append(f"\n**{f} by true value** (rows: accuracy)\n")
            out.append("| true value | rows | " + " | ".join(models[nm]["meta"]["model_id"] for nm in names)
                       + f" | {LIVE} |\n|" + "---|" * (len(names) + 3))
            for value, cnt in classes.most_common():
                sel = [i for i in ids if any_rows[i]["truth"][f] == value]
                cells = [f"{sum(models[nm]['perception'][i]['pred'][f] == value for i in sel) / cnt:.0%}"
                         for nm in names]
                cells.append(f"{sum(any_rows[i]['live'][f] == value for i in sel) / cnt:.0%}")
                out.append(f"| {value} | {cnt} | " + " | ".join(cells) + " |")

    # ---- grounding
    with_g = [m for m in models.values() if m["grounding"]]
    if with_g:
        common = sorted(set.intersection(*(set(m["grounding"]) for m in with_g)))
        n = len(common)
        out.append(f"\n### Grounding: {n} object lookups seen by every model (arm parked, overhead view)\n")
        out.append("*Found* = a pose inside the reachable workspace. Error = planar distance to the true "
                   "position, over found objects. The live loop aligns within 25 mm.\n")
        out.append("| model | found | median mm | p90 mm | within 10 mm | within 25 mm | median s |\n"
                   "|---|---|---|---|---|---|---|")
        for name, m in models.items():
            if not m["grounding"]:
                continue
            rows = [m["grounding"][i] for i in common]
            errs = [r["error_mm"] for r in rows if r["found"]]
            out.append(f"| {m['meta']['model_id']} | {pct(len(errs), n)} | {fmt(median(errs))} | {fmt(p90(errs))} | "
                       f"{pct(sum(e <= 10 for e in errs), n)} | {pct(sum(e <= 25 for e in errs), n)} | "
                       f"{fmt(median([r['latency_s'] for r in rows]))} |")
        any_g = next(iter(with_g))["grounding"]
        live = [any_g[i]["live_error_mm"] for i in common if any_g[i].get("live_error_mm") is not None]
        modes = sorted({str(any_g[i].get("live_perception")) for i in common})
        if live:
            out.append(f"| {LIVE} (logged, --perception {'/'.join(modes)}) | {pct(len(live), n)} | "
                       f"{fmt(median(live))} | {fmt(p90(live))} | {pct(sum(e <= 10 for e in live), n)} | "
                       f"{pct(sum(e <= 25 for e in live), n)} | - |")

        by_obj = defaultdict(list)
        for i in common:
            by_obj[any_g[i]["object"]].append(i)
        names = [nm for nm, m in models.items() if m["grounding"]]
        out.append("\n**Median grounding error by object** (mm; misses counted in brackets)\n")
        out.append("| object | " + " | ".join(models[nm]["meta"]["model_id"] for nm in names)
                   + " |\n|" + "---|" * (len(names) + 1))
        for obj, sel in sorted(by_obj.items()):
            cells = []
            for nm in names:
                rows = [models[nm]["grounding"][i] for i in sel]
                errs = [r["error_mm"] for r in rows if r["found"]]
                miss = len(rows) - len(errs)
                cells.append(fmt(median(errs)) + (f" ({miss} missed)" if miss else ""))
            out.append(f"| {obj} | " + " | ".join(cells) + " |")

    text = "\n".join(out) + "\n"
    print(text)
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Wrote {os.path.relpath(args.md, REPO_ROOT)}")
    return text


def main():
    ap = argparse.ArgumentParser(description="Replay saved frames through VLM backbones and compare them.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Replay logged frames through the model on one Colab server")
    r.add_argument("--colab_url", default=None, help="Tunnel URL from colab/launch_vlm.py (or COLAB_VLM_URL)")
    r.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    r.add_argument("--runs", default=None, help="Glob on source run folder names")
    r.add_argument("--tag", default=None, help="Only source runs with this tag (e.g. the benchmark run's tag)")
    r.add_argument("--out-dir", default=BENCH_DIR)
    r.add_argument("--name", default=None,
                   help="Output folder name (default: the server's model id). Use it to keep variants apart")
    r.add_argument("--limit", type=int, default=None, help="At most this many new rows per task (smoke test)")
    r.add_argument("--skip-perception", action="store_true")
    r.add_argument("--skip-grounding", action="store_true")
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="Compare every replayed model on the rows they all finished")
    p.add_argument("--out-dir", default=BENCH_DIR)
    p.add_argument("--names", default=None, help="Comma-separated result folder names (default: all)")
    p.add_argument("--include-ambiguous", action="store_true")
    p.add_argument("--md", default=None, help="Also write the tables to this Markdown file")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
