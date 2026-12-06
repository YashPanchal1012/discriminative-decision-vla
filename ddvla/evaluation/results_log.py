"""
Structured, append-only experiment log for comparing models (VLM, decision layer, checkpoints).

Each run writes results/runs/<run_id>/ (run_id matches the data/runs/<run_id>/ snapshot folder):
  run.json      configuration: models, backends, CLI args, git commit, CONFIG snapshot, scene seed
  events.jsonl  one JSON object per line:
                  episode_start, grounding, plan, decision, execution, error, episode_end

Simulator ground truth (true object poses) is recorded under "ground_truth" for EVALUATION ONLY.
It is never passed to the VLM, Laya or the controller (log.md takeaway #1: no simulator cheats).

Summaries for the report:  python -m ddvla.evaluation.summarize
"""
import dataclasses
import json
import math
import os
import platform
import subprocess
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

SCHEMA_VERSION = 1

# Episode outcomes written to episode_end. "unreachable": the task was refused at planning because its
# placement spot is out of reach (planning/plan.py UnreachablePlacement), so the arm never moved.
OUTCOMES = ("success", "timeout", "reset", "abandoned", "interrupted", "unreachable")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def to_jsonable(obj: Any) -> Any:
    """Recursively converts numpy types, tuples, dataclasses and NaN/inf into plain JSON values."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    return repr(obj)


def git_info(repo_root: str) -> Dict[str, Any]:
    """Commit, branch and dirty flag, so every result can be traced to the code that produced it."""
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=repo_root, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {
        "commit": git("rev-parse", "--short", "HEAD") or None,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def host_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


class RunLogger:
    """Writes run.json and events.jsonl for one session; tracks the current episode."""

    def __init__(self, run_dir: str, meta: Dict[str, Any]):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self.run_id = os.path.basename(os.path.normpath(run_dir))
        self.meta_path = os.path.join(run_dir, "run.json")
        self.events_path = os.path.join(run_dir, "events.jsonl")
        self.meta: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "started_at": now_iso(),
            "ended_at": None,
            **meta,
        }
        self._episode: Optional[Dict[str, Any]] = None
        self._episode_counter = 0
        # Set by the planner to a sim-truth reader; episode_end then logs the final state as "final_truth"
        self.final_truth_fn: Optional[Callable[[], Dict[str, Any]]] = None
        # Set by the planner to the VLM call counters; episode_end then logs the calls made during the episode
        self.counters_fn: Optional[Callable[[], Dict[str, int]]] = None
        self._write_meta()
        self._events = open(self.events_path, "a", encoding="utf-8")
        print(f"[Results] Logging structured results to: {run_dir}")

    # ------------------------------------------------------------------
    def _write_meta(self) -> None:
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(self.meta), f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.meta_path)

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        rec = {
            "event": event,
            "t": now_iso(),
            "episode": self._episode["id"] if self._episode else None,
            **fields,
        }
        self._events.write(json.dumps(to_jsonable(rec), ensure_ascii=False) + "\n")
        self._events.flush()
        if self._episode is not None:
            counts = self._episode["counts"]
            counts[event] = counts.get(event, 0) + 1
            if fields.get("perturbation"):   # probe decisions (--perturb) are counted apart from nominal ones
                counts["probe"] = counts.get("probe", 0) + 1
        return rec

    # ------------------------------------------------------------------
    @property
    def in_episode(self) -> bool:
        return self._episode is not None

    @property
    def episode_id(self) -> Optional[int]:
        return self._episode["id"] if self._episode else None

    def episode_count(self, event: str) -> int:
        """How many `event` records the current episode has (0 outside an episode)."""
        return self._episode["counts"].get(event, 0) if self._episode else 0

    def start_episode(self, instruction: str, **fields: Any) -> None:
        if self._episode is not None:
            self.end_episode("abandoned", reason="new episode started")
        self._episode_counter += 1
        self._episode = {"id": self._episode_counter, "instruction": instruction,
                         "t0": time.time(), "counts": {},
                         "counters0": dict(self.counters_fn()) if self.counters_fn else None}
        self.log("episode_start", instruction=instruction, **fields)

    def end_episode(self, outcome: str, **fields: Any) -> None:
        if self._episode is None:
            return
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown episode outcome {outcome!r} (expected one of {OUTCOMES})")
        ep = self._episode
        counts = {k: v for k, v in ep["counts"].items() if k != "episode_start"}
        if ep["counters0"] is not None:
            now = self.counters_fn()
            fields["vlm_calls"] = {k: v - ep["counters0"].get(k, 0) for k, v in now.items()}
        if self.final_truth_fn is not None and "final_truth" not in fields:
            try:   # end state for scoring (evaluation/task_check.py); never fail an episode end over it
                fields["final_truth"] = self.final_truth_fn()
            except Exception as e:
                fields["final_truth_error"] = repr(e)
        self.log("episode_end", instruction=ep["instruction"], outcome=outcome,
                 duration_s=round(time.time() - ep["t0"], 2), counts=counts, **fields)
        self._episode = None
        print(f"[Results] Episode {ep['id']} ended: {outcome.upper()}")

    def close(self) -> None:
        if self._events.closed:
            return
        self.end_episode("interrupted", reason="session closed")
        self.meta["ended_at"] = now_iso()
        self.meta["episodes"] = self._episode_counter
        self._write_meta()
        self._events.close()
