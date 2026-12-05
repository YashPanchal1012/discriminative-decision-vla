"""
The live loop in step mode: plan once with the VLM, then every cycle perceive -> decide -> check -> execute.

  plan     park the arm, ground every object in the overhead view, ask the VLM for PICK / PLACE skills and
           expand them into steps (planning/plan.py)
  decide   capture both views and the telemetry, ask the VLM what it sees about the current step's object,
           let Laya choose among the plan options (decision/step_options.py), fall back to the rule when
           Laya is unsure, then check the choice against telemetry (decision/guard.py)
  execute  run the step on the arm (control/controller.py)

VLM calls run in a background thread so the viewer keeps rendering at 20 Hz. Unattended runs (--episodes)
freeze the physics while a call is pending, so the decision acts on the state the VLM saw and VLM latency
cannot change the outcome (log.md Challenge 57).

Structured results go to <results_dir>/runs/<run>/ (evaluation/results_log.py). Camera snapshots and the
terminal log go to <data_dir>/runs/<run>/.
"""
import dataclasses
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image

from ..catalog import OBJECT_NAMES, color_of, display
from ..config import CONFIG
from ..control.controller import SO101Controller
from ..decision import guard
from ..decision.laya import LayaClient
from ..decision.state_record import build_state_record
from ..decision.step_options import Action, build_step_options
from ..evaluation.probes import FAULTS, ProbeContext, SimSnapshot, inject_fault
from ..evaluation.results_log import RunLogger, git_info, host_info
from ..evaluation.sim_truth import sim_ground_truth
from ..paths import REPO_ROOT
from ..perception.grounding import ObjectLocator
from ..planning.plan import (PlanError, TaskPlan, UnreachablePlacement, default_instruction, expand_plan,
                             parse_skills, random_instruction, sibling_step)
from ..sim.scene import CONTROL_FREQ, make_env, render
from ..vlm import CountingVLM, make_vlm
from .console import (TeeLogger, print_decision_banner, print_session_banner, print_task_plan, redact_argv,
                      save_dual_snapshot)
from .keyboard import SO101Keyboard


def plan_record(p: TaskPlan) -> Dict[str, Any]:
    """Parsed skills and expanded steps, enough to rebuild the plan offline for labelling."""
    return {
        "skills": [dataclasses.asdict(sk) for sk in p.skills],
        "steps": [{"key": st.key, "kind": st.kind, "obj": st.obj, "reference": st.reference,
                   "relation": st.relation, "place_xy": st.place_xy, "final_skill": st.final_skill}
                  for st in p.steps],
    }


def repo_relative(path: Optional[str]) -> Optional[str]:
    """Path relative to the repository when it is inside it (as logged in results/), else absolute."""
    if not path:
        return None
    path = os.path.abspath(path)
    try:
        rel = os.path.relpath(path, REPO_ROOT)
    except ValueError:   # another drive on Windows
        return path
    return path if rel.startswith("..") else rel


class Session:
    # A message, in a subclass where a Laya failure must stop the run instead of falling back to the rule
    LAYA_REQUIRED = ""

    def __init__(self, args):
        self.args = args
        self.perturb_faults = [f.strip() for f in args.perturb_faults.split(",") if f.strip()] or None
        self.run_id = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.run_name}" if args.run_name else "")
        self.run_dir = os.path.join(args.data_dir, "runs", self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self.tee = None
        if not args.no_log:
            self.tee = TeeLogger(os.path.join(self.run_dir, "session.txt"))
            sys.stdout = self.tee
            sys.stderr = self.tee
        print(f"[Run] Saving this run's outputs to: {self.run_dir}")

        # World and arm
        self.env = make_env(args.seed, headless=args.headless)
        self.site_id = self.env.sim.model.site_name2id("gripper0_right_grip_site")
        # One action per 20 Hz tick; speed 2.0 moves a held joint key 0.04 rad per tick
        self.keyboard = SO101Keyboard(speed=2.0, listen=not args.no_keyboard)
        self.env.reset()
        self.keyboard.sync_qpos(self.arm_qpos(), gripper_closed=False)

        # System 2, perception and the controller
        vlm = make_vlm(args.vlm, args.vlm_url)
        self.vlm = CountingVLM(vlm) if vlm is not None else None
        self.locator = ObjectLocator(mode=args.perception, vlm=self.vlm)
        self.controller = SO101Controller(self.env, self.locator)
        # The idle loop holds the arm through the keyboard driver, which clips targets to its own limits.
        # Narrower limits there made far reaches sag ~45 mm while the VLM was thinking (log.md Ch. 54).
        self.keyboard.joint_limits = list(self.controller.bounds)
        print(f"[Controller] Ready, grounding mode '{args.perception.upper()}'")

        # System 1
        self.laya: Optional[LayaClient] = None
        if args.decider == "laya":
            try:
                self.laya = LayaClient(checkpoint=args.laya_checkpoint)
            except Exception as e:
                if self.LAYA_REQUIRED:
                    raise SystemExit(f"[Laya] Failed to initialize ({e}). {self.LAYA_REQUIRED}")
                print(f"[Laya] Failed to initialize ({e}); the rule fallback decides every cycle.")

        self.results = RunLogger(os.path.join(args.results_dir, "runs", self.run_id), self.run_meta())
        self.results.final_truth_fn = self.sim_truth   # end state of every episode, for evaluation/task_check.py
        if self.vlm is not None:
            self.results.counters_fn = lambda: dict(self.vlm.calls)   # VLM calls per episode
        if not args.headless:
            print_session_banner()

        # Task state
        self.objects: List[str] = list(OBJECT_NAMES)
        self.instructions = args.instruction or [default_instruction(args.target)]
        self.instruction_rng = random.Random(f"instructions-{args.seed}")   # same task sequence per seed
        self.instruction = self.instruction_for(0)
        self.plan: Optional[TaskPlan] = None
        self.pointer = 0                                                    # next plan step to execute
        self.object_poses: Dict[str, Tuple[float, float, float]] = {}       # name -> (x, y, yaw) from grounding
        self.pending_action: Optional[Action] = None                        # verified, awaiting manual run

        # Loop state
        self.auto_trigger = bool(args.auto)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.active_job: Optional[Tuple[str, Any]] = None                   # ("plan" | "decide", future)
        self.query_counter = 0
        self.scene_index = 0              # resets since start; with --seed, (seed, scene_index) names a layout
        self.consecutive_errors = 0
        self.step_repeats: Tuple[int, int] = (-1, 0)                        # (step index, runs in a row)
        self.episodes_done = 0
        self.pending_reset = False
        self.stop_requested = False

        # Probes (--perturb)
        self.probe_rng = random.Random(f"perturb-{args.seed}")             # string seeds repeat across runs
        self.probe_snapshot: Optional[SimSnapshot] = None
        self.probed_steps: Dict[Tuple[Any, int], List[str]] = {}            # (episode, pointer) -> faults used

    def run_meta(self) -> Dict[str, Any]:
        args = self.args
        return {
            "run_name": args.run_name,
            "mode": "step",
            "tags": [t.strip() for t in args.tags.split(",") if t.strip()],
            "notes": args.notes,
            # results/ is committed: never store the private, short-lived tunnel URL
            "command": redact_argv(sys.argv, ("--vlm_url",)),
            "args": {k: v for k, v in vars(args).items() if k != "vlm_url"},
            "env": "multi",
            "seed": args.seed,
            "perception": args.perception,
            "auto": args.auto,
            "max_cycles": args.max_cycles,
            "episodes_requested": args.episodes,
            "instructions": "random" if args.random_instructions else args.instruction,
            "headless": args.headless,
            "perturb": {"rate": args.perturb, "max_per_episode": args.perturb_max,
                        "faults": self.perturb_faults or list(FAULTS)} if args.perturb > 0 else None,
            "vlm": {"backend": args.vlm, "model": self.vlm.model_id if self.vlm else None},
            "decision": {
                "backend": args.decider,
                "active": self.laya is not None,
                "model": self.laya.model_id if self.laya else None,
                "confidence_threshold": CONFIG.SYS1_CONFIDENCE_THRESHOLD,
            },
            "git": git_info(REPO_ROOT),
            "host": host_info(),
            "config": dataclasses.asdict(CONFIG),
            "snapshots_dir": repo_relative(self.run_dir),
        }

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def arm_qpos(self) -> np.ndarray:
        return self.env.sim.data.qpos[self.env.robots[0].joint_indexes]

    def sync_keyboard(self):
        # Hold the controller's last gripper command (0 = hold) instead of re-deriving open or closed from the
        # servo angle; otherwise the idle loop reopens the pre-shaped jaw while the VLM thinks (log.md Ch. 53).
        self.keyboard.sync_qpos(self.arm_qpos(), gripper_cmd=self.controller.last_gripper_cmd)

    def sim_truth(self) -> Dict[str, Any]:
        """Simulator truth for the results log ONLY (scoring and offline labels). Never fed to the pipeline."""
        return sim_ground_truth(self.env.sim, self.site_id, self.objects, self.controller.get_gripper_qpos())

    def object_xy(self) -> Dict[str, Tuple[float, float]]:
        return {k: (v[0], v[1]) for k, v in self.object_poses.items()}

    def instruction_for(self, k: int) -> str:
        """Instruction for episode k: sampled (--random_instructions) or cycled from --instruction."""
        if self.args.random_instructions:
            return random_instruction(self.instruction_rng, self.objects, self.args.place_fraction)
        return self.instructions[k % len(self.instructions)]

    def capture_views(self) -> Tuple[Image.Image, Image.Image]:
        return Image.fromarray(render(self.env, "sideview")), Image.fromarray(render(self.env, "birdview"))

    def save_snapshot(self, img_side, img_top, query_id: int, kind: str) -> Optional[str]:
        if self.args.snapshots == "none":
            return None
        return save_dual_snapshot(img_side, img_top, query_id, self.run_dir, kind=kind, fmt=self.args.snapshots)

    def action_label(self, act: Optional[Action]) -> Optional[str]:
        if act is None:
            return None
        return self.plan.steps[act[1]].key if act[0] == "step" and self.plan is not None else act[0].upper()

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------

    def reset_scene(self, outcome: str = "reset"):
        """New scene: the next seeded layout, no plan, no cached grounding."""
        self.results.end_episode(outcome)
        self.scene_index += 1
        self.step_repeats = (-1, 0)
        self.env.reset()
        self.keyboard.reset_state()
        self.plan, self.pointer, self.pending_action = None, 0, None
        self.object_poses = {}
        self.controller.forget_target()
        self.controller.last_gripper_cmd = self.controller.GRIPPER_OPEN
        self.sync_keyboard()

    def finish_episode(self):
        """Unattended mode: count a finished episode, then queue a scene reset or the end of the session."""
        if not self.args.episodes:
            return
        self.episodes_done += 1
        if self.episodes_done >= self.args.episodes:
            self.stop_requested = True
        else:
            self.pending_reset = True

    # ------------------------------------------------------------------
    # Probes: inject a fault, log one decision on it, restore the scene exactly
    # ------------------------------------------------------------------

    def start_probe(self, skip: List[str]) -> Optional[Dict[str, Any]]:
        snap = SimSnapshot(self.env, self.controller)
        ctx = ProbeContext(self.env, self.controller, self.plan, self.pointer, self.object_poses, color_of,
                           self.probe_rng, self.site_id, self.objects)
        fault = inject_fault(ctx, [f for f in (self.perturb_faults or FAULTS) if f not in skip])
        if fault is None:
            snap.restore(self.env, self.controller)
            return None
        self.probe_snapshot = snap
        self.sync_keyboard()
        print(f"\n[Probe] Injected '{fault['fault']}' at {fault['step']} (aims for: {fault['target_class']}). "
              "This decision is logged, not executed, then the scene is restored.")
        return fault

    def end_probe(self):
        self.probe_snapshot.restore(self.env, self.controller)
        self.probe_snapshot = None
        self.sync_keyboard()
        print("[Probe] Scene restored, continuing the episode.\n")

    # ------------------------------------------------------------------
    # System 2: task planning
    # ------------------------------------------------------------------

    def ground_objects(self) -> Dict[str, Tuple[float, float, float]]:
        """Parks the arm for a clear overhead view and locates every object."""
        self.controller.park()
        self.sync_keyboard()
        self.locator.clear_cache()
        top = render(self.env, "birdview")
        poses = {}
        for name in self.objects:
            loc = self.locator.locate(top, color_of(name), use_cache=False)
            if loc is not None:
                poses[name] = (float(loc[0]), float(loc[1]), float(loc[2]))
                print(f"             [Grounding] {name:<11} X={loc[0]:+.3f}m Y={loc[1]:+.3f}m "
                      f"Yaw={np.degrees(loc[2]):+.1f} deg")
            else:
                print(f"             [Grounding] {name:<11} not found")
        return poses

    def submit_planning(self):
        if self.vlm is None:
            print("\n[Planner] No VLM (--vlm none).")
            return
        if self.active_job is not None:
            print("\n[Planner] A query is already running in the background; wait for it to finish.")
            return
        self.query_counter += 1
        print(f"\n[Task Planning #{self.query_counter}] Instruction: '{self.instruction}'")
        if not self.results.in_episode:
            self.results.start_episode(self.instruction, seed=self.args.seed, scene_index=self.scene_index)
        self.object_poses = self.ground_objects()
        truth = self.sim_truth()["objects"]
        self.results.log(
            "grounding",
            query=self.query_counter,
            perceived={k: [round(v[0], 4), round(v[1], 4), round(v[2], 4)] for k, v in self.object_poses.items()},
            error_mm={k: round(float(np.linalg.norm(np.array(v[:2]) - np.array(truth[k][:2]))) * 1000.0, 1)
                      for k, v in self.object_poses.items() if k in truth},
            missing=[o for o in self.objects if o not in self.object_poses],
            ground_truth=truth,
        )
        img_side, img_top = self.capture_views()
        self.save_snapshot(img_side, img_top, self.query_counter, "plan")
        present = [o for o in self.objects if o in self.object_poses]
        q_id, inst, vlm = self.query_counter, self.instruction, self.vlm

        def job():
            t0 = time.time()
            data = vlm.plan_task(img_side, img_top, inst, present)
            return data, time.time() - t0, q_id, inst

        self.active_job = ("plan", self.executor.submit(job))

    def on_plan(self, data: Dict[str, Any], elapsed: float, q_id: int, inst: str):
        if not data:
            # No answer at all (server or tunnel down; the client returns nothing rather than raising).
            # Count it toward --max_errors instead of spending a scene on it.
            raise RuntimeError("task planning returned no output (is the VLM server up?)")
        self.consecutive_errors = 0
        try:
            skills = parse_skills(data, [o for o in self.objects if o in self.object_poses])
            self.plan = expand_plan(inst, skills, self.object_xy())
            self.pointer, self.pending_action = 0, None
            print(f"[Task Planning #{q_id}] VLM latency {elapsed:.2f}s")
            print_task_plan(self.plan, str(data.get("reasoning", "")))
            self.results.log("plan", query=q_id, instruction=inst, valid=True, latency_s=round(elapsed, 3),
                             skills=data.get("steps"), steps=[st.key for st in self.plan.steps],
                             warnings=list(self.plan.warnings), plan=plan_record(self.plan))
            self.auto_trigger = bool(self.args.auto)
        except PlanError as e:
            # A refused task had a sound plan whose placement spot is out of reach, so a new VLM answer would
            # not help: the episode ends before the arm moves, in interactive sessions too.
            refused = isinstance(e, UnreachablePlacement)
            print(f"\n[Task Planning #{q_id}] {'Task refused' if refused else 'Plan rejected'}: {e}")
            if data.get("_raw") and not refused:
                print(f"             Raw VLM output: {data['_raw']}")
            self.results.log("plan", query=q_id, instruction=inst, valid=False, latency_s=round(elapsed, 3),
                             error=str(e), unreachable=refused, skills=data.get("steps"), raw=data.get("_raw"))
            self.auto_trigger = False
            if refused:
                self.results.end_episode("unreachable", reason=str(e))
                self.finish_episode()
            elif self.args.episodes:   # unattended: count it and move on to the next scene
                self.results.end_episode("abandoned", reason="plan rejected")
                self.finish_episode()

    # ------------------------------------------------------------------
    # Decision cycle: perceive -> decide -> check
    # ------------------------------------------------------------------

    def telemetry_for(self, step_indices: List[int]) -> Dict[str, Any]:
        eef = self.env.sim.data.site_xpos[self.site_id].copy()
        errors: Dict[str, float] = {}
        for i in step_indices:
            st = self.plan.steps[i]
            xy = st.target_xy(self.object_xy())
            if xy is not None and st.target_desc not in errors:
                errors[st.target_desc] = float(np.linalg.norm(eef[:2] - np.array(xy))) * 1000.0
        return {"eef_z": float(eef[2]), "gripper_qpos": self.controller.get_gripper_qpos(),
                "gripper_load": self.controller.get_gripper_load(), "planar_errors": errors}

    def submit_decision(self):
        args = self.args
        if self.vlm is None:
            print("\n[Planner] No VLM (--vlm none).")
            return
        if self.active_job is not None:
            print("\n[Planner] A query is already running in the background; wait for it to finish.")
            return
        # Probe decisions are off the nominal path, so they do not count toward --max_cycles
        nominal = self.results.episode_count("decision") - self.results.episode_count("probe")
        if args.max_cycles and nominal >= args.max_cycles:
            print(f"\n[Results] Episode reached --max_cycles={args.max_cycles} decisions without finishing.")
            self.results.end_episode("timeout", max_cycles=args.max_cycles)
            self.finish_episode()
            return
        if not self.results.in_episode:   # continuing a plan after success or timeout counts as a new attempt
            self.results.start_episode(self.instruction, seed=args.seed, scene_index=self.scene_index,
                                       resumed_plan=True)
        self.query_counter += 1

        # At most --perturb_per_step probes per plan step per episode, each with a different fault
        perturbation = None
        used = self.probed_steps.setdefault((self.results.episode_id, self.pointer), [])
        if (args.perturb > 0 and self.results.episode_count("probe") < args.perturb_max
                and len(used) < args.perturb_per_step and self.probe_rng.random() < args.perturb):
            perturbation = self.start_probe(used)   # the fault goes in before views and telemetry are captured
            if perturbation:
                used.append(perturbation["fault"])

        criteria, actions = build_step_options(self.plan, self.pointer)
        window = [i for kind, i in actions.values() if kind == "step"]
        telemetry = self.telemetry_for(window)
        focus_step = self.plan.steps[min(self.pointer, len(self.plan.steps) - 1)]
        focus = display(focus_step.obj)
        reference = display(focus_step.reference) if focus_step.reference else None
        img_side, img_top = self.capture_views()
        snap = self.save_snapshot(img_side, img_top, self.query_counter, "probe" if perturbation else "decision")
        err_txt = ", ".join(f"{d}: {e:.1f}mm" for d, e in telemetry["planar_errors"].items())
        print(f"\n[Decision #{self.query_counter}] Expected step: {focus_step.key} | "
              f"EEF Z={telemetry['eef_z']:.3f}m, Gripper={telemetry['gripper_qpos']:.2f} | {err_txt} | "
              f"Saved: {snap}")
        print(f"             Options for Laya: {list(criteria)}")
        ctx = {
            "query": self.query_counter,
            "pointer": self.pointer,
            "expected_step": focus_step.key,
            "options": list(criteria),
            "criteria": criteria,   # option texts, so any Laya checkpoint can be replayed on this exact input
            "telemetry": telemetry,
            "ground_truth": self.sim_truth(),
            "snapshot": repo_relative(snap),
            "perturbation": perturbation,   # probe: logged, never executed (evaluation/probes.py)
        }
        vlm, laya = self.vlm, self.laya

        def job():
            t0 = time.time()
            perception = vlm.perceive(img_side, img_top, focus, reference)
            ctx["perception_latency_s"] = round(time.time() - t0, 3)
            laya_result = None
            if perception.get("visual_state"):
                # The exact text Laya reads, logged even when Laya is off (--decider rules)
                ctx["state_record"] = build_state_record(
                    perception.get("visual_state", {}), perception.get("reasoning", {}), telemetry)
                if laya is not None:
                    laya_result = laya.decide(perception.get("visual_state", {}), perception.get("reasoning", {}),
                                              telemetry, criteria)
            return perception, laya_result, actions, time.time() - t0, ctx

        self.active_job = ("decide", self.executor.submit(job))

    def on_decision(self, perception: Dict[str, Any], laya_result: Optional[Dict[str, Any]],
                    actions: Dict[str, Action], elapsed: float, ctx: Dict[str, Any]):
        args = self.args
        q_id = ctx["query"]
        probe = ctx.get("perturbation")
        laya_rec = None
        if laya_result is not None:
            laya_rec = {k: laya_result.get(k) for k in
                        ("success", "choice", "confidence", "probabilities", "latency_ms", "error", "model")}
        perceived = bool(perception and perception.get("visual_state"))
        decision_log = dict(
            ctx,
            cycle_latency_s=round(elapsed, 3),
            perception={
                "ok": perceived,
                "latency_s": ctx.get("perception_latency_s"),
                "visual_state": (perception or {}).get("visual_state"),
                "reasoning": (perception or {}).get("reasoning"),
            },
            laya=laya_rec,
        )
        decision_log.pop("perception_latency_s", None)

        if not perceived:
            # Unattended runs retry; interactive runs pause. A dead server or tunnel lands here too (the client
            # returns nothing on an HTTP error), so it counts toward --max_errors with a growing pause.
            retry = bool(args.episodes) or bool(probe and args.auto)
            self.consecutive_errors += 1
            print(f"\n[Planner Warning] Query #{q_id} returned no usable visual_state. "
                  + ("Retrying." if retry else "Pausing auto-execution."))
            self.results.log("decision", **decision_log, source=None, chosen=None, final=None)
            if probe:
                self.end_probe()
            self.auto_trigger = retry
            if args.episodes and self.consecutive_errors >= args.max_errors:
                print(f"[Episodes] {self.consecutive_errors} failed queries in a row (is the VLM server up?). "
                      "Stopping.")
                self.auto_trigger = False
                self.stop_requested = True
            elif retry and self.consecutive_errors > 1:
                pause = min(60, 5 * self.consecutive_errors)
                print(f"[Episodes] Failed query {self.consecutive_errors}/{args.max_errors} in a row; "
                      f"retrying in {pause} s.")
                time.sleep(pause)
            return

        self.consecutive_errors = 0
        print_decision_banner(perception, laya_result, elapsed, q_id)
        chosen = guard.choose(perception.get("visual_state"), laya_result, actions, self.pointer)
        verified = guard.verify_step(
            self.plan, chosen, self.env.sim.data.site_xpos[self.site_id].copy(),
            self.controller.get_gripper_qpos(), self.object_xy(), self.controller.get_gripper_load(),
        )
        self.results.log("decision", **decision_log, source=guard.decision_source(laya_result, actions),
                         chosen=self.action_label(chosen), final=self.action_label(verified),
                         guard_override=(chosen != verified))
        if probe:
            # Logged what the system would have done on the faulted scene; now undo the fault
            self.end_probe()
            self.auto_trigger = bool(args.auto)
            return

        label = self.action_label(verified)
        if args.auto:
            print(f"[AUTO EXECUTION] >>> {label} <<<")
            done = self.execute(verified)
            self.auto_trigger = not done   # plan is None after REPLAN, so the next trigger replans
            if not done:
                time.sleep(0.5)
        else:
            self.pending_action = verified
            print(f"  >>> Next Action: [{label}] (Press 'X' or Enter to execute) <<<\n")

    def on_job_error(self, job_kind: str, e: Exception):
        args = self.args
        print(f"\n[Planner Error] Query failed: {e}")
        self.results.log("error", job=job_kind, error=f"{type(e).__name__}: {e}")
        if self.probe_snapshot is not None:
            self.end_probe()   # never leave a fault in the scene
        self.consecutive_errors += 1
        if args.episodes and self.consecutive_errors < args.max_errors:
            # Long unattended runs ride out a tunnel or server hiccup instead of stopping
            pause = min(60, 5 * self.consecutive_errors)
            print(f"[Episodes] Failed query {self.consecutive_errors}/{args.max_errors} in a row; "
                  f"retrying in {pause} s.")
            time.sleep(pause)
            self.auto_trigger = True
        else:
            self.auto_trigger = False
            if args.episodes:
                print(f"[Episodes] {self.consecutive_errors} failed queries in a row (is the VLM server up?). "
                      "Stopping.")
                self.stop_requested = True

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, act: Action) -> bool:
        """Runs a verified action. Returns True when the episode is over (task done, or stuck when unattended)."""
        kind, idx = act
        if kind == "replan":
            print("\n[Execution] REPLAN requested: discarding current plan.")
            self.results.log("execution", action="replan", success=True)
            self.plan = None
            self.auto_trigger = bool(self.args.auto)
            return False
        if kind == "recover":
            st = self.plan.steps[min(self.pointer, len(self.plan.steps) - 1)]
            print(f"\n[Execution] RECOVER: reopening and re-acquiring the {st.obj}...")
            t0 = time.time()
            res = self.controller.recovery_reopen()
            print(f"[Execution] Result: {res}\n")
            self.results.log("execution", action="recover", object=st.obj, success=bool(res.get("success", True)),
                             duration_s=round(time.time() - t0, 2), result=res)
            self.object_poses.pop(st.obj, None)   # the object may have moved: locate it again on APPROACH
            approach = sibling_step(self.plan, min(self.pointer, len(self.plan.steps) - 1), "APPROACH")
            self.pointer = approach if approach is not None else 0
            self.sync_keyboard()
            return False

        st = self.plan.steps[idx]
        print(f"\n[Execution] Step {idx}: >>> {st.key} <<<")
        t0 = time.time()
        res = self.controller.execute_step(st, self.object_poses, color_of)
        print(f"[Execution] Result: {res}\n")
        self.results.log("execution", action="step", index=idx, step=st.key, kind=st.kind,
                         success=bool(res.get("success")), duration_s=round(time.time() - t0, 2), result=res,
                         ground_truth=self.sim_truth())
        self.sync_keyboard()
        if st.kind == "APPROACH" and res.get("target_xy"):
            # APPROACH may have located the object again (after RECOVER its pose was dropped). Keep the fresh
            # pose so the guard and Laya's planar errors use it instead of a missing or stale one.
            self.object_poses[st.obj] = (float(res["target_xy"][0]), float(res["target_xy"][1]),
                                         float(np.radians(res.get("target_yaw_deg", 0.0))))
        if res.get("success"):
            self.pointer = idx + 1
            if st.kind == "RELEASE" and res.get("placed_xy"):
                yaw = self.object_poses.get(st.obj, (0.0, 0.0, 0.0))[2]
                self.object_poses[st.obj] = (res["placed_xy"][0], res["placed_xy"][1], yaw)
            if st.kind == "DONE":
                print("\n" + "=" * 65)
                print(f"  [TASK COMPLETE] '{self.plan.instruction}' ({self.plan.summary()})")
                print("=" * 65 + "\n")
                self.results.end_episode("success")
                self.finish_episode()
                return True
        else:
            self.pointer = idx
        # Unattended: the same step run 3 times in a row is stuck, whether it fails (object bounced out of reach)
        # or succeeds while the guard keeps sending the arm back (object knocked off the table).
        self.step_repeats = (idx, self.step_repeats[1] + 1 if self.step_repeats[0] == idx else 1)
        if self.args.episodes and self.step_repeats[1] >= 3:
            print(f"\n[Episodes] {st.key} ran 3 times in a row without progress; ending the episode.")
            self.results.end_episode("abandoned", reason=f"{st.key} ran 3 times in a row")
            self.finish_episode()
            self.step_repeats = (-1, 0)
            return True
        return False

    # ------------------------------------------------------------------
    # The 20 Hz loop
    # ------------------------------------------------------------------

    def tick(self) -> bool:
        """One pass of the loop. Returns False when the session should end."""
        args = self.args
        start = time.time()

        # Unattended episodes: next scene and instruction, or done
        if self.stop_requested and self.active_job is None:
            print(f"\n[Episodes] Finished {self.episodes_done} of {args.episodes} episode(s); closing the session.")
            return False
        if self.pending_reset and self.active_job is None:
            self.pending_reset = False
            self.reset_scene()
            self.instruction = self.instruction_for(self.episodes_done)
            print(f"\n[Episodes] Episode {self.episodes_done + 1}/{args.episodes}: '{self.instruction}' "
                  f"(seed {args.seed}, scene {self.scene_index})")
            self.auto_trigger = True
            return True

        if self.keyboard.consume_reset():
            print("\n[Simulator] Manual reset triggered...")
            self.reset_scene()
            return True

        # Target keys set a default pick-and-lift instruction
        new_target = self.keyboard.check_target_switch()
        if new_target is not None:
            self.results.end_episode("abandoned", reason="target switched")
            self.instruction = default_instruction(new_target)
            self.plan, self.pointer, self.pending_action = None, 0, None
            print(f"\n[Target Switched] Instruction: '{self.instruction}' (press P to plan)\n")

        # A background VLM job finished
        if self.active_job is not None and self.active_job[1].done():
            job_kind, fut = self.active_job
            self.active_job = None
            try:
                if job_kind == "plan":
                    self.on_plan(*fut.result())
                else:
                    self.on_decision(*fut.result())
            except Exception as e:
                self.on_job_error(job_kind, e)

        # Manual execution ('X' / Enter / Numpad +)
        if self.keyboard.check_execute_trigger():
            if self.pending_action is not None and self.plan is not None:
                self.execute(self.pending_action)
                self.pending_action = None
            else:
                print("\n[Manual Execution] No pending action! Press 'P' to plan / query first.")

        # Plan or decide ('P' / Numpad 5 / auto)
        if self.keyboard.check_plan_trigger() or self.auto_trigger:
            self.auto_trigger = False
            if self.plan is None:
                self.submit_planning()
            else:
                self.submit_decision()

        # Typed instruction ('T'): new task, so plan again
        if self.keyboard.check_prompt_trigger():
            print("\n[Custom Prompt] Enter a task instruction (or press Enter for the default):")
            with self.keyboard.paused():
                text = input("Task > ").strip()
            self.results.end_episode("abandoned", reason="new instruction")
            self.instruction = text or default_instruction(args.target)
            self.plan, self.pointer, self.pending_action = None, 0, None
            self.submit_planning()

        self.apply_mouse_push()
        # Unattended runs freeze the physics while a VLM query is pending (see the module docstring).
        # Interactive sessions keep stepping so the keyboard and mouse still move the scene.
        if not (args.episodes and self.active_job is not None):
            self.env.step(self.keyboard.get_action())
        if not args.headless:
            self.env.render()

        sleep = (1.0 / CONTROL_FREQ) - (time.time() - start)
        if sleep > 0:
            time.sleep(sleep)
        return True

    def apply_mouse_push(self):
        """Passes a mouse push in the MuJoCo viewer (double-click a body, Ctrl+drag) into the simulation."""
        viewer = getattr(self.env.viewer, "viewer", None) if self.env.viewer else None
        perturb = getattr(viewer, "perturb", None) if viewer is not None else None
        if perturb is not None and (perturb.active or perturb.select):
            mujoco.mjv_applyPerturbPose(self.env.sim.model._model, self.env.sim.data._data, perturb, 0)
            mujoco.mjv_applyPerturbForce(self.env.sim.model._model, self.env.sim.data._data, perturb)

    def run(self):
        try:
            while self.tick():
                pass
        except KeyboardInterrupt:
            print("\nStopping the session...")
        except Exception:
            # Print the traceback while stderr is still teed, so crashes end up in the session log
            import traceback
            traceback.print_exc()
            raise SystemExit(1)
        finally:
            self.close()

    def close(self):
        self.results.close()
        self.keyboard.stop()
        self.executor.shutdown(wait=False)
        self.env.close()
        if self.tee is not None:
            sys.stdout = self.tee.terminal
            sys.stderr = self.tee.terminal
            self.tee.close()
        print("Session closed.")
