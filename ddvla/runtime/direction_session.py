"""
Direction mode, setups B, C and D (decision/direction.py): plan and ground once with the VLM, then one small
move per decision.

  setup B  --mode direction --decider vlm     the VLM picks every move from the same record and options as
                                              Laya, plus both camera views, like a VLA would
  setup C  --mode direction --decider laya    Laya reads the move record and picks one of nine moves
  setup D  --mode direction --decider rules   the hand-written rule picks the move from the same MoveState

In setup B an answer that is not one of the nine moves is logged and counts as no move. It is never replaced by
the rule's move, which would quietly turn setup B into setup D. A request that gets no answer at all is a server
or tunnel problem, so it is retried like a failed perception query in step mode.

Each episode, the VLM plans once and the objects are grounded with the arm parked, exactly as in step mode.
After that, apart from the move questions of setup B, the VLM is used only at checkpoints, each of which parks
the arm and grounds one object again:

  placement     after OPEN releases the object, to check that it landed at the spot
  missed grasp  after OPEN reopens jaws that closed on nothing, since the object may have been pushed
  drop          when the object slipped out of the jaws without an OPEN

Every decision logs the MoveState, the record Laya read, what the rule would have chosen and the simulator
truth, so evaluation/label_moves.py can label it afterwards. --explore adds random moves for training data:
the logged label still belongs to the state, whatever move was then executed.
"""
import dataclasses
import random
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..catalog import color_of, display
from ..config import CONFIG
from ..decision.direction import (MOVES, OPTIONS, QUESTION_INSTRUCTIONS, GoalTracker, MoveState,
                                  build_move_questions, jaw_state, low_and_travel_z, move_record, move_target,
                                  needs_preshape, rule)
from ..evaluation.oracle import skill_spans
from ..sim.scene import render
from ..vlm.mock import MockVLM
from ..vlm.parsing import parse_move_choice
from ..vlm.prompts import move_choice_prompt
from .session import Session, repo_relative

SETUPS = {"vlm": "B", "laya": "C", "rules": "D"}   # --decider in direction mode -> setup letter

IDLE_MM = 2.0   # a move shorter than this, or a jaw action that changes nothing, did nothing
MAX_IDLE = 3    # unattended runs end the episode after this many idle actions in a row


class DirectionSession(Session):
    # Without Laya, setup C would quietly become setup D and spoil the comparison
    LAYA_REQUIRED = "Setup C needs Laya; use --decider rules for setup D."

    def __init__(self, args):
        self.tracker: Optional[GoalTracker] = None
        self.idle_actions = 0
        super().__init__(args)
        self.explore_rng = random.Random(f"explore-{args.seed}")   # same exploration for the same seed

    def run_meta(self) -> Dict[str, Any]:
        meta = super().run_meta()
        meta["mode"] = "direction"
        meta["setup"] = SETUPS[self.args.decider]   # setup C always has Laya: without it the session stops
        meta["explore"] = self.args.explore
        if self.args.decider == "vlm":
            # The VLM is the decision layer here, so summarize --group-by decision names it instead of "rules-only"
            meta["decision"].update(active=True, model=self.vlm.model_id if self.vlm else None,
                                    confidence_threshold=None)
        return meta

    # ------------------------------------------------------------------
    # Scene, plan and targets
    # ------------------------------------------------------------------

    def reset_scene(self, outcome: str = "reset"):
        super().reset_scene(outcome)
        self.tracker, self.idle_actions = None, 0

    def on_plan(self, data: Dict[str, Any], elapsed: float, q_id: int, inst: str):
        previous = self.plan
        super().on_plan(data, elapsed, q_id, inst)
        if self.plan is not None and self.plan is not previous:
            self.tracker = GoalTracker(self.plan)
            self.idle_actions = 0
            self.controller.move_to_ready()
            self.sync_keyboard()

    def place_xy(self, skill: int) -> Tuple[float, float]:
        """Placement point of a PLACE skill, computed by planning.plan.expand_plan from grounded positions."""
        return self.plan.steps[skill_spans(self.plan)[skill][0]].place_xy

    def grip_target(self, anchor_xy) -> Tuple[float, float]:
        """grip_site target for an object or spot at anchor_xy: shifted away from the fixed jaw as the wrist
        is turned right now (controller.jaw_offset_xy)."""
        shift = self.controller.jaw_offset_xy()
        return float(anchor_xy[0] + shift[0]), float(anchor_xy[1] + shift[1])

    def yaw_of(self, obj: str) -> float:
        """Grounded yaw of an object; the wrist turns to it for the grasp and keeps it while carrying."""
        pose = self.object_poses.get(obj)
        return float(pose[2]) if pose is not None else 0.0

    def jaws(self) -> str:
        return jaw_state(self.controller.get_gripper_qpos(), self.controller.get_gripper_load())

    def eef(self) -> Tuple[float, float, float]:
        return tuple(float(v) for v in self.env.sim.data.site_xpos[self.site_id])

    def move_state(self) -> Tuple[Optional[MoveState], Optional[Tuple[float, float]]]:
        """(perceived MoveState, anchor: the object or spot the target belongs to). None while the current
        skill's object has no grounded pose."""
        tr = self.tracker
        goal = tr.goal()
        sk = tr.current() or tr.plan.skills[-1]
        low_z, travel_z = low_and_travel_z("place" if goal == "place" else "pick", sk.obj, self.controller.grip_z)
        target, anchor = None, None
        if goal != "done":
            pose = self.object_poses.get(sk.obj)
            if pose is None:
                return None, None
            anchor = (float(pose[0]), float(pose[1])) if goal == "pick" else tuple(self.place_xy(tr.skill))
            target = self.grip_target(anchor)
        state = MoveState(goal=goal, obj=sk.obj, jaws=self.jaws(), eef=self.eef(), target_xy=target, low_z=low_z,
                          travel_z=travel_z, instruction=self.plan.instruction, reference=sk.reference,
                          relation=sk.relation, skill=tr.skill, n_skills=len(tr.plan.skills))
        return state, anchor

    def move_telemetry(self, state: MoveState) -> Dict[str, Any]:
        dx, dy = state.offset()
        return {"eef_z": state.eef[2], "gripper_qpos": self.controller.get_gripper_qpos(),
                "gripper_load": self.controller.get_gripper_load(),
                "planar_error_mm": float(np.hypot(dx, dy)) * 1000.0 if state.target_xy is not None else None}

    def abandon(self, reason: str):
        print(f"\n[Episodes] {reason}; ending the episode.")
        self.results.end_episode("abandoned", reason=reason)
        self.finish_episode()

    # ------------------------------------------------------------------
    # Checkpoints: the only VLM calls after planning
    # ------------------------------------------------------------------

    def checkpoint(self, reason: str, obj: str) -> bool:
        """Parks the arm, grounds `obj` again, checks the placement when one was just made, then returns to the
        ready pose unless the plan is finished. Returns False when the object could not be found."""
        print(f"\n[Checkpoint] {reason}: grounding the {display(obj)} again...")
        if reason == "placement":
            # Rise straight up first, so the open jaws do not drag the released object
            x, y, _ = self.eef()
            self.controller.move_straight((x, y, CONFIG.ELEVATION_CARRY), target_yaw=self.yaw_of(obj))
        self.controller.park()
        self.sync_keyboard()
        loc = self.locator.locate(render(self.env, "birdview"), color_of(obj), use_cache=False)
        truth = self.sim_truth()["objects"]
        placed = None
        if loc is not None:
            self.object_poses[obj] = (float(loc[0]), float(loc[1]), float(loc[2]))
        if reason == "placement":
            spot = self.place_xy(self.tracker.skill)
            placed = loc is not None and float(np.hypot(loc[0] - spot[0], loc[1] - spot[1])) <= CONFIG.PLACE_TOLERANCE_M
            self.tracker.mark_placed(placed)
            print(f"[Checkpoint] Placement {'confirmed' if placed else 'missed'}"
                  + (f": {np.hypot(loc[0] - spot[0], loc[1] - spot[1]) * 1000:.1f} mm from the spot" if loc else ""))
        self.results.log(
            "grounding", query=None, checkpoint=reason, object=obj, placed=placed,
            perceived={obj: [round(v, 4) for v in loc]} if loc is not None else {},
            error_mm={obj: round(float(np.hypot(loc[0] - truth[obj][0], loc[1] - truth[obj][1])) * 1000.0, 1)}
            if loc is not None and obj in truth else {},
            missing=[] if loc is not None else [obj], ground_truth=truth,
        )
        finished = placed and self.tracker.skill == len(self.plan.skills) - 1
        if not finished:
            self.controller.move_to_ready()
            self.sync_keyboard()
        return loc is not None

    # ------------------------------------------------------------------
    # Decision cycle
    # ------------------------------------------------------------------

    def submit_decision(self):
        args = self.args
        if self.vlm is None or self.tracker is None:
            print("\n[Planner] No plan yet.")
            return
        if self.active_job is not None:
            print("\n[Planner] A decision is already running; wait for it to finish.")
            return
        if args.max_cycles and self.results.episode_count("decision") >= args.max_cycles:
            print(f"\n[Results] Episode reached --max_cycles={args.max_cycles} decisions without finishing.")
            self.results.end_episode("timeout", max_cycles=args.max_cycles)
            self.finish_episode()
            return
        if not self.results.in_episode:
            self.results.start_episode(self.instruction, seed=args.seed, scene_index=self.scene_index,
                                       resumed_plan=True)
        state, anchor = self.move_state()
        if state is None:
            obj = self.tracker.current().obj
            if not self.checkpoint("missing pose", obj):
                self.abandon(f"the {display(obj)} could not be found")
                return
            state, anchor = self.move_state()
        self.query_counter += 1
        record = move_record(state)
        ctx = {
            "mode": "direction",
            "query": self.query_counter,
            "goal": state.goal,
            "skill": state.skill,
            "object": state.obj,
            "move_state": dataclasses.asdict(state),
            "anchor_xy": anchor,
            "options": list(OPTIONS),
            "criteria": OPTIONS,
            "state_record": record,
            "telemetry": self.move_telemetry(state),
            "ground_truth": self.sim_truth(),
            "rule_choice": rule(state),
        }
        laya, questions, vlm = self.laya, build_move_questions(), self.vlm
        vlm_decides = args.decider == "vlm"
        if vlm_decides:
            # Setup B: both views are rendered here in the loop's thread. Unattended runs then freeze the physics
            # until the answer comes back, so the move acts on the scene the VLM saw.
            img_side, img_top = self.capture_views()
            ctx["snapshot"] = repo_relative(self.save_snapshot(img_side, img_top, self.query_counter, "decision"))
            prompt = move_choice_prompt(record, OPTIONS, QUESTION_INSTRUCTIONS)
            # Only the offline mock gets the rule's move, to answer with; a real VLM never sees it
            hint = ctx["rule_choice"] if isinstance(getattr(vlm, "inner", vlm), MockVLM) else None

        def job():
            t0 = time.time()
            if vlm_decides:
                result = vlm.choose_move(img_side, img_top, prompt, hint=hint)
            else:
                result = laya.choose(record, questions) if laya is not None else None
            return state, result, time.time() - t0, ctx

        self.active_job = ("decide", self.executor.submit(job))

    def on_decision(self, state: MoveState, result: Optional[Dict[str, Any]], elapsed: float,
                    ctx: Dict[str, Any]):
        """result: Laya's answer in setup C, the VLM's raw answer in setup B, None in setup D."""
        args = self.args
        rule_choice = ctx["rule_choice"]
        laya_result = result if args.decider == "laya" else None
        vlm_rec = None
        if args.decider == "vlm":
            if not result or not result.get("ok"):
                self.vlm_unanswered(result, elapsed, ctx)
                return
            self.consecutive_errors = 0
            choice, how = parse_move_choice(result.get("text", ""), OPTIONS)
            vlm_rec = {"text": (result.get("text") or "")[:300], "choice": choice, "parse": how,
                       "latency_s": result.get("latency_s"), "server_ms": result.get("server_ms")}
            # No rule fallback: an answer that is not a move is no move
            chosen, source = (choice, "vlm") if choice else (None, "vlm_invalid")
        elif self.laya is None:
            chosen, source = rule_choice, "rule"
        elif laya_result and laya_result.get("success") and laya_result.get("choice") in OPTIONS:
            chosen, source = laya_result["choice"], "laya"
        else:
            chosen, source = rule_choice, "fallback_unavailable"

        final, guard_override, explored = chosen, False, False
        if chosen == "DONE" and not self.tracker.done:
            final, guard_override = None, True   # the only override: DONE needs a finished plan
        if final not in (None, "DONE") and args.explore > 0 and self.explore_rng.random() < args.explore:
            final = self.explore_rng.choice([o for o in OPTIONS if o not in (chosen, "DONE")])
            explored = True

        laya_rec = None
        if laya_result is not None:
            laya_rec = {k: laya_result.get(k) for k in
                        ("success", "choice", "confidence", "probabilities", "latency_ms", "error", "model")}
        self.results.log("decision", **ctx, cycle_latency_s=round(elapsed, 3), laya=laya_rec, vlm=vlm_rec,
                         source=source, chosen=chosen, final=final, guard_override=guard_override, explore=explored)
        decider_txt = ""
        if laya_result and laya_result.get("success"):
            decider_txt = (f"Laya {laya_result.get('choice')} ({laya_result.get('confidence', 0):.2f}, "
                           f"{laya_result.get('latency_ms', 0):.0f} ms) | ")
        elif vlm_rec is not None:
            answer = vlm_rec["choice"] or f"invalid answer {vlm_rec['text'][:60]!r}"
            decider_txt = f"VLM {answer} ({vlm_rec['latency_s'] or 0:.1f} s) | "
        print(f"[Move #{ctx['query']}] {state.goal} {display(state.obj)}, jaws {state.jaws}, "
              f"Z={state.eef[2]:.3f} | rule {rule_choice} | {decider_txt}-> {final}"
              + (" (explore)" if explored else "") + (" (DONE rejected: plan not finished)" if guard_override else ""))

        if final is None:
            # A rejected DONE or an answer that is not a move changes nothing, so it counts toward the idle limit.
            # A decider that keeps answering DONE would otherwise loop until --max_cycles.
            self.idle_actions += 1
            if args.episodes and self.idle_actions >= MAX_IDLE:
                self.abandon(f"{MAX_IDLE} actions in a row changed nothing")
                self.idle_actions, self.auto_trigger = 0, False
                return
            self.auto_trigger = bool(args.auto)
            return
        if args.auto:
            done = self.execute_move(final, state)
            self.auto_trigger = not done
        else:
            self.pending_action = (final, state)
            print(f"  >>> Next move: [{final}] (Press 'X' or Enter to execute) <<<\n")

    def vlm_unanswered(self, result: Optional[Dict[str, Any]], elapsed: float, ctx: Dict[str, Any]):
        """
        Setup B: the move question got no answer at all. That is a server or tunnel problem, not a wrong move, so
        it does not count toward the idle limit. As with a failed perception query in step mode, unattended runs
        retry with a growing pause and stop after --max_errors failures in a row.
        """
        args = self.args
        result = result or {}
        self.consecutive_errors += 1
        self.results.log("decision", **ctx, cycle_latency_s=round(elapsed, 3), laya=None,
                         vlm={"error": result.get("error") or "no answer", "latency_s": result.get("latency_s")},
                         source=None, chosen=None, final=None, guard_override=False, explore=False)
        print(f"\n[Move #{ctx['query']}] No answer from the VLM ({result.get('error') or 'no answer'}).")
        if args.episodes and self.consecutive_errors >= args.max_errors:
            print(f"[Episodes] {self.consecutive_errors} failed queries in a row (is the VLM server up?). Stopping.")
            self.auto_trigger = False
            self.stop_requested = True
            return
        if args.episodes and self.consecutive_errors > 1:
            pause = min(60, 5 * self.consecutive_errors)
            print(f"[Episodes] Failed query {self.consecutive_errors}/{args.max_errors} in a row; retrying in {pause} s.")
            time.sleep(pause)
        self.auto_trigger = bool(args.auto)

    def execute(self, act) -> bool:
        """Manual execution ('X') of the pending move."""
        move, state = act
        return self.execute_move(move, state)

    def execute_move(self, move: str, state: MoveState) -> bool:
        """Runs one move. Returns True when the episode is over."""
        if move == "DONE":
            print("\n" + "=" * 65)
            print(f"  [TASK COMPLETE] '{self.plan.instruction}' ({self.plan.summary()})")
            print("=" * 65 + "\n")
            self.results.log("execution", action="move", move="DONE", success=True)
            self.results.end_episode("success")
            self.finish_episode()
            return True

        t0 = time.time()
        if move in MOVES:
            if needs_preshape(state, move, self.controller.get_gripper_qpos()):
                self.controller.preshape_jaws(self.controller.hold_target())
            target, yaw = move_target(state, move), self.yaw_of(state.obj)
            if state.jaws == "holding" and MOVES[move][2] == 0:
                # Carry sideways the way step mode's TRANSPORT does: one smooth joint-space move
                res = self.controller.move_joint(target, target_yaw=yaw)
            elif state.jaws == "holding":
                # Lift or lower a held object straight, at transport pace, without turning the wrist
                res = self.controller.move_straight(target, target_yaw=yaw, steps_per_waypoint=6, settle_steps=15,
                                                    reseed_roll=False)
            else:
                res = self.controller.move_straight(target, target_yaw=yaw)
        elif move == "CLOSE":
            res = self.controller.close_jaws()
        else:
            res = self.controller.open_jaws()
        jaws = self.jaws()
        self.results.log("execution", action="move", move=move, success=bool(res.get("success")),
                         duration_s=round(time.time() - t0, 2), result=res, ground_truth=self.sim_truth())
        self.sync_keyboard()

        changed = res.get("moved_mm", 0.0) >= IDLE_MM if move in MOVES else jaws != state.jaws
        self.idle_actions = 0 if changed else self.idle_actions + 1

        reason = None
        if move == "OPEN" and state.goal == "place" and state.jaws == "holding":
            reason = "placement"
        elif move == "OPEN" and state.goal == "pick" and state.jaws == "empty":
            reason = "missed grasp"
        elif state.jaws == "holding" and jaws != "holding" and move != "OPEN":
            reason = "drop"
        if reason and not self.checkpoint(reason, state.obj) and self.args.episodes:
            self.abandon(f"the {display(state.obj)} could not be found after a {reason}")
            return True
        self.tracker.update(self.jaws(), self.eef()[2])

        if self.args.episodes and self.idle_actions >= MAX_IDLE:
            self.abandon(f"{MAX_IDLE} actions in a row changed nothing")
            self.idle_actions = 0
            return True
        return False
