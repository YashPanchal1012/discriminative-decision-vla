"""
src/so101_interactive_planner.py

Interactive Real-Time Robosuite Session with Integrated VLM Semantic Planning.
Allows the user to teleoperate the SO-101 robot arm in an active 3D MuJoCo window
and prompt the High-Level Semantic Planner (System 2) and Discriminative Decision Layer (System 1).

Controls:
  NUMPAD CONTROLS (Recommended - Zero conflict with 3D viewer):
    - Joint 1 (Shoulder Pan):   Numpad 4 (Left) / Numpad 6 (Right)
    - Joint 2 (Shoulder Lift):  Numpad 8 (Up)   / Numpad 2 (Down)
    - Joint 3 (Elbow Flex):     Numpad 7 (Bend) / Numpad 1 (Extend)
    - Joint 4 (Wrist Flex):     Numpad 9 (Up)   / Numpad 3 (Down)
    - Joint 5 (Wrist Roll):     Numpad - (CCW)  / Numpad + (CW)
    - Gripper (Toggle):         Numpad 0
    - Reset Scene:              Numpad .
    - Trigger VLM Plan:         Numpad 5 (or 'P')
    - Execute Primitive:        Numpad + (or 'X' / Enter)

  TARGET SWITCHING KEYS (Press anytime to switch active target):
    - Key '1': 🔴 Red Cube
    - Key '2': 🟢 Green Cube
    - Key '3': 🔵 Blue Cube
    - Key '4' (or 'Y'): 🟡 Yellow Pen (with oriented grasp)
    - Key '5' (or 'C'): 🥤 Soda Can

  STANDARD CONTROLS (Terminal focused):
    - Joint 1: Left / Right Arrow | Joint 2: Up / Down Arrow
    - Joint 3: A / D              | Joint 4: W / S
    - Joint 5: E / R              | Gripper: Spacebar / G
    - Trigger Plan: P             | Execute Primitive: X / Enter
    - Custom Prompt: T            | Reset Scene: Q
"""

import os
import sys
import time
import argparse
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any, List, Dict, Tuple
import numpy as np
from PIL import Image

# Setup sys.path for workspace modules
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.abspath(os.path.dirname(__file__))
ROBOSUITE_DIR = os.path.join(REPO_ROOT, "robosuite")

for p in [SRC_DIR, ROBOSUITE_DIR, os.path.join(SRC_DIR, "planning"), os.path.join(SRC_DIR, "controllers")]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Modular imports
from config import SO101Config, CONFIG
from teleop import SO101InteractiveKeyboard
from planning import (
    VLMPlannerEngine,
    ProgressionGuard,
    print_plan_banner,
    format_instruction,
    save_dual_camera_snapshot,
    load_environment_variables,
    LayaDecisionClient,
    OBJECT_CATALOG,
    ENV_OBJECTS,
    TaskPlan,
    PlanError,
    parse_skills,
    expand_plan,
    build_decision_options,
)
from controllers.primitive_controller import SO101PrimitiveController, OverheadVisualGrounding
from evaluation import RunLogger, git_info, host_info
import robosuite as suite
from robosuite.controllers import load_part_controller_config

# Load workspace .env
load_environment_variables(REPO_ROOT)


class DualTeeLogger:
    """Tees stdout/stderr output simultaneously to the console and a session text log file."""

    def __init__(self, filepath: str):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")
        self.log_file.write(f"===== Session started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        self.log_file.write(f"Command: python {' '.join(sys.argv)}\n\n")
        print(f"[Logger] Exporting session terminal logs to: {os.path.abspath(filepath)}")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    # Libraries (tqdm, transformers, input()) query these on sys.stdout/sys.stderr.
    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def close(self):
        try:
            self.log_file.close()
        except Exception:
            pass


def redact_argv(argv: List[str], secret_flags: Tuple[str, ...]) -> List[str]:
    """Copy of argv with the values of `secret_flags` replaced (handles '--flag value' and '--flag=value')."""
    out, hide_next = [], False
    for a in argv:
        if hide_next:
            out.append("<redacted>")
            hide_next = False
        elif a in secret_flags:
            out.append(a)
            hide_next = True
        elif a.split("=", 1)[0] in secret_flags and "=" in a:
            out.append(a.split("=", 1)[0] + "=<redacted>")
        else:
            out.append(a)
    return out


def create_environment(env_type: str = "multi", seed: Optional[int] = None):
    """Configures and instantiates the Robosuite simulation environment for SO-101.

    With `seed`, the multi-object scene sequence is reproducible: the k-th reset of a session
    produces the same layout in every run, so different models can be compared on paired scenes.
    """
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [CONFIG.KP_MIN, CONFIG.KP_MAX]
    joint_config["kp"] = CONFIG.KP_DEFAULT
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    common_kwargs = dict(
        robots="SO101",
        has_renderer=True,            # Onscreen interactive GLFW window
        has_offscreen_renderer=True, # Offscreen dual-camera capture for VLM
        use_camera_obs=False,        # Keeps 20 FPS high-speed step loop
        camera_names=["sideview", "birdview"],
        camera_heights=512,
        camera_widths=512,
        render_camera=None,          # Free camera for mouse navigation
        control_freq=20,
        horizon=10_000_000,          # Continuous interactive session
        controller_configs=controller_configs,
    )

    if env_type == "multi":
        from environments.multi_object_lift import MultiObjectLift
        print("[Robosuite] Launching Multi-Object Lift simulation (Red/Green/Blue cubes, Yellow Pen, Soda Can)"
              + (f" with scene seed {seed}..." if seed is not None else " with unseeded scenes..."))
        return MultiObjectLift(placement_seed=seed, **common_kwargs)
    else:
        if seed is not None:
            print("[Robosuite] Warning: --seed only applies to --env multi; the single-cube Lift scene is unseeded.")
        print("[Robosuite] Launching Lift simulation with SO-101 arm (Single Red Cube)...")
        return suite.make(env_name="Lift", **common_kwargs)


def print_session_banner():
    """Prints control mappings and session instructions to the terminal."""
    print("\n" + "=" * 70)
    print("  INTERACTIVE SESSION READY! (Single Continuous Session)")
    print("=" * 70)
    print("NUMPAD CONTROLS (Recommended - Zero conflict with 3D window):")
    print("  - Joint 1 (Shoulder Pan):   Numpad 4 (Left) / Numpad 6 (Right)")
    print("  - Joint 2 (Shoulder Lift):  Numpad 8 (Up)   / Numpad 2 (Down)")
    print("  - Joint 3 (Elbow Flex):     Numpad 7 (Bend) / Numpad 1 (Extend)")
    print("  - Joint 4 (Wrist Flex):     Numpad 9 (Up)   / Numpad 3 (Down)")
    print("  - Joint 5 (Wrist Roll):     Numpad - (CCW)  / Numpad + (CW)")
    print("  - Gripper (Toggle):         Numpad 0")
    print("  - Reset Scene:              Numpad .")
    print("  - Trigger VLM Plan:         Numpad 5 (or 'P')")
    print("  - Execute Winner Primitive: Numpad + (or 'X' / Enter)")
    print("\nTARGET SWITCHING KEYS (Press anytime to switch active target):")
    print("  - Key '1': 🔴 Red Cube")
    print("  - Key '2': 🟢 Green Cube")
    print("  - Key '3': 🔵 Blue Cube")
    print("  - Key '4' (or 'Y'): 🟡 Yellow Pen (with oriented grasp)")
    print("  - Key '5' (or 'C'): 🥤 Soda Can")
    print("\nSTANDARD CONTROLS (Use with terminal focused):")
    print("  - Joint 1: Left / Right Arrow | Joint 2: Up / Down Arrow")
    print("  - Joint 3: A / D              | Joint 4: W / S")
    print("  - Joint 5: E / R              | Gripper: Spacebar / G")
    print("  - Trigger Plan: P             | Execute Primitive: X / Enter")
    print("  - Custom Prompt: T            | Reset Scene: Q")
    print("\nMuJoCo 3D Viewer Controls (Mouse):")
    print("  - Left-Click + Drag: Rotate 3D camera | Scroll: Zoom")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Live Robosuite session with real-time VLM planner.")
    parser.add_argument("--backend", choices=["colab", "gemini", "none"], default="colab", help="VLM perception backend")
    parser.add_argument("--colab_url", type=str, default=None, help="Remote Colab VLM server endpoint URL (or set COLAB_VLM_URL)")
    parser.add_argument("--api_key", type=str, default=None, help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--env", choices=["single", "multi"], default="multi", help="Table setup: 'multi' or 'single'")
    parser.add_argument("--decision_backend", choices=["laya", "none"], default="laya", help="System 1 decision layer ('none' = rule fallback only)")
    parser.add_argument("--vlm_model", type=str, default="gemini-3.5-flash-lite", help="Gemini model slug")
    parser.add_argument("--auto", action="store_true", help="Automatically execute winner primitives in closed-loop")
    parser.add_argument("--target_color", choices=["red", "green", "blue", "yellow", "pen", "can", "soda"], default="red")
    parser.add_argument(
        "--perception",
        choices=["hsv", "vlm", "hybrid"],
        default="hsv",
        help="Target perception method: 'hsv', 'vlm', or 'hybrid'",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional label appended to this run's folder name (data/runs/<timestamp>_<run_name>/)",
    )
    parser.add_argument(
        "--no_log",
        action="store_true",
        help="Do not save terminal output to session.txt in the run folder (snapshots are still saved)",
    )
    # Experiment tracking (structured results in results/runs/<run>/, summarized by src/evaluation/summarize.py)
    parser.add_argument("--seed", type=int, default=None,
                        help="Scene placement seed (multi env) so different models see the same scene sequence")
    parser.add_argument("--max_cycles", type=int, default=0,
                        help="End an episode as TIMEOUT after this many perception/decision cycles (0 = no limit)")
    parser.add_argument("--tags", type=str, default="",
                        help="Comma-separated labels for grouping results, e.g. 'baseline,pick'")
    parser.add_argument("--notes", type=str, default="", help="Free-text note stored with this run's results")
    args = parser.parse_args()

    # Per-run output folder: terminal log + dual-camera snapshots
    run_folder = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.run_name}" if args.run_name else "")
    run_dir = os.path.join(REPO_ROOT, "data", "runs", run_folder)
    os.makedirs(run_dir, exist_ok=True)

    tee_logger = None
    if not args.no_log:
        tee_logger = DualTeeLogger(os.path.join(run_dir, "session.txt"))
        sys.stdout = tee_logger
        sys.stderr = tee_logger
    print(f"[Run] Saving this run's outputs to: {run_dir}")

    # 1. Environment & Teleop
    env = create_environment(args.env, args.seed)
    site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
    gripper_joint_idx = 5
    if hasattr(env, "robots") and len(env.robots) > 0:
        robot = env.robots[0]
        if hasattr(robot, "_ref_gripper_joint_pos_indexes") and "right" in robot._ref_gripper_joint_pos_indexes:
            gripper_joint_idx = robot._ref_gripper_joint_pos_indexes["right"][0]
        elif hasattr(robot, "gripper_joints") and "right" in robot.gripper_joints and len(robot.gripper_joints["right"]) > 0:
            gripper_joint_idx = env.sim.model.get_joint_qpos_addr(robot.gripper_joints["right"][0])
    device = SO101InteractiveKeyboard(speed=1.0)
    obs = env.reset()
    device.sync_qpos(env.sim.data.qpos[env.robots[0].joint_indexes], gripper_closed=False)

    # 2. Primitive Controller & Perception
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    visual_grounding = OverheadVisualGrounding(
        perception_mode=args.perception,
        vlm_model=args.vlm_model,
        api_key=api_key,
        colab_url=args.colab_url,
    )
    controller = SO101PrimitiveController(env, visual_grounding=visual_grounding)
    print(f"[Controller] Initialized SO101PrimitiveController with perception mode: '{args.perception.upper()}'")

    # 3. VLM Planner & Decision Clients
    planner = None
    if args.backend != "none":
        planner = VLMPlannerEngine(
            backend=args.backend,
            api_key=api_key,
            vlm_model=args.vlm_model,
            colab_url=args.colab_url,
        )

    laya_client = None
    if args.decision_backend == "laya":
        try:
            laya_client = LayaDecisionClient()
            print("[Laya Decision Layer] Active (Native PyTorch ModernBERT on GPU)")
        except Exception as e:
            print(f"[Laya Decision Layer] Failed to initialize: {e}")

    # 4. Structured experiment log (one folder per run, same name as the snapshot folder)
    results = RunLogger(os.path.join(REPO_ROOT, "results", "runs", run_folder), {
        "run_name": args.run_name,
        "tags": [t.strip() for t in args.tags.split(",") if t.strip()],
        "notes": args.notes,
        # results/ is committed: never store the API key or the (private, short-lived) tunnel URL
        "command": redact_argv(sys.argv, ("--api_key", "--colab_url")),
        "args": {k: v for k, v in vars(args).items() if k not in ("api_key", "colab_url")},
        "env": args.env,
        "seed": args.seed,
        "perception": args.perception,
        "auto": args.auto,
        "max_cycles": args.max_cycles,
        "vlm": {"backend": args.backend, "model": planner.model_id if planner else None},
        "decision": {
            "backend": args.decision_backend,
            "active": laya_client is not None,
            "model": laya_client.model_id if laya_client else None,
            "confidence_threshold": CONFIG.SYS1_CONFIDENCE_THRESHOLD,
        },
        "git": git_info(REPO_ROOT),
        "host": host_info(),
        "config": dataclasses.asdict(CONFIG),
        "snapshots_dir": os.path.relpath(run_dir, REPO_ROOT),
    })

    print_session_banner()

    # ------------------------------------------------------------------
    # Session state
    # ------------------------------------------------------------------
    available_objects = ENV_OBJECTS[args.env]

    def color_of(name: str) -> str:
        return OBJECT_CATALOG[name]["color"]

    instruction = format_instruction(args.target_color)
    plan: Optional[TaskPlan] = None
    pointer = 0                                   # index of the next plan step to execute
    object_poses: Dict[str, Tuple[float, float, float]] = {}   # name -> (x, y, yaw) from overhead camera
    pending_action: Optional[Tuple[str, int]] = None            # verified action awaiting manual execution
    auto_trigger_pending = bool(args.auto)
    executor = ThreadPoolExecutor(max_workers=1)
    active_job: Optional[Tuple[str, Any]] = None  # ("plan" | "decide", future)
    query_counter = 0
    scene_index = 0                               # resets since start; with --seed, (seed, scene_index) names a layout

    def sync_keyboard():
        device.sync_qpos(
            env.sim.data.qpos[env.robots[0].joint_indexes],
            gripper_closed=(controller.get_gripper_qpos() < CONFIG.GRIPPER_OPEN_THRESHOLD),
        )

    def capture_views() -> Tuple[Image.Image, Image.Image]:
        side = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
        top = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
        return Image.fromarray(side), Image.fromarray(top)

    def ground_objects() -> Dict[str, Tuple[float, float, float]]:
        """Parks the arm (unobstructed overhead view) and locates every object in the scene."""
        controller.park()
        sync_keyboard()
        controller.vision.clear_cache()
        top = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
        poses = {}
        for name in available_objects:
            loc = controller.vision.locate_target(top, color_of(name), use_cache=False)
            if loc is not None:
                poses[name] = (float(loc[0]), float(loc[1]), float(loc[2]))
                print(f"             [Grounding] {name:<11} X={loc[0]:+.3f}m Y={loc[1]:+.3f}m Yaw={np.degrees(loc[2]):+.1f}°")
            else:
                print(f"             [Grounding] {name:<11} not found")
        return poses

    def object_xy() -> Dict[str, Tuple[float, float]]:
        return {k: (v[0], v[1]) for k, v in object_poses.items()}

    def sim_ground_truth() -> Dict[str, Any]:
        """
        Simulator truth for the results log ONLY (grounding error, offline labelling).
        Never passed to the VLM, Laya, the guard or the controller.
        """
        objects = {}
        for name in available_objects:
            for body in (f"{name}_main", "cube_main"):
                try:
                    bid = env.sim.model.body_name2id(body)
                except Exception:
                    continue
                objects[name] = [round(float(v), 4) for v in env.sim.data.body_xpos[bid]]
                break
        eef = env.sim.data.site_xpos[site_id]
        return {"eef_xyz": [round(float(v), 4) for v in eef], "objects": objects}

    def action_label(act: Optional[Tuple[str, int]]) -> Optional[str]:
        if act is None:
            return None
        return plan.steps[act[1]].key if act[0] == "step" and plan is not None else act[0].upper()

    def telemetry_for(step_indices: List[int]) -> Dict[str, Any]:
        eef = env.sim.data.site_xpos[site_id].copy()
        errors: Dict[str, float] = {}
        for i in step_indices:
            st = plan.steps[i]
            xy = st.target_xy(object_xy())
            if xy is not None and st.target_desc not in errors:
                errors[st.target_desc] = float(np.linalg.norm(eef[:2] - np.array(xy))) * 1000.0
        return {"eef_z": float(eef[2]), "gripper_qpos": controller.get_gripper_qpos(),
                "gripper_load": controller.get_gripper_load(), "planar_errors": errors}

    def print_task_plan(p: TaskPlan, reasoning: str = ""):
        print("\n" + "=" * 70)
        print(f"  TASK PLAN: {p.summary()}")
        print("=" * 70)
        if reasoning:
            print(f"  VLM reasoning: {reasoning}")
        for i, st in enumerate(p.steps):
            extra = f"  -> place at ({st.place_xy[0]:+.3f}, {st.place_xy[1]:+.3f})" if st.place_xy else ""
            print(f"    {i:2d}. {st.key}{extra}")
        for w in p.warnings:
            print(f"  [Plan Warning] {w}")
        print("=" * 70 + "\n")

    def submit_planning():
        """System 2 task planning: ground objects, capture views, ask the VLM for a skill sequence."""
        nonlocal active_job, query_counter, object_poses
        if planner is None:
            print("\n[Planner] Backend is disabled (--backend none).")
            return
        if active_job is not None:
            print("\n[Planner] A query is already running in background! Please wait for it to finish.")
            return
        query_counter += 1
        print(f"\n[Task Planning #{query_counter}] Instruction: '{instruction}'")
        if not results.in_episode:
            results.start_episode(instruction, seed=args.seed, scene_index=scene_index)
        object_poses = ground_objects()
        truth = sim_ground_truth()["objects"]
        results.log(
            "grounding",
            query=query_counter,
            perceived={k: [round(v[0], 4), round(v[1], 4), round(v[2], 4)] for k, v in object_poses.items()},
            error_mm={k: round(float(np.linalg.norm(np.array(v[:2]) - np.array(truth[k][:2]))) * 1000.0, 1)
                      for k, v in object_poses.items() if k in truth},
            missing=[o for o in available_objects if o not in object_poses],
            ground_truth=truth,
        )
        img_side, img_top = capture_views()
        save_dual_camera_snapshot(img_side, img_top, query_counter, plans_dir=run_dir, kind="plan")
        present = [o for o in available_objects if o in object_poses]
        q_id, inst = query_counter, instruction

        def _job():
            t0 = time.time()
            data = planner.plan_task(img_side, img_top, inst, present)
            return data, time.time() - t0, q_id, inst

        active_job = ("plan", executor.submit(_job))

    def submit_decision():
        """One perception -> decision cycle for the current plan step."""
        nonlocal active_job, query_counter
        if planner is None:
            print("\n[Planner] Backend is disabled (--backend none).")
            return
        if active_job is not None:
            print("\n[Planner] A query is already running in background! Please wait for it to finish.")
            return
        if args.max_cycles and results.episode_count("decision") >= args.max_cycles:
            print(f"\n[Results] Episode reached --max_cycles={args.max_cycles} decisions without finishing.")
            results.end_episode("timeout", max_cycles=args.max_cycles)
            return
        if not results.in_episode:  # continuing an existing plan after success/timeout: count it as a new attempt
            results.start_episode(instruction, seed=args.seed, scene_index=scene_index, resumed_plan=True)
        query_counter += 1
        criteria, actions = build_decision_options(plan, pointer)
        window = [i for kind, i in actions.values() if kind == "step"]
        telemetry = telemetry_for(window)
        focus_step = plan.steps[min(pointer, len(plan.steps) - 1)]
        focus = OBJECT_CATALOG[focus_step.obj]["display"]
        reference = OBJECT_CATALOG[focus_step.reference]["display"] if focus_step.reference else None
        img_side, img_top = capture_views()
        dual_path = save_dual_camera_snapshot(img_side, img_top, query_counter, plans_dir=run_dir, kind="decision")
        err_txt = ", ".join(f"{d}: {e:.1f}mm" for d, e in telemetry["planar_errors"].items())
        print(f"\n[Decision #{query_counter}] Expected step: {focus_step.key} | EEF Z={telemetry['eef_z']:.3f}m, "
              f"Gripper={telemetry['gripper_qpos']:.2f} | {err_txt} | Saved: {dual_path}")
        print(f"             Options for Laya: {list(criteria)}")
        inst = instruction
        ctx = {
            "query": query_counter,
            "pointer": pointer,
            "expected_step": focus_step.key,
            "options": list(criteria),
            "telemetry": telemetry,
            "ground_truth": sim_ground_truth(),
            "snapshot": os.path.relpath(dual_path, REPO_ROOT) if dual_path else None,
        }

        def _job():
            t0 = time.time()
            perception = planner.perceive(img_side, img_top, inst, focus, reference)
            ctx["perception_latency_s"] = round(time.time() - t0, 3)
            decision = None
            if perception.get("visual_state") and laya_client and laya_client.is_healthy():
                decision = laya_client.decide_action_primitive(
                    perception.get("visual_state", {}), perception.get("reasoning", {}), telemetry, criteria
                )
            return perception, decision, actions, time.time() - t0, ctx

        active_job = ("decide", executor.submit(_job))

    def execute_action(act: Tuple[str, int]) -> bool:
        """Executes a verified action. Returns True if the task is complete."""
        nonlocal pointer, plan, auto_trigger_pending
        kind, idx = act
        if kind == "replan":
            print("\n[Execution] REPLAN requested: discarding current plan.")
            results.log("execution", action="replan", success=True)
            plan = None
            auto_trigger_pending = bool(args.auto)
            return False
        if kind == "recover":
            st = plan.steps[min(pointer, len(plan.steps) - 1)]
            print(f"\n[Execution] RECOVER: reopening and re-acquiring the {st.obj}...")
            t0 = time.time()
            res = controller.recovery_reopen()
            print(f"[Execution] Result: {res}\n")
            results.log("execution", action="recover", object=st.obj, success=bool(res.get("success", True)),
                        duration_s=round(time.time() - t0, 2), result=res)
            object_poses.pop(st.obj, None)          # object may have moved: re-locate it on the next APPROACH
            approach = ProgressionGuard._sibling(plan, min(pointer, len(plan.steps) - 1), "APPROACH")
            pointer = approach if approach is not None else 0
            sync_keyboard()
            return False

        st = plan.steps[idx]
        print(f"\n[Execution] Step {idx}: >>> {st.key} <<<")
        t0 = time.time()
        res = controller.execute_step(st, object_poses, color_of)
        print(f"[Execution] Result: {res}\n")
        results.log("execution", action="step", index=idx, step=st.key, kind=st.kind,
                    success=bool(res.get("success")), duration_s=round(time.time() - t0, 2), result=res,
                    ground_truth=sim_ground_truth())
        sync_keyboard()
        if res.get("success"):
            pointer = idx + 1
            if st.kind == "RELEASE" and res.get("placed_xy"):
                yaw = object_poses.get(st.obj, (0.0, 0.0, 0.0))[2]
                object_poses[st.obj] = (res["placed_xy"][0], res["placed_xy"][1], yaw)
            if st.kind == "DONE":
                print("\n" + "=" * 65)
                print(f"  [TASK COMPLETE] '{plan.instruction}' ({plan.summary()})")
                print("=" * 65 + "\n")
                results.end_episode("success")
                return True
        else:
            pointer = idx
        return False

    try:
        while True:
            start_time = time.time()

            # 1. Action polling & reset
            action = device.get_action()
            if action is None:
                print("\n[Simulator] Manual reset triggered...")
                results.end_episode("reset")
                scene_index += 1
                obs = env.reset()
                device.reset_state()
                plan, pointer, pending_action = None, 0, None
                object_poses = {}
                controller.cached_target_xy = None
                controller.cached_waypoints = []
                controller.vision.clear_cache()
                sync_keyboard()
                continue

            # 2. Target switching: sets a default pick-and-lift instruction (multi-object only)
            new_target = device.check_target_switch()
            if new_target is not None and args.env != "single":
                results.end_episode("abandoned", reason="target switched")
                instruction = format_instruction(new_target)
                plan, pointer, pending_action = None, 0, None
                print(f"\n[Target Switched] Instruction: '{instruction}' (press P to plan)\n")

            # 3. Background job completion
            if active_job is not None and active_job[1].done():
                job_kind, fut = active_job
                active_job = None
                try:
                    if job_kind == "plan":
                        data, elapsed, q_id, inst = fut.result()
                        try:
                            skills = parse_skills(data, [o for o in available_objects if o in object_poses])
                            plan = expand_plan(inst, skills, object_xy())
                            pointer, pending_action = 0, None
                            print(f"[Task Planning #{q_id}] VLM latency {elapsed:.2f}s")
                            print_task_plan(plan, str(data.get("reasoning", "")))
                            results.log("plan", query=q_id, instruction=inst, valid=True,
                                        latency_s=round(elapsed, 3), skills=data.get("steps"),
                                        steps=[st.key for st in plan.steps], warnings=list(plan.warnings))
                            auto_trigger_pending = bool(args.auto)
                        except PlanError as e:
                            print(f"\n[Task Planning #{q_id}] Plan rejected: {e}")
                            if data.get("_raw"):
                                print(f"             Raw VLM output: {data['_raw']}")
                            results.log("plan", query=q_id, instruction=inst, valid=False,
                                        latency_s=round(elapsed, 3), error=str(e),
                                        skills=data.get("steps"), raw=data.get("_raw"))
                            auto_trigger_pending = False
                    else:
                        perception, decision, actions, elapsed, ctx = fut.result()
                        q_id = ctx["query"]
                        laya_rec = None
                        if decision is not None:
                            laya_rec = {k: decision.get(k) for k in
                                        ("success", "choice", "confidence", "probabilities", "latency_ms", "error", "model")}
                        decision_log = dict(
                            ctx,
                            cycle_latency_s=round(elapsed, 3),
                            perception={
                                "ok": bool(perception and perception.get("visual_state")),
                                "latency_s": ctx.get("perception_latency_s"),
                                "visual_state": (perception or {}).get("visual_state"),
                                "reasoning": (perception or {}).get("reasoning"),
                            },
                            laya=laya_rec,
                        )
                        decision_log.pop("perception_latency_s", None)
                        if not perception or not perception.get("visual_state"):
                            print(f"\n[Planner Warning] Query #{q_id} returned no usable visual_state. Pausing auto-execution.")
                            results.log("decision", **decision_log, source=None, chosen=None, final=None)
                            auto_trigger_pending = False
                        else:
                            print_plan_banner(perception, decision, elapsed, q_id)
                            chosen = ProgressionGuard.choose(perception.get("visual_state"), decision, actions, pointer)
                            verified = ProgressionGuard.verify_step(
                                plan, chosen,
                                env.sim.data.site_xpos[site_id].copy(),
                                controller.get_gripper_qpos(),
                                object_xy(),
                                controller.get_gripper_load(),
                            )
                            label = action_label(verified)
                            results.log("decision", **decision_log,
                                        source=ProgressionGuard.decision_source(decision, actions),
                                        chosen=action_label(chosen), final=label,
                                        guard_override=(chosen != verified))
                            if args.auto:
                                print(f"[AUTO EXECUTION] >>> {label} <<<")
                                done = execute_action(verified)
                                auto_trigger_pending = not done  # plan is None after REPLAN -> next trigger replans
                                if not done:
                                    time.sleep(0.5)
                            else:
                                pending_action = verified
                                print(f"  >>> Next Action: [{label}] (Press 'X' or Enter to execute) <<<\n")
                except Exception as e:
                    print(f"\n[Planner Error] Query failed: {e}")
                    results.log("error", job=job_kind, error=f"{type(e).__name__}: {e}")
                    auto_trigger_pending = False

            # 4. Manual execution trigger ('X' / Enter / Numpad +)
            if device.check_execute_trigger():
                if pending_action is not None and plan is not None:
                    execute_action(pending_action)
                    pending_action = None
                else:
                    print("\n[Manual Execution] No pending action! Press 'P' to plan / query first.")

            # 5. Plan / decision trigger ('P' / Numpad 5 / auto)
            if device.check_plan_trigger() or auto_trigger_pending:
                auto_trigger_pending = False
                if plan is None:
                    submit_planning()
                else:
                    submit_decision()

            # 6. Custom instruction ('T'): new task -> replan
            if device.check_prompt_trigger():
                print("\n[Custom Prompt] Enter a task instruction (or press Enter for the default):")
                custom_text = input("Task > ").strip()
                results.end_episode("abandoned", reason="new instruction")
                instruction = custom_text or format_instruction(args.target_color)
                plan, pointer, pending_action = None, 0, None
                submit_planning()

            # 7. Mouse Perturbations & Simulation Step
            if env.viewer and getattr(env.viewer, "viewer", None):
                v = env.viewer.viewer
                if getattr(v, "perturb", None) and (v.perturb.active or v.perturb.select):
                    import mujoco
                    mujoco.mjv_applyPerturbPose(env.sim.model._model, env.sim.data._data, v.perturb, 0)
                    mujoco.mjv_applyPerturbForce(env.sim.model._model, env.sim.data._data, v.perturb)

            # Re-sample keyboard action to guarantee freshest synchronized angles
            action = device.get_action()
            obs, reward, done, info = env.step(action)
            env.render()

            # Maintain 20 FPS
            elapsed = time.time() - start_time
            sleep_time = (1.0 / 20.0) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping interactive session...")

    except Exception:
        # Print the traceback while stderr is still teed, so crashes end up in the session log.
        import traceback
        traceback.print_exc()
        raise SystemExit(1)

    finally:
        results.close()
        device.stop()
        executor.shutdown(wait=False)
        env.close()
        if tee_logger is not None:
            sys.stdout = tee_logger.terminal
            sys.stderr = tee_logger.terminal
            tee_logger.close()
        print("Robosuite interactive environment closed cleanly.")


if __name__ == "__main__":
    main()
