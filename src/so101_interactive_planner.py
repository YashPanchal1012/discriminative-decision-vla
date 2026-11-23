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
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any, List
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
from teleop import SO101InteractiveKeyboard
from planning import (
    VLMPlannerEngine,
    PLANNING_SYSTEM_PROMPT,
    ProgressionGuard,
    print_plan_banner,
    format_instruction,
    save_dual_camera_snapshot,
    load_environment_variables,
    LayaDecisionClient,
    H2ODecisionClient,
    extract_json,
)
from controllers.primitive_controller import SO101PrimitiveController, OverheadVisualGrounding
import robosuite as suite
from robosuite.controllers import load_part_controller_config

# Load workspace .env
load_environment_variables(REPO_ROOT)


def create_environment(env_type: str = "multi"):
    """Configures and instantiates the Robosuite simulation environment for SO-101."""
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [0, 2000]
    joint_config["kp"] = 600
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
        print("[Robosuite] Launching Multi-Object Lift simulation (Red/Green/Blue cubes, Yellow Pen, Soda Can)...")
        return MultiObjectLift(**common_kwargs)
    else:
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
    parser.add_argument("--backend", choices=["local_qwen", "gemini", "openrouter", "colab", "none"], default="gemini")
    parser.add_argument("--colab_url", type=str, default=None, help="Remote Colab VLM server endpoint URL")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--model_id", type=str, default="qwen/qwen-2.5-vl-72b-instruct", help="Model slug for OpenRouter")
    parser.add_argument("--env", choices=["single", "multi"], default="multi", help="Table setup: 'multi' or 'single'")
    parser.add_argument("--decision_backend", choices=["laya", "h2o", "both", "none"], default="laya", help="Discriminative decision layer")
    parser.add_argument("--vlm_model", type=str, default="gemini-3.5-flash-lite", help="Gemini model slug")
    parser.add_argument("--local_model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct", help="Local Hugging Face model ID")
    parser.add_argument("--auto", action="store_true", help="Automatically execute winner primitives in closed-loop")
    parser.add_argument("--target_color", choices=["red", "green", "blue", "yellow", "pen", "can", "soda"], default="red")
    parser.add_argument(
        "--perception",
        choices=["hsv", "vlm", "hybrid"],
        default="hsv",
        help="Target perception method: 'hsv', 'vlm', or 'hybrid'",
    )
    args = parser.parse_args()

    # 1. Environment & Teleop
    env = create_environment(args.env)
    site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
    device = SO101InteractiveKeyboard(speed=1.0)
    obs = env.reset()
    device.sync_qpos(env.sim.data.qpos[env.robots[0].joint_indexes], gripper_closed=False)

    # 2. Primitive Controller & Perception
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if args.backend == "openrouter":
        api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")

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
            model_id=args.model_id,
            local_model_id=args.local_model_id,
            colab_url=args.colab_url,
        )

    laya_client = None
    h2o_client = None
    if args.decision_backend in ["laya", "both"]:
        try:
            laya_client = LayaDecisionClient()
            print("[Laya Decision Layer] Active (Native PyTorch ModernBERT on GPU)")
        except Exception as e:
            print(f"[Laya Decision Layer] Failed to initialize: {e}")

    if args.decision_backend in ["h2o", "both"]:
        h2o_client = H2ODecisionClient()
        if h2o_client.is_healthy():
            print("[H2O Decision Layer] Connected to http://localhost:8080/v1/systemone (Active)")
        else:
            print("[H2O Decision Layer] Offline (start llama-server on port 8080 to enable)")

    def _run_decisions(plan_dict, pos, grip):
        results = []
        state_kwargs = {
            "visual_state": plan_dict.get("visual_state", {}),
            "reasoning": plan_dict.get("reasoning", {}),
            "telemetry": {"eef_z": pos[2], "gripper_qpos": grip},
            "current_stage": plan_dict.get("current_stage"),
            "vlm_proposed_intent": plan_dict.get("next_subgoal_intent"),
        }
        if laya_client and laya_client.is_healthy():
            results.append(laya_client.decide_action_primitive(**state_kwargs))
        if h2o_client and h2o_client.is_healthy():
            results.append(h2o_client.decide_action_primitive(**state_kwargs))
        return results[0] if len(results) == 1 else (results if len(results) > 1 else None)

    print_session_banner()

    # Session State
    current_target_color = args.target_color
    last_winner_primitive = None
    auto_trigger_pending = bool(args.auto)
    executor = ThreadPoolExecutor(max_workers=1)
    active_future = None
    query_counter = 0

    try:
        while True:
            start_time = time.time()

            # 1. Action polling & reset
            action = device.get_action()
            if action is None:
                print("\n[Simulator] Manual reset triggered...")
                obs = env.reset()
                device.reset_state()
                continue

            # 2. Dynamic target switching
            new_target = device.check_target_switch()
            if new_target is not None and new_target != current_target_color:
                current_target_color = new_target
                controller.cached_target_xy = None
                controller.cached_target_yaw = 0.0
                print(f"\n[Target Switched] Active object: >>> {current_target_color.upper()} <<<")
                print(f"                 Default command: '{format_instruction(current_target_color)}'\n")

            # 3. Background VLM query completion handling
            if active_future is not None and active_future.done():
                try:
                    plan, decision_res, elapsed, q_id = active_future.result()
                    print_plan_banner(plan, decision_res, elapsed, q_id)

                    # Arbitration: System 1 (ModernBERT) vs System 2 (VLM)
                    candidate = ProgressionGuard.arbitrate(plan.get("next_subgoal_intent"), decision_res)

                    # Physical Telemetry Progression Guard
                    eef_now = env.sim.data.site_xpos[site_id].copy()
                    grip_q_now = controller.get_gripper_qpos()
                    verified_prim, clamped, is_complete = ProgressionGuard.verify_and_advance(
                        candidate_primitive=candidate,
                        eef_pos=eef_now,
                        gripper_qpos=grip_q_now,
                        target_xy=controller.cached_target_xy,
                        hover_elevation=controller.ELEVATION_HOVER,
                        grasp_elevation=controller.cached_grasp_z,
                    )
                    last_winner_primitive = verified_prim
                    print(f"  >>> Next Action: [{last_winner_primitive}] (Press 'X' or Enter to execute) <<<\n")

                    # Auto Execution Mode
                    if args.auto and last_winner_primitive:
                        print(f"[AUTO EXECUTION] Executing winner primitive: >>> {last_winner_primitive} <<< (Target: {current_target_color})...")
                        exec_res = controller.execute_primitive(last_winner_primitive, target_color=current_target_color)
                        print(f"[AUTO EXECUTION] Result: {exec_res}\n")
                        device.sync_qpos(
                            env.sim.data.qpos[env.robots[0].joint_indexes],
                            gripper_closed=(controller.get_gripper_qpos() < 0.8),
                        )
                        final_grip = controller.get_gripper_qpos()
                        final_clamped = ProgressionGuard.is_clamped(final_grip)
                        if last_winner_primitive == "HOLD_STABLE" and final_clamped:
                            print("\n" + "=" * 65)
                            print(f"  [TASK COMPLETE] Object '{current_target_color.upper()}' lifted and held stable! Auto session finished.")
                            print("=" * 65 + "\n")
                            auto_trigger_pending = False
                        else:
                            time.sleep(0.5)
                            auto_trigger_pending = True

                except Exception as e:
                    print(f"\n[Planner Error] Query failed: {e}")
                active_future = None

            # 4. Manual Primitive Execution Trigger ('X' / Enter / Numpad +)
            if device.check_execute_trigger():
                if last_winner_primitive is not None:
                    print(f"\n[Manual Execution] Executing winner primitive: >>> {last_winner_primitive} <<< (Target: {current_target_color})...")
                    exec_res = controller.execute_primitive(last_winner_primitive, target_color=current_target_color)
                    print(f"[Manual Execution] Result: {exec_res}\n")
                    device.sync_qpos(
                        env.sim.data.qpos[env.robots[0].joint_indexes],
                        gripper_closed=(controller.get_gripper_qpos() < 0.8),
                    )
                    last_winner_primitive = None
                else:
                    print("\n[Manual Execution] No pending winner primitive! Press 'P' to query planner first.")

            # 5. Plan Trigger ('P' / Numpad 5 / Auto-Trigger)
            if device.check_plan_trigger() or auto_trigger_pending:
                auto_trigger_pending = False
                if planner is None:
                    print("\n[Planner] Backend is disabled (--backend none).")
                elif active_future is not None:
                    print("\n[Planner] A query is already running in background! Please wait for it to finish.")
                else:
                    query_counter += 1
                    side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
                    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                    img_side = Image.fromarray(side_arr)
                    img_top = Image.fromarray(top_arr)
                    eef_pos = env.sim.data.site_xpos[site_id].copy().tolist()
                    gripper_qpos = float(env.sim.data.qpos[5])

                    dual_path = save_dual_camera_snapshot(img_side, img_top, query_counter)

                    # Ground target position
                    target_xy = controller.cached_target_xy
                    target_yaw = controller.cached_target_yaw
                    if target_xy is None:
                        top_arr_clean = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                        loc = controller.vision.locate_target(top_arr_clean, current_target_color)
                        if loc is None:
                            controller.park()
                            top_arr_clean = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                            loc = controller.vision.locate_target(top_arr_clean, current_target_color)
                        if loc is not None:
                            target_xy = (loc[0], loc[1])
                            target_yaw = loc[2]
                            controller.cached_target_xy = target_xy
                            controller.cached_target_yaw = target_yaw
                            print(f"             [Grounding] Acquired '{current_target_color}' at X={target_xy[0]:.3f}m, Y={target_xy[1]:.3f}m, Yaw={np.degrees(target_yaw):+.1f}°")

                    err_xy_mm = 0.0
                    is_aligned = False
                    if target_xy is not None:
                        err_xy = float(np.linalg.norm(np.array(eef_pos[:2]) - np.array(target_xy)))
                        err_xy_mm = err_xy * 1000.0
                        is_aligned = (err_xy < 0.025) and (abs(eef_pos[2] - controller.ELEVATION_HOVER) < 0.040)

                    instruction_text = format_instruction(current_target_color)
                    print(f"\n[Planner #{query_counter}] Dual-camera snapshot captured (Side + Top View).")
                    print(f"             EEF Z={eef_pos[2]:.3f}m, Gripper={gripper_qpos:.2f} | Saved: {dual_path}")
                    if target_xy is not None:
                        print(f"             Target [{current_target_color}]: X={target_xy[0]:.3f}m, Y={target_xy[1]:.3f}m, Yaw={np.degrees(target_yaw):+.1f}° | Planar Error: {err_xy_mm:.1f}mm (Aligned: {is_aligned})")
                    print(f"             Instruction: '{instruction_text}'")
                    print(f"             Submitting to {args.backend} + {args.decision_backend} in background worker...")

                    def _async_query(side_im, top_im, inst, pos, grip, q_id, t_xy, e_xy, is_al):
                        t0 = time.time()
                        p = planner.query(side_im, top_im, inst, pos, grip, target_xy=t_xy, err_xy_mm=e_xy, is_aligned=is_al)
                        dec_res = _run_decisions(p, pos, grip)
                        return p, dec_res, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query,
                        img_side, img_top, instruction_text, eef_pos, gripper_qpos, query_counter, target_xy, err_xy_mm, is_aligned
                    )

            # 6. Custom Prompt Trigger ('T')
            if device.check_prompt_trigger():
                if planner is None:
                    print("\n[Planner] Backend is disabled (--backend none).")
                elif active_future is not None:
                    print("\n[Planner] A query is already running in background! Please wait for it to finish.")
                else:
                    print("\n[Custom Prompt Triggered] Enter prompt below (or press Enter for default):")
                    custom_text = input("User Prompt > ").strip()
                    if not custom_text:
                        custom_text = format_instruction(current_target_color)

                    low = custom_text.lower()
                    for color_key in ["pen", "yellow", "can", "soda", "coke", "green", "blue", "red"]:
                        if color_key in low:
                            current_target_color = "yellow" if color_key in ["pen", "yellow"] else ("soda" if color_key in ["can", "soda", "coke"] else color_key)
                            controller.cached_target_xy = None
                            break

                    query_counter += 1
                    side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
                    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                    img_side = Image.fromarray(side_arr)
                    img_top = Image.fromarray(top_arr)
                    eef_pos = env.sim.data.site_xpos[site_id].copy().tolist()
                    gripper_qpos = float(env.sim.data.qpos[5])
                    dual_path = save_dual_camera_snapshot(img_side, img_top, query_counter)

                    target_xy = controller.cached_target_xy
                    target_yaw = controller.cached_target_yaw
                    if target_xy is None:
                        loc = controller.vision.locate_target(top_arr, current_target_color)
                        if loc is not None:
                            target_xy = (loc[0], loc[1])
                            target_yaw = loc[2]
                            controller.cached_target_xy = target_xy
                            controller.cached_target_yaw = target_yaw

                    err_xy_mm = 0.0
                    is_aligned = False
                    if target_xy is not None:
                        err_xy = float(np.linalg.norm(np.array(eef_pos[:2]) - np.array(target_xy)))
                        err_xy_mm = err_xy * 1000.0
                        is_aligned = (err_xy < 0.025) and (abs(eef_pos[2] - controller.ELEVATION_HOVER) < 0.040)

                    print(f"[Planner #{query_counter}] Querying with custom instruction: '{custom_text}'...")

                    def _async_query_custom(side_im, top_im, inst, pos, grip, q_id, t_xy, e_xy, is_al):
                        t0 = time.time()
                        p = planner.query(side_im, top_im, inst, pos, grip, target_xy=t_xy, err_xy_mm=e_xy, is_aligned=is_al)
                        dec_res = _run_decisions(p, pos, grip)
                        return p, dec_res, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query_custom,
                        img_side, img_top, custom_text, eef_pos, gripper_qpos, query_counter, target_xy, err_xy_mm, is_aligned
                    )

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

    finally:
        device.stop()
        executor.shutdown(wait=False)
        env.close()
        print("Robosuite interactive environment closed cleanly.")


if __name__ == "__main__":
    main()
