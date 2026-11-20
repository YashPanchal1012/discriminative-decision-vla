"""
Verification & Closed-Loop Evaluation for Method A (RT-2 Style Action Binning with Laya).
Tests whether Laya's multi-question binned action heads can steer the SO-101
arm step-by-step using continuous Cartesian displacement deltas [dx, dy, dz] + gripper commands.
"""
import os
import sys
import time
import numpy as np

# Add repository search paths
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "robosuite"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "controllers"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "planning"))

from robosuite.controllers import load_part_controller_config
from test_multi_object_env import MultiObjectLift
from primitive_controller import SO101PrimitiveController
from laya_binned_action_client import LayaBinnedActionClient


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Method A (RT-2 Style Binned Actions with Laya).")
    parser.add_argument("--target_color", choices=["red", "green", "blue"], default="red")
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--render", action="store_true", help="Launch interactive GLFW onscreen window")
    args = parser.parse_args()

    print("=" * 70)
    print("  METHOD A: RT-2 STYLE MULTI-QUESTION BINNED ACTIONS WITH LAYA")
    print("=" * 70)

    # 1. Initialize Controller Configuration
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 300
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    # 2. Make Environment
    print("[Robosuite] Initializing Multi-Object simulation with SO-101...")
    env = MultiObjectLift(
        robots="SO101",
        has_renderer=args.render,
        has_offscreen_renderer=True,
        camera_names=["birdview", "sideview"],
        camera_heights=512,
        camera_widths=512,
        use_camera_obs=False,
        control_freq=20,
        controller_configs=controller_configs,
    )
    env.reset()

    controller = SO101PrimitiveController(env)
    binned_client = LayaBinnedActionClient()

    # Clear camera and locate target visually
    controller.park()
    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
    target_xy = controller.vision.locate_target(top_arr, args.target_color)
    if target_xy is None:
        print(f"[Error] Target '{args.target_color}' cube not found in overhead camera view!")
        env.close()
        return

    c_id = env.sim.model.body_name2id(f"{args.target_color}_cube_main")
    target_pos = np.array([target_xy[0], target_xy[1], 0.840])
    print(f"[Perception] Target '{args.target_color}' grounded at X={target_pos[0]:.4f}m, Y={target_pos[1]:.4f}m, Z={target_pos[2]:.4f}m\n")

    print("-" * 70)
    print(f"{'Step':<6}{'Choices (X, Y, Z, Grip)':<45}{'Deltas [dx, dy, dz]':<22}{'Conf':<8}")
    print("-" * 70)

    success = False
    for step in range(1, args.max_steps + 1):
        eef_pos = controller.get_eef_position()
        grip_q = controller.get_gripper_qpos()
        cube_z = float(env.sim.data.body_xpos[c_id][2])
        is_grasped = (grip_q < 0.6) and (grip_q > 0.1) and (cube_z > 0.835)

        # Predict multi-head action deltas from Laya
        res = binned_client.predict_action_deltas(
            eef_pos=eef_pos,
            target_pos=target_pos,
            gripper_qpos=grip_q,
            instruction=f"Pick up the {args.target_color} cube and lift it up",
            is_grasped=is_grasped,
        )

        choices = res["raw_choices"]
        delta = res["cartesian_delta"]
        grip_cmd = res["gripper_cmd"]
        mean_conf = res["mean_confidence"]

        choice_summary = f"{choices.get('delta_x')}, {choices.get('delta_y')}, {choices.get('delta_z')}, {choices.get('gripper_action')}"
        delta_str = f"[{delta[0]:+.3f}, {delta[1]:+.3f}, {delta[2]:+.3f}]"

        print(f"#{step:<5}{choice_summary:<45}{delta_str:<22}{mean_conf:.1%}")

        # Execute continuous Cartesian displacement via IK
        exec_res = controller.step_cartesian_delta(delta, gripper_cmd=grip_cmd, trajectory_steps=12, settle_steps=4)

        new_cube_z = float(env.sim.data.body_xpos[c_id][2])
        new_eef = controller.get_eef_position()

        # Check success condition (>0.850m elevation)
        if new_cube_z > 0.850:
            print(f"\n[SUCCESS] Target '{args.target_color}' cube lifted to Z = {new_cube_z:.4f} m (Delta: +{(new_cube_z - 0.820)*1000:.1f} mm)!")
            success = True
            break

    final_cube_z = float(env.sim.data.body_xpos[c_id][2])
    print("\n" + "=" * 70)
    print(f"  EVALUATION SUMMARY: Success = {success} | Final Cube Elevation = {final_cube_z:.4f} m")
    print("=" * 70)

    env.close()


if __name__ == "__main__":
    main()
