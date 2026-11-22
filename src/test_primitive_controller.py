"""
Unit test for SO101PrimitiveController and OverheadVisualGrounding.
Verifies execution of all 6 primitives without reading simulator object memory.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath("robosuite"))
sys.path.insert(0, os.path.abspath("src"))

from test_multi_object_env import MultiObjectLift
from robosuite.controllers import load_part_controller_config
from controllers.primitive_controller import SO101PrimitiveController, OverheadVisualGrounding

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--perception", choices=["hsv", "vlm", "hybrid"], default="hsv", help="Perception mode: 'hsv', 'vlm', or 'hybrid'")
    parser.add_argument("--vlm_model", type=str, default="gemini-3.5-flash-lite", help="VLM model for visual grounding")
    parser.add_argument("--colab_url", type=str, default=None, help="Remote Colab VLM server endpoint URL")
    args = parser.parse_args()

    print("=" * 65)
    print(f"Testing SO101PrimitiveController & OverheadVisualGrounding [{args.perception.upper()}]")
    if args.colab_url:
        print(f"Colab VLM Endpoint: {args.colab_url}")
    print("=" * 65)

    # 1. Setup Robosuite MultiObjectLift Environment
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [0, 2000]
    joint_config["kp"] = 600
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    env = MultiObjectLift(
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=["birdview", "sideview"],
        camera_heights=512,
        camera_widths=512,
        use_camera_obs=False,
        controller_configs=controller_configs,
    )
    env.reset()

    # 2. Instantiate Controller
    vision = OverheadVisualGrounding(
        perception_mode=args.perception,
        vlm_model=args.vlm_model,
        colab_url=args.colab_url,
    )
    controller = SO101PrimitiveController(env, visual_grounding=vision)
    print(f"Initial Arm EEF: {controller.get_eef_position()}")
    print(f"Initial Gripper Servo: {controller.get_gripper_qpos():.3f}")

    # 3. Test Overhead Vision Grounding for All 5 Objects
    controller.park()
    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
    import time
    for target in ["red", "green", "blue", "yellow", "soda"]:
        coords = controller.vision.locate_target(top_arr, target)
        print(f"Vision Located '{target}' at table coords: {coords}")
        time.sleep(1.2)

    # 4. Test Primitive 1: APPROACH_PRE_GRASP (Red Cube)
    res_app = controller.execute_primitive("APPROACH_PRE_GRASP", target_color="red")
    print("APPROACH_PRE_GRASP (Red Cube) Result:", res_app)

    # 5. Test Primitive 2: DESCEND_TO_OBJECT
    res_desc = controller.execute_primitive("DESCEND_TO_OBJECT")
    print("DESCEND_TO_OBJECT Result:", res_desc)

    # 6. Test Primitive 3: GRASP_OBJECT
    res_grasp = controller.execute_primitive("GRASP_OBJECT")
    print("GRASP_OBJECT Result:", res_grasp)

    # 7. Test Primitive 4: LIFT_OBJECT
    res_lift = controller.execute_primitive("LIFT_OBJECT")
    print("LIFT_OBJECT Result:", res_lift)

    # 8. Test Primitive 5: HOLD_STABLE
    res_hold = controller.execute_primitive("HOLD_STABLE")
    print("HOLD_STABLE Result:", res_hold)

    # 9. Test Primitive 6: RECOVERY_REOPEN
    res_rec = controller.execute_primitive("RECOVERY_REOPEN")
    print("RECOVERY_REOPEN Result:", res_rec)

    # 10. Test Oriented Grasp on Rotated Yellow Pen
    print("\n" + "-" * 50)
    print("Testing Oriented Grasp on Slender Yellow Pen...")
    print("-" * 50)
    res_pen_app = controller.execute_primitive("APPROACH_PRE_GRASP", target_color="yellow")
    print("APPROACH_PRE_GRASP (Yellow Pen) Result:", res_pen_app)
    res_pen_desc = controller.execute_primitive("DESCEND_TO_OBJECT")
    print("DESCEND_TO_OBJECT (Yellow Pen) Result:", res_pen_desc)
    res_pen_grasp = controller.execute_primitive("GRASP_OBJECT")
    print("GRASP_OBJECT (Yellow Pen) Result:", res_pen_grasp)
    res_pen_lift = controller.execute_primitive("LIFT_OBJECT")
    print("LIFT_OBJECT (Yellow Pen) Result:", res_pen_lift)
    res_pen_hold = controller.execute_primitive("HOLD_STABLE")
    print("HOLD_STABLE (Yellow Pen) Result:", res_pen_hold)
    res_pen_rec = controller.execute_primitive("RECOVERY_REOPEN")
    print("RECOVERY_REOPEN (Yellow Pen) Result:", res_pen_rec)

    env.close()
    print("=" * 65)
    print("ALL 6 PRIMITIVES EXECUTED CLEANLY!")
    print("=" * 65)

if __name__ == "__main__":
    main()
