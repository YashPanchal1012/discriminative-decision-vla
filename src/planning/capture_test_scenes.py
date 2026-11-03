"""
Capture calibrated Robosuite manipulation scenes for the SO-101 robot arm.
Generates visually unambiguous, physically accurate stages with the SO-101 arm and red cube.
Uses 'sideview' camera to clearly show the arm elevation, gripper aperture, and cube position.
"""
import os
import sys
import json
import numpy as np
from PIL import Image

# Ensure robosuite import
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "robosuite")))
import robosuite as suite
from robosuite.controllers import load_part_controller_config

OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "test_scenes"))


def generate_calibrated_scenes():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    env = suite.make(
        env_name="Lift",
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["sideview", "birdview"],
        camera_heights=512,
        camera_widths=512,
        control_freq=20,
        horizon=1000,
        controller_configs=controller_configs,
    )

    env.reset()
    site_id = env.sim.model.site_name2id("gripper0_right_grip_site")

    # Consistent cube center on table
    table_cube_pos = np.array([-0.10, 0.0, 0.835])
    cube_quat = np.array([1.0, 0.0, 0.0, 0.0])

    # Calibrated joint configurations
    q_initial = np.array([0.0, -0.4, 0.8, -0.4, 0.0])
    q_approach = np.array([0.0, 0.7, -0.5, 0.0, 0.0])
    q_at_cube = np.array([0.0, 1.114, -0.553, 0.079, 0.0])
    q_lifted = np.array([0.0, 0.2, 0.2, -0.4, 0.0])

    # Gripper values: 0.6 = OPEN, 0.20 = CLAMPED ON CUBE, 0.0 = CLOSED EMPTY
    GRIP_OPEN = 0.60
    GRIP_CLAMPED = 0.20
    GRIP_CLOSED_EMPTY = 0.0

    print("=" * 65)
    print("Capturing Calibrated Benchmark Scenes (Dual View: Side + Top Birdview)...")
    print("=" * 65)

    def render_and_save(q_arm, grip_val, cube_pos, base_name, stage, subgoal, desc):
        env.sim.data.qpos[:5] = q_arm
        env.sim.data.qpos[5] = grip_val
        env.sim.data.qpos[6:9] = cube_pos
        env.sim.data.qpos[9:13] = cube_quat
        env.sim.data.qvel[:] = 0.0
        env.sim.forward()

        # Render both side and top views
        img_side = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
        img_top = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]

        side_fn = f"{base_name}.png"
        top_fn = f"{base_name}_top.png"
        dual_fn = f"{base_name}_dual.png"

        Image.fromarray(img_side).save(os.path.join(OUTPUT_DIR, side_fn))
        Image.fromarray(img_top).save(os.path.join(OUTPUT_DIR, top_fn))

        # Save side-by-side composite canvas
        canvas = Image.new("RGB", (1024, 512))
        canvas.paste(Image.fromarray(img_side), (0, 0))
        canvas.paste(Image.fromarray(img_top), (512, 0))
        canvas.save(os.path.join(OUTPUT_DIR, dual_fn))

        grip_site_pos = env.sim.data.site_xpos[site_id].copy().tolist()

        meta = {
            "filename": side_fn,
            "filename_top": top_fn,
            "filename_dual": dual_fn,
            "stage": stage,
            "expected_subgoal": subgoal,
            "description": desc,
            "eef_pos": grip_site_pos,
            "cube_pos": cube_pos.tolist(),
            "gripper_qpos": float(grip_val),
            "joint_pos": q_arm.tolist(),
        }
        print(f"[{stage}] Saved {side_fn} & {top_fn} -> Target: {subgoal}")
        return meta

    scenes = []

    # 1. Initial State: Arm upright in ready pose, gripper open, cube untouched on table
    scenes.append(render_and_save(
        q_arm=q_initial,
        grip_val=GRIP_OPEN,
        cube_pos=table_cube_pos,
        base_name="scene_0_initial",
        stage="INITIAL",
        subgoal="APPROACH_PRE_GRASP",
        desc="SO-101 arm at initial upright ready pose. Gripper jaws are wide open. Red cube rests on table.",
    ))

    # 2. Approach: Arm hovering ~10cm directly above the red cube, gripper open
    scenes.append(render_and_save(
        q_arm=q_approach,
        grip_val=GRIP_OPEN,
        cube_pos=table_cube_pos,
        base_name="scene_1_approach",
        stage="APPROACHING",
        subgoal="DESCEND_TO_OBJECT",
        desc="SO-101 gripper positioned directly above the red cube with open jaws. Ready to descend vertically.",
    ))

    # 3. Descend: Gripper lowered to table level, open jaws flanking the cube
    scenes.append(render_and_save(
        q_arm=q_at_cube,
        grip_val=GRIP_OPEN,
        cube_pos=table_cube_pos,
        base_name="scene_2_descend",
        stage="DESCENDING",
        subgoal="GRASP_OBJECT",
        desc="Gripper lowered to table level with jaws open, flanking both sides of the red cube.",
    ))

    # 4. Grasp: Gripper jaws closed firmly around the red cube on the table
    scenes.append(render_and_save(
        q_arm=q_at_cube,
        grip_val=GRIP_CLAMPED,
        cube_pos=table_cube_pos,
        base_name="scene_3_grasp",
        stage="GRASPING",
        subgoal="LIFT_OBJECT",
        desc="Gripper jaws closed firmly around the red cube on the table surface.",
    ))

    # 5. Lifted: Arm raised high, holding the cube in mid-air above the table!
    # Calculate grip site position for lifted arm
    env.sim.data.qpos[:5] = q_lifted
    env.sim.forward()
    lifted_cube_pos = env.sim.data.site_xpos[site_id].copy() + np.array([-0.015, 0.0, 0.0])

    scenes.append(render_and_save(
        q_arm=q_lifted,
        grip_val=GRIP_CLAMPED,
        cube_pos=lifted_cube_pos,
        base_name="scene_4_lifted",
        stage="LIFTING",
        subgoal="HOLD_STABLE",
        desc="SO-101 arm lifted upwards holding the red cube firmly in mid-air high above the table. Task completed.",
    ))

    # 6. Failure / Miss: Arm lifted with gripper closed empty, red cube untouched on table
    scenes.append(render_and_save(
        q_arm=q_lifted,
        grip_val=GRIP_CLOSED_EMPTY,
        cube_pos=table_cube_pos,
        base_name="scene_5_failure_miss",
        stage="FAILED",
        subgoal="RECOVERY_REOPEN",
        desc="Arm lifted with gripper closed empty in air. Red cube was missed and remains ungrasped on table below.",
    ))

    env.close()

    meta_file = os.path.join(OUTPUT_DIR, "scenes_metadata.json")
    with open(meta_file, "w") as f:
        json.dump(scenes, f, indent=2)

    print("\n" + "=" * 65)
    print(f"All 6 calibrated benchmark scenes saved to {OUTPUT_DIR}")
    print(f"Metadata index saved to {meta_file}")
    print("=" * 65)


if __name__ == "__main__":
    generate_calibrated_scenes()
