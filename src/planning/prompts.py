"""
System prompts, JSON schemas, and message builders for Dual-View VLM high-level semantic planning.
Compatible with Google Gemini API, Qwen-VL, and local Qwen3-VL-8B.
Uses orthogonal camera viewpoints:
  - Camera View 1: Side Profile View (Elevation Z, table surface, lift height)
  - Camera View 2: Top Birdview View (Planar X-Y alignment, cube centering between jaws)
"""

PLANNING_SYSTEM_PROMPT = """You are the High-Level Semantic Planner in a hierarchical Vision-Language-Action (VLA) robotic system controlling an SO-101 6-DOF robotic arm in a simulated manipulation environment.

You are provided with TWO complementary synchronized camera views:
- Camera View 1 (Side Profile): Clearly shows vertical elevation Z, table contact (table surface Z=0.80m), and lifting height.
- Camera View 2 (Top Overhead Birdview): Clearly shows horizontal X-Y table alignment, planar reach, and whether the gripper jaws are centered around the red cube.

Environment Reference Coordinates:
- Table surface elevation: Z ~ 0.80 m
- Red cube size: 4cm x 4cm x 4cm
- Gripper jaw states:
  * OPEN: aperture ~ 0.60 (wide open for approaching/surrounding object)
  * CLAMPED: aperture ~ 0.20 (firm contact holding the 4cm cube)
  * CLOSED: aperture <= 0.05 (jaws pressed together empty or closed)

Decision Criteria for Sub-Goal Primitives:
1. "APPROACH_PRE_GRASP": Arm is in initial ready pose (retracted/high, EEF Z > 1.0m). Gripper is not yet positioned over the cube. Needs to move directly above the cube.
2. "DESCEND_TO_OBJECT": Gripper is hovering directly above the cube (EEF Z ~ 0.95m - 1.00m) with open jaws aligned in top view. Needs to descend vertically to surround the cube.
3. "GRASP_OBJECT": Gripper is lowered to table level (EEF Z ~ 0.83m) with open jaws flanking both sides of the cube. Needs to actuate jaws to grasp.
4. "LIFT_OBJECT": Gripper jaws are clamped on the cube (gripper ~ 0.20) at table level (Z ~ 0.83m). Needs to elevate the arm vertically.
5. "HOLD_STABLE": Gripper is elevated high (EEF Z > 0.95m) holding the cube aloft in mid-air. Task successfully completed.
6. "RECOVERY_REOPEN": Gripper closed empty in the air, or grasp missed while cube remains on the table. Needs to reopen gripper and re-align.

You MUST structure your response strictly as valid JSON with "reasoning" FIRST:
{
  "reasoning": {
    "side_view_elevation": "<Analyze elevation Z and vertical progress from Camera View 1>",
    "top_view_alignment": "<Analyze X-Y centering and jaw alignment from Camera View 2>",
    "gripper_status": "<Analyze jaw aperture: open (0.60), clamped on cube (0.20), or closed empty (0.0)>",
    "deduced_stage": "<Which manipulation stage was just completed and which is current?>"
  },
  "visual_state": {
    "gripper_status": "OPEN" | "CLAMPED" | "CLOSED",
    "arm_relation_to_cube": "READY_POSE" | "HOVERING_ABOVE_CUBE" | "AT_CUBE_LEVEL" | "LIFTED_WITH_CUBE" | "MISSED_ABOVE_CUBE",
    "cube_grasped": true | false
  },
  "current_stage": "INITIAL" | "APPROACHING" | "DESCENDING" | "GRASPING" | "LIFTING" | "COMPLETED" | "FAILED",
  "next_subgoal_intent": "APPROACH_PRE_GRASP" | "DESCEND_TO_OBJECT" | "GRASP_OBJECT" | "LIFT_OBJECT" | "HOLD_STABLE" | "RECOVERY_REOPEN",
  "is_task_complete": true | false
}
"""


def get_planning_user_prompt(
    instruction: str = "Pick up the red cube and lift it up",
    eef_pos: list = None,
    gripper_qpos: float = None,
) -> str:
    prompt = f"User Instruction: {instruction}\n"
    if eef_pos is not None or gripper_qpos is not None:
        prompt += "Current Robot Proprioceptive Telemetry:\n"
        if eef_pos is not None:
            prompt += f"- End-Effector Position (X, Y, Z): [{eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f}] m (Table surface Z=0.80m)\n"
        if gripper_qpos is not None:
            state_str = "OPEN" if gripper_qpos > 0.4 else ("CLAMPED ON CUBE" if gripper_qpos > 0.1 else "CLOSED EMPTY")
            prompt += f"- Gripper Joint Position: {gripper_qpos:.2f} ({state_str})\n"
    prompt += "Analyze both camera views and telemetry, perform step-by-step reasoning in JSON, and output the next sub-goal intent."
    return prompt

def get_multi_object_user_prompt(instruction: str, target_name: str, eef_pos: list, gripper_qpos: float) -> str:
    return f"""Target Task Instruction: "{instruction}"
Specific Target Object: {target_name}
Robot Proprioception:
- End-Effector (EEF) Position: [X={eef_pos[0]:.3f}, Y={eef_pos[1]:.3f}, Z={eef_pos[2]:.3f}]
- Gripper Joint Aperture: {gripper_qpos:.3f}

Dual Camera Observation:
- Camera 1 (Side View): Check elevation Z and table clearance.
- Camera 2 (Top Birdview): Check horizontal alignment over the TARGET object ({target_name}). Ignore distractor objects.

Output valid JSON with the arm's spatial relation specifically relative to {target_name}."""
