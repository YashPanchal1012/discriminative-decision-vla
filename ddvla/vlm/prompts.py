"""
Every piece of text sent to the VLM. The server is a generic images + prompt endpoint, so changing what the
VLM is asked only touches this file.
"""
from typing import Dict, List

from ..catalog import display
from ..planning.plan import RELATIONS

# Caption placed before each camera image in /generate requests
IMAGE_LABELS = [
    "Camera View 1 (Side Profile - vertical elevation and lift status):",
    "Camera View 2 (Top Overhead Birdview - horizontal centering and jaw placement):",
]


def planning_prompt(instruction: str, available_objects: List[str]) -> str:
    """Once per task: instruction + both views -> a short list of PICK / PLACE skills (planning/plan.py)."""
    objs = "\n".join(f'- "{o}": {display(o)}' for o in available_objects)
    rels = ", ".join(f'"{r}"' for r in RELATIONS)
    return f"""You are the task planner for an SO-101 robotic arm working on a tabletop.
You are given two camera views of the table (Camera View 1: side profile, Camera View 2: overhead birdview)
and a task instruction. Break the task into a short sequence of skills the robot can execute.

Objects on the table (use these exact names):
{objs}

Available skills:
- {{"skill": "PICK", "object": <name>}}
    Grasp the object from the table and lift it. The gripper must be empty.
- {{"skill": "PLACE", "object": <name>, "reference": <name>, "relation": <relation>}}
    Put the currently held object down on the table relative to the reference object.
    Relations: {rels}.
    Relations are from the ROBOT'S point of view: "left_of"/"right_of" are the robot's left/right,
    "in_front_of" is closer to the robot, "behind" is farther from the robot, "near" is simply next to it.

Rules:
- The robot holds at most one object; every PLACE must follow a PICK of the same object.
- A task that only asks to pick up / lift an object is a single PICK.
- "Move X close to / next to Y" is PICK X, then PLACE X near Y.
- If the task cannot be done with these skills and objects, set "feasible" to false and explain in "reason".

Task Instruction: "{instruction}"

Respond with valid JSON only:
{{
  "reasoning": "<one or two sentences on how the task decomposes>",
  "feasible": true,
  "reason": "",
  "steps": [ <skill objects in execution order> ]
}}

Example: for "Put the red cube to the left of the blue cube", "steps" is
[{{"skill": "PICK", "object": "red_cube"}}, {{"skill": "PLACE", "object": "red_cube", "reference": "blue_cube", "relation": "left_of"}}]
"""


# Every decision cycle in step mode. The task instruction is deliberately left out: with "Lift the blue
# cube" in context the VLM reported a held, lifted cube for a parked arm (log.md Challenge 54).
PERCEPTION_PROMPT = """You are the visual perception module of an SO-101 robotic arm doing tabletop manipulation.
Your ONLY job is to describe the current scene accurately. Do NOT decide or suggest the robot's next action.

You are given TWO synchronized camera views:
- Camera View 1 (Side Profile): shows the gripper's height above the table and whether an object is lifted.
- Camera View 2 (Top Overhead Birdview): shows whether the gripper is horizontally centered over objects and where the jaws sit.

Describe the scene with respect to the FOCUS OBJECT named below.

Field definitions:
- gripper_status:
    "OPEN"    = jaws visibly apart.
    "CLAMPED" = jaws closed onto an object, which is between them.
    "CLOSED"  = jaws shut with nothing between them.
- arm_relation_to_object (relative to the focus object):
    "AWAY_FROM_OBJECT"      = gripper is parked, retracted, or not above the focus object.
    "HOVERING_ABOVE_OBJECT" = gripper is centered above the focus object, clearly higher than it.
    "AT_OBJECT_LEVEL"       = gripper is lowered to the focus object's height, jaws on either side of it.
    "LIFTED_WITH_OBJECT"    = gripper is raised and the focus object is held off the table.
    "MISSED_OBJECT"         = gripper is near the focus object but it is not between the jaws.
- object_grasped: true only if the focus object is held between the jaws.
- object_on_table: true if the focus object is resting on the table surface.

Respond with valid JSON only, observations FIRST:
{
  "reasoning": {
    "side_view_observation": "<gripper height and focus-object lift status from Camera View 1>",
    "top_view_observation": "<horizontal centering and jaw placement relative to the focus object and any reference object from Camera View 2>",
    "gripper_observation": "<what the jaws look like and whether the focus object is between them>"
  },
  "visual_state": {
    "gripper_status": "OPEN" | "CLAMPED" | "CLOSED",
    "arm_relation_to_object": "AWAY_FROM_OBJECT" | "HOVERING_ABOVE_OBJECT" | "AT_OBJECT_LEVEL" | "LIFTED_WITH_OBJECT" | "MISSED_OBJECT",
    "object_grasped": true | false,
    "object_on_table": true | false
  }
}
"""


def perception_prompt(focus_object: str, reference_object: str = None) -> str:
    """focus_object / reference_object are display names such as "red cube"."""
    context = f"FOCUS OBJECT: the {focus_object}"
    if reference_object:
        context += f"\nReference object (mention its position relative to the focus object): the {reference_object}"
    return f"{PERCEPTION_PROMPT}\n\n{context}\nDescribe the scene in valid JSON."


# Setup B, before every move in direction mode: the same record and the same nine options Laya reads in setup C
# (decision/direction.py), plus both camera views. The VLM answers with the option name alone, the way a VLA
# outputs an action without explaining it, so a move costs one short generation (log.md Challenge 64).
MOVE_CHOICE_MAX_NEW_TOKENS = 16   # an option name is a few tokens; the slack keeps a stray word or two


def move_choice_prompt(record: str, criteria: Dict[str, str], instructions: str) -> str:
    """record: decision.direction.move_record(); criteria: option key -> the situation it fits (OPTIONS)."""
    options = "\n".join(f"- {key}: {text}" for key, text in criteria.items())
    return f"""You choose the next move of the gripper of an SO-101 robotic arm on a tabletop, one small move at a time.
Camera View 1 shows the table from the side and Camera View 2 from above. Forward is away from the robot base,
and left and right are the robot's own left and right.

Current state:
{record}

{instructions}
Each option below is followed by the situation in which it is the right move:
{options}

Answer with one option name exactly as written in the list, and nothing else."""


def grounding_query(target: str) -> str:
    """
    How to name an object for /ground, from its color key. Describe what the overhead camera sees: from
    straight above the can shows its red top, and "soda can" alone matched the grey pen (log.md Ch. 48).
    """
    t = target.lower().strip()
    if t in ["red", "green", "blue"]:
        return f"{t} square cube"
    if "pen" in t or t == "yellow":
        return "pen lying on the table (not the yellow robot arm)"
    if "can" in t or "soda" in t or "coke" in t:
        return "red soda can seen from above"
    return target
