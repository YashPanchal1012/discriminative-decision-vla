"""
Discriminative Decision VLA: a vision-language model plans and perceives, Laya decides, the SO-101 executes.

  sim/         the robosuite + MuJoCo tabletop scene and the SO-101 model
  perception/  overhead camera geometry and object grounding
  vlm/         System 2: the VLM client, every prompt, and an offline mock
  planning/    task plans: skills, steps and placement geometry
  decision/    System 1: Laya, its options and state record, the rule fallback and the telemetry guard
  control/     arm motion: IK, trajectories and the skill steps
  runtime/     the live loop, the command line, keyboard and console output
  evaluation/  results logging, simulator-truth labels, success checks and summary tables
"""
__version__ = "0.2.0"
