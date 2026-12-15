# Discriminative Decision Layer for VLA Control of the SO-101 Arm

CSCI 5551 Intelligent Robotic Systems, University of Minnesota, Fall 2026.
Yashwardhan Panchal and Shubham Panchal.

![Side and overhead views of the simulated SO-101 arm with the five objects; the overhead view marks each grounded object](figures/sim_views.png)

## What this is

Vision-language-action models such as RT-2 and OpenVLA write robot actions one token at a time, so every decision is slow. This project tests a split design instead. A vision-language model handles the parts that need language and vision: it reads the instruction, makes a plan, and finds the objects in the camera images. Laya, a small ModernBERT classifier from Convai Innovations, then makes the frequent decisions by scoring a short list of options in a single pass, which is much faster than generating an answer.

The robot is an SO-101 arm simulated in robosuite and MuJoCo, with three cubes, a pen and a soda can on the table. Tasks are picks, such as "Lift the blue cube", and pick-and-place tasks, such as "Put the green cube behind the red cube". Only camera images and robot telemetry drive the arm. The simulator's object positions are logged for scoring and labelling, and they never reach the pipeline.

The repo runs four setups side by side, so the same tasks can be compared with different models making the decisions. Our measured results are in the final report rather than here.

## How it works

```
instruction + side and overhead camera images
        |
        v
VLM: Qwen3-VL-8B on a Colab GPU     turns the instruction into a plan,
        |                           e.g. PICK(red_cube) then PLACE(red_cube, left_of, blue_cube)
        |                           finds each object: a box in the overhead image, then a SAM 2 mask
        v
decider on the laptop               picks the next action from a short list of options:
        |                           Laya, a hand-written rule, or the VLM itself
        v
guard                               rejects choices the robot state rules out
        |
        v
SO-101 controller                   inverse kinematics and smooth joint trajectories at 20 Hz
```

The VLM runs on a Colab GPU behind a small HTTP server, so the laptop never loads it. Laya, the rule, the simulator and the controller all run on the laptop.

There are two ways to split the work between the VLM and the decider.

### Step mode: setup A

The plan expands into fixed steps. A pick becomes APPROACH, DESCEND, GRASP and LIFT, and a place becomes TRANSPORT, LOWER and RELEASE. Every plan ends with DONE.

![The four steps of a pick: approach, descend, grasp and lift](figures/pick_sequence.png)

Before every step, the VLM looks at both camera images and describes the scene. The decider then gets five options written from the plan: redo the previous step, run the current step, skip to the next step, RECOVER, or REPLAN. Laya picks one, and when it is unsure the rule fallback decides instead. A telemetry guard checks the choice against gripper height, jaw angle and servo load before the controller runs it.

### Direction mode: setups B, C and D

Direction mode gives the decision layer more of the work. The VLM plans the task and finds the objects once. After that, the decider picks one small move at a time from telemetry and that cached scene, so no decision waits for the VLM.

There are nine moves: forward, back, left, right, up, down, close, open and done. Forward is away from the robot base and left is the robot's left. A move goes until the gripper lines up with the current target on that axis, or reaches the travel or grasp height. It goes at most 6 cm with open jaws or 12 cm while carrying. The current target is the object during a pick and the placement spot during a place. A move that heads away from the target still goes 1 cm, so a wrong choice costs a detour instead of a crash.

The three direction setups differ only in who picks the move:

| Setup | Decider | What it reads |
|---|---|---|
| B | the VLM, the way a VLA would decide | the text record and the nine options, plus both camera images |
| C | Laya, fine-tuned on moves | the text record and the nine options |
| D | a hand-written rule | the same facts as the record |

The rule lines up over the object at hover height, goes down with open jaws, closes and lifts, then lines up over the spot at carry height, goes down and opens. Because setups C and D read the same inputs, setup D is the reference Laya tries to match, and every setup C decision also logs what the rule would have chosen. The record and the options are written in `ddvla/decision/direction.py`.

Setup B asks the VLM to answer with one option name and nothing else, so a move costs one short generation instead of a full scene description. An answer that is not a move counts as no move. The rule never fills in for the VLM, because that would quietly turn setup B into setup D. The prompt is `move_choice_prompt` in `ddvla/vlm/prompts.py`.

In all three, DONE is rejected until the plan is finished, and three moves in a row that change nothing end the episode. The VLM is called again only at three checkpoints, each of which parks the arm and grounds one object: after a release, to check the placement; after a grasp that closed on nothing; and after an object slips out of the jaws.

### Design notes

Unattended runs freeze the physics while a VLM query is pending, so a decision acts on the scene the VLM saw and VLM latency cannot change the outcome.

The jaws collide through two flat pads on the finger faces in `ddvla/sim/assets/so101/gripper.xml`, not through their meshes. MuJoCo collides a mesh as its convex hull, and the hulls pinched cubes by their top edge until they slipped out. Keep the pads if you change the gripper meshes.

When the spot a task asks for is out of reach, the planner moves it to the nearest reachable point and prints a "[Plan Warning] ... clamped" line. If the object would overlap another object there, the session prints "Task refused" and ends the episode as `unreachable` before the arm moves.

## Repository layout

```
ddvla/                    the Python package
  config.py               every physical threshold and gain in one place
  catalog.py              the five objects: names, colors, sizes, grasp heights
  sim/                    robosuite scene, SO-101 model and meshes, spaced object placement
  perception/             overhead camera geometry and object grounding, by color or by VLM
  vlm/                    the VLM: server client, every prompt, an offline mock
  planning/               skills, steps and placement geometry
  decision/               Laya client and fine-tuning, step and direction options, rule fallback and guard
  control/                inverse kinematics, trajectories and the skill steps
  runtime/                the live loops for step and direction mode, command line, keyboard, console
  evaluation/             results log, simulator truth, labels and training rows, success check, tables
colab/                    the VLM server and two ways to start it on Colab
tests/                    pytest suite, about 10 seconds
figures/                  figures for this README and the report
```

Each folder in `ddvla/` does one job and can be used on its own. For example, `ddvla.sim.make_env()` builds the scene, `ddvla.control.controller.SO101Controller` moves the arm, and `ddvla.decision.laya.LayaClient` answers one decision. `ddvla/runtime/session.py` wires them into the step-mode loop, and `ddvla/runtime/direction_session.py` into the direction-mode loop.

## Installation

Tested on Windows 11 with Python 3.10, robosuite 1.5.2, MuJoCo 3.9.0, NumPy 1.26.4, PyTorch 2.6 with CUDA 12.4, and laya 0.4.34.

```bash
git clone https://github.com/YashPanchal1012/discriminative-decision-vla.git
cd discriminative-decision-vla
conda create -n vla python=3.10 -y
conda activate vla
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[laya,dev]"
python -m pytest
```

robosuite comes from PyPI, and the SO-101 arm and gripper are registered with it from `ddvla/sim/so101.py`. Install PyTorch for your own CUDA version first, since Laya needs it.

Copy `.env.example` to `.env`. It holds the VLM server URL, which changes every time the server starts, and an optional Hugging Face token.

## Quick start without a GPU server

The mock VLM lets you try every setup offline. It reads the plan from the instruction text and always reports a normal scene, and color grounding finds the cubes. That makes it good for learning the system and testing code changes, but it says nothing about model quality.

```bash
python -m ddvla.run --decider rules --vlm mock --perception hsv --seed 7                                                       # setup A
python -m ddvla.run --mode direction --decider vlm --vlm mock --perception hsv --seed 7                                        # setup B
python -m ddvla.run --mode direction --laya_checkpoint yashpanchal1012/so101-laya-moves --vlm mock --perception hsv --seed 7   # setup C
python -m ddvla.run --mode direction --decider rules --vlm mock --perception hsv --seed 7                                      # setup D
```

Offline, the mock answers setup B with the rule's move, so a mock run of setup B makes exactly the moves of setup D and only tests the loop.

A viewer window opens. Click the terminal, press T and type a task. The mock reads the task from the words themselves, so name the objects as "red cube", "green cube" or "blue cube", and the relation as "to the left of", "to the right of", "in front of", "behind" or "next to". Left and right are the robot's, "in front of" is closer to the robot base and "behind" is farther from it. One object and no relation is a pick. Two objects and a relation is a pick and place. With the real VLM, any wording works, and the pen and the can can be found too.

Then press P to see the proposed step or move, and X to run it, so you can read each decision before it happens. Add `--auto` to let the session run until the task is done. Q loads the next scene, and the same `--seed` gives the same scenes in the same order. To disturb a task, double-click an object in the viewer and Ctrl+drag it.

| Key | Action |
|---|---|
| Numpad 5 or P | Plan the task, then run one decision cycle per press |
| Numpad +, X or Enter | Run the proposed step |
| T | Type a new instruction in the terminal; other keys are ignored while you type |
| 1 to 5 | Pick-and-lift instruction for the red, green or blue cube, the pen or the can |
| Numpad . or Q | Reset the scene |
| Numpad 4/6, 8/2, 7/1, 9/3, -/* | Move joints 1 to 5 |
| Numpad 0 | Toggle the gripper |

## Starting the VLM server

The real VLM runs on a Colab Pro GPU. There are two ways to start it.

From the terminal, with google-colab-cli installed:

```bash
python colab/launch_vlm.py              # L4 by default; add --gpu A100 when one is free
python colab/launch_vlm.py --stop       # always stop the session afterwards
```

Keep that terminal open. It sends a heartbeat every four minutes, which stops Colab from reclaiming an idle VM. When Colab refuses `colab ssh`, the launcher runs its remote commands as short `colab exec` cells instead, and the server's start-up output goes to `/content/run_server.log` on the VM. When no L4 is free, `colab new` answers "Service Unavailable", and the only fix is to try again a few minutes later.

From the browser: open `colab/vlm_server.ipynb` in Colab, choose an L4 runtime, run all cells, and keep the tab open.

Either way, the server prints a `trycloudflare.com` URL. Put it in `.env` as `VLM_URL=...`. The first start downloads about 18 GB of weights. The launcher passes `HF_TOKEN` from the environment or `.env` to the VM for faster downloads, and `--no-hf-token` leaves it out, since the weights are public. Cloudflare sometimes refuses a new tunnel from a Colab VM, and the server then keeps retrying for about 11 minutes, which is usually enough.

The server runs Qwen3-VL-8B with SAM 2 for object masks, and checks the model with one short generation at start-up. Other Qwen models work with `--model`, for example `python colab/launch_vlm.py --model Qwen/Qwen3.5-9B`, or by changing `MODEL_ID` in the notebook. For Qwen3.5 the server turns thinking mode off so answers come back as plain JSON. If it stops with "Warm-up generation failed", start it again with `--no-fast-kernels`, or untick `FAST_KERNELS` in the notebook.

On a machine with its own GPU, run `python colab/vlm_server.py` after `pip install -e ".[server]"` and use `http://127.0.0.1:8000`. The 8B model needs about 18 GB of GPU memory, so on a smaller card set `VLM_MODEL_ID` to a smaller model for testing, such as `Qwen/Qwen3-VL-2B-Instruct`.

## Running the four setups

With the server up and `VLM_URL` set:

```bash
python -m ddvla.run --auto                                                                     # setup A: step mode, Laya with the rule as fallback
python -m ddvla.run --auto --mode direction --decider vlm                                      # setup B: the VLM picks each move
python -m ddvla.run --auto --mode direction --laya_checkpoint yashpanchal1012/so101-laya-moves # setup C: Laya picks each move
python -m ddvla.run --auto --mode direction --decider rules                                    # setup D: the rule picks each move
```

Add `--decider rules` to setup A to let the rule decide every step with no Laya.

Always pass `--laya_checkpoint` for setup C. Without it, direction mode loads the published zero-shot model, which was never trained on moves and picks them poorly. The fine-tuned checkpoint is on the Hugging Face Hub as [`yashpanchal1012/so101-laya-moves`](https://huggingface.co/yashpanchal1012/so101-laya-moves), and a fresh clone downloads it on first use, about 840 MB. On an 8 GB GPU, run at most two setup C sessions at once, since more than that can crash the graphics driver.

The most used options are below. `python -m ddvla.run --help` lists the rest.

| Option | Meaning |
|---|---|
| `--mode step` or `direction` | Step mode is setup A; direction mode is setups B, C and D |
| `--decider laya`, `rules` or `vlm` | Who picks the next action; `vlm` works in direction mode only |
| `--instruction "..."` | Task instruction; repeat the flag to cycle through several across episodes |
| `--random_instructions` | A new random pick or pick-and-place task every episode, the same sequence for each seed |
| `--episodes N` | Run N episodes unattended, then exit; needs `--auto` |
| `--seed S` | Placement seed, so the k-th scene is the same in every run and setups can be compared on the same scenes |
| `--max_cycles N` | End an episode as a timeout after N decision cycles |
| `--headless` | No viewer window; cameras still render offscreen; needs `--auto` and `--episodes` |
| `--perception hsv` | Color grounding instead of VLM grounding; works for the cubes only |
| `--laya_checkpoint DIR` | A fine-tuned Laya checkpoint, as a local folder or a Hugging Face repo id |
| `--tags a,b` | Labels stored with the run, used to filter and group runs later |

A typical comparison runs every setup on the same seed and tag, for example:

```bash
python -m ddvla.run --auto --headless --mode direction --decider rules --episodes 20 --random_instructions --seed 2000 --tags my-compare
```

## Logs and evaluation tools

Every session writes two folders with the same name. Git ignores both, so your runs stay on your machine.

- `results/runs/<run>/`: `run.json` with the models, arguments, git commit and full config, and `events.jsonl` with one line per episode start, grounding, plan, decision, execution, error and episode end.
- `data/runs/<run>/`: the terminal log and a stitched side and overhead snapshot for every query.

```bash
python -m ddvla.evaluation.summarize --tag my-compare --group-by setup   # one row per setup, with 95% Wilson intervals
python -m ddvla.evaluation.summarize --tag my-compare --per-episode      # reported outcome next to the simulator check
python -m ddvla.evaluation.summarize --results-dir path/to/other/results --group-by setup
```

`summarize` writes `summary.csv` and a booktabs table in `summary.tex` into the results folder it reads. The table reports simulator-checked success, decisions, VLM calls and time per episode, how often the decider agreed with the rule, Laya's latency, and how long decisions waited for the VLM. For setup B, "Invalid answers" counts the VLM answers that were not a move.

A success only counts when the simulator confirms it. A picked object must be in the gripper at least 25 mm up, and a placed object must be released, upright, and on the requested side of the reference object. `ddvla/evaluation/task_check.py` runs this check, and a reported success that fails it is counted as a false success. Refused tasks stay out of the success rate and have their own column.

## Training Laya

Laya is trained on rows of `{state, questions, expected}`: a text record of the robot state, the option texts, and the right option.

### Moves, for setup C

The rule and the record are plain functions, so training rows for direction mode need neither the simulator nor the VLM:

```bash
python -m ddvla.evaluation.synth_moves --n 3000 --out results/train/moves_synth.jsonl                 # about 2 seconds
python -m ddvla.evaluation.synth_moves --n 900 --seed 1 --out results/train/moves_synth_test.jsonl    # held-out test rows
python -m ddvla.decision.finetune --data results/train/moves_synth.jsonl --eval results/train/moves_synth_test.jsonl \
    --out checkpoints/laya-moves-1 --epochs 1 --micro_batch 1 --grad_accum 16
python -m ddvla.decision.finetune --base checkpoints/laya-moves-1 --data results/train/moves_synth.jsonl \
    --eval results/train/moves_synth_test.jsonl --out checkpoints/laya-moves --epochs 1 --micro_batch 1 --grad_accum 16
```

These settings fit an 8 GB laptop GPU. Micro-batch 1 keeps a full fine-tune of Laya's 395M parameters at about 7.9 GB, and each pass over 3,000 rows takes about 50 minutes. One pass from the published model is not always reliable, so the second command continues from the first with `--base`. `--base` is also how to adapt a checkpoint after a change to what the record says. Larger micro-batches spill into system memory and stall, and `--freeze_encoder`, which trains only the decision head, learns poorly. On a 16 GB or larger GPU, leave out `--micro_batch` and `--grad_accum` and train for more epochs. Checkpoints go in `checkpoints/`, which git ignores because the weights are too large.

To test a checkpoint on real states, label a direction-mode run and score the checkpoint on it:

```bash
python -m ddvla.evaluation.label_moves --tag my-run --out results/eval/moves.jsonl
python -m ddvla.evaluation.score_laya results/eval/moves.jsonl --checkpoint checkpoints/laya-moves
```

`label_moves` gives each decision two labels: the rule applied to what the decider saw, and the rule applied to simulator truth. Rows where the two differ are tagged perception-limited, because no decider reading the perceived state could have known better. Running with `--explore 0.3` makes the arm take a random move now and then, which visits off-nominal states and gives more varied rows. Each row keeps the option texts its run logged, so after changing the options in `direction.py`, add `--current-options` to score a newer checkpoint on older runs.

### Steps, for setup A

Step-mode rows come from live runs. `label_decisions` labels every logged decision from simulator truth, using the jaw contacts, the servo angle and the object heights. Normal runs give mostly "run the current step" decisions, so `--perturb` adds probe decisions for the rarer cases: it saves the whole simulator state, injects one fault such as a dropped object or jaws closed on nothing, logs one decision, and restores the state exactly. Probe decisions are never executed, so they do not change episodes or success rates.

Use seeds of 1000 and up for training and lower seeds for evaluation. Label the evaluation runs first, then pass that file to `--disjoint-from` so no scene appears in both sets:

```bash
python -m ddvla.evaluation.label_decisions --tag eval --out results/eval/decisions.jsonl
python -m ddvla.run --auto --headless --decider rules --episodes 500 --random_instructions --seed 1000 \
    --max_cycles 25 --perturb 1.0 --perturb_max 12 --perturb_per_step 2 --snapshots jpg --tags train
python -m ddvla.evaluation.label_decisions --tag train --exclude-ambiguous \
    --disjoint-from results/eval/decisions.jsonl --out results/train/decisions.jsonl
```

On an L4 with Qwen3-VL-8B, one such episode takes about 3 minutes and gives about 15 labelled rows.

## Tests

`python -m pytest` runs the whole suite in about 10 seconds. It covers plan validation and placement geometry, the telemetry guard, the direction-mode rule and record, setup B's answer parsing, the decision labeller on 20 recorded simulator snapshots, the episode success check, and a check that the scene builds with the SO-101 on stock robosuite.

## Adding a new setup

Direction mode is the worked example of adding a setup:

1. The decision logic lives in its own module, `ddvla/decision/direction.py`, as pure functions that are easy to test.
2. The loop, `ddvla/runtime/direction_session.py`, subclasses the step-mode `Session` and replaces only the decision cycle and the execution, so planning, grounding, logging and episode handling stay shared.
3. The run metadata records `"mode"` and `"setup"`, so `summarize --group-by setup` puts every setup in one table.

## Object assets

The pen uses the YCB Object and Model Set scan of the large marker, `040_large_marker`, licensed under CC BY 4.0 by the YCB Benchmarks project. I recentered and lightly smoothed the mesh and kept its original texture. Its collision shape is a hexagonal prism instead of the round scan, so it does not roll out of the jaws. The soda can uses the can mesh and label from robosuite's PickPlace task, under robosuite's MIT license. I scaled it down to 34 mm by 76 mm so it fits the SO-101 jaws. The SO-101 model and meshes come from TheRobotStudio and Hugging Face LeRobot.

## Contributors

- Yashwardhan Panchal, panch068@umn.edu
- Shubham Panchal, panch062@umn.edu
