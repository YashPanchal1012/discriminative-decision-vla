# Discriminative Decision Layer for VLA Control of the SO-101 Arm

CSCI 5551 Intelligent Robotic Systems, University of Minnesota, Fall 2026.
Yashwardhan Panchal and Shubham Panchal.

Vision-language-action models such as RT-2 and OpenVLA write robot actions one token at a time, so every decision is slow. This project tests a split design instead. A vision-language model handles the parts that need language and vision, and Laya, a small ModernBERT classifier from Convai Innovations, makes the frequent decisions by scoring a set of options in a single pass. The robot is an SO-101 arm simulated in robosuite and MuJoCo.

## How it works

```
instruction + side and overhead camera views
        |
        v
VLM: Qwen3-VL-8B on a Colab GPU     plans the task once, e.g. PICK(red_cube) then PLACE(red_cube, left_of, blue_cube)
        |                           finds each object in the overhead view: a box, then a SAM 2 mask
        |                           describes the scene on every decision cycle
        v
Laya on the laptop                  picks the next step from five options written from the plan:
        |                           redo the previous step, the current step, the next step, RECOVER, REPLAN
        v
telemetry guard                     checks the choice against gripper height, jaw angle and servo load
        |
        v
SO-101 controller                   runs the step with inverse kinematics and smooth joint trajectories at 20 Hz
```

A pick expands to APPROACH, DESCEND, GRASP and LIFT. A place expands to TRANSPORT, LOWER and RELEASE. Every plan ends with DONE. We call this setup step mode, or setup A. Direction mode, setups C and D below, gives the decision layer more of the work: the VLM plans and finds the objects once, and the decider picks one small move at a time. Setup B runs the same loop with the VLM picking every move, the way a VLA would, as the baseline. Only camera images and robot telemetry drive the arm. Simulator object positions are logged for scoring and labelling, and never reach the pipeline.

`log.md` records every problem we hit along the way, what caused it, and what fixed it.

## Repository layout

```
ddvla/                    the Python package
  config.py               every physical threshold and gain, with the log.md chapter that measured it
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
results/                  logged runs, offline comparisons and labelled rows, mapped to log.md in results/README.md
figures/                  report figures
log.md                    engineering log
```

Each folder in `ddvla/` does one job and can be used on its own. For example, `ddvla.sim.make_env()` builds the scene, `ddvla.control.controller.SO101Controller` moves the arm, and `ddvla.decision.laya.LayaClient` answers one decision. `ddvla/runtime/session.py` wires them into the live loop.

## Setup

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

robosuite comes from PyPI. The SO-101 arm and gripper are registered from `ddvla/sim/so101.py`, so the repo no longer carries its own copy of robosuite. If your environment still has the old copy from `pip install -e ./robosuite`, run `pip install robosuite==1.5.2` once to replace it.

The jaws collide through two flat pads on the finger faces in `ddvla/sim/assets/so101/gripper.xml`, not through their meshes. MuJoCo collides a mesh as its convex hull, and the hulls pinched cubes by their top edge until they slipped out, as log.md Challenge 60 explains. Keep the pads if you change the gripper meshes.

Copy `.env.example` to `.env`. It holds the VLM server URL, which changes every time the server starts.

## Starting the VLM server

The VLM runs on a Colab Pro GPU, so the laptop never loads it. There are two ways to start it.

From the terminal, with google-colab-cli installed:

```bash
python colab/launch_vlm.py              # L4 by default; add --gpu A100 when one is free
python colab/launch_vlm.py --stop       # always stop the session afterwards
```

Keep that terminal open. It sends a heartbeat every four minutes, which stops Colab from reclaiming an idle VM, as log.md Challenge 55 explains.

When Colab refuses `colab ssh`, the launcher runs its remote commands as short `colab exec` cells instead, and the server's start-up output goes to `/content/run_server.log` on the VM rather than the terminal. When no L4 is free, `colab new` answers "Service Unavailable", and trying again a few minutes later is the only fix. Both happened on Dec 6, as log.md Challenge 64 describes.

From the browser: open `colab/vlm_server.ipynb` in Colab, choose an L4 runtime, run all cells, and keep the tab open.

Either way, the server prints a `trycloudflare.com` URL. Put it in `.env` as `VLM_URL=...`. The first start downloads about 18 GB of weights. The launcher passes `HF_TOKEN` from the environment or `.env` to the VM for faster downloads, and `--no-hf-token` leaves it out, since the weights are public. Cloudflare sometimes refuses a new tunnel from a Colab VM. The server then logs the refusal and tries again for about 11 minutes, which is usually enough.

The server runs Qwen3-VL-8B with SAM 2 for object masks, and checks the model with one short generation at start-up.

Qwen3.5-9B was the default from log.md Challenge 58 until its first Colab run in Challenge 62. There it answered perception queries 44% slower than Qwen3-VL-8B and put 4 of 30 grounding boxes more than 20 mm off, against none for Qwen3-VL-8B on the same images. It still works with `python colab/launch_vlm.py --model Qwen/Qwen3.5-9B`, or by changing `MODEL_ID` in the notebook. For that model the server turns Qwen's thinking mode off, so answers come back as plain JSON, and installs `flash-linear-attention` for its linear-attention layers. If it stops with "Warm-up generation failed", start it again with `--no-fast-kernels`, or untick `FAST_KERNELS` in the notebook.

On a machine with its own GPU you can also run `python colab/vlm_server.py` and use `http://127.0.0.1:8000`. The 8B model needs about 18 GB of GPU memory, so on a smaller card set `VLM_MODEL_ID` to a smaller model for testing, such as `Qwen/Qwen3-VL-2B-Instruct`.

## Running a session

```bash
python -m ddvla.run                          # interactive: P plans, P again decides, X runs the step
python -m ddvla.run --auto                   # plans, decides and executes on its own
python -m ddvla.run --auto --decider rules   # the rule fallback decides every cycle, no Laya
python -m ddvla.run --vlm mock --auto --episodes 3 --seed 0 --headless --instruction "Pick up the red cube"
```

The last command runs offline with no Colab session. The mock VLM reads the plan from the instruction text and always reports a normal scene, and color grounding finds the cubes, so it is good for testing code changes but says nothing about model quality.

| Key | Action |
|---|---|
| Numpad 5 or P | Plan the task, then run one decision cycle per press |
| Numpad +, X or Enter | Run the proposed step |
| T | Type a new instruction in the terminal; other keys are ignored while you type |
| 1 to 5 | Pick-and-lift instruction for the red, green or blue cube, the pen or the can |
| Numpad . or Q | Reset the scene |
| Numpad 4/6, 8/2, 7/1, 9/3, -/* | Move joints 1 to 5 |
| Numpad 0 | Toggle the gripper |

The most used options are below. `python -m ddvla.run --help` lists the rest.

| Option | Meaning |
|---|---|
| `--instruction "..."` | Task instruction; repeat the flag to cycle through several across episodes |
| `--episodes N` | Run N episodes unattended, then exit; needs `--auto` |
| `--seed S` | Placement seed, so the k-th scene is the same in every run and setups can be compared on paired scenes |
| `--max_cycles N` | End an episode as a timeout after N decision cycles |
| `--headless` | No viewer window; cameras still render offscreen |
| `--perception hsv` | Color grounding instead of VLM grounding; works for the cubes only |
| `--laya_checkpoint DIR` | Use a fine-tuned Laya checkpoint, a local folder or a Hugging Face repo id, instead of the published zero-shot model |
| `--tags a,b` | Labels stored with the run, used to filter and group results |

Unattended runs freeze the physics while a VLM query is pending, so the decision acts on the scene the VLM saw and VLM latency cannot change the outcome. log.md Challenge 57 has the details.

### Trying your own tasks

Start a session with the viewer, click the terminal, press T and type a task.

```bash
python -m ddvla.run --decider rules --vlm mock --perception hsv --seed 7                                                       # setup A
python -m ddvla.run --mode direction --decider vlm --vlm mock --perception hsv --seed 7                                        # setup B, offline the same moves as setup D
python -m ddvla.run --mode direction --laya_checkpoint yashpanchal1012/so101-laya-moves --vlm mock --perception hsv --seed 7   # setup C
python -m ddvla.run --mode direction --decider rules --vlm mock --perception hsv --seed 7                                      # setup D
```

Offline, the mock VLM reads the task from the words themselves. Name the objects as "red cube", "green cube" or "blue cube", and the relation as "to the left of", "to the right of", "in front of", "behind" or "next to". Left and right are the robot's, "in front of" is closer to the robot base and "behind" is farther from it. One object and no relation is a pick, such as "Lift the blue cube". Two objects and a relation is a pick and place, such as "Put the green cube behind the red cube". With the Colab VLM, any wording works, and the pen and the can can be found too.

Without `--auto`, P proposes the next step or move and X runs it, so you can read each decision before it happens. With `--auto` the session runs until the task is done, then waits for the next T. Q loads the next scene, and the same `--seed` gives the same scenes in the same order. To disturb a task, double-click an object in the viewer and Ctrl+drag it. When the spot a task asks for is out of reach, the planner moves it to the nearest reachable point and prints a "[Plan Warning] ... clamped" line. If the object would overlap another object there, the session prints "Task refused" instead and the arm does not move, so choose another relation or press Q.

## Direction mode: setups C and D

In step mode the VLM looks at the scene before every step. Direction mode moves that work to the decision layer. The VLM plans the task and finds the objects once, and then the decider picks one small move at a time from telemetry and that cached scene, so no decision waits for the VLM.

```bash
python -m ddvla.run --auto --mode direction --laya_checkpoint yashpanchal1012/so101-laya-moves   # setup C: Laya picks each move
python -m ddvla.run --auto --mode direction --decider rules                                      # setup D: a rule picks each move
```

There are nine moves: forward, back, left, right, up, down, close, open and done. Forward is away from the robot base and left is the robot's left. A move goes until the gripper lines up with the current target on that axis, or reaches the travel or grasp height, and at most 6 cm with open jaws or 12 cm while carrying. The current target is the object during a pick and the placement spot during a place. A move that heads away from the target still goes 1 cm, so a wrong choice costs a detour instead of a crash.

Setup D's rule lines up over the object at hover height, goes down with open jaws, closes and lifts, then lines up over the spot at carry height, goes down and opens. Setup C gives Laya the same facts as a short text record and the nine options, both written in `ddvla/decision/direction.py`. Both setups read exactly the same inputs, so setup D is the reference Laya tries to match, and every setup C decision also logs what the rule would have chosen.

The VLM is used again only at three checkpoints, each of which parks the arm and grounds one object: after a release, to check the placement; after a grasp that closed on nothing; and after an object slips out of the jaws.

Zero-shot Laya chose the right move on 35 of 180 held-out rows, mostly by answering MOVE_FORWARD, so setup C needs a fine-tuned checkpoint. The rule and the record are plain functions, so training rows need neither the simulator nor the VLM:

```bash
python -m ddvla.evaluation.synth_moves --n 3000 --out results/train/moves_synth.jsonl                 # about 2 seconds
python -m ddvla.evaluation.synth_moves --n 900 --seed 1 --out results/train/moves_synth_test.jsonl    # held out
python -m ddvla.decision.finetune --data results/train/moves_synth.jsonl --eval results/train/moves_synth_test.jsonl \
    --out checkpoints/laya-moves-1 --epochs 1 --micro_batch 1 --grad_accum 16
python -m ddvla.decision.finetune --base checkpoints/laya-moves-1 --data results/train/moves_synth.jsonl \
    --eval results/train/moves_synth_test.jsonl --out checkpoints/laya-moves --epochs 1 --micro_batch 1 --grad_accum 16
```

These settings fit the 8 GB laptop GPU. Micro-batch 1 keeps a full fine-tune of Laya's 395M parameters at about 7.9 GB, and each pass over 3,000 rows takes about 50 minutes. One pass from the published model is not reliable: two runs on similar rows reached 96% and 89%, and the weaker one got only half of the MOVE_UP rows right. The second command continues from the first with `--base`. Larger micro-batches spill into system memory and stall, and `--freeze_encoder`, which trains only the decision head, was no better than guessing after 300 steps. On a 16 GB or larger GPU, leave out `--micro_batch` and `--grad_accum` and train for more epochs.

The project's checkpoint came from two such passes: the first on rows from before the release-height change in log.md Challenge 60, the second continuing from it on the current rows. It chose the rule's move on 97.6% of the 900 test rows and on 506 of 521 states logged in real setup D runs, at about 50 ms per decision on the laptop GPU. The test rows are not strictly held out: 11 of them also appear in the training or calibration rows, because distances are rounded to 0.1 cm and identical records repeat. `--base` is also how to adapt a checkpoint when the states it reads change.

The checkpoint is published on the Hugging Face Hub as [`yashpanchal1012/so101-laya-moves`](https://huggingface.co/yashpanchal1012/so101-laya-moves). `--laya_checkpoint` takes that id directly, so a fresh clone downloads it on first use, about 840 MB. Checkpoints you train yourself go in `checkpoints/`, which git ignores because the weights are too large for GitHub. Always pass `--laya_checkpoint` for setup C. Without it, direction mode loads the published zero-shot model, which chose the right move on only 19% of rows.

To test a checkpoint on real states, label a direction-mode run and score the checkpoint on it:

```bash
python -m ddvla.evaluation.label_moves --tag my-run --out results/eval/moves.jsonl
python -m ddvla.evaluation.score_laya results/eval/moves.jsonl --checkpoint yashpanchal1012/so101-laya-moves
```

`label_moves` gives each decision two labels: the rule applied to what the decider saw, and the rule applied to simulator truth. Rows where the two differ are tagged perception-limited, because no decider reading the perceived state could have known better. `--explore 0.3` makes a run execute a random move now and then, which visits off-nominal states and gives more varied rows. Each row keeps the option texts its run logged, so after changing the options in `direction.py`, add `--current-options` to score a newer checkpoint on older runs.

On the 8 GB laptop GPU, run at most two setup C sessions at once. Five at once crashed the NVIDIA driver and Windows with it, as log.md Challenge 60 notes.

Compare the setups on the same seeds with `python -m ddvla.evaluation.summarize --tag my-tag --group-by setup`. The table reports simulator-checked success, decisions, VLM calls and time per episode, how often Laya's choice was accepted, how often the decider's choice matched the rule, Laya's latency, and how long each decision waited for the VLM.

## Setup B: the VLM picks every move

Setup B is the baseline for the question this project started from: what happens when the big model makes every decision, the way a VLA does? It is direction mode with the VLM as the decider.

```bash
python -m ddvla.run --auto --mode direction --decider vlm    # setup B: the VLM picks each move
```

Before every move, the VLM gets the same text record and the same nine options that Laya reads in setup C, plus the side and overhead camera images. It answers with an option name and nothing else, so a move costs one short generation instead of a full description of the scene. Planning, grounding, the checkpoints, the DONE guard and the move geometry are the same as in setups C and D, so the only difference from setup C is which model picks the move. The prompt is `move_choice_prompt` in `ddvla/vlm/prompts.py`.

An answer counts as a move when it is exactly one option name, or when a longer answer names exactly one option in capitals. Anything else is logged with its raw text and counts as no move, and three moves in a row that change nothing end the episode, as in setups C and D. The rule never fills in for the VLM, because that would quietly turn setup B into setup D. A request that gets no answer at all is a server or tunnel problem rather than a wrong move, so it is retried like a failed perception query in step mode.

Offline, `--vlm mock` answers with the rule's move, so a mock run of setup B makes exactly the moves of setup D and only tests the loop. In the `summarize` table, setup B fills the "Decider = rule" column with the VLM's agreement with the rule, "VLM wait p50" with the median time a move waited for the VLM, and "Invalid answers" with the share of its answers that were not a move.

On Dec 6 all four setups ran the same 20 scenes with Qwen3-VL-8B, as log.md Challenge 64 describes. Each refused the same 5 placements. Setups A, C and D verified all 15 attempted tasks, and setup B verified 3. Every answer setup B got was a valid option name, but only 20% matched the rule. It never chose OPEN, so no placement could finish, and it rarely said DONE once a task was done. It also needed 29.5 VLM calls per episode, against 6.5 for setups C and D and 13.0 for step mode. `results/README.md` has the full table.

## Results and evaluation

Every session writes two folders with the same name:

- `results/runs/<run>/`, committed: `run.json` with the models, arguments, git commit and full config, and `events.jsonl` with one line per episode start, grounding, plan, decision, execution, error and episode end.
- `data/runs/<run>/`, local only: the terminal log and a stitched side and overhead snapshot for every query.

```bash
python -m ddvla.evaluation.summarize --tag my-tag                  # comparison table with 95% Wilson intervals
python -m ddvla.evaluation.summarize --group-by vlm,decision,mode  # group runs by setup
python -m ddvla.evaluation.summarize --tag my-tag --per-episode    # reported outcome next to the simulator check
python -m ddvla.evaluation.label_decisions --tag my-tag            # labelled decision set for scoring Laya
```

The summary writes `results/summary.csv` and a booktabs table in `results/summary.tex` for the report. A success only counts when the simulator confirms the task was done: a picked object is in the gripper at least 25 mm up, and a placed object is released, upright, and on the requested side of the reference. `ddvla/evaluation/task_check.py` runs this check. Reported successes that fail this check show up as false successes. A task refused because its spot is out of reach ends as `unreachable` before the arm moves. Like other episodes without an action, it stays out of the success rate, and the Refused column counts it.

`label_decisions` labels every logged decision from simulator truth, using the jaw contacts, the servo angle and the object heights, and writes rows in Laya's `{state, questions, expected}` format. The same file scores zero-shot Laya, a fine-tuned checkpoint and the rule fallback. Normal runs give mostly "continue with the current step" decisions, so `--perturb 0.3` adds probe decisions for the rarer cases: it saves the whole simulator state, injects one fault such as a dropped object or jaws closed on nothing, logs one decision, and restores the state exactly. Probe decisions are never executed, so they do not change episodes or success rates.

A training-data collection run for Laya looks like this. Use seeds of 1000 and up for training and lower seeds for evaluation, and pass `--disjoint-from` so no scene appears in both sets.

```bash
python -m ddvla.run --auto --headless --decider rules --episodes 500 --random_instructions --seed 1000 \
    --max_cycles 25 --perturb 1.0 --perturb_max 12 --perturb_per_step 2 --snapshots jpg --tags train
python -m ddvla.evaluation.label_decisions --tag train --exclude-ambiguous \
    --disjoint-from results/eval/decisions.jsonl --out results/train/decisions.jsonl
```

On an L4 with Qwen3-VL-8B, one such episode took 2.6 to 3.8 minutes and gave about 15 labelled rows, as measured in log.md Challenge 54.

## Tests

`python -m pytest` runs the whole suite in about 10 seconds. It covers plan validation and placement geometry, the telemetry guard, the decision labeller on 20 recorded simulator snapshots, the episode success check, and a check that the scene builds with the SO-101 on stock robosuite.

## Adding a new setup

Direction mode is the worked example of adding a setup:

1. The decision logic lives in its own module, `ddvla/decision/direction.py`, as pure functions that are easy to test.
2. The loop, `ddvla/runtime/direction_session.py`, subclasses the step-mode `Session` and replaces only the decision cycle and the execution, so planning, grounding, logging and episode handling stay shared.
3. The run metadata records `"mode"` and `"setup"`, so `summarize --group-by setup` puts every setup in one table.

## Object assets

The pen uses the YCB Object and Model Set scan of the large marker, `040_large_marker`, licensed under CC BY 4.0 by the YCB Benchmarks project. I recentered and lightly smoothed the mesh and kept its original texture. Its collision shape is a hexagonal prism instead of the round scan, so it does not roll out of the jaws. The soda can uses the can mesh and label from robosuite's PickPlace task, under robosuite's MIT license. I scaled it down to 34 mm by 76 mm so it fits the SO-101 jaws. The SO-101 model comes from TheRobotStudio and Hugging Face LeRobot; the original URDF and MJCF are in `ddvla/sim/assets/so101/reference/`.

## Contributors

- Yashwardhan Panchal, panch068@umn.edu
- Shubham Panchal, panch062@umn.edu
