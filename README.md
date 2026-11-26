# Discriminative Decision Layer for Efficient Vision-Language-Action Control of 6-DOF Robot Arms

**CSCI 5551: Intelligent Robotic Systems — University of Minnesota (Fall 2026)**  
**Authors:** Yashwardhan Panchal & Shubham Panchal  

---

## 📌 Project Overview

Vision-Language-Action (VLA) models such as OpenVLA and Octo typically use autoregressive transformers to predict low-level continuous actions token-by-token. While flexible, this approach incurs substantial computational latency (5–10 Hz inference bottleneck), rendering real-time closed-loop robotic manipulation fragile and compute-heavy.

This project investigates a **hierarchical architecture** that decouples semantic reasoning from high-frequency physical execution:
**Pipeline:** `Instruction + dual camera images → Qwen VLM on Colab (task plan, then per-step perception) → Laya (decision) → Skill controller (arm)`

1. **System 2 — VLM Planning & Perception**: A Qwen VLM served from a Google Colab GPU (`colab/vlm_server.py`, model set by `VLM_MODEL_ID`) first turns the instruction into a short skill plan, e.g. *"move the red cube close to the blue cube"* → `PICK(red_cube) → PLACE(red_cube near blue_cube)`. During execution it reports *what it sees* about the current step's object (gripper open / clamped / closed, arm position relative to the object, whether it is held) but does **not** choose the action. Gemini is available as an alternative backend.
2. **System 1 — Laya Discriminative Decision**: Each cycle, Laya (ModernBERT) reads the VLM perception plus measured telemetry (EEF height, gripper servo angle, planar errors to the relevant targets) and chooses among options generated from the plan: redo the previous step, the current step, the next step, `RECOVER`, or `REPLAN`. Because the options are generated per task, the same model works for any task. If Laya is unavailable or below the confidence threshold, a conservative rule decides instead (recover on visible failure, otherwise follow the plan). *Zero-shot Laya is currently unreliable on these fine-grained states (see `log.md` Challenge 44); fine-tuning is the planned next step.*
3. **Progression Guard + Skill Controller**: Telemetry preconditions per step prevent stage skipping, then the step runs on an IK-based joint-trajectory controller. Skills: `PICK` (approach → descend → grasp → lift) and `PLACE` (transport → lower → release, with visual verification). Placement relations: `near`, `left_of`, `right_of`, `in_front_of`, `behind`, from the robot's point of view (its left is +Y; "in front of" is closer to the robot). Decisions happen once per step (every few seconds); the controller runs the arm at 20 Hz.
4. **Simulation Platform**: A **Robosuite** environment (`Lift` task) featuring an **SO-101 (SO-ARM100)** 6-DOF robotic manipulator simulated via **MuJoCo**.

---

## 🗂️ Repository Structure

```
discriminative-decision-vla/
├── .gitignore                          # Clean repository filter rules
├── README.md                           # Project documentation & setup guide
├── robosuite/                          # Editable source of Robosuite with SO-101 support
├── data/
│   └── runs/<timestamp>/               # One folder per live planner run (gitignored)
│       ├── session.txt                 # Terminal output of the run
│       └── NNN_{plan,decision}_dual.png # Stitched Side + Birdview snapshot per query
├── results/                            # Structured experiment results (committed)
│   ├── runs/<timestamp>/               # run.json (models, config, git) + events.jsonl per run
│   ├── eval/decisions.jsonl            # Labelled decision eval set from src/evaluation/label_decisions.py
│   └── summary.{csv,tex}               # Model-comparison tables from src/evaluation/summarize.py
└── src/
    ├── config.py                       # Centralized physical thresholds, tolerances, and gains
    ├── so101_interactive_planner.py    # Real-time Robosuite session + VLM planning + Laya decision
    ├── test_so101.py                   # Standalone 5-DOF joint teleoperation script
    ├── data/
    │   └── test_scenes/                # Standardized 6-scene benchmark dataset
    │       ├── scenes_metadata.json    # Ground-truth labels & robot telemetry
    │       ├── scene_*_dual.png        # Stitched Side + Birdview snapshots
    │       ├── scene_*.png             # Orthogonal Side profile snapshots
    │       └── scene_*_top.png         # Overhead Birdview snapshots
    ├── controllers/
    │   └── primitive_controller.py     # 6 Action primitives + overhead visual grounding
    ├── environments/
    │   ├── multi_object_lift.py        # 5-object tabletop scene
    │   ├── objects.py                  # Pen and soda can mesh objects, spaced placement sampler
    │   └── assets/                     # Pen and soda can MJCF, meshes, and label texture
    ├── teleop/
    │   └── interactive_keyboard.py     # Conflict-free Numpad teleoperation driver
    ├── evaluation/
    │   ├── results_logger.py           # Per-run structured log (run.json + events.jsonl)
    │   ├── summarize.py                # Aggregates runs into CSV / LaTeX / Markdown tables
    │   ├── sim_truth.py                # Poses and jaw/table contacts, logged for labelling only
    │   ├── oracle.py                   # Labels a decision from simulator truth
    │   ├── task_check.py               # Did the episode really do the task? Scored from simulator truth
    │   ├── perturbations.py            # Probe faults with exact save and restore (--perturb)
    │   ├── label_decisions.py          # Logged decisions -> labelled Laya eval JSONL
    │   ├── test_oracle.py              # Regression tests on recorded sim snapshots
    │   └── test_task_check.py          # Tests for the episode success check
    └── planning/
        ├── vlm_planner_engine.py       # System 2 VLM perception (Colab / Gemini)
        ├── progression_guard.py        # Physical sanity verification & arbitration
        ├── task_plan.py                # Skill plans, placement geometry, per-task Laya options
        ├── state_record.py             # Perception + telemetry record for System 1
        ├── laya_decision_client.py     # ModernBERT System 1 discriminative client
        ├── colab_vlm_client.py         # Client for the Colab-hosted Qwen VLM server
        ├── evaluate_vlm_planner.py     # Quantitative benchmark evaluation harness
        ├── json_parser.py              # Multi-stage resilient JSON extractor
        └── planner_utils.py            # Instruction formatting & snapshot capture
```

---

## ⚙️ Hardware & System Requirements

- **Operating System:** Windows 10/11 or Linux (Ubuntu 20.04/22.04)
- **GPU:** NVIDIA GPU with $\ge$ 8 GB VRAM (Tested on **NVIDIA GeForce RTX 3070 Laptop GPU 8GB**; consumes **~5.95 GB VRAM** in 4-bit NF4 mode)
- **RAM:** $\ge$ 16 GB system memory
- **Python:** 3.10 (recommended via Miniconda / Anaconda)

---

## 🚀 Installation & Environment Setup

### 1. Clone the Repository
```bash
git clone https://github.com/YashPanchal1012/discriminative-decision-vla.git
cd discriminative-decision-vla
```

### 2. Create and Activate Conda Environment
```bash
conda create -n vla python=3.10 -y
conda activate vla
```

### 3. Install PyTorch with CUDA Support
```bash
# For CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install MuJoCo and Editable Robosuite
```bash
pip install "mujoco>=3.3.0,<3.10"
pip install -e ./robosuite
```

### 5. Install VLM & Vision Dependencies
```bash
pip install transformers>=4.48.0 accelerate bitsandbytes qwen-vl-utils pynput pillow scipy
```

---

## ☁️ Colab VLM Server Setup

The VLM runs remotely on a Google Colab GPU, so no local model weights are needed.

```bash
python colab/launch_vlm.py          # Provision session, start server, print tunnel URL
python colab/launch_vlm.py --status # Check session status and GPU memory
python colab/launch_vlm.py --stop   # Stop the session to save compute units
```

Set the printed URL as `COLAB_VLM_URL` in `.env` (or pass `--colab_url`). To change the served model, set `VLM_MODEL_ID` on the Colab side (default `Qwen/Qwen3-VL-8B-Instruct`).

Laya runs locally: `pip install laya`.

---

## 🕹️ Module 1: Standalone Joint Teleoperation

Verify the SO-101 robot arm physics and joint control in an interactive MuJoCo 3D viewer:

```bash
cd src
python test_so101.py
```

### Conflict-Free Numpad Teleoperation Controls
> [!TIP]
> **Use the Numpad controls!** MuJoCo's built-in GLFW viewer hardcodes single-letter keyboard shortcuts (`W` toggles wireframe, `A` toggles visual vectors, `Spacebar` pauses physics). Using the **Numpad** keys completely avoids key collisions, allowing you to teleoperate smoothly even while clicking and interacting directly inside the 3D window.

| Joint / Actuator | Numpad Key | Standard Fallback (Terminal focused) | Description |
| :--- | :---: | :---: | :--- |
| **Joint 1 (Shoulder Pan)** | `Numpad 4` / `Numpad 6` | `Left` / `Right` Arrow | Swings base left / right |
| **Joint 2 (Shoulder Lift)** | `Numpad 8` / `Numpad 2` | `Up` / `Down` Arrow | Lifts arm up / lowers down |
| **Joint 3 (Elbow Flex)** | `Numpad 7` / `Numpad 1` | `A` / `D` | Bends elbow up / extends down |
| **Joint 4 (Wrist Flex)** | `Numpad 9` / `Numpad 3` | `W` / `S` | Wrist pitch up / pitch down |
| **Joint 5 (Wrist Roll)** | `Numpad -` / `Numpad +` | `E` / `R` (or `/` and `*`) | Wrist roll counter-clockwise / clockwise |
| **Gripper Toggle** | `Numpad 0` | `Spacebar` or `G` | Toggle jaws between Open and Closed |
| **Reset Environment** | `Numpad .` | `Q` | Reset robot arm and cube to initial state |

### 3D MuJoCo Mouse Navigation
- **Left-Click + Drag:** Rotate 3D camera around the scene.
- **Right-Click + Drag:** Pan and translate the camera.
- **Scroll Wheel:** Zoom in and out.
- **Ctrl + C in terminal:** Exit the simulation cleanly.

---

## 🧠 Module 2: Live Interactive Robosuite + VLM Planner Session

Run a live Robosuite session with the full pipeline (Colab VLM → Laya → arm):

```bash
python src/so101_interactive_planner.py --backend colab --colab_url <URL> --perception vlm --auto
```

Each run saves its terminal output (`session.txt`) and every dual-camera snapshot into its own folder, `data/runs/<YYYYMMDD_HHMMSS>/`.

*(Available backends: `--backend colab` (default), `--backend gemini`, or `--backend none` for manual physics testing.)*

### CLI Options & Features
- `--backend`: VLM perception provider (`colab`, `gemini`, `none`)
- `--decision_backend`: System 1 decision model (`laya`, or `none` to use the rule fallback only)
- `--perception`: Visual grounding mode (`hsv`, `vlm`, `hybrid`)
- `--env`: Tabletop layout (`single` for 1 cube, `multi` for 5 objects)
- `--auto`: Closed-loop autonomous execution of winner primitives
- `--run_name`: Label appended to the run folder name (e.g. `--run_name pen_trial3` → `data/runs/20261124_193944_pen_trial3/`)
- `--no_log`: Skip `session.txt` (snapshots are still saved to the run folder)
- `--seed`: Scene placement seed (`--env multi`). The k-th reset in a session gives the same layout in every run, so models can be compared on paired scenes
- `--max_cycles`: End an episode as `timeout` after this many perception/decision cycles (0 = no limit)
- `--tags`, `--notes`: Labels and a free-text note stored with the run's results, for filtering and grouping
- `--instruction`: Task instruction; repeat the flag to cycle through several instructions across episodes
- `--episodes`: Run this many episodes unattended (needs `--auto`), resetting to the next seeded layout after each success, timeout, rejected plan or step that runs three times in a row without progress, then exit
- `--no_keyboard`: Do not listen to the keyboard. The listener hears keys typed in every window, so use this for unattended runs
- `--perturb`, `--perturb_max`, `--perturb_faults`: Probe decisions for the eval set, see below

### Tracking Results Across Models
Every session also writes a structured log to `results/runs/<run>/` (same folder name as `data/runs/<run>/`). Unlike `data/`, this folder is meant to be committed:
- `run.json`: VLM model (as reported by the Colab server's `/health`), decision model, CLI args, git commit and dirty flag, scene seed, the full `CONFIG`, GPU.
- `events.jsonl`: one line per `episode_start`, `grounding` (perceived vs. true object poses), `plan`, `decision` (perception, Laya probabilities and latency, who decided: Laya, rule fallback, or guard override), `execution`, `error`, `episode_end`.

An episode starts with the first plan for an instruction and ends as `success` (DONE step), `timeout`, `reset`, `abandoned` (new target or instruction) or `interrupted` (session closed). `episode_end` also stores the final simulator state. Simulator ground truth is logged for scoring only and is never passed to the pipeline.

The summary only counts a success that the simulator confirms (`src/evaluation/task_check.py`): for a pick, the object is in the gripper at least 25 mm up; for a place, it is released, still upright, and on the requested side of the reference. A reported success that fails this check shows up in the "False success" column, and `--per-episode` prints the check for every episode.

Unattended runs (`--episodes`) freeze the physics while a VLM query is pending, so the decision applies to the state the VLM saw and VLM latency does not change the outcome.

To compare runs, e.g. the same 16 seeded scenes per model:
```bash
python src/so101_interactive_planner.py --backend colab --colab_url <url> --auto --seed 0 --max_cycles 25 --tags vlm-compare
python src/evaluation/summarize.py --tag vlm-compare                          # group by VLM x decision model
python src/evaluation/summarize.py --group-by vlm,decision,perception
python src/evaluation/summarize.py --tag bench --per-episode                 # reported outcome vs. sim check per episode
```
This prints a Markdown table and writes `results/summary.csv` (all metrics) and `results/summary.tex` (booktabs table for the report, needs `\usepackage{booktabs}`). Success rates include 95% Wilson intervals because trial counts are small.

### Labelled Decision Eval Set
Every logged decision can be labelled from simulator truth, so Laya can be scored without hand-labelling:
```bash
python src/evaluation/label_decisions.py --tag eval-live   # writes results/eval/decisions.jsonl
python -m pytest src/evaluation/test_oracle.py             # labeller regression tests
```
The labeller rebuilds the plan from the true object positions and works out which step actually matches the scene from jaw contacts, the servo angle and object heights. It then maps that step onto the options Laya was shown: redo the previous step, the current step, the next step, RECOVER or REPLAN. Each row uses Laya's `{state, questions, expected, tags}` format with the exact state record from the run, so the same file scores zero-shot Laya, a fine-tuned checkpoint and the rule fallback. States close to a threshold are tagged `ambiguous`. The script also prints the class balance and how often the VLM's perception fields matched the truth.

Nominal runs mostly produce "continue with the current step" decisions, so `--perturb` adds probe decisions for the rarer cases. Before a decision, with the given chance, the planner saves the whole simulator state, injects one fault, logs one perception and decision cycle on the faulted scene, and restores the saved state exactly. The probed decision is never executed, so episodes, success rates and same-seed comparisons are unaffected. The faults are a step done but not recorded, jaws reopened after GRASP, arm raised after DESCEND, jaws closed empty, object dropped in transport, object moved 6 to 10 cm, and the reference knocked off the table, which aim for the next step, redo, RECOVER and REPLAN. The label still comes from simulator truth, not from the fault. A full collection run looks like this, on seeds that are never used for training data:
```bash
python src/so101_interactive_planner.py --backend colab --colab_url <url> --perception vlm --auto \
    --episodes 30 --max_cycles 25 --seed 200 --no_keyboard --perturb 0.3 --perturb_max 3 --tags eval-live \
    --instruction "Put the red cube to the right of the blue cube" --instruction "Pick up the soda can"
python src/evaluation/label_decisions.py --tag eval-live
```

### Collecting Laya Training Data
Training rows come from the same pipeline and labeller as the eval set, on separate seeds, with a new random task each episode and much denser probes. The simulator runs headless on the laptop, so there is no window to steal focus and no keyboard listener, and only the VLM runs on Colab:
```bash
python colab/launch_vlm.py --gpu A100          # or G4 / L4 when A100s are unavailable
python src/so101_interactive_planner.py --backend colab --colab_url <url> --perception vlm --decision_backend none \
    --headless --auto --episodes 500 --random_instructions --seed 1000 --max_cycles 25 \
    --perturb 1.0 --perturb_max 12 --perturb_per_step 2 --snapshots jpg --tags train
python src/evaluation/label_decisions.py --tag train --exclude-ambiguous \
    --disjoint-from results/eval/decisions.jsonl --out results/train/decisions.jsonl
python colab/launch_vlm.py --stop
```
- `--decision_backend none`: Laya is not needed to collect its own training data. The rule fallback and the guard drive the arm, and the labels come from simulator truth.
- `--random_instructions`: a pick or pick-and-place task over all objects and relations, the same sequence for the same seed.
- `--perturb 1.0 --perturb_per_step 2`: up to two probes at every step, each with a different fault, so the rare decisions are well represented.
- `--snapshots jpg` keeps a 500-episode run to a few hundred MB instead of several GB.
- Failed VLM queries are retried with a growing pause, up to `--max_errors` in a row, so a short tunnel drop does not end the run. Each event is written to disk as it happens, so stopping the run at any point keeps everything collected so far.
- Use seeds of 1000 and up for training and lower seeds for evaluation, and pass `--disjoint-from` so no layout appears in both.
- On an L4, an episode with these settings takes 2.6 to 3.8 minutes and gives about 15 labelled rows, about half of them probes. Each decision takes about 11 s, nearly all of it VLM perception, so 500 episodes take about 25 to 30 hours.
- Keep the laptop awake while plugged in. A second collector with another `--seed` and `--run_name` uses the GPU better, since each collector spends part of every cycle simulating.

### Key Capabilities
- **Continuous 20 FPS Physics:** The simulation runs uninterrupted in an infinite horizon session (`horizon=10_000_000`).
- **Non-Blocking Asynchronous VLM Worker:** When querying the model, inference runs in a background thread (`ThreadPoolExecutor`). The 3D viewer maintains a responsive 20 FPS frame rate without freezing or stuttering.
- **Plan-Driven Execution:**
  - Press **`Numpad 5`** (or **`P`**): With no plan yet, locates all objects, captures both views and asks the VLM for a skill plan. With a plan, runs one perception → Laya → guard cycle and proposes the next step (executed automatically with `--auto`, or with **`X`** / Enter). Snapshots are saved to the run folder as `NNN_plan_dual.png` / `NNN_decision_dual.png`, numbered by query.
  - Press **`T`**: Type a new task instruction (e.g. *"Put the green cube to the left of the red cube"*); the current plan is discarded and the VLM replans.
  - Keys **`1`–`5`** set a default pick-and-lift instruction for that object; reset (**`Q`** / Numpad .) also clears the plan and all cached object positions.

---

## 📊 Module 3: Benchmark Suite & Multi-Camera Evaluation

We established a standardized benchmark dataset capturing 6 distinct manipulation stages of the SO-101 pick-and-lift task:
1. `scene_0_initial` $\rightarrow$ Target Intent: `APPROACH_PRE_GRASP`
2. `scene_1_approach` $\rightarrow$ Target Intent: `DESCEND_TO_OBJECT`
3. `scene_2_descend` $\rightarrow$ Target Intent: `GRASP_OBJECT`
4. `scene_3_grasp` $\rightarrow$ Target Intent: `LIFT_OBJECT`
5. `scene_4_lifted` $\rightarrow$ Target Intent: `HOLD_STABLE`
6. `scene_5_failure_miss` $\rightarrow$ Target Intent: `RECOVERY_REOPEN`

### Orthogonal Dual-Camera Perception
- **Camera 1 (`sideview`):** Captures vertical elevation $Z$ relative to the table surface ($Z \approx 0.80\text{m}$) and lifting altitude.
- **Camera 2 (`birdview`):** Captures planar $X-Y$ horizontal alignment, ensuring the open jaws properly straddle the red cube before descent.

### Run Quantitative Evaluation
Evaluate the VLM on all benchmark scenes:

```bash
cd src/planning
python evaluate_vlm_planner.py --backend local_qwen --views dual
```

### Benchmark Results
- **Overall Sub-Goal Accuracy:** **83.3% (5 / 6 exact matches)**
- **Reasoning Fidelity:** 100% compliant with structured Chain-of-Thought (CoT) JSON schema.
- **Failure Recovery Detection:** Accurately recognizes empty grasp failures (`RECOVERY_REOPEN`) when the cube remains on the table.

---

## 🗓️ Project Roadmap & Milestones

- [x] **Milestone 1:** Robosuite integration of the SO-101 6-DOF arm; conflict-free Numpad teleoperation.
- [x] **Milestone 2:** High-level semantic planning with local 4-bit `Qwen3-VL-8B-Instruct`; multi-camera perception pipeline; benchmark suite achieving 83.3% accuracy.
- [ ] **Milestone 3:** Low-level discriminative decision model (Laya) integration; sub-goal to action primitive mapping; end-to-end autonomous closed-loop evaluation.

---

## Object Assets

The pen uses the YCB Object and Model Set scan of the large marker, `040_large_marker`, licensed under CC BY 4.0 by the YCB Benchmarks project. I recentered and lightly smoothed the mesh and kept its original texture. Its collision shape is a hexagonal prism instead of the round scan, so it does not roll out of the jaws. The soda can uses the can mesh and label from robosuite's PickPlace task, under robosuite's MIT license. I scaled it down to 34 mm by 76 mm so it fits the SO-101 jaws.

---

## 👥 Contributors
- **Yashwardhan Panchal** (`panch068@umn.edu`)
- **Shubham Panchal** (`panch062@umn.edu`)
