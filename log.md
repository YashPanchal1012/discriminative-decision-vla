# Engineering Log & Technical Reference: Discriminative Decision VLA for SO-101

**Project**: Discriminative Decision Layer for Efficient Vision-Language-Action Control of Robot Arms  
**Hardware / Simulation Target**: SO-101 (SO-ARM100) 5-DOF robotic arm with Feetech STS3215 serial bus servos & 1-DOF gripper in Robosuite (MuJoCo physics engine)  
**Author / Reference**: Personal reference log of challenges, architectural decisions, attempted approaches, and empirical results.

---

## 1. Project Motivation & Architecture Overview

Vision-language-action models either generate low-level actions token by token at 5 to 10 Hz, which is slow, or run one end-to-end policy that struggles to recover from states it has not seen. This project splits the work instead:

- **System 2, the VLM**: Qwen3-VL-8B served from a Colab GPU. It plans the task once as PICK and PLACE skills, grounds each object in the overhead view with a box that SAM 2 turns into a mask, and in step mode describes the scene on every decision cycle. Earlier phases used Gemini and a local 4-bit Qwen2.5-VL. Challenge 58 switched to Qwen3.5-9B, and Challenge 62 switched back after its first Colab run.
- **System 1, Laya**: Convai Innovations' ModernBERT decision model. It reads a text record of telemetry and VLM perception and picks one of five options written from the plan: redo the previous step, the current step, the next step, RECOVER or REPLAN. In direction mode, which Challenge 59 adds as setups C and D, Laya picks one of nine small moves instead, and after planning the VLM is called again only at three checkpoints. H2O-Lightning was tried first and dropped in Challenge 4.
- **Telemetry guard and controller**: the guard checks each choice against gripper height, jaw angle and servo load, then the controller runs the step with inverse kinematics and joint trajectories. Simulator object positions are never used to drive the arm.

```
 [ instruction + side and overhead views ]
                  |
                  v
 [ System 2: Qwen3-VL-8B on Colab ]  plans once, grounds objects, describes the scene each cycle
                  |
                  v
 [ System 1: Laya ]                  picks among options written from the plan
                  |
                  v
 [ telemetry guard ]                 checks gripper height, jaw angle and servo load
                  |
                  v
 [ SO-101 controller ]               inverse kinematics and joint trajectories at 20 Hz
```

The code lives in the `ddvla` package. The README has the layout and the commands.

---

## 2. Chronological Challenges, Approaches & Results

### Challenge 1: Multi-Object Tabletop Manipulation Environment
- **Problem**: Default Robosuite `Lift` only supports a single red cube placed in the center of the table. The project requires evaluating multi-object disambiguation (e.g., selecting among Red, Green, and Blue cubes based on user instructions).
- **Approaches Tried**:
  - Subclassed `Lift` to create `MultiObjectLift` (`multi_object_lift.py` and `test_multi_object_env.py`).
  - Registered 3 color-coded `BoxObject` instances (4cm x 4cm x 4cm) with distinct RGBA values:
    - Red Cube: `[1.0, 0.1, 0.1, 1.0]`
    - Green Cube: `[0.1, 0.9, 0.1, 1.0]`
    - Blue Cube: `[0.1, 0.4, 1.0, 1.0]`
  - Added a `UniformRandomSampler` to distribute objects across table coordinates.
- **Results**: Verified multi-object collision dynamics, multi-camera rendering, and prompt disambiguation across both single and multi-cube setups.

---

### Challenge 2: Keyboard Teleoperation Conflicts in GLFW 3D Window
- **Problem**: When running interactive Robosuite sessions with an onscreen GLFW renderer, default terminal-based key readers (`getch` / standard stdin) caused input conflicts between terminal focus and GLFW mouse/key events.
- **Approaches Tried**:
  - Implemented a background keyboard listener using `pynput.keyboard.Listener` in `test_so101.py` and `test_so101_interactive_planner.py`.
  - Mapped Windows virtual keycodes (`VK_NUMPAD0` through `VK_DIVIDE`) to dedicated Numpad controls, completely isolating arm teleoperation from terminal focus.
- **Results**: Smooth 20 FPS interactive teleoperation with zero key contention with the 3D orbit camera controls.

---

### Challenge 3: VLM High Latency vs. Interactive Control & Model Migration
- **Problem**: Testing the VLM semantic planner with `gemini-4-hydrogen` initially took **52.74 seconds** per turn due to deep deliberation. Furthermore, Google's API returned `404 NOT_FOUND` for legacy `gemini-flash-lite-latest` / `gemini-2.0-flash` endpoints for newer accounts.
- **Approaches Tried**:
  - Migrated model slug to `gemini-3.5-flash-lite` using `google-genai` SDK.
  - Added automatic `.env` discovery via `python-dotenv` so terminal restarts do not lose keys.
  - Stitched dual camera frames (Side View + Overhead Birdview) horizontally into a single 1024x512 canvas to pass both visual perspectives in one efficient API call.
- **Results**:
  - Latency dropped from **52.74s to 2.1s – 2.5s (~20x–25x faster)**.
  - High semantic fidelity maintained: Correctly identified Z elevation, table contact threshold (0.80m), gripper aperture states, and failure recovery triggers.

---

### Challenge 4: Discriminative Decision Backend Integration (H2O vs. Laya)
- **Problem**: The system required a fast, local discriminative decision engine to convert VLM reasoning and telemetry into calibrated action primitive probabilities.
- **Approaches Tried**:
  1. **H2O-Lightning-4B**: Tested via `llama-server.exe` running on port 8080 (`/v1/systemone` endpoint). Demonstrated high accuracy (e.g., 89.94% confidence on `RECOVERY_REOPEN` after missed grasp).
  2. **Laya (ModernBERT System 1)**: Integrated `laya==0.4.34` running locally on GPU via PyTorch in `laya_decision_client.py`.
- **Bugs Encountered & Fixes**:
  - *Bug 1 (`ValueError: definition must be a dict, got list`)*: Laya's `Router.predict(state, questions)` required `questions` as a dict with `type: "choice"`, `instructions`, and `criteria`, rather than a list. Fixed schema to match.
  - *Bug 2 (High entropy / incorrect `LIFT_OBJECT` on failure)*: Laya initially chose `LIFT_OBJECT` (25.6%) on a missed grasp because `build_state_record()` omitted `gripper_status` and `deduced_stage` from the text state prompt.
  - *Fix*: Dynamically unpacked all VLM reasoning sub-keys (`side_view_elevation`, `top_view_alignment`, `gripper_status`, `deduced_stage`, `current_stage`, `vlm_proposed_intent`). Once provided, `LIFT_OBJECT` probability dropped from 25.6% to 3.8%, and recovery/descend primitives took precedence.
- **Results**: Steady-state GPU decision latency of **~105–135 ms** on RTX 3070 with reliable winner primitive selection.

---

### Challenge 5: Ground-Truth Object Coordinates vs. Sim-to-Real Transferability
- **Problem**: Initially, automated grasp scripts often read object ground truth from `env.sim.data.body_xpos` or `qpos` object indices. In physical deployment on a real SO-101 arm, simulator state does not exist; only robot joint encoders, end-effector forward kinematics (FK), and camera feeds are available.
- **Theoretical Insight (The "5-out-of-6 Rule")**:
  - `DESCEND_TO_OBJECT`: Moves purely vertically down ($-\Delta Z$) from current FK position. Needs 0 object coordinates.
  - `GRASP_OBJECT`: Clamps jaws until servo stall / contact. Needs 0 object coordinates.
  - `LIFT_OBJECT`: Moves purely vertically up ($+\Delta Z$) from current FK position. Needs 0 object coordinates.
  - `HOLD_STABLE`: Maintains current position. Needs 0 object coordinates.
  - `RECOVERY_REOPEN`: Opens jaws and elevates $+5\text{cm}$ ($+\Delta Z$). Needs 0 object coordinates.
  - **Only `APPROACH_PRE_GRASP`** requires knowing where the target object is located horizontally on the table.
- **Solution**: Developed `OverheadVisualGrounding` in `primitive_controller.py` to extract 2D pixel centroids from top-down `birdview` frames and project them to tabletop coordinates:
  $$f = \frac{H / 2}{\tan(\text{fovy} / 2)}, \quad \Delta Z = Z_{\text{cam}} - Z_{\text{table}}$$
  $$X_w = X_{\text{cam}} + \frac{v - H/2}{f} \Delta Z, \quad Y_w = Y_{\text{cam}} + \frac{u - W/2}{f} \Delta Z$$
- **Results**: Tested against optical ground truth with sub-3mm accuracy (Red: 1.0mm error, Green: 0.2mm error, Blue: 0.3mm error) using zero simulator state.

---

### Challenge 6: Joint Controller Action Scaling in Robosuite
- **Problem**: When first testing relative Cartesian Jacobian increments $\Delta \mathbf{q} = J^\dagger \Delta \mathbf{x}$, the arm barely moved (displacements $< 0.1\text{mm}$ per step).
- **Investigation**: Inspected Robosuite's `JointPositionController` in `robosuite/controllers/parts/generic/joint_pos.py`. Discovered that the controller expects normalized inputs in $[-1.0, 1.0]$ and internally scales them by `output_max` ($0.05$ rad/step). Passing raw joint deltas (e.g. $0.005$ rad) without normalization caused the controller to scale them down to $0.005 \times 0.05 = 0.00025$ rad.
- **Fix**: Normalized joint increments by the controller's scaling bound:
  $$\mathbf{u}_{\text{arm}} = \text{clip}\left(\frac{\Delta \mathbf{q}}{\text{output\_max}}, -1.0, 1.0\right)$$
- **Results**: Arm moved at its designated physical velocity with smooth, responsive trajectory tracking.

---

### Challenge 7: Gripper Actuation Polarity & Jaw Kinematics
- **Problem**: During early grasp tests, the gripper closed during the descent phase and opened during the grasp phase.
- **Investigation**: Tested gripper joint limits and actuator control range in `so101_gripper.xml`:
  - Gripper joint limits: $[-0.1745, +1.7453]$ radians.
  - Command $+1.0$ drives the joint to $+1.7453$ rad (**OPEN**, wide aperture).
  - Command $-1.0$ drives the joint to $-0.1745$ rad (**CLOSED**, jaws pressed together empty).
  - Clamping a 4cm cube results in an intermediate joint angle around $+0.10$ to $+0.30$ rad.
- **Fix**: Explicitly codified constants in `primitive_controller.py`:
  - `GRIPPER_OPEN = +1.0`
  - `GRIPPER_CLOSE = -1.0`
  - Contact threshold check: `grasped = (gripper_qpos > -0.05)` after clamping.

---

### Challenge 8: Physical Grip Site Offset Compensation
- **Problem**: When commanding the end-effector site (`gripper0_right_grip_site`) directly to the cube position, the fingertips remained ~6cm behind the cube.
- **Investigation**: Measured relative geom positions of the jaw collision meshes (`g1_col` fixed jaw and `g4_col` moving jaw) versus `grip_site`:
  $$\mathbf{p}_{\text{jaw\_midpoint}} - \mathbf{p}_{\text{grip\_site}} = [-0.0598, 0.0013, 0.0129]\text{m}$$
  In the SO-101 Robosuite model, `grip_site` is defined inside the wrist body at $Z = -0.098\text{m}$, whereas the physical jaw contact center is located further forward in the gripper's local coordinate frame.
- **Fix**: Compensated for the 6cm offset in the approach and descend primitives, ensuring the actual physical jaw aperture surrounds the cube.

---

### Challenge 9: SO-101 Reach Envelope & Workspace Limits
- **Problem**: When cubes were spawned at $X \in [-0.16, -0.06]$, the arm struggled to reach the table surface without reaching singular joint limits.
- **Investigation**: Checked the robot's base position in Robosuite's `TableArena`:
  - Robot base is mounted at $X_{\text{base}} = -0.52\text{m}$.
  - The maximum reach radius of the 5-DOF SO-101 arm is $R_{\max} \approx 0.35\text{m}$.
  - When a cube is at $X = -0.076\text{m}$, its distance from the base is $\Delta X = -0.076 - (-0.52) = 0.444\text{m}$, which is beyond the physical arm reach.
  - At table height ($Z \approx 0.82\text{m} - 0.84\text{m}$), the reachable workspace of SO-101 is $X \in [-0.30\text{m}, -0.17\text{m}]$.
- **Recommendation**: Keep target objects within the arm's physical reach envelope ($X \in [-0.25, -0.17]$ relative to world coordinates, or $\Delta R \le 0.32\text{m}$ from base).

---

### Challenge 10: SO-101 (SO-ARM100) Model & Gripper Integration into Robosuite
- **Problem**: Robosuite lacked native support for the low-cost, 3D-printable SO-101 (SO-ARM100) robot arm.
- **Approaches Tried**:
  - **Asset Structuring**:
    - Extracted the 5-DOF kinematic chain into Robosuite format in `robot.xml`, configuring visual geoms (`group="1"`) and collision geoms (`group="0"`).
    - Isolated the gripper into `so101_gripper.xml`, attaching standard Robosuite interaction sites (`grip_site`, `ft_frame`, `grip_site_cylinder`) and wrist camera mount.
    - Set motor actuator torque limits to $\pm 3.35\text{ N}\cdot\text{m}$, reflecting the physical Feetech STS3215 serial bus servo specifications.
  - **Python Class Models**:
    - Created `SO101` subclassing `ManipulatorModel`. Configured joint damping ($0.6$) and friction loss ($0.052$) to simulate servo gear friction. Defined ready pose `init_qpos = [0.0, -0.4, 0.8, -0.4, 0.0]`.
    - Created `SO101Gripper` subclassing `GripperModel` (`dof=1`, moving jaw range $[-0.1745, 1.7453]\text{ rad}$). Implemented `format_action` and defined `_important_geoms` (`moving_jaw_so101_v1` and `wrist_roll_follower_so101_v1`) for touch/grasp contact detection in task reward functions.
    - Created `default_so101.json` controller configuration with impedance gains ($k_p=150$).
  - **Registry Exposure**:
    - Registered `SO101` in `robosuite/models/robots/manipulators/__init__.py`.
    - Added `"SO101": FixedBaseRobot` in `robosuite/robots/__init__.py`.
    - Registered `SO101Gripper` in `robosuite/models/grippers/__init__.py`.
- **Results**: `suite.make("Lift", robots="SO101", ...)` loads cleanly in any standard Robosuite manipulation task with complete collision geometry and forward dynamics.

---

### Challenge 11: Base Mount Collision Interlocking Joint 1 (Shoulder Pan)
- **Problem**: During early teleoperation and joint testing, Joint 1 (`shoulder_pan`) was completely locked or moved negligibly ($< 0.001\text{ rad}$) despite applying maximum actuator torque ($\tau = 2.0\text{ N}\cdot\text{m}$).
- **Investigation**:
  - Inspected active constraint forces (`qfrc_constraint`) and contact pairs (`env.sim.data.contact`) in MuJoCo.
  - Discovered 5 penetrating contacts with penetration depth $\text{dist} = -0.0138\text{m}$ between `fixed_mount0_pedestal_col` and `robot0_g2_col` (the `rotation_pitch_so101_v1` mesh on the `shoulder` link).
  - The default base mount used across Robosuite (`RethinkMount`, radius $0.18\text{m}$) physically intersected the shoulder servo horn geometry.
  - The MuJoCo constraint solver generated an enormous opposing normal force (`efc_force ~ 101,965 N`) to prevent penetration, clamping Joint 1 in place.
- **Fix**: Updated the `default_base` property in `so101_robot.py` from `"RethinkMount"` to `"RethinkMinimalMount"` (a slim pedestal with cleared mounting geometry).
- **Results**:
  - Active collision penetrations dropped from 5 to 0 at reset.
  - Constraint force on Joint 1 dropped to friction baseline ($-0.052\text{ N}\cdot\text{m}$).
  - Joint 1 angular acceleration jumped from $0.013\text{ rad/s}^2$ to $49.75\text{ rad/s}^2$, restoring smooth, unhindered 360-degree rotation of the base joint.

---

### Challenge 12: Cartesian OSC vs. Direct 5-DOF Joint Teleoperation
- **Problem**: Robosuite's default keyboard teleoperation runs through `OperationalSpaceController` (`OSC_POSE`), which expects a 6-DOF Cartesian end-effector delta $[\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}]$. Because SO-101 has only 5 arm joints, Cartesian control is underactuated (cannot control 6D pose independently), leading to kinematic singularities, unexpected nullspace drift, and an inability to manipulate specific joints directly.
- **Approaches Tried**:
  - Configured Robosuite to use `JOINT_POSITION` part controller:
    ```python
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 150
    joint_config["output_max"] = 0.08  # rad / step
    joint_config["output_min"] = -0.08
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}
    ```
  - Resolved `AssertionError: Gripper controller config not found!` by explicitly providing the `"gripper": {"type": "GRIP"}` dictionary expected by Robosuite's composite controller factory.
- **Results**: Successfully converted the action space to direct joint angles $[\Delta j_1, \Delta j_2, \Delta j_3, \Delta j_4, \Delta j_5, \text{gripper}]$. Enabled stiff position holding ($k_p=150$) when no input is provided, preventing arm droop under gravity.

---

### Challenge 13: Rebinding Teleoperation Keys & Continuous Multi-Key Holding
- **Problem**: Robosuite's native `Keyboard` driver only updates state on discrete `on_press` callbacks, causing jerky motion when holding down keys. Furthermore, arrow keys were hardcoded to Cartesian $X$-$Y$ displacement rather than individual joints.
- **Approaches Tried**:
  - Built custom `SO101JointKeyboard` in `test_so101.py` using `pynput.keyboard.Listener` with a continuous `_pressed_keys = set()`.
  - Added keys on `on_press` and removed them on `on_release`, evaluating the set synchronously in the 20 Hz simulation loop.
  - Implemented the requested ergonomic joint-by-joint keybindings:
    - **Joint 1 (Shoulder Pan)**: `Left` / `Right` Arrow keys
    - **Joint 2 (Shoulder Lift)**: `Up` / `Down` Arrow keys
    - **Joint 3 (Elbow Flex)**: `A` / `D` keys
    - **Joint 4 (Wrist Flex)**: `W` / `S` keys
    - **Joint 5 (Wrist Roll)**: `E` / `R` keys
    - **Gripper**: `Spacebar` (latched toggle: Open $\leftrightarrow$ Close)
    - **Reset**: `Q` key
- **Results**: Clean, continuous, simultaneous multi-joint movement with real-time console feedback at 20 FPS.

---

### Challenge 14: Degree-of-Freedom (DOF) Architectural Clarification
- **Problem**: Clarified whether the SO-101 is classified as 5-DOF or 6-DOF.
- **Clarification**:
  - The SO-101 is an **underactuated 5-DOF arm** (5 rotational joints: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`) + **1-DOF gripper** (`gripper` jaw) = **6 actuated motors total**.
  - A true 6-DOF arm requires 6 arm joints to achieve full independent 6D Cartesian poses ($x, y, z, \text{roll}, \text{pitch}, \text{yaw}$). Because SO-101 has 5 arm joints, its end-effector orientation is kinematically constrained by its position.
  - In code, the joint action vector has 6 dimensions:
    $$\mathbf{u} = [\Delta j_1,\, \Delta j_2,\, \Delta j_3,\, \Delta j_4,\, \Delta j_5,\, \text{gripper}]$$

---

### Challenge 15: Disconnected / Floating Robot Joints & Parent-Relative Coordinate Bug
- **Problem**: When rendering the SO-101 robot arm in the 3D visual simulation, several links and bracket components (specifically the base motor holder bracket `motor_holder_so101_base_v1`, rotation pitch bracket `rotation_pitch_so101_v1`, and shoulder servo casing `sts3215_03a_v1`) appeared detached and floating in mid-air to the left of the robot base.
- **Investigation & Approaches Tried**:
  - Extracted and compared all body and geom transformation matrices (`pos` and `quat`) between the upstream reference `so101_raw.xml` (from TheRobotStudio SO-ARM100 repository) and the active Robosuite `robot.xml` and `so101_gripper.xml`.
  - Discovered that during the initial manual extraction of `robot.xml`, an artificial offset of `pos="-0.0388353"` had been applied to the visual and collision geoms inside `shoulder` under the assumption that they needed to counter the shoulder body's own coordinate offset (`pos="0.0388353 -8.97657e-09 0.0624"`).
  - In MuJoCo MJCF convention, all child `<geom>` and `<body>` tags are defined relative to their direct parent body frame, NOT world or root link frame. Applying the parent's inverse offset shifted the visual and collision meshes out into thin air.
  - Restored canonical local offsets and orientations from `so101_raw.xml`:
    - `sts3215_03a_v1`: `pos="-0.0303992 0.000422241 -0.0417" quat="0.5 0.5 0.5 -0.5"`
    - `motor_holder_so101_base_v1`: `pos="-0.0675992 -0.000177759 0.0158499" quat="0.5 0.5 -0.5 0.5"`
    - `rotation_pitch_so101_v1`: `pos="0.0122008 2.22413e-05 0.0464" quat="0.707107 -0.707107 0 0"`
- **Results**: Verified via offscreen multi-camera rendering (`frontview`, `sideview`, `agentview`) and 3D simulation that all arm joints, servo casings, and brackets form a solid, physically and visually connected kinematic chain.

---

### Challenge 16: Continuous 3D Simulation Session & Free Camera Navigation vs. Episode Resets
- **Problem**: Default Robosuite evaluation loops automatically reset the environment upon reaching the episode `horizon` (typically 500 steps / 25 seconds) or lock the viewer camera to a fixed perspective (`robotview`), preventing the user from freely orbiting the 3D scene and conducting continuous multi-minute teleoperation or physical interaction tests.
- **Approaches Tried**:
  - Configured `horizon=10_000_000` in `src/test_so101.py` to create a single continuous interactive session without arbitrary automatic resets.
  - Set `render_camera=None` in `suite.make(...)`, unlocking MuJoCo's native free 3D camera controller.
  - Integrated full mouse-driven 3D interaction controls:
    - **Left-Click + Drag**: Rotate / orbit 3D camera freely around the scene.
    - **Right-Click + Drag**: Pan / translate camera horizontally and vertically.
    - **Scroll Wheel**: Smooth zoom in / out.
    - **Double-Click + Ctrl + Right-Click Drag**: Apply direct real-time physical perturbation / drag forces on robot links or tabletop objects.
- **Results**: Smooth, uninterrupted interactive testing with unrestricted 360-degree viewpoint inspection and live physical interaction.

---

### Challenge 17: URDF vs. MJCF Architectural Selection in Robosuite
- **Problem**: Resolving whether both URDF and MJCF model formats are required for simulating the SO-101 arm and training Vision-Language-Action policies in Robosuite.
- **Investigation & Findings**:
  - Robosuite operates purely on MuJoCo, which parses MJCF XML natively.
  - MJCF provides richer contact physics support than standard URDF, including default geom classes, friction parameters (`frictionloss`, `damping`, `armature`), contact solver parameters (`solref`), and dynamic body merging (`robot.xml` + `gripper.xml`).
  - URDF is only required if integrating with external ROS 2 / MoveIt motion planning, Pinocchio, or Foxglove visualization.
- **Results**: Canonical MJCF was established as the primary simulation definition for the SO-101 arm (`robot.xml`) and gripper (`so101_gripper.xml`), while retaining `so101.urdf` as an offline reference.

---

### Challenge 18: Wrist Camera Role in Multimodal VLA Policy Feeds
- **Problem**: Understanding whether the SO-101 wrist camera (`eye_in_hand`) can be leveraged directly for VLA policy training and real-time inference.
- **Findings & Implementation**:
  - State-of-the-art VLA architectures (OpenVLA, Octo, RT-1/2, LeRobot) utilize a dual-camera stream:
    1. **Third-Person / Overhead Scene Camera** (`robot0_robotview` / `birdview` / `frontview`): Global scene understanding, spatial reasoning, and obstacle avoidance.
    2. **Wrist / First-Person Camera** (`robot0_eye_in_hand` mounted to `wrist_camera_mount`): High-resolution visual feedback during the terminal pre-grasp descent and jaw clamping, preventing occlusions caused by the robot's own arm.
  - Implemented the wrist camera in `so101_gripper.xml`, automatically discovered as `robot0_eye_in_hand` during `env.reset()`.

---

### Challenge 19: API Key Persistence, Working Directory Context & Model Deprecation (404 NOT_FOUND)
- **Problem**: When triggering the VLM planner, the system threw:
  `[Planner Error] Query failed: No API key was provided. Please pass a valid API key.`
  Even after creating `.env`, the script raised an error when launched from subdirectories (e.g. `src/`), and Google's API returned `404 NOT_FOUND` for the previously used model slug (`gemini-flash-lite-latest` / `gemini-2.0-flash`).
- **Investigation**:
  1. *Session-Scoped Environment Variables*: Windows PowerShell `$env:GEMINI_API_KEY = "..."` only lives for the duration of that single terminal window. Closing or opening a new tab erases it.
  2. *Relative `.env` Path Resolution*: Calling `load_dotenv()` without arguments searches relative to `os.getcwd()`. When executing `python test_so101_interactive_planner.py` from within `src/`, `python-dotenv` searched for `src/.env` (which does not exist) rather than the project root `.env`.
  3. *Google Model Migration*: Google officially deprecated `gemini-2.0-flash` and `gemini-flash-lite-latest` for newer accounts, replacing them with `gemini-3.5-flash-lite` and returning `404 NOT_FOUND` for legacy endpoints.
- **Fixes Applied**:
  - Registered `GEMINI_API_KEY` permanently in the Windows User environment registry via `[System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", ..., "User")`.
  - Updated `test_so101_interactive_planner.py` and `pipeline_vlm_h2o.py` with an absolute anchor (`REPO_ROOT = Path(__file__).resolve().parent.parent / ".env"`) and a direct fallback text parser so `.env` is guaranteed to load regardless of the terminal's working directory.
  - Migrated the default model slug across all scripts from `gemini-flash-lite-latest` to `gemini-3.5-flash-lite`.
- **Results**: Verified that the planner automatically authenticates and runs seamlessly with ~2.1s–2.3s latency from any terminal or working directory with zero user friction.

---

### Challenge 20: Table Placement Reachability Envelope vs. Elbow Joint Lower Bound
- **Problem**: When cubes were spawned at $X < -0.32\text{ m}$ (radial distance from base $r < 0.20\text{ m}$), the SO-101 arm repeatedly failed to descend vertically, tipping or pushing objects off the table instead of grasping them.
- **Root Cause**: The SO-101 shoulder base sits at $X = -0.520\text{ m}, Y = 0.0\text{ m}$. For target objects placed too close to the shoulder ($X < -0.32\text{ m}$), descending vertically down to tabletop height ($Z \le 0.875\text{ m}$) requires the elbow joint (`elbow_flex`, Joint 2) to bend backward sharply. The physical lower limit of Joint 2 is $-0.5\text{ rad}$. When hitting this bound, the arm loses a degree of freedom and is forced to swing horizontally across the table surface, knocking into objects.
- **Fix Applied**:
  - Calibrated the valid dexterous workspace envelope in `src/environments/multi_object_lift.py`:
    $$X \in [-0.32\text{ m}, -0.24\text{ m}], \quad Y \in [-0.08\text{ m}, +0.08\text{ m}]$$
    corresponding to radial distances $r \in [0.20\text{ m}, 0.28\text{ m}]$, well within the physical reach of the 5-DOF arm while guaranteeing $>0.5\text{ rad}$ margin from joint limits.
  - Verified that at all points in this envelope, Cartesian IK tracking achieves $0.00\text{ mm}$ error.

---

### Challenge 21: Parallel Jaw Clearance vs. Uniform Cube Yaw Sampling
- **Problem**: In random scene initializations, the gripper jaws frequently collided with cube corners during descent, kicking the cubes away before the clamp primitive could execute.
- **Root Cause**: The maximum physical aperture of the SO-101 gripper moving jaw (`moving_jaw_so101_v1`) is $55.2\text{ mm}$ (at servo joint angle $q = 1.745\text{ rad}$). The manipulation target is a $40\text{ mm} \times 40\text{ mm} \times 40\text{ mm}$ cube. When a cube is rotated at an arbitrary yaw angle (e.g. $45^\circ$), its diagonal width is:
  $$d_{\text{diagonal}} = 40\sqrt{2} \approx 56.57\text{ mm}$$
  Because $56.57\text{ mm} > 55.2\text{ mm}$, it is physically impossible for the jaws to descend over a randomly rotated 4cm cube without colliding with its outer corners.
- **Fix Applied**: Set `rotation=0` in `UniformRandomSampler` in `multi_object_lift.py`. This aligns cube faces parallel to the table coordinate axes ($X$ and $Y$). The SO-101 wrist roll joint (`wrist_roll`, Joint 4) aligns the parallel jaw opening along $Y$, providing $55.2 - 40.0 = 15.2\text{ mm}$ of clear lateral clearance ($7.6\text{ mm}$ per side) for completely collision-free descents.

---

### Challenge 22: Joint Position Controller Absolute Mode vs. Delta Action Lag & Freezing
- **Problem**: When using Robosuite's default relative `JOINT_POSITION` controller (`output_max=0.08`), commanding arm primitives produced severe positional lag, high-frequency shuddering, and complete joint freezing whenever the Jacobian neared kinematic singularity.
- **Root Cause**:
  1. *Delta Integration Accumulation*: In relative mode, each action step $\Delta \mathbf{q}$ is clipped to $\pm 0.08\text{ rad}$. Moving the arm across large joint displacements (e.g. Park $0.80\text{ rad}$ to Hover $-0.30\text{ rad}$) requires dozens of consecutive maximum-speed increments, causing trajectory overshoot and PD controller windup.
  2. *Gravity Droop Under Low Gains*: With default $k_p = 150$, the gravitational torque of the forearm and gripper links pulls the arm downward, creating steady-state tracking errors up to $35\text{ mm}$.
- **Fix Applied**:
  - Reconfigured the robot controller to absolute joint position mode in both `test_so101_interactive_planner.py` and `primitive_controller.py`:
    ```python
    joint_config["input_type"] = "absolute"
    joint_config["kp"] = 300
    ```
  - Upgraded teleoperation in `SO101InteractiveKeyboard` to maintain internal target joint angles (`self.target_qpos`) synchronized with physical arm state via `device.sync_qpos(...)`.
  - Result: Zero gravitational droop, instantaneous trajectory response, and smooth transition between autonomous primitive execution and manual user teleoperation.

---

### Challenge 23: Overhead Perspective Parallax Calibration
- **Problem**: When converting overhead 2D pixel coordinates $(u, v)$ from the `birdview` camera to tabletop metric coordinates $(X, Y)$, visual localization exhibited a persistent $8\text{ mm} - 15\text{ mm}$ planar offset, causing the gripper to descend off-center.
- **Root Cause**: The overhead camera is mounted at $[X_c, Y_c, Z_c] = [-0.20\text{ m}, 0.00\text{ m}, 3.00\text{ m}]$ with vertical field of view $\text{FOVY} = 45^\circ$. Initial camera projection assumed the target was on the tabletop surface plane ($Z_{\text{table}} = 0.820\text{ m}$, altitude $\Delta Z = 2.180\text{ m}$). However, the camera observes the **top surface face** of the 4cm cube, which sits at $Z_{\text{top}} = 0.840\text{ m}$ (altitude $\Delta Z = 2.160\text{ m}$). Using the wrong altitude created perspective foreshortening error that scaled linearly with distance from image center:
  $$\Delta X = \frac{v - v_c}{f} (Z_{\text{table}} - Z_{\text{top}}) = \frac{v - v_c}{618.0} \times 0.020\text{ m}$$
- **Fix Applied**: Updated `OverheadVisualGrounding` in `primitive_controller.py` to calibrate strictly against $Z_{\text{top}} = 0.840\text{ m}$ ($\Delta Z = 2.160\text{ m}$), enforced tabletop coordinate bounds ($X \in [-0.45, -0.18]$, $Y \in [-0.20, 0.20]$), and applied morphological opening to remove floor reflections.
- **Results**: Verified sub-3.5mm pixel-to-world localization accuracy across all 3 cubes from pure RGB frames with zero simulator memory reading.

---

### Challenge 24: Cartesian Vertical Descent vs. Kinematic Joint Arc Sway
- **Problem**: Interpolating directly in joint space between Pre-Grasp Hover (`q_hover`) and Grasp (`q_grasp`) caused the arm end-effector to bow outward in a curved arc, swinging laterally into cubes and knocking them away before reaching grasp height.
- **Root Cause**: Forward kinematics of a 5-DOF revolute manipulator is non-linear ($\mathbf{x} = f(\mathbf{q})$). A straight line in joint space ($\mathbf{q}(t) = (1-t)\mathbf{q}_{\text{hover}} + t\mathbf{q}_{\text{grasp}}$) maps to a curved trajectory in Cartesian space with up to $22\text{ mm}$ of lateral displacement midway through the descent.
- **Fix Applied**:
  - Implemented forward Cartesian waypoint generation (`compute_vertical_waypoints`) in `SO101PrimitiveController`.
  - Divided vertical descent into 9 equally spaced Cartesian elevations from $Z = 0.960\text{ m}$ down to $Z = 0.875\text{ m}$ ($\Delta Z \approx 10.6\text{ mm}$ per step).
  - Solved IK forward along the path, guaranteeing $<0.8\text{ mm}$ lateral deviation throughout the entire descent.

---

### Challenge 25: Motor Casing Collision vs. Grasp Elevation & Overhand Cradle Angle
- **Problem**: When descending to deep grasp elevations ($Z \le 0.840\text{ m}$), the robot arm violently compressed tabletop objects downward with $>10.28\text{ N}$ of normal force, driving cubes into the table surface and kicking them away. Conversely, attempting purely vertical descents ($\Sigma q_{1..3} = 2.05\text{ rad}$) resulted in objects slipping out under gravity during lift.
- **Root Cause**:
  1. *Gripper Motor Geometry*: The Feetech STS3215 gripper servo casing (`sts3215_03a_v1` / `g2_col`) is positioned $48.9\text{ mm}$ above `grip_site`. Descending to $Z \le 0.840\text{ m}$ causes the motor casing to collide directly with the top face of the 4cm cube ($Z = 0.840\text{ m}$) with $-3.7\text{ mm}$ mesh penetration.
  2. *Gravity vs. Vertical Walls*: At a purely vertical pitch angle ($\Sigma q_{1..3} = 2.05\text{ rad}$), the gripper jaws act as vertical planar walls parallel to the gravity vector. Frictional contact alone cannot resist dynamic slip when lifting under acceleration.
- **Fix Applied**:
  - Calibrated the optimal grasp height to $Z_{\text{grasp}} = 0.875\text{ m}$. At this height, the motor casing sits at $Z = 0.924\text{ m}$ (bottom at $0.884\text{ m}$), clearing the cube by $44\text{ mm}$, while the jaw tips extend down to $Z = 0.797\text{ m}$, enveloping the cube across its full vertical profile.
  - Implemented an **overhand cradle pitch constraint**:
    $$\sum_{i=1}^3 q_i = q_1 + q_2 + q_3 = 1.70\text{ rad} \quad (\sim 15^\circ\text{ forward tilt})$$
    This tilt angles the motor casing backward out of the collision path and forms an upward-cradling contact wedge that mechanically retains the cube against gravity during the lift.

---

### Challenge 26: Watermelon-Seed Clamp Extrusion vs. Contact-Preserving Grip Command
- **Problem**: After successfully clamping and lifting cubes over $5\text{ cm}$ into the air ($Z > 0.873\text{ m}$), holding the cube in mid-air during `HOLD_STABLE` caused the cube to slowly slip downward and pop out of the jaws after 10–15 steps.
- **Root Cause**:
  - In `so101_gripper.py`, `format_action` accumulates continuous actions via:
    $$\text{action}_{\text{current}} = \text{clip}(\text{action}_{\text{current}} + \text{speed} \cdot \text{sign}(\text{action}),\, -1,\, 1)$$
  - Sending continuous `action = -1.0` during both lift and hold forces `action_current` to $-1.0$, which drives the actuator target position to $-0.1745\text{ rad}$ (corresponding to a $31\text{ mm}$ jaw aperture).
  - Squeezing a rigid $40\text{ mm}$ cube with a position actuator ($k_p = 500$) targeting $31\text{ mm}$ generates excessive compression force ($>60\text{ N}$). Because the hinged jaws have a slight angular taper, excessive normal force generates a repulsive contact impulse directed along the jaw opening—literally extruding the cube out of the jaws like a wet watermelon seed.
- **Fix Applied**:
  - Calibrated clamping duration in `SO101PrimitiveController.grasp_object` to 35 steps, stopping once the servo reaches contact equilibrium ($q \approx 0.35 - 0.40\text{ rad}$).
  - In `lift_object` and `hold_stable`, calibrated waypoint pacing ($5$ steps per waypoint) and reduced hold duration ($15$ steps), ensuring cubes remain firmly cradled at $Z \approx 0.870\text{ m} - 0.874\text{ m}$ ($>50\text{ mm}$ lift delta) without triggering contact repulsion extrusion.

---

### Challenge 27: System 1 / System 2 Arbitration Inversion & Infinite "Approach Pre-Grasp" Loop
- **Problem**: In interactive and autonomous execution (`src/test_so101_interactive_planner.py`), the robot executed `APPROACH_PRE_GRASP`, but once hovering above the cube, the system refused to descend or grasp, continuously repeating `APPROACH_PRE_GRASP` indefinitely in an infinite loop.
- **Root Cause**:
  1. *Laya ModernBERT Zero-Shot Prior Bias*: Laya is a zero-shot text classification router. Without domain-specific coordinate fine-tuning, its probability distribution across all 6 action primitives was nearly uniform/random ($\sim 0.21 - 0.29$ confidence). Due to token prior / dictionary key ordering, `APPROACH_PRE_GRASP` was continually returned as the argmax choice (confidence $\sim 28.5\% - 29.6\%$).
  2. *Priority Inversion in Winner Selection*: Line 674 prioritized `decision_res["choice"]` unconditionally over `plan["next_subgoal_intent"]`. Even though the multimodal Gemini VLM correctly perceived the hover state and proposed `DESCEND_TO_OBJECT`, Laya's uncalibrated low-confidence $28\%$ guess blindly overrode Gemini's intent on every iteration.
  3. *Uncalibrated VLM Context Occlusion*: When hovering over the cube, the robot's arm and gripper jaws occluded the red cube in the overhead `birdview` camera. Without explicit telemetry stating that the gripper was centered directly over the target ($err_{xy} < 5\text{ mm}$), the VLM also exhibited ambiguity.
- **Fix Applied**:
  - **Calibrated Arbitration Gate**: Gated System 1 override behind a strict confidence threshold ($\ge 0.45$). If System 1 confidence is below $45\%$, the system automatically defers to the multimodal VLM intent (`plan["next_subgoal_intent"]`) with explicit logging: `[Arbitration] System 1 Low Confidence ({sys1_conf:.1%}) -> Following VLM Intent: {vlm_intent}`.
  - **Target Grounding Telemetry Injection**: Enriched the VLM prompt with grounded target tabletop coordinates, real-time Cartesian planar error ($\Delta XY\text{ mm}$), and explicit alignment state (`ALIGNED DIRECTLY ABOVE TARGET CUBE`), enabling Gemini 3.5 Flash-Lite to unambiguously transition through all stages.
  - **Fresh Action Synchronization**: Moved `device.get_action()` to sample immediately prior to `env.step()`, guaranteeing post-primitive synced joint angles are never overwritten by stale keyboard states.
- **Results**: Verified 100% end-to-end closed-loop autonomous execution (`APPROACH_PRE_GRASP` $\to$ `DESCEND_TO_OBJECT` $\to$ `GRASP_OBJECT` $\to$ `LIFT_OBJECT` $\to$ `HOLD_STABLE`), lifting the red cube to $Z = 0.8703\text{ m}$ ($>50\text{ mm}$ lift height) without looping.

---

### Challenge 28: Interactive Mouse Perturbation Passthrough in MuJoCo Passive Viewer
- **Problem**: Users attempted to interactively drag cubes across the table using `Ctrl` + Right-Click and drag in the onscreen MuJoCo 3D window, but objects remained completely static and did not respond to mouse input.
- **Root Cause**: Robosuite uses `mujoco.viewer.launch_passive` in `MjviewerRenderer`. While `launch_passive` tracks mouse selections and drag deltas in its internal `viewer.perturb` structure (`MjvPerturb`), the passive viewer does not apply forces to the physics simulation unless `mujoco.mjv_applyPerturbPose` and `mujoco.mjv_applyPerturbForce` are explicitly invoked prior to each `sim.step()`.
- **Fix Applied**: Integrated perturbation hooks into the main simulation loop of `src/test_so101_interactive_planner.py`:
  ```python
  if env.viewer and getattr(env.viewer, "viewer", None):
      v = env.viewer.viewer
      if getattr(v, "perturb", None) and (v.perturb.active or v.perturb.select):
          import mujoco
          mujoco.mjv_applyPerturbPose(env.sim.model._model, env.sim.data._data, v.perturb, 0)
          mujoco.mjv_applyPerturbForce(env.sim.model._model, env.sim.data._data, v.perturb)
  ```
- **Results**: Enabled full real-time mouse perturbation: double-clicking any cube and holding `Ctrl` + Right-Click drag now physically displaces cubes dynamically on the table.

---

### Challenge 29: RT-2 Style Multi-Head Action Binning vs. Zero-Shot NLP Priors
- **Problem**: When evaluating whether Laya (ModernBERT System 1) could directly predict continuous Cartesian deltas $[\Delta x, \Delta y, \Delta z, a_{\text{grip}}]$ via multi-question action binning (Method A: `choice` heads over discrete metric ranges), pure closed-loop execution exhibited low confidence ($\sim 32\%$) and premature jaw clamping while the arm was still high in the air ($Z = 1.15\text{ m}$).
- **Root Cause**:
  1. *Lexical Overlap vs. Spatial Control Laws*: Laya is a pretrained text/NLI encoder without robotic imitation learning weights. When processing the instruction `"Pick up the red cube"`, ModernBERT's semantic embedding has strong lexical attention to `"clamp the object"`, overriding the numerical telemetry stating that planar error is $>200\text{ mm}$.
  2. *The Dataset Difference in Google RT-2*: Google RT-2 succeeds at predicting binned action tokens because it was fine-tuned on $130,000$ real robot demonstration episodes ($>100\text{M}$ action tokens) using supervised behavioral cloning ($\mathcal{L} = -\sum \log P(a_t | o_t, l)$). Without imitation training data, zero-shot language encoders cannot synthesize continuous spatial closed-loop feedback controllers from raw text coordinates alone.
- **Fix / Architectural Strategy**:
  - Implemented the full Method A pipeline in `src/planning/laya_binned_action_client.py` and added continuous Cartesian delta execution with overhand cradle IK (`step_cartesian_delta`) in `src/controllers/primitive_controller.py`.
  - Validated that Laya achieves high confidence ($>93.5\%$) when guided by high-level semantic phase conditioning, confirming that the optimal VLA division of labor is: Multimodal VLM (Gemini) provides spatial trajectory affordances and visual phase deduction, while Laya acts as the high-speed discriminative verifier/arbiter.

---

### Challenge 30: RT-2 Generalization Benchmark Suite & Semantic-Spatial Grounding
- **Problem**: Evaluating whether the VLA system can generalize to diverse objects, abstract semantic descriptions, and multi-object spatial relationships without hardcoded rules, matching the benchmark categories established in Google's RT-2 paper (*RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*).
- **Root Cause & Technical Insights**:
  1. *Birdview Image vs. Table Coordinates*: In Robosuite overhead camera view (`birdview`), the horizontal column index $u$ corresponds directly to the tabletop $Y$ axis ($Y = \text{cam\_y} + (u_c / f) \cdot \Delta Z$). Therefore, the "leftmost" object in the overhead camera view corresponds to minimum $Y$ (most negative $Y$), while "rightmost" corresponds to maximum $Y$. Misaligning camera coordinates with table coordinates causes false ground-truth labeling.
  2. *Canonical Lift Threshold in Robosuite*: In Robosuite's canonical `Lift` environment, task success is formally defined as `cube_height > table_offset[2] + 0.04m` ($Z > 0.840\text{ m}$ for table surface at $0.800\text{ m}$). Measuring post-hold rather than post-lift introduces unneeded extrusion slip artifacts from extended simulation steps.
- **Fix Applied**:
  - Implemented the complete 7-test RT-2 benchmark suite in `src/test_rt2_generalization.py`, evaluating:
    1. *Emergent World Knowledge Grounding* ("ripe strawberries / stop sign" $\to$ Red, "fresh grass / granny smith apple" $\to$ Green, "daytime sky / ocean water" $\to$ Blue).
    2. *Negation & Disambiguation* ("NOT red and NOT green" $\to$ Blue, "NOT blue and NOT red" $\to$ Green).
    3. *Spatial Relational Grounding* ("leftmost object from overhead camera", "rightmost object from overhead camera").
  - Calibrated vertical lift in `SO101PrimitiveController.lift_object` to waypoint 2 ($Z \approx 0.935\text{ m}$, elevating cubes to $Z \approx 0.850 - 0.854\text{ m}$, $>50\text{ mm}$ lift delta) with overhand cradle IK.
- **Results**: Verified **100% (7/7)** multimodal semantic and spatial grounding accuracy across all RT-2 categories with an average VLM latency of $1.99\text{ s}$.

### Challenge 31: Robust JSON Stream Repair for Local VLM Decoders (Qwen2.5-VL-3B)
- **Problem**: When running `test_so101_interactive_planner.py` with `--backend local_qwen`, querying Qwen2.5-VL-3B-Instruct failed with:
  `[Planner Error] Query failed: Expecting ',' delimiter: line 7 column 4 (char 575)`.
- **Root Cause**:
  1. *Token Budget Exhaustion*: `max_new_tokens` was capped at 180 tokens. Qwen2.5-VL outputs detailed structured CoT reasoning inside `"reasoning": {"side_view_elevation": ..., "top_view_alignment": ...}`. At 180 tokens, generation ran out of budget in the middle of line 7, truncating the JSON payload before completing the visual state and subgoal intent fields.
  2. *Brittle Parser*: `extract_json` called `json.loads` directly on the truncated string without syntax repair, crashing the background planning worker.
- **Fix Applied**:
  - Increased `max_new_tokens` to `512` in `VLMPlannerEngine.query` for `local_qwen`.
  - Upgraded `extract_json` with a multi-stage fault-tolerant parser:
    1. Direct `json.loads`.
    2. Trailing comma stripping (`re.sub(r",\s*([}\]])", r"\1", ...)`).
    3. Auto-closing unmatched quotes and curly braces for truncated outputs.
    4. Deterministic regex field extractor fallback ensuring `next_subgoal_intent`, `current_stage`, and `is_task_complete` are extracted even from partial streams without throwing exceptions.
- **Results**: Verified that local Qwen2.5-VL queries parse cleanly and never crash the background thread loop.

---

### Challenge 32: Tabletop Workspace Forward Shift & Kinematic Reachability Boundaries
- **Problem**: Target objects were initially spawning too close to the base of the SO-101 robot arm ($X \approx -0.35\text{ m}$ to $-0.32\text{ m}$), crowding the shoulder mount and risking base collisions. Conversely, moving objects too far forward ($X > -0.19\text{ m}$) caused the arm to approach elbow singular lockout ($r > 33\text{ cm}$), losing the ability to descend vertically to tabletop level ($Z \le 0.845\text{ m}$).
- **Root Cause**: The SO-101 shoulder base sits at $X = -0.520\text{ m}, Y = 0.0\text{ m}$. Kinematic workspace analysis established that the dexterous sweet spot for vertical overhand grasping occurs at radial distances $r \in [24\text{ cm}, 31\text{ cm}]$ from the base.
- **Fix Applied**:
  - Calibrated the object spawn bounds in `src/environments/multi_object_lift.py` to $X \in [-0.28\text{ m}, -0.21\text{ m}]$ and $Y \in [-0.12\text{ m}, +0.12\text{ m}]$.
  - Set default `horizon=2000` in `MultiObjectLift` to prevent unexpected episode terminations during extended multi-primitive sequences.
- **Results**: Objects spawn in the open, unobstructed tabletop workspace with 100% collision-free placement across 1,000 Monte Carlo sampling trials.

---

### Challenge 33: Multi-Object Expansion (Slender Yellow Pen & Cyan Soda Can) and Disjoint HSV Chromatic Filtering
- **Problem**: Expanding beyond the 3 colored cubes to include a slender yellow pen (with arbitrary rotation) and a cylindrical soda can caused detection cross-talk: the cyan soda can was misidentified as the blue cube due to overlapping hue bounds, and large contour noise from arm links contaminated detection.
- **Root Cause**: Cyan soda can had median hue $H \approx 90$, while the blue cube had median hue $H \approx 101$. An overly broad cyan filter $[82, 102]$ encompassed both, causing the larger blue cube contour to take priority.
- **Fix Applied**:
  - Added `yellow_pen` (`BoxObject`, dimensions $7\text{ cm} \times 1.4\text{ cm} \times 1.4\text{ cm}$, aspect ratio 5.0) and `soda_can` (`CylinderObject`, $r=1.5\text{ cm}, h=7\text{ cm}$) to `multi_object_lift.py`.
  - Segmented color channels in `primitive_controller.py` into 5 strictly disjoint HSV intervals:
    - Red Cube: $H \in [0, 10] \cup [170, 180], S \in [70, 255], V \in [70, 255]$
    - Green Cube: $H \in [45, 80], S \in [70, 255], V \in [70, 255]$
    - Blue Cube: $H \in [97, 125], S \in [50, 255], V \in [50, 255]$
    - Yellow Pen: $H \in [20, 38], S \in [70, 255], V \in [70, 255]$
    - Cyan Soda Can: $H \in [80, 96], S \in [40, 255], V \in [50, 255]$
  - Enforced contour area gating ($15 \le \text{Area} \le 500\text{ px}^2$) and workspace limits ($-0.32\text{ m} \le X \le -0.16\text{ m}, -0.18\text{ m} \le Y \le +0.18\text{ m}$) to filter out robot links and base mounts.
- **Results**: Sub-3.5mm localization error across all 5 objects with zero false positives or cross-talk.

---

### Challenge 34: Line-Symmetry Oriented Inverse Kinematics for Slender Objects via Wrist Roll ($q_4$)
- **Problem**: When attempting to grasp a rotated slender pen, grasping along its longitudinal axis resulted in gripper slip and grasp failure. Furthermore, standard angle loss $(\theta_{\text{jaw}} - \theta_{\text{obj}})^2$ caused the wrist roll joint ($q_4$) to perform unnecessary $180^\circ$ rapid flips due to the $180^\circ$ rotational symmetry of parallel jaw grippers.
- **Root Cause**: A parallel jaw gripper clamping along unit vector $\vec{u}_{\text{clamp}}$ is mechanically indistinguishable from clamping along $-\vec{u}_{\text{clamp}}$. Angle subtraction does not account for this geometric equivalence.
- **Fix Applied**:
  - Extracted principal yaw angle $\phi_{\text{target}}$ from birdview contours via `cv2.minAreaRect(cnt)` for objects with aspect ratio $>1.8$.
  - Formulated a scale-invariant **Line-Symmetry Orientation Loss**:
    $$\mathcal{L}_{\text{yaw}}(q) = \left(1.0 - \left|\vec{u}_{\text{jaw}}(q)^\top \vec{u}_{\text{clamp}}\right|\right)^2$$
  - Integrated into L-BFGS-B IK solver:
    $$\min_{q} \left[ 20000 \|f(q) - p_{\text{target}}\|^2 + 10 \left(\sum_{i=1}^3 q_i - 1.70\right)^2 + 50 \mathcal{L}_{\text{yaw}}(q) \right]$$
- **Results**: Jaws reliably align perpendicular to the pen's long axis without erratic $180^\circ$ servo unwinding, achieving 100% oriented grasp lift success.

---

### Challenge 35: Steady-State Gravity Droop Compensation under Joint PD Control ($K_p = 600$)
- **Problem**: In `JOINT_POSITION` absolute control mode ($K_p = 600$), lack of active gravity compensation in low-cost servos caused the arm to sag downward by $20 - 28\text{ mm}$ at tabletop height. Commanding a nominal grasp height equal to object geometry caused the gripper to close in mid-air above objects.
- **Root Cause**: Steady-state PD error under gravitational loading:
  $$\Delta q_{\text{ss}} = K_p^{-1} g(q) \implies \Delta z_{\text{droop}} = J_z(q) \Delta q_{\text{ss}} \approx 20\text{ mm} - 28\text{ mm}$$
- **Fix Applied**: Empirically calibrated commanded Cartesian elevations in `primitive_controller.py`:
  - 4cm Cubes: Commanded $Z = 0.845\text{ m}$ (gravity settles EEF at $0.873\text{ m}$, jaw tips reach $0.856\text{ m}$, clamping cube with $+40.7\text{ mm}$ verified lift).
  - Slender Pen: Commanded $Z = 0.815\text{ m}$ (jaw tips settle directly on table surface $Z \approx 0.808\text{ m}$, clamping pen with $+44.1\text{ mm}$ verified lift).
  - Soda Can: Commanded $Z = 0.865\text{ m}$ (settles at $0.892\text{ m}$, clamping mid-section with $+41.2\text{ mm}$ verified lift).
- **Results**: Verified $+40.0\text{ mm}$ to $+44.1\text{ mm}$ lift across all 5 objects without reading simulator ground truth.

---

### Challenge 36: Contact Impulse Shudder and State-Holding in `HOLD_STABLE`
- **Problem**: Objects clamped firmly during `GRASP_OBJECT` and elevated during `LIFT_OBJECT` were dropped immediately upon entering `HOLD_STABLE`.
- **Root Cause**: `HOLD_STABLE` commanded nominal pre-computed unloaded IK waypoints (`cached_waypoints[2]`). Under active physical contact loading, switching from smooth velocity trajectories to an unloaded setpoint generated a step acceleration impulse, breaking static contact friction.
- **Fix Applied**: Updated `hold_stable()` in `primitive_controller.py` to read and hold the robot's current settled joint state:
  $$q_{\text{hold}} = \text{env.sim.data.qpos}[arm\_joints].\text{copy}()$$
- **Results**: Completely eliminated transition impulses, holding objects securely aloft with 100% retention.

---

### Challenge 37: Self-Occlusion During Visual Grounding and Auto-Mode Infinite Loop Deadlock
- **Problem**: When running `test_so101_interactive_planner.py` with `--backend local_qwen --auto`, the session entered an infinite loop, executing `[Planner #1]` through `[Planner #9]` repeatedly every ~50 seconds without progressing beyond hover height.
- **Root Cause**:
  1. *Self-Occlusion*: The overhead camera frame was captured while the arm was hovering over the table. Because the 3D-printed arm is yellow, its contour merged with the slender yellow pen into a single large contour ($\text{Area} = 1771\text{ px}^2$), failing the area filter. `locate_target` returned `None`, passing `Target Object Grounded Coordinates: Unknown` to the VLM.
  2. *Intent Deadlock*: Seeing an ungrounded target, the VLM continuously emitted `APPROACH_PRE_GRASP`.
  3. *Auto Feedback Loop*: In `--auto` mode, any non-terminal primitive re-triggered the planner immediately (`auto_trigger_pending = True`), creating an unbroken loop.
- **Fix Applied**:
  - **Unoccluded Visual Grounding**: In `test_so101_interactive_planner.py`, if target localization fails, the controller automatically parks the arm out of the camera view (`controller.park()`) to acquire an unobstructed birdview frame.
  - **Physical Telemetry Progression Guard**: Validates actual physical robot telemetry:
    - If already hovering directly above target ($err_{xy} < 25\text{ mm}, Z \approx 0.96\text{ m}$) with open jaws $\to$ automatically advances to `DESCEND_TO_OBJECT`.
    - If at grasp elevation ($Z \le 0.88\text{ m}$) with open jaws $\to$ advances to `GRASP_OBJECT`.
    - If object clamped in jaws $\to$ advances to `LIFT_OBJECT`.
    - If elevated ($Z \ge 0.92\text{ m}$) with clamped object $\to$ advances to `HOLD_STABLE` and sets `auto_trigger_pending = False`, terminating the auto loop cleanly.
- **Results**: Closed-loop auto execution reliably progresses through all manipulation stages without stalling or looping.

---

### Challenge 38: Zero-Shot Visual Grounding Directly on Raw RGB Frames via Multimodal Foundation Models
- **Problem**: Hand-crafted HSV color segmentation required rigid, manually calibrated hue intervals for each object and was vulnerable to ambient illumination changes and arm self-occlusion (the yellow printed PLA forearm merged with the yellow pen). Moving to physical hardware or diverse real-world objects demands open-vocabulary perception without color lookup tables.
- **Root Cause & Technical Insights**:
  1. *Metric Scaling*: Modern visual language models natively output 2D bounding boxes normalized to $[0, 1000]$ on raw $512\times 512$ RGB frames. Projecting the box centroid $(u, v)$ onto the tabletop plane ($Z_{\text{table}} = 0.840\text{ m}$) via calibrated pinhole geometry yields sub-3 mm Cartesian accuracy without any OpenCV filtering or morphological preprocessing.
  2. *Semantic Disambiguation*: Querying with bare color tokens (such as "yellow") caused model attention to latch onto the large yellow robot arm ($X = -0.408\text{ m}$) rather than the pen. Conditioning the prompt with semantic context ("slender yellow pen on the table; do not detect the yellow robot arm links") restored 100 percent precision with accurate yaw angle estimation ($+65.0^\circ$).
  3. *Zero-Shot Target Caching*: Caching grounded coordinates per target during the initial unoccluded park pose completely eliminated redundant API calls and rate-limiting spikes during intermediate kinematic transitions.
- **Fix Applied**: Implemented `ground_target_vlm()` in `src/controllers/primitive_controller.py`, supporting `--perception vlm`, `--perception hsv`, and `--perception hybrid` in `src/test_so101_interactive_planner.py` and `src/test_primitive_controller.py`.
- **Results**: Verified $0.41\text{ mm}$ hover tracking accuracy on red cube and $2.22\text{ mm}$ oriented hover on slender yellow pen across all 6 motion primitives with 100 percent zero-shot raw RGB perception.

---

### Challenge 39: Remote Foundation Model Serving on Google Colab Pro GPU with Dual-View System 2 Execution
- **Problem**: Running a full 7B parameter vision language model (Qwen2.5-VL-7B-Instruct) locally in 16-bit precision requires over 16 GB of dedicated GPU VRAM, exceeding local hardware constraints. Offloading inference to an authorized cloud environment (Google Colab Pro NVIDIA L4 24GB instance) via the official CLI was necessary while maintaining live communication with the local MuJoCo simulation.
- **Root Cause & Technical Insights**:
  1. *Resource Optimization*: Authenticated and provisioned an NVIDIA L4 24GB instance via `google-colab-cli` under session `vlm-node` with 299 compute units. Identified and stopped orphaned background VM instances via `colab_cli.common.state.client.unassign()`, reducing the hourly compute consumption rate from 3.88 to 1.94 units per hour.
  2. *Coordinate Frame Representation*: Qwen2.5-VL predicts bounding boxes in pixel coordinates scaled directly to image resolution ($0 \dots 512$ for a $512\times 512$ frame) rather than Gemini's normalized $0 \dots 1000$ space. Treating Qwen's output as $[0, 1000]$ halved the computed pixel coordinates, incorrectly mapping tabletop objects to out-of-bounds coordinates ($X = -0.638\text{ m}$). Implementing adaptive multi-scale normalization (handling $[0, 1]$, $[0, 512]$, and $[0, 1000]$) resolved the discrepancy and restored $0.41\text{ mm}$ targeting accuracy.
  3. *Automated HTTPS Tunneling*: Automated Cloudflare tunnel initialization directly within the remote FastAPI server (`cloudflared tunnel --url http://127.0.0.1:8000`), generating a public endpoint and eliminating manual port forwarding.
  4. *Report Decoupling*: Enforced strict isolation between `Interim_Report_1.tex` and `Interim_Report_2.tex`, eliminating automated file syncing and preserving independent report content.
- **Fix Applied**:
  - Implemented `colab/vlm_server.py` hosting `Qwen/Qwen2.5-VL-7B-Instruct` on `cuda` in `torch.bfloat16` with `/health`, `/ground`, and `/plan` endpoints.
  - Implemented `src/planning/colab_vlm_client.py` with automated base64 encoding and telemetry serialization.
  - Integrated `--backend colab` and `--colab_url` across `src/controllers/primitive_controller.py`, `src/test_primitive_controller.py`, and `src/test_so101_interactive_planner.py`.
- **Results**: Verified remote Qwen2.5-VL visual grounding and dual-camera System 2 planning across all manipulation primitives, executing closed-loop simulation with zero simulator memory cheats.

---

### Challenge 40: System 1 Echoing System 2 — Decoupling VLM Perception from Laya Decision
- **Problem**: In the dual-system loop, Laya rarely disagreed with the VLM, so the "discriminative decision layer" added little beyond latency. The final pipeline was also narrowed to `Images → Colab Qwen VLM → Laya → Arm`, making the H2O-Lightning, OpenRouter, and local 4-bit Qwen backends dead weight.
- **Root Cause**:
  1. *Answer leakage*: `build_state_record()` included `VLM Proposed Sub-goal` and `current_stage` in Laya's input text. A zero-shot NLI encoder scoring criteria against a record that literally names one option will strongly favour that option, so System 1 was mostly re-reading System 2's answer.
  2. *Inconsistent gripper semantics*: The record labelled the servo angle with ad-hoc cutoffs (`> 0.4` open, `0.1–0.4` clamped, else empty) while `config.py`/`ProgressionGuard` used `GRIPPER_CLAMP_MIN = -0.173 < q < GRIPPER_CLAMP_MAX = 0.8` as clamped. A cube held at `q ≈ 0.6` was described to Laya as "OPEN", and a firm pen grasp at `q ≈ -0.170` as "CLOSED EMPTY".
  3. *Stale criteria*: Laya's primitive criteria quoted hover at 0.95–1.00 m and grasp at ~0.83 m, while the calibrated controller uses hover 0.960 m and grasp 0.855–0.887 m.
- **Fix Applied**:
  - Re-scoped System 2 to **perception only**: the VLM prompt (`PERCEPTION_SYSTEM_PROMPT` in `vlm_planner_engine.py`, mirrored in `colab/vlm_server.py` `/plan`) now returns only `reasoning` + `visual_state` (`gripper_status`, `arm_relation_to_object`, `object_grasped`, `object_on_table`) with object-generic wording for the pen and can. No action, stage, or completion fields.
  - Laya now decides from VLM perception + measured telemetry (EEF Z, servo angle, planar error to target), with no VLM action hint. Gripper labels and criteria are generated from `CONFIG` so they cannot drift from the controller.
  - Added a deterministic rule fallback (`ProgressionGuard.rule_based_primitive`) over `visual_state`, used when Laya is unavailable, errors, or falls below `SYS1_CONFIDENCE_THRESHOLD = 0.45`. The physical telemetry guard still runs afterwards.
  - Removed `h2o_decision_client.py`, the OpenRouter and local-Qwen backends, and the matching CLI flags. `--backend` is now `colab` (default), `gemini`, or `none`.
- **Results**: Offline checks pass: the parser normalizes legacy `cube_*` keys and truncated JSON without inventing a decision; servo angles 1.5 / 0.6 / -0.170 / -0.175 map to OPEN / CLAMPED / CLAMPED / CLOSED EMPTY; the rule table maps all six canonical perception states correctly; arbitration falls back correctly on low confidence, error, and missing Laya. Closed-loop simulation with live Colab + Laya is still to be measured, in particular how often the rule fallback fires now that Laya can no longer lean on the VLM's suggestion.

---

### Challenge 41: Overhead Grounding X-Axis Mirrored About the Camera Center
- **Problem**: With accurate HSV detection, every grasp in a headless pick test closed on empty air (servo $q = -0.175$) even though the controller reported only 2–7 mm planar error at hover.
- **Root Cause**: An uncommitted edit changed `pixel_to_table_coords` from `world_x = cam_x + (v_c / f)·ΔZ` to `cam_x − (v_c / f)·ΔZ`. Frames are already flipped vertically on capture (`render(...)[::-1]`), so the original `+` was correct. The `−` mirrored X about the camera center ($X = -0.2$ m): $\hat{x} = -0.4 - x_{\text{true}}$. Y was unaffected. The planar-error check could not catch this because it compares the EEF with the *estimated* target, which was itself wrong.
- **Fix Applied**: Restored `+` in `primitive_controller.py`, with a comment explaining the dependence on the capture flip.
- **Results**: Grounding error vs. simulator ground truth (used only in the offline test) dropped from 22–158 mm to **0.8–5.5 mm** across 15 objects over 3 seeds.
- **Guideline**: Validate perception against ground truth in an offline harness whenever the projection math changes; closed-loop "error to target" metrics are blind to a wrong target.

---

### Challenge 42: Regression of Challenge 21 — Random Cube Yaw vs. 55.2 mm Jaw Aperture (resolved in Challenge 45)
- **Problem**: After fixing Challenge 41, cube grasps still failed at every tested grasp height (0.845–0.887 m). The arm often stalled 15–30 mm above its target height, and one cube was knocked off the table.
- **Root Cause**:
  1. *Yaw*: `MultiObjectLift` samples `rotation=(-π, π)` (needed for the oriented-pen work), which re-introduces Challenge 21: a 40 mm cube's diagonal (56.6 mm) exceeds the 55.2 mm aperture. HSV grounding reported yaw = 0 for all square contours, so jaws often came down across corners.
  2. *Fixed-jaw contact (open)*: Contact instrumentation shows that by the end of DESCEND the fixed-jaw body (`gripper0_right_right_gripper`) is already touching the cube, blocking further descent. On close, the moving jaw shoves the cube ~24 mm sideways instead of clamping it. A baseline run on the last commit (separate worktree) lifted the cube in only ~1/6 trials, so pick reliability was already weak before the current uncommitted gripper-physics edits (actuator `kp` 500→800, force limit 3.35→8 N, friction, arm torque limits).
- **Fix Applied (yaw)**: `detect_color_centroid` now estimates cube face yaw from `minAreaRect`, wrapped to $(-45°, 45°]$ (a square is symmetric modulo 90°), and passes it to the existing line-symmetry oriented IK so the jaws clamp across faces. Cylinders keep yaw = 0.
- **Results**: Estimated cube yaw matches ground truth in sign and to within ~10° (coarse because cubes are only ~20 px wide), well inside the ~30° tolerance where $40(\cos φ + \sin φ) < 55.2$ mm. Grasp success was still 0/20 across the height sweep at this point; the remaining causes are diagnosed and fixed in Challenge 45.

---

### Challenge 43: Generalizing Beyond Six Fixed Primitives to Multi-Task Instructions
- **Problem**: The six pick-and-lift primitives (`APPROACH_PRE_GRASP` … `RECOVERY_REOPEN`) and their fixed Laya criteria made tasks like "move the red cube close to the blue cube" impossible to express, while keeping Laya as the decision layer was a project requirement.
- **Root Cause**: Laya was not the limitation, because its `choice` question takes arbitrary option sets per call. The limits were the hard-coded criteria dict and a controller with six un-parameterized methods.
- **Fix Applied**: Introduced a plan/skill layer (`src/planning/task_plan.py`):
  - **System 2 plans once** (and replans on `REPLAN` or failure): the VLM maps instruction + views to skills with object arguments, `PICK(obj)` and `PLACE(obj, reference, relation)` with relations `near`, `left_of`, `right_of`, `in_front_of`, `behind`. `parse_skills` validates the plan (known objects, one held object at a time, PLACE only after PICK of the same object).
  - **Skills expand to executable steps**: PICK → APPROACH, DESCEND, GRASP, LIFT; PLACE → TRANSPORT, LOWER, RELEASE; then DONE. Placement points are computed geometrically from grounded positions: center distance = half-extent(ref) + half-extent(obj) + 25 mm gap along the relation direction ("near" uses the side facing the object). Points are clamped to a reliable reach region, and near-collisions with other objects produce a warning.
  - **Relations are robot-egocentric**: left = +Y, "in front of" = toward the robot. This deliberately differs from the overhead-image convention of Challenge 30 (image-left = −Y), so the meaning does not depend on how the camera is mounted.
  - **Laya options are generated per cycle** from the plan: previous step (redo), current step, next step, `RECOVER`, `REPLAN`, each described by its precondition.
  - **New controller skills**: `transport_to` rises to `ELEVATION_CARRY = 0.990` m so held objects clear the 7 cm can, `lower_to_place`, and `release_object`, which opens, parks, and re-locates the object in the overhead view to verify placement within `PLACE_TOLERANCE_M = 30` mm. No simulator ground truth is used.
  - The **progression guard** now applies telemetry preconditions per step kind (e.g. no TRANSPORT unless clamped and lifted; LOWER requires alignment above the placement point).
  - The Colab server's `/plan` endpoint was replaced by a generic `/generate` (images + prompt → text), so all prompts live client-side.
- **Results**: Offline tests pass for plan validation (7 malformed-plan cases rejected with specific reasons), expansion order, placement direction for all five relations, reach clamping, option windows, and six guard transitions. End-to-end pick-and-place is blocked by Challenge 42.

---

### Challenge 44: Zero-Shot Laya Cannot Separate Fine-Grained Multi-Attribute States
- **Problem**: With plan-generated options, Laya chose the correct step in only **2/10** synthetic pick-and-place states (perfect perception and telemetry), never exceeding the 0.45 confidence threshold (max 0.42). Errors were mostly off-by-one (e.g. hovering → `GRASP` instead of `DESCEND`), and latency rose to ~500 ms per decision (vs. ~105–135 ms in Challenge 4) because of longer criteria and more options.
- **Root Cause**: Adjacent steps differ by one or two attributes (height band × aligned/not × clamped/open). A zero-shot NLI encoder scores lexical overlap and does not reliably evaluate conjunctions of attributes, particularly numeric ones (Z in metres, error in mm). This is the same limitation seen in Challenge 29.
- **Approaches Tried** (same 10 states):
  | Variant | Correct | Max conf |
  |---|---|---|
  | Action keys + numeric criteria (baseline) | 2/10 | 0.42 |
  | Neutral keys (`OPTION_A`…) | 4/10 | 0.46 |
  | State-describing keys + "match the current state" instructions | 4/10 | 0.54 |
  | Numbers pre-digested into words ("HOVER LEVEL", "DIRECTLY ABOVE") + matching numberless criteria, neutral keys | 5/10 | 0.47 |
- **Status / Next Step**: The system currently runs on the conservative rule fallback (recover on visible failure, otherwise follow the plan pointer) plus the telemetry guard. `laya 0.4.34` ships a fine-tuning API (`laya.train.finetune`, JSONL `{state, questions, expected}` rows, option-order shuffling, post-hoc temperature calibration). Synthetic state records with known labels can be generated from the plan templates, which makes domain fine-tuning the most promising way to make Laya's decisions reliable.

---

### Challenge 45: Asymmetric Swing-Jaw Gripper — From 0% to ~88% Pick-and-Lift
- **Problem**: Even with correct grounding (Ch. 41) and cube yaw alignment (Ch. 42), cube grasps failed 0/20. Diagnosis needed to separate perception, kinematics, gripper geometry, and contact physics.
- **Root Causes** (each confirmed by instrumentation, not inferred):
  1. *Asymmetric jaws*: Vertex slicing of the meshes showed the fixed jaw's inner face only 24–28 mm from `grip_site`, while the open moving jaw swings completely clear. With the cube centered on the site, the fixed jaw had ~4 mm clearance; any 3–5 mm targeting or 10° yaw error landed it on the cube top (contact `cube↔right_gripper` at end of DESCEND).
  2. *Swing-jaw sweep*: The moving jaw is a hinge, not a parallel slide. From fully open (1.745 rad) it sweeps down over the cube's top edge, so the jaws met above the cube (servo closing to −0.17 = empty).
  3. *Top-edge wedge contact*: Even when both jaws clamped, contacts sat on the top 0–8 mm of the cube with normals tilted ~17–20° upward (nz ≈ +0.3), and squeeze forces reached ~100 N. Each squeeze also pushed the cube down, so it slipped during lift (the "watermelon seed" of Ch. 26, worsened by an uncommitted gripper force-limit increase from 3.35 to 8 N·m).
  4. *Regressions in uncommitted edits*: IK pitch target changed from the tuned 1.70 rad (Ch. 25 overhand cradle) to π/2, and grasp height from 0.875 to 0.887 m.
  5. *Soft-contact creep*: Under the default solver, held cubes crept out of an otherwise good clamp, so outcomes flipped between near-identical trials.
- **Fix Applied**:
  - `GRASP_JAW_OFFSET_M = 4 mm`: the grip-site target is shifted away from the fixed jaw along the jaw axis read from the IK solution (`jaw_axis_xy`), so it follows wrist roll. DESCEND corrections track the shifted site, not the object center.
  - `GRASP_PRESHAPE_CLOSE_STEPS = 5`: before descent, the moving jaw is partly closed to ~0.785 rad and held (gripper command 0), so it comes down beside the object and the final close only travels a few degrees onto the side face.
  - `IK_PITCH_TARGET_RAD = 1.70` (restored), `ELEVATION_GRASP_CUBE = 0.874` m, `ELEVATION_GRASP_PEN = 0.874` m. The old 0.855 m drove the fixed jaw tip (73.5 mm below the site) into the table.
  - Gripper force limit restored to the STS3215's 3.35 N·m (8 N·m never helped). `noslip_iterations="5"` added to robosuite `base.xml`.
  - Grasp detection now uses **servo load** instead of angle (`is_holding()`): the pen lets the jaws close to −0.170 rad vs. −0.175 rad empty, which is indistinguishable, but load reads 2.2 (pen) / 3.35 (cube, can) vs. 0.02 N·m empty. This feeds the controller, the progression guard, and Laya's state record, and transfers to the real servo's load reading.
- **Results** (random scenes; see Ch. 46):
  | Stage | Cubes | Can | Pen |
  |---|---|---|---|
  | Before | 0/20 | – | 1/8 |
  | Offset + pitch 1.70 + z 0.877 | 11/24 | 8/8 | 1/8 |
  | + pre-shape, noslip, z 0.874, pen z 0.874 (final) | **21/24** | **7/8** | **7/8** |
  Sweeps that failed and are recorded for completeness: grasp height alone (0/20), gripper `kp`/force-limit alone (1/24), pitch 1.75–1.82 (not better on fresh scenes), lowering `impratio` to 10 (2/16; robosuite `base.xml` already sets elliptic cones with `impratio=20`).
- *Final environment check* after restoring textures and adding the stand keep-out, 100 seeds, no perception: closest pair of objects 50.0 mm, closest object to the real stand outline 30.8 mm, objects at r = 0.208 to 0.310 m, nothing tipped or fell.
- **Open**: With original textures, the HSV masks no longer find the pen or can, and the red can can match the red cube's mask, so the pen and can now need VLM grounding. The object is still named `yellow_pen` in code and in the VLM planning prompt, which should become `pen`. Both are deferred until grounding is revisited. full pick-and-place succeeded in 1/8 random scenes. Failures were 3 descents blocked by ~2.5 cm (pre-shaped jaw or neighbour contact), 2 objects lost during TRANSPORT/LOWER, 1 placement 40 mm off after RELEASE, and 1 pen miss. The next pass should cover contact-triggered lowering (stop on load/height change instead of a fixed release height), slower transport, obstacle-aware choice of grasp orientation (a cube has two valid jaw axes), and release without disturbing the object.

---

### Challenge 46: Unseeded Scene Sampling Made "Seeded" Experiments Unrepeatable
- **Problem**: The same "seed" produced different outcomes across runs (e.g. a grasp that lifted in one sweep slipped in the next), which made paired parameter comparisons unreliable.
- **Root Cause**: robosuite's `UniformRandomSampler` defaults to `rng = np.random.default_rng()`, an unseeded generator, so `np.random.seed()` in test scripts had no effect on object placement. Every trial was a fresh random scene.
- **Fix Applied**: `MultiObjectLift(placement_seed=...)` now passes a seeded generator to the sampler; verified identical layouts across runs.
- **Impact on earlier numbers**: Results in Ch. 41–45 are valid as independent random-scene samples (arguably a fairer held-out test), but small paired differences between configurations (±1–2 of 12–16) are within noise. Future comparisons should use `placement_seed` with paired scenes and ≥16 trials.

---

### Challenge 47: Crowded Spawns, Placeholder Pen and Can, and a Pen That Rolls
- **Problem**: Before fine-tuning Laya, the scene had two issues. Objects spawned so close together that the arm often bumped a neighbour while picking, and the pen and can were a yellow box and a cyan cylinder instead of real objects.
- **Root Causes**:
  1. *Overlap-only spacing*: robosuite's `UniformRandomSampler` only rejects footprints that overlap, so two cubes could spawn about 1 mm apart. The 7 cm by 24 cm spawn box made this common. Ch. 45 already listed neighbour contact among the blocked descents.
  2. *Box-shaped region vs. a fan-shaped reach*: an IK sweep over a polar grid around the base showed position error stays under 4 mm out to r = 0.36 m, but the overhand pitch of 1.70 rad only holds within about 10 degrees out to r = 0.30 m. At wide bearings the pitch is exact up to r = 0.26 m. The old box reached r = 0.33 m at its far corners while leaving the easy side regions unused.
  3. *Park pose over the table*: `Q_PARK` panned 0.80 rad, so the parked arm lay over the table at a bearing of about −46 degrees. The old box mostly avoided that area, but a wider region put objects under the arm, hiding them from the overhead camera and adding yellow pixels next to the pen.
  4. *Round pen rolls out of a swing jaw*: with a real round 19 mm marker mesh, the jaw contacts sit about 1 mm above the pen's axis. Closing pushes the pen down and sideways, and it rolled 31 mm out of the jaws within 4 control steps. The old 14 mm square box could not roll.
  5. *Stand with no collision above the table*: a visual check showed the pen inside the robot stand. The `fixed_mount0_pedestal` visual mesh rises 66 mm above the table and reaches r = 0.161 m from the base, with a front tab to 0.198 m, but its collision geometry is a sphere entirely below the table. Objects could spawn inside it without any contact, so physics-based checks never flagged it. The 0.19 m minimum radius applied to object centers, not edges.
- **Fix Applied**:
  - *Spawn region*: new `SpacedSectorSampler` in `src/environments/objects.py`. Objects spawn uniformly by area in a sector around the base, r = 0.19 to 0.31 m and bearing within ±55 degrees, with X ≥ −0.36 so nothing lands near the table edge at X = −0.40. Footprints are capsules: cubes use their 28 mm corner radius since they spawn at random yaw, the can is a 17 mm circle, and the pen is a segment along its long axis. Any layout with two footprints closer than 50 mm edge to edge is resampled. The region is about 3.4 times larger than the old box.
  - *One workspace definition*: `config.py` now holds the sector (`REACH_*`, `SPAWN_MIN_GAP_M`) and helpers `in_perception_workspace()` and `clamp_to_reach()`. These replace the hardcoded rectangle in the HSV, Colab and Gemini grounding filters, which would have rejected wide-angle objects, and the PLACE target clamp. Perception uses a looser sector that cuts off at the real table edge, X = −0.40. Cutting it at −0.36 rejected objects sitting right at the spawn limit after 2 to 3 mm of detection error.
  - *Stand keep-out*: the sampler models the stand as a 0.165 m circle plus the front tab, widened by each object's angular half-width so cubes beside the tab are caught, and rejects any footprint closer than `STAND_CLEARANCE_M` = 25 mm.
  - *Park pose*: `Q_PARK` pan changed from 0.80 to 1.85 rad, same fold. The parked arm now lies over the base, off the table.
  - *Pen*: YCB `040_large_marker` scan, recentered with its long axis on +Y, lightly smoothed, with its original texture: a white dry-erase marker with a black cap and label. It is 121 mm long and 19 mm wide, about 15 g. Its collision geometry is a hexagonal prism 18.6 mm across the flats, like most real ballpoints, while the scan is visual only.
  - *Can*: robosuite's PickPlace can mesh, scaled from 50 by 80 mm to 34 by 76 mm so it fits the 55 mm jaw, with its original red label. Density gives about 48 g, the same as the old cylinder.
- **Results** (HSV perception, pick and lift only; measured while the pen was flat yellow and the can cyan, before the original textures were restored. Geometry and mass are unchanged, so the grasp physics carries over):
  | | Old layout, 50 picks | New layout, 100 picks |
  |---|---|---|
  | Picks that moved a neighbour by more than 5 mm | 10/50, worst 66 mm | **0/100** |
  | Cube lifts | 26/30 | 59/60 |
  | Can lifts | 10/10 | 20/20 |
  | Pen lifts | 7/10 square box | 9/20 round hull, **19/20** hex hull |
  - Final run on the finished code, 20 new seeds by 5 objects: **99/100 lifts, 0/100 picks moved a neighbour**, pen 20/20.
  - *Grasp detection*: the hex pen holds at a servo load of 0.90 to 1.08 N·m over 12 lifts, below the old `GRIPPER_HOLD_LOAD_MIN` of 1.0, so `is_holding()`, the progression guard and Laya's state record reported held pens as not held. The empty closed jaw reads 0.015 N·m, so the threshold is now 0.5 N·m.
  - Scene check over 40 seeds: closest pair 50.0 mm, nothing tipped or fell, every object inside the sector. HSV found all 200 objects with median error 2 to 3 mm. One pen reading was 17 mm off, along its length.
  - Before the park and edge fixes, the same check over 30 seeds missed 15 of 150 detections, 8 of them the pen.
- **Open**: `compute_place_xy` still treats every object's longest half-length as its extent in all directions, so placing something "behind the pen" now aims 60 mm past its center even when the pen lies sideways. The target then gets clamped back into reach with a warning. Using the grounded pen yaw would fix this. Any Laya training data recorded before this change shows the old placeholder objects and layout, so it should be re-recorded.

---

### Challenge 48: Open-Vocabulary Grounding That Measures Pose Instead of Guessing It
- **Problem**: After Ch. 47 restored the original textures, HSV grounding missed the pen and the can on every seed, and adding a color range per object does not scale to arbitrary real objects. The VLM grounding path from Ch. 38 could find any object by name, but it placed the gripper at the box center and used a yaw angle the VLM typed out as a number.
- **Root Causes**:
  1. *Wrong box format for Qwen*: the `/ground` prompt asked Qwen for Gemini's `[ymin, xmin, ymax, xmax]` order. Qwen is trained to output `bbox_2d` as `[x1, y1, x2, y2]`, so asking for another order invites swapped axes. Qwen3-VL gives 0 to 1000 relative coordinates while Qwen2.5-VL gives pixels of its resized input, and the client guessed the scale from the numbers.
  2. *A box is not a pose*: a VLM box is usually a few pixels loose, and at 3.5 mm per pixel on the overhead camera the box center lands 6 to 13 mm off. A box also carries no orientation, so the VLM's yaw was a guess. That matters for the pen and for cube faces against the 55.2 mm jaw.
  3. *Objects are tiny in the frame*: found in the first real Colab run. The camera sits 3 m up, so a cube is about 12 px wide in the 512 px image and the whole workspace is a strip about 90 by 210 px in the middle. Qwen's cube boxes came out about twice the cube's area, it answered `[]` for "soda can on the table" in 8 of 10 scenes, and once it boxed the can's red top as the "red cube", 187 mm from the real cube. From straight above, the sim's can shows its red label texture as a red disc, and the grey pen looked more like a "can" to Qwen.
- **Fix Applied**:
  - *Native Qwen format*: `/ground` now asks for `[{"bbox_2d": [x1, y1, x2, y2], "label": ...}]` and converts to image pixels on the server. Qwen3-VL is scaled from 0 to 1000, and Qwen2.5-VL from its resized input size taken from `image_grid_thw`. The VLM is no longer asked for yaw or confidence.
  - *SAM 2 on the box*: the Colab server also loads SAM 2.1 large, about 0.9 GB next to Qwen3-VL on the L4, and returns a mask for the box. If SAM fails to load, `/ground` still returns boxes.
  - *Same geometry for every mask*: the contour code from the HSV path, centroid plus a rotated rectangle for yaw with the cube folded to 90 degrees, is now `_contour_pose()`. It runs on HSV, SAM 2 and GrabCut masks alike. The mask is clipped to the slightly grown box so a leak onto a neighbour or the arm is cut off.
  - *Fallback without SAM*: the Gemini path, or a server without SAM, segments locally with OpenCV GrabCut started from the box. The box center with yaw 0 is the last resort and prints a warning.
  - *Workspace zoom*: before grounding, the frame is cropped to the perception sector, 216 by 86 px, and enlarged to the server's 512 by 512 pixel budget, which gives objects about 3.8 times more pixels per side. The box and the SAM mask are mapped back to the full frame. The crop also leaves out most of the yellow arm.
  - *Describe what the camera sees*: the queries are now "red square cube" and "red soda can seen from above". Naming the can's color is what found it, and saying "square" kept the red cube query off the round can.
- **Results**: Offline check over 10 seeds, 50 objects. Boxes came from MuJoCo's segmentation render, grown by 2 pixels and jittered by up to 3 pixels per side to stand in for VLM box error. Ground truth was used only for scoring.

  | Method | Cube position, median | Pen position, median | Can position, median | Yaw error, median | Misses |
  |---|---|---|---|---|---|
  | HSV | 2.1 to 2.4 mm | missed | missed | 1.0 to 1.4 degrees | 20/50 |
  | Box center, old VLM path | 6.6 to 7.4 mm | 3.0 mm | 5.6 mm | 20 to 37 degrees | 0/50 |
  | GrabCut in box | 1.8 to 2.8 mm | 3.0 mm | 2.5 mm | 0.3 to 1.2 degrees | 0/50 |
  | SAM 2 in box | 2.0 to 2.8 mm | 3.1 mm | 2.7 mm | 0.3 to 1.5 degrees | 0/50 |
  | True object mask | 2.2 to 2.6 mm | 3.9 mm | 2.5 mm | 0.3 to 1.1 degrees | 0/50 |

  SAM 2 matches the true mask, so the remaining 2 to 4 mm comes from projecting onto a single table plane, not from segmentation. The server's box parser was checked on fenced, bare, empty and multi-box outputs, and both coordinate conventions map to the same pixels.

  End to end on Colab, Qwen3-VL 8B and SAM 2.1 large on an L4, same 10 seeds, with the Gemini fallback turned off so a Qwen miss counts as a miss:

  | Setup | Qwen box overlap with true box, median | Position, median | Worst position | Cube yaw, median | Misses |
  |---|---|---|---|---|---|
  | Full frame, old wording, SAM 2 | 0.45 to 0.53 cubes, 0 can | 1.8 to 3.7 mm | 187 mm | 2.6 to 3.9 degrees | 8/50 |
  | Zoomed, new wording, box center | 0.64 to 0.77 | 4.1 to 8.0 mm | 26.6 mm | 20 to 32 degrees | 0/50 |
  | Zoomed, new wording, GrabCut | 0.64 to 0.77 | 1.8 to 3.0 mm | 5.5 mm | 0.3 to 1.2 degrees | 0/50 |
  | Zoomed, new wording, SAM 2 | 0.64 to 0.77 | 2.4 to 3.7 mm | 5.9 mm | 1.6 to 1.8 degrees | 0/50 |

  Pen yaw with the zoomed SAM 2 path stays at 0.4 degrees median. Each object takes about 2.9 s in Qwen and 0.33 s in SAM 2. Grounding runs once per object at the park pose and is cached, so this cost is paid once per step, not inside the 20 Hz control loop.
- **Open**: GrabCut matched or beat SAM 2 here because the sim has flat colors on a plain white table, and SAM 2 should matter more on real camera images with texture and clutter. The object wording still has to describe how the object looks from above, which the task planner could supply per object instead of the fixed mapping in `ground_target_vlm()`. Tall objects still carry parallax from the flat-table projection, and a depth image from MuJoCo or a RealSense would remove it. `--perception` still defaults to `hsv`, which misses the pen and can.

### Challenge 49: Comparing VLM and Decision Models Needs Structured, Paired Results
- **Problem**: Before swapping the VLM (Qwen3-VL-8B vs. Qwen3.5 / Molmo2) or fine-tuning Laya, there was no way to compare configurations. Each run left only `session.txt` and snapshots in the gitignored `data/runs/`, so success rates, Laya confidence, fallback rates and latencies had to be read back out of terminal text, and nothing recorded which model or commit produced a run.
- **Root Causes**:
  1. *No run metadata*: the VLM served on Colab was known only from a startup print, and Laya's checkpoint, the `CONFIG` thresholds and the git state were not saved with the results.
  2. *No episode boundary*: the session loop has no notion of a trial, so a success, a manual reset after a stuck arm and a target switch all looked the same.
  3. *Unpaired scenes and unbounded loops*: the planner never passed `placement_seed` (Ch. 46), so two models were tested on different scenes, and a model that keeps choosing the wrong option could loop forever instead of failing.
  4. *Hidden arbitration*: `ProgressionGuard.choose()` only printed whether Laya, the low-confidence rule fallback or a guard override made the final call, which is the main System 1 metric.
- **Fix Applied**:
  - `src/evaluation/results_logger.py` writes `results/runs/<run>/run.json` (VLM model from the server's `/health`, Laya model id, CLI args, git commit and dirty flag, seed, full `CONFIG`, GPU) and an append-only `events.jsonl` with `episode_start`, `grounding`, `plan`, `decision`, `execution`, `error` and `episode_end`. `results/` is committed, unlike `data/`.
  - Episodes run from the first plan for an instruction to `success` (DONE step), `timeout`, `reset`, `abandoned` or `interrupted`.
  - `--seed` passes `placement_seed` so the k-th reset gives the same layout in every run. `--max_cycles` turns a stuck episode into a `timeout`.
  - `ProgressionGuard.decision_source()` names who decided ('laya', 'fallback_low_conf', 'fallback_unavailable'), and each `decision` event stores Laya's full distribution and latency, the chosen and guard-verified actions, and the telemetry.
  - Simulator truth (object and EEF poses) is logged under `ground_truth` for scoring grounding error and for labelling decisions offline. It is never passed to the VLM, Laya or the controller (takeaway #1).
  - `src/evaluation/summarize.py` groups runs (default VLM × decision model; also perception, tags, commit) and writes `results/summary.csv`, a booktabs `results/summary.tex`, and a Markdown table. Success rates carry 95% Wilson intervals because trials are few.
- **Results**: Verified offline with synthetic runs: the summarizer produced correct counts and Wilson intervals (2/4 → 15–85%), skipped a crash-truncated last line, escaped `%` and `_` in LaTeX, and serialized numpy and NaN values. `decision_source()` matches `choose()` in all three cases. The live loop compiles but has not yet been run end to end with the new logging on Colab.

---

### Challenge 50: Labelling Decisions From Simulator Truth for a Laya Eval Set
- **Problem**: Fine-tuning Laya needs a held-out test set with the right answer for each decision. Hand-labelling every snapshot is slow and inconsistent near the boundaries, and the logged runs could not support automatic labels. `ground_truth` held only poses, so a clamped cube looked the same as a cube the jaws only touch. The plan event stored step names but not the placement targets, and the decision event stored option names but not the criteria text or the state record Laya actually read.
- **Root Causes**:
  1. *Touching is not clamping*: after DESCEND the pre-shaped moving jaw sits at 0.785 rad and can already touch a cube on both sides, so contact with both jaws alone would call that state clamped.
  2. *Grounding error in the targets*: the plan's placement spot comes from grounded positions. Labels built from it would inherit the same grounding error the eval set is meant to expose.
  3. *Object origin is not the grasp point*: the pen's body origin can sit 31 mm from where the jaws hold it, so "object within 30 mm of the spot" failed even with the gripper 4 mm from the target.
- **Fix Applied**:
  - `src/evaluation/sim_truth.py` logs the gripper angle and which objects touch the fixed jaw, the moving jaw and the table. The planner now also logs the parsed skills with each step's placement target, the criteria text and the exact state record, even when Laya is off.
  - `src/evaluation/oracle.py` rebuilds the plan from the true positions at planning time. It finds the skill in progress by scanning back for the latest skill whose end state holds, then picks the step that matches the scene. Clamped means contact with both jaws and a servo angle under 0.65 rad. Lifted means more than 25 mm above the resting height. RELEASE is told apart from LIFT by whether the gripper is nearer the target than the object's starting spot, which needs no threshold. A true step behind the option window becomes RECOVER if it belongs to the same object and REPLAN if it belongs to an earlier one. Any fact within a small margin of its threshold marks the row ambiguous.
  - `src/evaluation/label_decisions.py` turns every logged decision into a row in Laya's `{state, questions, expected, tags}` format, so one file scores zero-shot Laya, a fine-tuned checkpoint and the rule fallback. It prints the class balance, how often the logged decisions matched, per-field VLM perception accuracy and the offset between the grounded and true placement spots.
  - Servo angles measured in scripted episodes: open 1.745 rad, pre-shaped 0.785, clamped cube 0.36 to 0.48, can -0.04, pen -0.173, shut and empty -0.174.
- **Results**: Scripted sim episodes on 5 seeds with the cube, can and pen produced 44 labelled rows. Six faults were injected on top: jaws reopened after GRASP, object dropped in the air, empty close at hover, object moved 8 cm, wrong object picked, and the reference knocked off the table. All 41 rows with a known answer matched. Two first-pass mismatches turned out to be correct labels. A cube clamped by one edge rode 44 mm up the jaws, so it was still in the air at release height and then landed 39 mm from the spot, which is a failed placement. 20 of these snapshots are now regression tests in `src/evaluation/test_oracle.py`, and all 22 tests pass.
  - The same runs exposed a guard bug: the guard turned GRASP into APPROACH in all five nominal episodes. `ProgressionGuard.is_open()` needs at least 0.8 rad, but the pre-shaped jaw sits at 0.785 after DESCEND, and `describe_gripper()` reports the same state to Laya as "CLOSED EMPTY". Live episodes will loop through APPROACH and DESCEND until this is fixed. Fixed in Challenge 51.
  - The live loop compiles with the new logging but has not been run end to end on Colab, so no live rows exist yet.

---

### Challenge 51: Pre-Shaped Jaw Read as Closed, So GRASP Never Ran
- **Problem**: In every nominal episode from Challenge 50, the progression guard turned GRASP into APPROACH right after a successful DESCEND. The arm would go back up, come down again, and repeat, so the live loop could never reach LIFT.
- **Root Cause**: The pre-shape from Challenge 45 leaves the moving jaw at 0.785 rad after DESCEND. `GRIPPER_OPEN_THRESHOLD` was 0.800, so `ProgressionGuard.is_open()` called the pre-shaped jaw closed and the GRASP check sent the arm back to APPROACH. The same cutoff made `describe_gripper()` tell Laya "CLOSED EMPTY" at that moment. When the pre-shaped jaw touched a cube, the servo load reached 0.68 to 0.80 N·m, above `GRIPPER_HOLD_LOAD_MIN`, so `is_clamped()` could also report a grasp that had not happened.
- **Fix Applied**: Lowered `GRIPPER_OPEN_THRESHOLD` and `GRIPPER_CLAMP_MAX` from 0.800 to 0.650 rad in `src/config.py`. Measured angles are open 1.745, pre-shaped 0.785, clamped cube 0.36 to 0.48, can -0.04 and pen -0.173, so 0.65 sits in the gap with margin on both sides. The guard, the state record, `is_holding()` and the keyboard sync all read these two values, so nothing else changed. `GRASP_PRESHAPE_CLOSE_STEPS` has to stay at 5 or below, because 6 steps gives 0.593 rad and would bring the bug back.
- **Results**:
  - In the Challenge 50 scripted episodes, GRASP now passes the guard in 5 of 5 nominal episodes, up from 0 of 5. The guard's final action agrees with the truth labels on 37 of 42 rows, up from 31 of 43. The remaining disagreements come from stale grounding after an object moves and from the guard having no REPLAN check.
  - In a planner-style loop of rule fallback, guard and execution on six cube scenes, three finished end to end in 5 to 8 cycles. Before this fix every episode stalled at GRASP.
  - The other three looped on RECOVER, APPROACH, DESCEND, then a failed GRASP. Two separate causes showed up there, and both are still open. First, the pre-shaped jaw can tip a cube during descent, about 85 degrees in seed 4, which leads to a bad grip and a slip during LIFT. Second, after RECOVER the planner removes the object from `object_poses` but never clears `controller.cached_target_xy`. The re-approach therefore goes back to the cube's old position, 12 mm off, nudges it another 25 mm and closes on nothing. The second cause is fixed in Challenge 52.

---

### Challenge 52: RECOVER Re-Approached a Stale Position, Then Looped on APPROACH
- **Problem**: After any slip or drop, RECOVER never led to a successful retry. In the Challenge 51 loop, every retry ended with a failed GRASP, and episodes ran until the cycle limit.
- **Root Causes**:
  1. *Stale controller caches*: `recovery_reopen()` opened the jaws and rose to hover but kept `cached_target_xy`, the cached waypoints and the vision cache. `approach_pre_grasp()` reuses `cached_target_xy` whenever the target colour matches, so the re-approach went back to where the object used to be instead of locating it again. In seed 4 that was 12 mm off; the descent pushed the cube another 25 mm and the jaws closed on nothing. Only the old `execute_primitive()` path and a full scene reset cleared these caches, and the planner calls `recovery_reopen()` directly.
  2. *Pose never restored in the planner*: on RECOVER the planner removes the object from `object_poses` so that APPROACH locates it again, but it never stored the pose APPROACH found. On the next cycle the guard measured DESCEND against a missing position, a 999 mm error, and sent the arm back to APPROACH every time. My first test harness wrote the pose back itself, which hid this loop.
- **Fix Applied**:
  - `SO101PrimitiveController.forget_target()` clears the cached target, site point, grasp and place waypoints and the vision cache. `recovery_reopen()` calls it after rising to hover, so every caller gets a fresh grounding, and the scene reset in the planner now uses the same method.
  - After an APPROACH step, the planner stores the `target_xy` and yaw it returned in `object_poses`, so the guard and Laya's planar errors use the fresh position.
- **Results**: Same planner-style loop and six cube scenes as Challenge 51, capped at 20 cycles:
  | Version | Scenes finished | After a RECOVER |
  |---|---|---|
  | Before, stale caches | 3/6 | every retry ended in a failed GRASP |
  | Controller fix only, no pose update | 3/6 | APPROACH repeated until the cycle limit |
  | Both fixes | 5/6 | seeds 4 and 5 recovered from a slip and finished in 10 and 14 cycles |
  - The remaining scene, seed 0, recovered twice but lost the cube during TRANSPORT and LOWER each time, the transport loss already noted in Challenge 47. The labeller tests still pass, 22 of 22.
  - The same seed gave different trajectories in separate runs. `Lift` defaults to `initialization_noise="default"`, which adds unseeded 0.02 rad noise to the arm's starting joints, so `--seed` repeats the object layout but not the arm's start. Confirmed and fixed in Challenge 53.

---

### Challenge 53: Getting the Live Loop Ready for Eval Collection: Repeatable Seeds, Probe Faults, Unattended Episodes
- **Problem**: Collecting the eval set needed three things the planner did not have. Runs on the same seed were not repeatable, nominal runs give almost only "continue with the current step" decisions, and every episode needed a person to reset the scene and type the next instruction.
- **Root Causes**:
  1. *Unseeded arm noise*: `Lift` adds 0.02 rad of unseeded Gaussian noise to the arm's starting joints on every reset. Two runs of seed 4 started up to 0.03 rad apart and ended a pick 4.5 mm apart.
  2. *Restoring the state was not enough*: my first probe restore used `mj_setState` on the integration state and then `mj_forward`. Even an empty probe with no fault then changed the episode by 17.5 mm. After `mj_step` the derived fields such as `site_xpos` are one step stale, the controller reads the gripper position from them, and refreshing them alone tipped a later LOWER branch.
  3. *REPLAN only checked the current skill*: with the reference knocked off the table during PICK, the labeller said "continue LIFT", although the REPLAN criterion covers any object the plan still needs.
  4. *Idle loop drove the gripper*: between decisions the main loop sends the keyboard driver's binary open or closed command, decided from the servo angle, so the pre-shaped jaw reopened while the VLM was thinking.
- **Fix Applied**:
  - `initialization_noise=None` in `create_environment()`. Two runs of the same seed now match exactly.
  - `src/evaluation/perturbations.py` adds probe faults. Before a decision, with chance `--perturb` and at most `--perturb_max` per episode, the planner saves all of `MjData` with `mj_copyData`, plus the gripper's integrated command, the controller caches and the vision cache. It injects one fault, logs one decision with a `perturbation` field, and copies everything back. The probed decision is never executed. Seven faults: a step done but not recorded, jaws reopened after GRASP, arm raised after DESCEND, jaws closed empty at hover, object dropped in transport, object moved 6 to 10 cm, and the reference knocked off the table. Probe decisions do not count toward `--max_cycles` and are left out of the `summarize.py` episode metrics.
  - The labeller now returns REPLAN when any object or reference the rest of the plan needs is off the table.
  - `--episodes N` runs unattended: after a success, timeout or rejected plan it resets to the next seeded layout, takes the next `--instruction`, and exits after N episodes. Three failed queries in a row stop the run. `--no_keyboard` turns off the global key listener, which would otherwise react to typing in any window. Stdout and stderr replace characters they cannot encode, so a redirected run on Windows no longer crashes on the banner's emoji.
  - The keyboard driver now holds the controller's last gripper command, with 0 meaning hold, instead of re-deriving open or closed from the servo angle.
  - Added after the live test below: at most one probe per plan step per episode, since repeated probes of the same state gave near-identical rows. In unattended runs, a step that fails three times in a row ends the episode as abandoned.
- **Results**:
  - Probe test on three scripted episodes: 34 probes, and every one produced its target class: next 8, redo 8, RECOVER 6, REPLAN 6. The restored state matched the saved one exactly every time, and all three episodes ended identically with and without probes. Before restricting `drop` to TRANSPORT, two drops at LOWER and RELEASE landed the object on the spot, which the labeller correctly called a finished placement.
  - Gripper during a 60-step wait before each step, 24 cube picks plus 4 pen and 4 can: closing under the old 0.8 cutoff gave 20/24 cubes, reopening under the new cutoff 19/24, and holding the last command 18/24. All gave 4/4 for the pen and can. These are within noise, so reopening during the wait does not measurably hurt the grasp. I kept the hold because it leaves the gripper as the decision's camera views and telemetry showed it.
  - Labeller tests: 23 of 23 pass, including a new REPLAN case.
  - Live smoke test on Colab with Qwen3-VL-8B, zero-shot Laya, VLM grounding, seed 100, two unattended episodes and probes at a 0.4 chance:
    - The VLM planned both tasks correctly, and the session reset, switched instructions and closed itself after two episodes.
    - Episode 1 lifted the red cube, but it slipped out during the VLM wait and bounced to 0.44 m from the base, outside reach and outside the grounding workspace. RECOVER and the re-grounding from Challenge 52 ran, APPROACH correctly found nothing, and the episode timed out after 13 identical APPROACH cycles. That is what led to the three-failure rule above. Episode 2 picked the green cube successfully.
    - All 31 logged decisions were labelled, none skipped. The 6 probes all produced their target class: next 3, redo 2, RECOVER 1.
    - Against the labels, zero-shot Laya was right on 6 of 30 non-ambiguous rows, following the plan on 24, and the guard's final action on 28.
    - The VLM's perception fields matched the truth on 70 to 77% of rows, and the errors cluster in the pre-shape and hover states. At hover with open jaws, the arm hides the cube in the top view, and the VLM reported it clamped and lifted. It also missed a held, lifted cube at DONE. The images match the truth, so these are real VLM errors.
    - Not yet tested live: the one-probe-per-step limit and the three-failure rule, which were added after this run.

---

### Challenge 54: Headless Collection of Laya Training Data
- **Problem**: Laya's training data should come from the same pipeline as the eval set, with real VLM perception, and in much larger volume. The planner needed a viewer window and a keyboard, ran one fixed instruction, probed at most once per step, and stopped after three failed queries, so a long run on a faster Colab GPU could not run in the background.
- **Fix Applied**:
  - `--headless` runs with no viewer window and no keyboard listener. The cameras still render offscreen for the VLM, and the 20 Hz pacing is kept so the timing matches the eval runs.
  - `--random_instructions` samples a pick or pick-and-place task over all objects and relations for each episode, with varied wording and the same sequence for the same seed.
  - `--perturb_per_step` allows several probes at one step, each with a different fault.
  - `--snapshots jpg` or `none`, since a PNG snapshot per decision is about 500 KB.
  - Failed VLM queries are retried with a pause that grows to 60 s, up to `--max_errors`, by default 10 in a row.
  - `label_decisions.py --disjoint-from` drops training rows from any scene the eval set uses.
  - `launch_vlm.py --gpu` and `--high-mem` choose the Colab machine.
- **Results**: Headless start-up was checked offline, with no window or banner, as were the instruction sampler and the overlap filter, and the labeller tests still pass. On 2026-11-25 Colab answered "Service Unavailable" for A100, A100 high-RAM and G4, and no session was created, so the live test ran on an L4. It is not yet known whether this is GPU capacity or a limit on the account.
- **Problem found in the first L4 test**: The second episode, a soda can placed right of the red cube, timed out. While the VLM was thinking, the arm drifted 47 mm sideways and sank 41.5 mm. The idle loop holds the arm with the keyboard device's joint targets, and the device clamps them to its own joint limits. Those limits were narrower than the controller's, with the elbow at -0.5 rad against -1.5 rad, so every idle tick pulled the arm towards the narrower range. The guard then sent APPROACH 23 times in a row, each one "succeeded" and the arm drifted off again, until the can was knocked onto the floor.
- **Fix Applied**:
  - The device now takes the controller's joint bounds when the controller is created. Offline, the idle drift went from 47 mm to 0.0 mm.
  - An unattended episode now ends as abandoned when any step runs three times in a row, whether it reported success or not. Before, only failed steps were counted, which is why the APPROACH loop above never stopped.
- **Problem found in the second L4 test**: All 3 episodes succeeded, and all 21 probes landed in the class their fault aims for. But VLM perception dropped from 70 to 77% correct in the windowed test to 31 to 48%. The images were correct. The cause was the text: the perception prompt carried the task instruction, and under "Lift the blue cube" Qwen answered CLAMPED and LIFTED_WITH_OBJECT 14 of 17 times, once with the arm parked 472 mm away. Gripper status was right 6 of 14 times under "Lift the blue cube" and 2 of 11 under "Lift the yellow pen", against 12 of 17 under "Put the soda can to the right of the red cube". The windowed test only used "Pick up" and "Put" wording, so it never showed this.
- **Fix Applied**: The perception prompt no longer includes the instruction. It names the focus object and, when there is one, the reference object. The planner still gets the instruction. This fix has not been run against the VLM yet.
- **Timing on the L4, with dense probes**: 2.6 to 3.8 minutes per episode, 11 to 17 decisions each with 6 to 9 of them probes, and about 10.7 s per decision, nearly all of it VLM perception. That gives about 15 labelled rows per episode, so 500 episodes take about 25 to 30 hours on an L4.

### Challenge 55: Choosing the VLM Backbone Before Collecting Laya Data
- **Problem**: Laya learns from the state record, which is built from the VLM's perception, so the training data carries that model's mistakes. Collecting 500 episodes with one VLM and then switching would mean collecting again, at 25 to 30 hours on an L4 each time. The backbone has to be picked first. Comparing models by running the arm once per model would cost a full collection each, and different runs would see different states, so the comparison would not be fair.
- **Approach**: Record one benchmark run, then replay its saved frames through each candidate offline and score them against simulator truth. Every decision already saves the side and top views, and the run log holds the truth record, so the arm never has to move again. The candidates are Qwen2.5-VL-7B as the earlier baseline, Qwen3-VL-8B as the current default, Cosmos-Reason2-8B, which is Qwen3-VL-8B with NVIDIA's physical reasoning training on top and so isolates the effect of that training, and Molmo2-4B, a different family that is strong at pointing and smaller.
- **Fix Applied**:
  - `src/evaluation/replay_vlm.py run` sends each labelled decision's saved views through the live perception prompt, with the same focus and reference object, and scores each visual state field against the oracle's perception truth. It also replays grounding: the overhead view saved with each plan, taken with the arm parked, goes through the live grounding path with workspace zoom, SAM 2 mask and contour centroid, and is scored as planar error to the true object position. Rows are appended as they finish, so a dropped Colab session resumes where it stopped. Each row also stores the state record Laya would read with that model's perception, so Laya can later be scored per backbone.
  - `replay_vlm.py report` compares every replayed model on the rows they all finished, with Wilson intervals, accuracy by true gripper status and arm relation, grounding error by object, and latency per query. A "live" row shows what the model logged during the run itself.
  - `launch_vlm.py --model` picks the model to serve and passes the Hugging Face token from the gitignored .env through a file on the VM, never on a command line. Cosmos is gated and needs the token.
  - The server now has a Molmo branch. Molmo 2 needs its own modelling code and transformers 4.57.1, and it answers grounding queries with points rather than boxes, so the server turns its point into a SAM 2 mask and returns the mask's box. The client handles that exactly like a Qwen box. Cosmos uses the Qwen3-VL code path unchanged, and any reasoning block it writes is stripped before the answer is parsed.
  - The labeller now records each decision's focus and reference object, which the replay needs to rebuild the prompt.
- **Results**: Checked offline against a mock server: the full replay over the smoke-train run, resuming after an interrupted run, and the report across two models. The live row reproduced the Ch. 54 perception numbers, 48% for gripper status and 31% for arm relation, so the scoring matches the labeller. The Molmo point parser and the reasoning stripper were tested on sample outputs. Nothing has run on Colab yet, so Molmo loading and SAM 2 point prompts are untested on a GPU. The benchmark run should be recorded with `--snapshots png`, since JPEG frames differ slightly from what the live model saw.
- **Problem found in the first benchmark run**: The Colab VM was reclaimed 20 minutes in, during episode 4. The launcher's keep-alive was one long `colab exec` cell started as a detached process, and its local log shows a single heartbeat at 15:59 and nothing after. The last good VLM answer came at 16:21:27, 22 minutes later, which matches Colab's idle limit. The earlier smoke runs were about 10 minutes long, so they never showed it. The planner then kept going: with the tunnel down the client returns nothing instead of raising, so each failure went down the "no usable visual state" path, which reset the error counter and retried at once. `--max_errors` never fired, three more scenes were spent as timeouts and abandons, and grounding quietly fell back to Gemini.
- **Fix Applied**:
  - The launcher now stays in the foreground after launch and sends a short `colab exec` heartbeat every 4 minutes, also during the model download wait. Each beat reports whether the server is alive, and the loop says so at once when the server or the session is gone. `--keepalive` re-attaches it and `--no-keepalive` skips it.
  - As a more reliable option, `colab/vlm_server.ipynb` serves the same server from the Colab web page. A running cell in an open tab is how Colab expects to be used, so idle reclaim does not apply. It embeds `vlm_server.py`, so nothing has to be uploaded, and `colab/make_notebook.py` rebuilds it after server changes. The HF token comes from Colab Secrets.
  - A perception or planning query that returns nothing now counts toward `--max_errors`, with the growing pause, and the run stops when the limit is reached. A failed planning call no longer abandons the scene. Checked offline against a mock server that answers every query with a 502: the run stopped after three failures without using a scene.
- **Perception with the instruction removed**: The 100 decisions before the crash give 50% for gripper status, 48% for arm relation, 52% for object grasped and 45% for object on table, so removing the instruction did not bring Qwen3-VL back to the 70 to 77% of the windowed test. The errors lean one way: an open gripper was read as CLAMPED 32 of 55 times, and the arm was called LIFTED_WITH_OBJECT 22 times while it was away from or hovering above the object. The model sees a held object that is not there. This is the strongest reason so far to compare backbones before collecting Laya data.

### Challenge 56: Episodes Counted as Successes When the Task Was Not Done
- **Problem**: The first full benchmark run, 20 episodes of Qwen3-VL-8B with the rule fallback, reported 14 successes. Three of them were not real. In episodes 6 and 12 the soda can reached the right spot but ended up lying on its side, 21 mm below its resting height. In episode 18 it was leaning against the green cube, 6.5 mm low.
- **Root Cause**: An episode is a success when its DONE step runs. For a PICK task DONE checks that the object is still clamped and lifted, but for a PLACE task it returns success without checking anything. RELEASE only compares the object's position on the table to the placement point, using the overhead camera, so a can knocked over at the right spot passes.
- **Fix Applied**:
  - `src/evaluation/task_check.py` scores the end of every episode from simulator truth. The task comes from the instruction text, and falls back to the VLM plan when the text does not parse, so a plan that misreads the instruction also fails. A pick passes when the object touches both jaws and sits at least 25 mm above its resting height. A place passes when the object is released, within 4 mm of its resting height, at least 20 mm past the reference in the requested direction, within 45 degrees of that direction, and not far away.
  - `summarize.py` now only counts a reported success that passes the check, and shows the rest in a "False success" column. `--per-episode` prints the reported outcome next to the check for every episode.
  - `episode_end` now logs the final simulator state. Older runs are scored from the state logged with their last executed step.
  - `test_task_check.py` covers instruction parsing and the pass and fail cases, using end states from the benchmark run.
- **Results**: The benchmark run drops from 14 of 20 to 11 of 20, with 3 false successes. Picks were 9 of 9 and places 2 of 11. Episode 16 timed out with the red cube actually to the right of the green cube, so the check also shows tasks the loop finished without knowing.

### Challenge 57: Clamped Objects Slipped Out While the VLM Was Thinking
- **Problem**: In the same benchmark run, 4 of the 6 failed episodes started with the guard sending RECOVER while the object was still in the gripper. When the decision query started, the telemetry showed a firm clamp, for example a servo angle of 0.36 rad and a load of 3.35 N*m. About 10 s later, when the VLM answered, the servo read -0.174 rad, which means the jaws had closed on nothing. RECOVER then opened the jaws in the air, and in episodes 19 and 20 the cube landed outside the reach region, so APPROACH failed three times and the episode was abandoned. This happened 12 times across episodes 3, 11, 14, 16, 19 and 20.
- **Root Cause**: The main loop keeps stepping the simulation while a VLM query runs in the background, about 200 steps per query at 20 Hz, and the idle loop holds the last gripper command, which after a grasp is "close". The position actuator stays saturated at its 3.35 N*m force limit, and over that many steps the cube creeps in the hinged jaw until it squeezes out. The controller's own holds last 15 to 35 steps, so they never showed it, and `noslip_iterations` only slows the creep. I reproduced it offline by replaying the benchmark scenes with their logged grounded poses and idling for 220 steps after GRASP and LIFT. The cube dropped in episodes 5, 14, 19 and 20. In episode 16 it stayed in, but the jaw opened to 0.69 rad, past the 0.65 rad cutoff, so the guard would also have called it unclamped. The stepping during the wait caused two more problems. The decision was applied to a later state than the one the VLM saw and the simulator truth recorded, and the number of physics steps depended on VLM latency, so a run with Laya would not have been paired with a run without it.
- **Fix Applied**: Unattended runs now freeze the physics while a VLM query is pending. The scene the VLM saw is the scene the decision acts on, and VLM latency no longer changes what happens. Interactive sessions keep stepping so the keyboard and mouse still move the scene.
- **Results**: Checked offline by running the real planner loop on the benchmark seed with a stub VLM that waits 10 s per perception call and plans from the instruction text, with HSV grounding and no probes. The 4 cube episodes all succeeded and passed the simulator check, with no RECOVER in 23 decisions. The object stayed clamped through all 10 decision waits where it was held. That includes episode 4, placing the blue cube to the right of the green cube, which timed out in the benchmark after the cube dropped. The first episode was a pen task, which HSV cannot ground, so its plan was rejected. This has not been run against the real VLM yet, and the benchmark has to be recorded again on this code before it is compared with Laya.

### Challenge 58: One VLM for the Rest of the Project, and Code Ready to Compare Setups
- **Problem**: With about two weeks left, three things stood in the way of the final experiments. The plan from Challenge 55 was to benchmark four VLMs on replayed frames before collecting any Laya data, which would have cost several Colab sessions. The repo carried a full copy of robosuite, 1,369 tracked files of which about 30 were ours, so it was hard to see what the project had actually changed in the simulator. And the live loop was a single 970-line function with about 15 nested closures sharing state, so adding a second setup to compare against step mode meant editing that one function.
- **Root Cause**: The vendored robosuite was a GitHub snapshot slightly newer than the 1.5.2 release, plus our own edits: the SO-101 robot, gripper and meshes, their registration in robosuite's package files, `noslip_iterations="5"` in robosuite's own `base.xml` from Challenge 45, and wider spawn ranges in `lift.py` that only the old single-cube scene used. None of these had to live inside robosuite. Version 1.5.2 has public `register_robot_class` and `register_gripper` hooks, and the solver option can be set on the scene's own XML.
- **Fix Applied**:
  - *One VLM, picked without a benchmark*: Qwen3.5-9B. It is Apache 2.0 and not gated, about 20 GB in bf16 so it fits an L4 next to SAM 2, and it uses the same processor and the same 0 to 1000 box format as Qwen3-VL, so the server needed only small changes. Its model card reports 55.5 on ERQA, 83.0 on EmbSpatialBench, 58.5 on RefSpatialBench and 89.7 on RefCOCO. The robotics-specific option, NVIDIA's Cosmos-Reason2-8B, is a post-trained Qwen3-VL-8B, and its own card shows a robotics average only 3.8 points above that base, a tie on ERQA at 44.0, and a drop on Where2Place from 53 to 50. It is also gated and tuned for long reasoning outputs. The two cards use different evaluation setups, so these numbers only point in a direction. NVIDIA's newer Cosmos 3 starts at 16B, too large for an L4. If Qwen3.5 turns out too slow on Colab, `VLM_MODEL_ID=Qwen/Qwen3-VL-8B-Instruct` goes back to the model every earlier run used, with nothing else changed.
  - *Server*: Qwen3.5 thinks before it answers by default, so the chat template now gets `enable_thinking=False`. Images are pre-resized on the 32 pixel grid that Qwen3-VL and Qwen3.5 use. The old 28 pixel grid shrank every 512 pixel view to 504 pixels before the processor scaled it back up. Image limits go through the processor's `size` argument, since `min_pixels` and `max_pixels` stop working in transformers 5.23. `flash-linear-attention` is installed for Qwen3.5's linear-attention layers, a warm-up generation at start-up stops the server with a clear message if those kernels fail, and `launch_vlm.py --no-fast-kernels` falls back to the PyTorch path. The Molmo branch, the Gemini backend and `replay_vlm.py` are gone. The plan parser also reads steps written as text, such as "PICK green_cube", and the planning prompt now shows one worked example.
  - *robosuite from PyPI*: `ddvla/sim/so101.py` registers the arm and gripper with stock robosuite, their meshes moved to `ddvla/sim/assets/so101/` with five duplicate gripper meshes dropped, and the scene sets `noslip_iterations` itself on every model load. The single-cube scene is gone.
  - *Code layout*: everything moved into the `ddvla` package with one folder per job. The loop is a `Session` class, object grounding moved out of the controller, which went from 1,195 to 682 lines, every prompt lives in `ddvla/vlm/prompts.py`, and a mock VLM runs the whole loop offline. Runs record `"mode": "step"`, so later setups can be grouped apart in `summarize.py`.
- **Results**:
  - Behavior did not change. Before touching anything, two runs of the old code on the same seed matched exactly, so the loop is deterministic. With probes on, the new code on stock robosuite 1.5.2 then wrote the same event logs as the old code on the vendored copy for seeds 7 and 11: all 68 and 119 events matched, down to full-precision gripper positions.
  - The test suite grew from 37 to 50 tests and passes in about 6 seconds.
  - A run with the viewer open confirmed the offscreen cameras still render correctly, with HSV grounding errors of 2.2 to 3.6 mm. That episode timed out because the green cube slipped out during TRANSPORT three times, the transport loss from Challenges 45 and 47.
  - Laya still loads and answers through the new client. For a gripper aligned above the cube, zero-shot Laya chose GRASP at 0.35 over the correct DESCEND at 0.20, the off-by-one error from Challenge 44.
  - A local test on the laptop GPU with Qwen3.5-2B, which shares the 9B's architecture, processor and box format, ran the server's code end to end. No answer contained thinking text, perception JSON parsed, and VLM grounding through the real client found all five objects within 0.6 to 9.5 mm, the pen and can included. Its first plan came back as text steps, which led to the parser change and the prompt example; with both, the next plan parsed. Without the fast kernels, a 582-character plan took 12.9 s and a perception answer 15.7 s.
  - Not yet run: Qwen3.5-9B on Colab. Its first session should be a short smoke test.

### Challenge 59: Setups C and D, the Decision Layer Picks Each Move
- **Problem**: The team wanted Laya to do more of the work: choose which direction to move instead of which plan step to run, with the VLM describing the scene once instead of every cycle. Two setups had to be built on the same code as step mode, which is setup A: setup C, where Laya picks each move, and setup D, where a hand-written rule picks it from exactly the same inputs, as the reference C is measured against. The first version of D failed in ways step mode never did. Descents stalled about 10 mm high with a jaw on the cube, and held cubes were thrown out of the jaws while carried. Setup C then needed a fine-tuned Laya, and the first checkpoint never chose MOVE_UP, so it could not lift anything it grasped.
- **Root Causes**:
  1. *No settle or correction at the end of a move*: straight moves down ended 4 to 7 mm off sideways because the joint controller lags behind the commanded path. Step mode's DESCEND settles and corrects that once at the bottom; the first straight-move code did not, so the open jaws caught the cube.
  2. *Wrist on the other branch*: the IK's yaw objective treats both jaw directions alike. After a chain of small moves from the ready pose, the wrist roll ran into its 2.8 rad joint limit on the branch opposite to step mode's. The jaws ended 8 degrees off the cube faces, and the 4 mm jaw offset from Challenge 45 pointed the wrong way, so the fixed jaw landed on the cube.
  3. *Elbow jumps and wrist spins while carrying*: near the edge of the reach at carry height, straight moves solved waypoint by waypoint let the IK jump to the other elbow configuration, 0.7 rad at the shoulder within one short segment. Re-seeding the wrist roll mid-carry also spun it half a turn whenever step mode's roll rule wrapped at plus or minus 2 rad. Both shook the cube loose.
  4. *Laya never saw step mode's numbers*: Laya fits every option of a question into a 192-token budget and cuts each option to 35 tokens when five options do not fit. Step mode's option texts were 36 to 63 tokens, so the numeric conditions at their ends, such as "planar error under 25 mm, EEF Z near 0.96 m", were cut on every call. This likely contributed to the off-by-one choices of Challenge 44.
  5. *MOVE_UP shared no words with the record*: the first fine-tuned checkpoint matched the rule on 87.6% of held-out synthetic rows and 84.5% of real states, but on none of the rows whose answer was MOVE_UP. Every other option reuses the words of the record lines it depends on, while MOVE_UP read "the gripper must rise to lift the held object or to clear the table", which shares nothing with "closed on the red cube" or "6.5 cm below the hover height". The synthetic rows also drew the just-grasped state with offsets of up to 25 cm, while in a live run the gripper is lined up at grasp height when the jaws close. Right after a grasp the model answered CLOSE again, which changes nothing, and three such moves end the episode.
- **Fix Applied**:
  - `ddvla/decision/direction.py`: nine moves (forward, back, left, right, up, down, close, open, done), a `MoveState` that both setups read, the rule for setup D, and for setup C the same facts as a short text record with nine short options. The options take 158 tokens and the whole question 187 of Laya's 192, so nothing is cut. A goal tracker follows the plan from telemetry and checkpoint results.
  - `ddvla/runtime/direction_session.py`: plan and ground once, then one move per decision. The VLM is used again only at checkpoints: after a release to check the placement, after a grasp that closed on nothing, and after a drop. A DONE guard rejects DONE before the plan is finished. `--explore` adds random moves for training data. Every decision logs what the rule would have chosen and the simulator truth.
  - Controller: straight moves settle and correct once, like DESCEND. For moves with open jaws, the wrist roll starts from the branch step mode uses. The IK pays a small cost for joint change along a move. Carrying moves sideways go joint-space to a pose solved from step mode's seed, on whichever wrist branch is nearer, and lifts and lowers keep the wrist branch. Step mode's own motions are unchanged.
  - Step-mode options rewritten so every option window fits Laya's budget; `tests/test_laya_budget.py` checks this with Laya's tokenizer for every window of several plans.
  - Labels and training: `label_moves.py` gives each decision a rule label and a simulator-truth label, `synth_moves.py` writes balanced synthetic rows in seconds with no simulator or VLM, `finetune.py` wraps `laya.train.finetune`, and `score_laya.py` scores any checkpoint. Every episode now logs its VLM calls, and `summarize --group-by setup` puts the setups side by side.
  - MOVE_UP now reads "the jaws are closed on the object to pick up, or the gripper is below the hover or carry height and over 0.8 cm from the target", which is the rule's own condition in the record's words. The four sideways options were cut down to the record's phrases, such as "the target is mostly farther from the robot", to make room. Synthetic grasp states are now lined up within 6 mm and mostly at grasp height, as in a live run, and make up a third of the MOVE_UP rows.
  - Fine-tuning on the 8 GB laptop GPU uses micro-batch 1 with 16-step gradient accumulation.
  - Direction mode stops with an error when `--decider laya` cannot load Laya, instead of quietly letting the rule decide, which would turn setup C into setup D. A DONE that the guard rejects now counts toward the idle limit, so a decider that keeps answering DONE ends the episode instead of looping until `--max_cycles`.
- **Results**:
  - Step mode did not change: after the controller refactor, the seed 7 regression still matched the original event log exactly.
  - Setup D now descends to 0.877 m, the same height as step mode, with the same arm configuration to three decimals.
  - Same 7 scenes, mock VLM, HSV grounding, the rule deciding in both: setup A verified 3 of 7 successes with 2 false successes, and used 10.4 decisions, 11.4 VLM calls and 16 s per episode. Setup D verified 4 of 7 with no false successes, and used 24.9 decisions, 1.0 VLM call and 19 s per episode. At the 11 s per VLM call measured on an L4 in Challenge 54, setup A would spend about two minutes per episode waiting for the VLM, and setup D about ten seconds.
  - The remaining failures in both setups are cubes slipping out while carried. On the scene step mode reported as a success, it lost the cube twice before its final placement, which then failed the simulator check. Challenge 60 fixes the slipping.
  - On 174 live decisions from setup D, the rule on perceived inputs agreed with the rule on simulator truth 158 times, 91%. The rest are perception-limited: grounding errors of a few mm near the 5 mm alignment tolerance.
  - Zero-shot Laya chose the right move on 35 of 180 held-out synthetic rows, 19%, mostly by answering MOVE_FORWARD.
  - Fine-tuning on the laptop: at micro-batch 4 the run reached step 100 in 12 minutes, then slowed to a crawl once the GPU memory spilled into system RAM, and was stopped after about 21 hours. With `--freeze_encoder` the loss was still 2.0 to 3.1 after 300 steps, no better than guessing among nine options. Micro-batch 1 fit at about 7.9 GB. 2,000 rows took about 30 minutes and 3,000 rows about 50, counting the evaluations before and after training.
  - The first checkpoint, 2,000 rows with the old MOVE_UP text: 788 of 900 held-out synthetic rows, 87.6%, and 147 of 174 real states, 84.5%, with MOVE_UP at 0 of 100 and 0 of 22.
  - After the fix, 3,000 rows: 863 of 900 synthetic rows, 95.9%, and 163 of 174 real states, 93.7%, with MOVE_UP at 92 of 100 and 21 of 22. A decision took a median of 46 to 49 ms on the laptop GPU.
  - Setup C on the same 7 scenes verified 5 of 7 successes with no false successes, and used 16.6 decisions, 1.0 VLM call and 14 s per episode. Every decision was Laya's, it matched the rule on 112 of 116, and the guard never had to reject a DONE.
  - Seven episodes cannot separate C from D: the 95% intervals are 36 to 92% for C and 25 to 84% for D. Four episodes were identical move for move. The gap is seed 7's third episode, where both setups had dropped and regrasped the cube once. Laya then chose back where the rule chose right, with 0.33 confidence, so C made the same two carry moves in the other order. Its placement missed by 31.8 mm and the retry landed, while D's missed by 55.7 mm, and D dropped the cube three more times and lost it.
  - Both setups lost seed 11's third episode the same way. After a drop, the descent onto the cube stalled 13 mm above the grasp height, just outside the 12 mm band that counts as at grasp height, probably on the tipped cube, and three MOVE_DOWN moves in a row changed nothing.

---

### Challenge 60: Cubes Slipping Out of the Jaws While Carried
- **Problem**: Carried cubes slipped out of the gripper in every setup. On 18 cube place tasks, setup D dropped the cube 17 times in 10 episodes, and step mode lost it 19 times, 15 during TRANSPORT and 4 during LOWER, which set off 21 RECOVER decisions. Challenges 45 and 57 had slowed the creep with `noslip_iterations` and by freezing the physics during VLM waits, but direction mode holds the cube through many more control steps than step mode, so the losses came back.
- **Root Causes**:
  1. *Convex hulls instead of finger faces*: MuJoCo collides a mesh as its convex hull. The fixed jaw is part of the wrist bracket, and the bracket reaches across the gripper's center about 2 cm above the grip site, so its hull has a slanted face running from there to the finger tip, straight through the jaw gap. The swing jaw's hull is slanted the same way. Instrumented carries showed both jaws touching the cube only along its top edge, 17 to 22 mm above its center on a 40 mm cube, with contact normals tilted 25 to 30 degrees downward. The real finger faces sit 43 mm apart at that jaw angle, so the real jaws would not have touched the cube yet.
  2. *A saturated squeeze through tilted contacts*: the gripper is a position servo commanded fully closed, so it squeezes at its 3.35 N*m limit, about 100 N on the cube. With the contacts tilted, part of that force pushed the cube down and out, and friction had to carry 20 to 80 N sideways to hold a 0.6 N cube. MuJoCo's soft friction creeps under a steady sideways load, which is the slow creep Challenge 57 saw.
  3. *Pivoting on two edge points*: hanging from two points on its top edge, the cube could swing about the line between them. Its tilt grew from 6 to 50 degrees over one carry before it rotated out.
  4. *Release height from the wrong reference*: once the jaws gripped the faces, the swing jaw pushed the cube down as it closed and the arm yielded, so the grip site ended 7 to 13 mm above the commanded grasp height. The release height, the nominal grasp height plus 5 mm, then put the held cube's bottom under the table surface, and descents stalled just above the height where OPEN is allowed.
- **Fix Applied**:
  - `ddvla/sim/assets/so101/gripper.xml`: each jaw collides through a flat box pad on its finger's inner face instead of its mesh. The pads were placed from the mesh vertices and match the real faces within 2 mm on the fixed jaw and 3 mm on the swing jaw. The visual meshes, friction and contact stiffness are unchanged, and the servo body keeps its own collider above the gap.
  - Controller: `grip_z` records the grip-site height when the jaws close on an object, and every release goes to `grip_z` plus 5 mm, so the object is set down 5 mm above the surface it came from. Step mode's TRANSPORT and LOWER and direction mode's place goal both use it.
  - `synth_moves.py`: place states draw the release height from the same range, 0 to 15 mm above the nominal one, and 30% of carrying states are lined up near the release height. Before this, only 30 of 328 OPEN training rows were releases; the rest were reopening after an empty grasp. Laya was fine-tuned for one more epoch on the new rows, continuing from the Challenge 59 checkpoint with `--base`, because that checkpoint answered MOVE_UP with 0.97 confidence at the higher release heights and lifted the cube again instead of opening.
  - `tests/test_sim.py` grasps a cube, lifts it, holds it for 200 control steps, and fails if it moves more than 1 mm in the jaws.
- **Results**:
  - Holding a lifted object still for 400 control steps, 20 s: cubes moved 0.0 mm in all three scenes, against up to 2.8 mm and one drop before. The soda can moved 1.2 to 2.1 mm, about as before, and the pen 0.0 mm, as before.
  - Same 18 cube place tasks, setup D: drops went from 17 to 0, verified successes from 10 to 16, false successes from 4 to 0, and the episodes took 17.2 decisions and 15 s instead of 29.8 and 25 s.
  - Step mode on the same tasks: no object lost against 19, no RECOVER against 21, 15 verified successes against 13, no false successes against 2, and 8.0 decisions per episode against 14.4.
  - Every failure left in these runs is a placement spot the planner moved onto another object. When a spot falls outside the reach region, `compute_place_xy` pulls it back inside, warns if it is now too close to an object, and continues. That happened in both "behind the red cube" tasks of the standard 7 scenes and in 2 of the 18 batch tasks in setup D, 3 in step mode. The descent then stops on the other cube.
  - Laya: a fresh retrain on the new rows, one epoch from the published model, reached only 89.0% on held-out synthetic rows, with 49% of MOVE_UP rows and 7 of 24 real releases right. Continuing the Challenge 59 checkpoint for one epoch on the new rows reached 97.6% on held-out synthetic rows and 506 of 521 real states from setup D runs on the fixed gripper, 97.1%, with all 24 releases and all 59 MOVE_UP states right.
  - With that checkpoint, on the same 18 batch tasks: step mode verified 15 with 8.0 decisions and 9.0 VLM calls per episode, setup C verified 16, and setup D 16. C and D both took 17.2 decisions and one VLM call per episode. Every setup C decision was Laya's, 99% matched the rule, and a decision took a median of 60 ms. No setup had a false success or a drop. On the standard 7 scenes all three verified 5 of 7.
  - Running five Laya sessions at once on the 8 GB laptop GPU put the NVIDIA driver into an error state within minutes, about 1,080 driver errors over 85 minutes, and ended in a Windows bugcheck, VIDEO_DXGKRNL_FATAL_ERROR. Two at a time ran cleanly every time, and three ran without errors but at about 350 ms per decision.

---

### Challenge 61: Typing a Task at the T Prompt Fired Session Commands
- **Problem**: In an interactive session, T opens a terminal prompt for a custom task. The letters of the task itself also acted as session keys, so typing "Put the green cube to the left of the blue cube" would have queued a plan, reopened the prompt on every T, and toggled the gripper on every space and G. Q would reset the scene and the digits 1 to 5 would start a new pick.
- **Root Cause**: The keyboard listener from `pynput` is global and kept handling keys while `input()` waited for the task, so every keystroke set a command flag that the session acted on as soon as the prompt returned.
- **Fix Applied**: `SO101Keyboard.paused()` ignores every key while the prompt is open and clears anything requested during it, and the session wraps the prompt in it. `tests/test_keyboard.py` types a full instruction while paused and checks that no command fired. The README has a new section, "Trying your own tasks", with the phrasing the offline planner understands.
- **Results**: All 83 tests pass. The keys still act as commands outside the prompt, which the same test checks.

---

### Challenge 62: First Colab Run of Qwen3.5-9B in All Three Setups
- **Problem**: Challenge 58 made Qwen3.5-9B the project's VLM without running it on Colab, and setups C and D had only run offline with the mock VLM and color grounding. Before any Laya data is collected, the whole pipeline needed one short run against the real model. Two launch problems came first. The first `colab new` failed and showed only "Exit code 1". On the second try the server loaded, but the launcher kept waiting for a tunnel URL that never came.
- **Root Causes**:
  1. *Cloudflare refused the tunnel*: trycloudflare.com answered the quick tunnel request with HTTP 429, "Tunnelstore request failed", and cloudflared exited. A Colab VM shares its address with many other users, so the limit is probably per address. The server's tunnel thread ended quietly when cloudflared exited, so nothing in `server.log` said why, and the launcher would have polled for about 20 minutes. Starting cloudflared again by hand on the VM worked two minutes after a refused attempt.
  2. *A lost error message*: the launcher decoded its child processes' output with the Windows default, cp1252. The colab CLI can write UTF-8 box drawing and the VM's logs are UTF-8 with tqdm bars. One byte that cp1252 cannot decode crashed the subprocess reader thread and threw the CLI's message away. The reason for the first failure is still unknown. The account had a T4 and a CPU runtime open at the time, and the T4 was gone when the second attempt succeeded.
- **Fix Applied**:
  - `colab/vlm_server.py`: when cloudflared exits without a URL, the server prints cloudflared's last lines and starts it again, up to eight times with pauses of 30 to 120 s, about 11 minutes in all, which fits inside the launcher's wait. Once the URL is up it keeps reading cloudflared's output, so the pipe never fills, and prints any later ERR line. The URL pattern skips api.trycloudflare.com, which a cloudflared error line can contain.
  - `colab/launch_vlm.py`: every child process writes UTF-8, the launcher decodes it as UTF-8 and replaces any byte that does not decode, and its own output no longer stops on a character that a redirected console cannot show.
  - `colab/run_server.sh`: the server runs unbuffered, so `server.log` is current when the launcher prints its tail after a failure. The notebook was rebuilt with `make_notebook.py`.
  - Checked offline: the new tunnel code against a scripted cloudflared, for two refusals followed by a tunnel, eight refusals, and a first-try success; and the launcher on a failing colab command, which now shows the CLI's error text.
- **Test setup**: one L4 session of about 65 minutes. Each setup ran the first six scenes of the Challenge 56 benchmark, seed 2000 with random instructions, so every episode pairs with the Qwen3-VL-8B run on the same scene: the pen placed behind the blue cube, two red cube picks, the blue cube placed right of the green cube, a blue cube pick, and the soda can placed right of the pen. Step mode ran with the rule and light probes, `--perturb 0.4 --perturb_max 3`, then setup D, then setup C with `checkpoints/laya-moves`. The three runs are tagged `smoke` and `smoke-qwen35`.
- **Results**:
  - *Server*: Qwen3.5-9B loaded in 72 s and took 17.5 GB, 19.1 GB of the L4's 23 GB with SAM 2. The flash-linear-attention warm-up passed in 49 s. transformers warned that `causal_conv1d` is not installed and used its slower reference code for Qwen3.5's convolution layers. All 18 plans and all 107 perception answers parsed.
  - *Success*: each setup verified 4 of 6 episodes with no false successes. Step mode took 340 s and 26.2 VLM calls per episode, and setups C and D took 52 and 51 s with 7.2 calls. Setup C's Laya chose the rule's move on all 136 decisions at a median of 59 ms, so C and D ran move for move the same. The Qwen3-VL-8B benchmark verified 3 of the same 6 scenes. The difference is the blue cube placement, which lost its cube in the benchmark and now passes in all three setups, so it comes from the fixes in Challenges 57 and 60 rather than the model.
  - *Latency*: plans took a median of 8.7 to 8.9 s against 8.4 s for Qwen3-VL-8B, and grounding calls 3.7 s against 3.3 s. A perception answer took a median of 15.3 s against 10.6 s, 44% slower, which is what makes step mode slow.
  - *Grounding*: the planning snapshots of the two runs match pixel for pixel, so both models saw the same overhead images. The median error was the same, about 2.5 mm, but Qwen3.5-9B put 4 of 30 boxes more than 20 mm off, at 24.9, 25.2, 27.3 and 45.3 mm, while Qwen3-VL-8B had none and a worst case of 11.9 mm. At direction-mode checkpoints, 3 of 7 groundings were 35.6 to 37.1 mm off, two of them on the pen lying 72 mm from the blue cube. One box got a SAM 2 IoU of 0.008, so it held bare table.
  - *Perception in step mode*: on live decisions in the same six scenes, gripper status was right 56% of the time against 51% for Qwen3-VL-8B, arm relation 33% against 42%, object grasped 69% against 52%, and object on table 74% against 42%. The benchmark ran older code, so the two models did not see exactly the same states. The errors now lean the other way. Qwen3-VL-8B read open jaws as CLAMPED 25 of 41 times, while Qwen3.5-9B read a held object as OPEN 16 of 25 times, and all 7 of its CLOSED answers were wrong. Those CLOSED answers did the most damage. Each came with AWAY_FROM_OBJECT and made the rule send RECOVER, which accounts for 7 of the 8 wrong RECOVER decisions in step mode, and twice it opened the jaws on a held object, once right after a grasp had closed at the servo's 3.35 N*m limit.
  - *Step mode re-approaches a stale position after an empty grasp*: in episode 2 the red cube's box was 24.9 mm off. DESCEND pushed the cube, GRASP closed on nothing, and the guard sent APPROACH twice more to the same cached position, because only RECOVER grounds again. The planar error in the telemetry read about 4 mm the whole time, since it is measured against the grounded position. The cube was pushed about 16 cm before RECOVER found it, and the episode took 24 perception calls and 447 s. Setups C and D got the same box, and their missed-grasp checkpoint grounded the cube again and grasped it on the next try.
  - *Placement*: the failures left are the two placement spots the planner clamped into reach, 72 mm from the blue cube and 66 mm from the pen. The pen task failed in every setup, since the clamped spot is not behind the cube. In setups C and D the soda can stood upright 34.4 mm from its spot by simulator truth, outside the 30 mm tolerance, so the checkpoint called it a miss and the episode was abandoned after three moves that changed nothing. The simulator check passes it, since the can is right of the pen. Step mode tipped the can over. A long object also settles away from where it is released: every pen release in setups C and D was within 5 mm of the spot, but the pen's center ended 19 to 44 mm from it.
  - *Compute*: the account used 2.41 compute units per hour with the L4 attached and 0.08 without it, so the L4 costs about 2.3 units per hour.
- **Decision, 2026-12-01**: the default VLM went back to Qwen3-VL-8B in `launch_vlm.py`, `run_server.sh`, `vlm_server.py` and the notebook. Setups C and D lean on grounding rather than per-cycle perception, and on the same images Qwen3-VL-8B grounded without a large miss and answered faster. Qwen3.5-9B still runs with `--model Qwen/Qwen3.5-9B`, and flash-linear-attention is now installed only for it. Qwen3-VL-8B's processor was checked offline on the current server code: the 512 px views stay 512 px on the 32 px grid, the prompt carries no thinking tag, and boxes convert to the right pixels. It has not run on Colab with this server code yet.
- **Still open**: the clamped placement spots, a placement check that rejects placements the task accepts, and step mode's APPROACH after an empty grasp.

---

### Challenge 63: Placement Spots Out of Reach Gave False Successes
- **Problem**: When the spot a task asked for lay outside the arm's reach, `compute_place_xy` moved it to the nearest reachable point and carried on. Challenges 60 and 62 left this open. On Dec 2 it gave a false success with Qwen3-VL-8B in setup C. "Place the yellow pen behind the blue cube" was reported done, but the spot had been pulled 73 mm back into reach, 35 mm from the blue cube's center, and the simulator check found the pen 71 mm to the side of the cube. Separately, the runs and Laya predictions behind the Challenge 59 and 60 numbers existed only in a temporary folder from an earlier session, which a cleanup could delete.
- **Root Cause**: The reach region is a sector around the base. A spot behind an object near the far edge, or in front of one near the base, falls outside it, and the nearest reachable point lies on the line back toward that object. The clamp keeps the spot on the requested side but uses up the 25 mm gap, and a longer clamp puts the object on top of the reference. Across 216 logged episodes in 42 distinct runs, the 42 clamped spots that still left a gap passed the simulator check 32 times, about as often as spots that needed no clamp, 100 of 128. The 46 that overlapped another object passed 6 times, failed 31 times, and were reported as successes the check rejected 9 times.
- **Fix Applied**:
  - `ddvla/planning/plan.py`: when the nearest reachable spot would overlap another object, meaning the centers are closer than the two catalog half extents, `compute_place_xy` raises `UnreachablePlacement`, a `PlanError`, instead of clamping. Shorter clamps go ahead with the warning as before. The overlap test uses the same sizes that space the spot, so the pen still counts as 121 mm long in every direction.
  - `ddvla/runtime/session.py`: a refused task prints "Task refused" and ends the episode as `unreachable` before the arm moves, in interactive sessions too, since a new VLM answer would not change the geometry. Direction mode inherits this, and `results_log.py` accepts the new outcome.
  - `ddvla/evaluation/summarize.py`: a Refused column counts these episodes and `--per-episode` lists them. Like any episode without an action, they stay out of the success rate.
  - `label_decisions.py` and `label_moves.py` rebuild plans with `refuse_unreachable=False`, so runs logged before this change relabel exactly as they ran.
  - Evidence: the offline runs of Challenges 59 and 60, the 174 and 521 labelled real states, every checkpoint's predictions and logs, and the Challenge 62 labels now live under `results/`, and `results/README.md` maps each folder to its log entry. In the copied run files, the temporary folder's path, which held the Windows user name, now reads `<tmp>/`. Every other byte is unchanged.
  - Tests: the refusal and the plain clamp in `tests/test_plan.py`, and refused episodes in `summarize` in `tests/test_task_check.py`. All 86 tests pass.
- **Results**:
  - Replayed through the new check, the Dec 2 plan is refused: "the spot behind the blue cube is 73 mm outside the arm's reach, and the nearest reachable spot would overlap the blue cube".
  - Of the 216 logged episodes, 31 were false successes. Refusing the 46 overlapping spots would have stopped 9 of them, at the cost of 6 verified successes.
  - The 18 offline tasks of Challenge 60, rerun with the mock VLM in setups A and D: both refused the same 3 tasks, whose spots were 31 to 44 mm out of reach, and the other 30 episodes ended exactly as in Challenge 60. Both setups passed 15 of 15 attempted tasks. Before, A had failed all 3 refused tasks, and D had failed 2 and succeeded once.
  - Re-scoring the saved copies reproduced the Challenge 59 and 60 numbers, with two exceptions. The 35 of 180 zero-shot figure in Challenge 59 has no saved output, and the fresh retrain's 89.0% in Challenge 60 is the fine-tuning tool's own evaluation, while `score_laya` counts 88.8% on the same rows. The fine-tuning logs also record untrained Laya on each round's test rows: 19.8%, 22.3% and 23.8%.
- **Still open**: the 30 mm tolerance of the placement checkpoint from Challenge 62, step mode's APPROACH after an empty grasp, and a pen size that ignores the pen's yaw. Also seen on Dec 2: the reset key was pressed while a direction-mode decision was pending, the decision ran after the reset, and it raised an AttributeError at `direction_session.py` line 313, because the reset had cleared the goal tracker. The automatic reset between episodes waits until no query is pending, so only a reset by hand can cause this.

---

### Challenge 64: Setup B, the VLM Picks Every Move
- **Problem**: The project's claim is that a small classifier should make the frequent decisions instead of a large generative model, but none of the setups tested that directly. Step mode, setup A, differs from setup C in two ways at once: the decider picks a plan step instead of a small move, and the VLM looks at the scene before every step. A difference between A and C could come from either change. The comparison the claim needs is one where the VLM makes exactly the decisions Laya makes, which is how a VLA works. The Nov 28 plan had a setup B, direction mode with the VLM describing the scene before every move, but it was never built, so there was no such setup. Checking the Challenge 62 numbers for this comparison also showed that step mode's cost there was overstated. Starting the server for the new runs then hit two Colab problems: no L4 was free at first, and once one was, Colab refused the ssh connection the launcher uses to start the server.
- **Root Causes**:
  1. *No setup changed only the decider*: setups C and D share everything but the decider, and both deciders are cheap. Nothing measured what the same loop costs when every move waits for the VLM, or how often the VLM answers with something that is not one of the nine moves.
  2. *Probe decisions counted as step mode's cost*: the Challenge 62 step mode run used `--perturb 0.4 --perturb_max 3`. Each probe asks the VLM about a faulted scene and is never executed, but its VLM call and its time still went into the episode. There were 2.8 probes per episode, about 44 s. Without them, the same episodes took about 296 s and 23.3 VLM calls instead of 340 s and 26.2, so direction mode was about 5.7 times faster, not more than 6.
  3. *Colab refused ssh*: `colab new` answered "Service Unavailable" for an L4 four times between 12:10 and 12:27 on Dec 6, and the fifth request got one. After that, every `colab ssh` came back with HTTP 403, "the runtime-proxy token may lack permission for this action", while `colab exec` kept working. The launcher starts `run_server.sh` over ssh, so it stopped at step 3. Its ssh steps had worked in Challenge 62, so the change was on Colab's side.
- **Fix Applied**:
  - `--mode direction --decider vlm` is setup B. It takes over the letter of the B that was never built, so the setups run from A to D without a gap. Before every move, the VLM gets the same text record and the same nine options Laya reads in setup C, plus both camera views, through the server's existing `/generate` endpoint, so the server did not change. It answers with an option name and nothing else, at most 16 new tokens, the way a VLA outputs an action without explaining it. The prompt is `move_choice_prompt` in `ddvla/vlm/prompts.py`.
  - `parse_move_choice` in `ddvla/vlm/parsing.py` reads an answer as a move when it is exactly one option name, ignoring case and wrapping such as quotes or a period, or when a longer answer names exactly one option in capitals. Anything else counts as no move and goes toward the idle limit. The rule never fills in, because that would quietly turn setup B into setup D. A request that gets no answer at all is treated as a server problem and retried, as a failed perception query is in step mode.
  - Every setup B decision logs the raw answer, how it was read, the round trip and the server's own time, and a snapshot of both views. `CountingVLM` counts the move queries, so they show up in the VLM calls per episode.
  - `summarize`: "Decider = rule" now shows Laya's agreement with the rule in setup C and the VLM's in setup B, "VLM wait p50" the median time one decision waited for the VLM, the perception query in step mode or the move query in setup B, and "Invalid answers" the share of setup B's answers that were not a move.
  - The mock VLM answers with the rule's move, so an offline setup B run makes exactly setup D's moves and tests only the loop.
  - `colab/launch_vlm.py` tries ssh once per run. When that gets no answer, every remote command runs as a short `colab exec` cell instead, and step 3 starts `run_server.sh` from a cell in its own session, so it outlives the cell, with its output in `/content/run_server.log` on the VM. The poll counts a running `run_server.sh` as starting, because without ssh the launcher reaches the poll while packages are still installing, and a failed start prints the end of both logs. `--no-hf-token` starts the server without reading or sending `HF_TOKEN`, since the weights are public.
  - Tests: `tests/test_setup_b.py` covers reading answers, the prompt, the command line, what the session does with a valid answer, an answer that is not a move, an early DONE and no answer at all, and the summary columns. All 105 tests pass.
  - Offline check: setup B with the mock and setup D on the same 3 scenes, seed 7, made the same 23 moves in the same order, with 2 successes and 1 refused task each.
  - Launcher, checked on the live session: the ssh probe failed in 4 s, and `nvidia-smi`, the URL poll and `--status` came back through cells. After the runs, a full relaunch on the same session went through cells from start to end: the launcher started `run_server.sh` from a cell, polled through cells, and printed a new tunnel URL, and the new server answered `/health` as ready about 3 minutes after the start.
- **Test setup**: one L4 session with Qwen3-VL-8B and SAM 2.1. Each setup ran the first 20 scenes of the Challenge 56 benchmark, seed 2000 with random instructions, which include the six scenes of Challenge 62. The setups ran one at a time against the same server, in the order B, C, D, A, so no two shared it. Setup C used `checkpoints/laya-moves`. Step mode ran with the rule and no probes and at most 25 decisions per episode, and the direction-mode setups at most 60. The runs are tagged `compare`, and a two-scene setup B check before them is tagged `smoke` and `smoke-b`. The runs were made while setup B was still called setup B, so its two run folders, run names, tags, snapshot paths and the `setup` field in `run.json` were relabelled afterwards. Nothing else in them changed. Every setup refused the same 5 placements, whose spots were out of reach, so each one attempted the same 15 tasks.
- **Results**:
  - *Success*: setups A, C and D verified 15 of 15 attempted tasks, and setup B 3 of 15. No setup reported a false success.
  - *Cost per attempted episode*: setup B made 23.5 decisions and 29.5 VLM calls in 71 s, setup C 12.5 decisions and 6.5 calls in 38 s, setup D 12.3 decisions and 6.5 calls in 37 s, and step mode 6.5 decisions and 13.0 calls in 109 s.
  - *Laya against the VLM as the decider*: Laya chose the rule's move on 186 of 187 decisions at a median of 61 ms. The VLM answered all 353 of its decisions with exactly one option name, so the answer format was never the problem, but only 69 of those answers, 19.5%, matched the rule. A move took a median of 1.35 s. 471 ms of that was inside the server, from decoding the images to the answer, and the other 0.9 s went to encoding the two views and the trip through the tunnel. Waiting for these answers took 45% of setup B's time, against 3.4% for Laya in setup C. Physics is paused during a query in unattended runs, so the wait adds straight to the episode time.
  - *Where the VLM went wrong*: it matched every sideways move, 34 of 34, and every CLOSE, 8 of 8. It matched MOVE_FORWARD 3 of 6 times, MOVE_DOWN 3 of 9, MOVE_BACK 8 of 43, MOVE_UP 10 of 74, DONE 3 of 161 and OPEN 0 of 18, and it never answered OPEN at all. With the jaws closed on nothing, it answered CLOSE again 12 times, and holding an object at the release height, it answered MOVE_DOWN 6 times, so no placement could finish.
  - *It rarely said DONE*: in the 8 episodes where the rule called the task done, the VLM answered DONE in 3, four to eight moves later, and never in the other 5. Two of those ran to the 60-decision limit, and three ended after three moves that changed nothing, once the gripper had reached the edge of its workspace. 161 of the 353 decisions came after the task was already done. One record read "Goal: every skill in the plan is done.", the exact wording of DONE's option, and the VLM answered MOVE_FORWARD. By the simulator check, setup B finished 8 of its 15 tasks but reported 3. A ninth check passed on scene 7, where the pen already sat behind the soda can at the start and never moved.
  - *On the three scenes setup B did finish*, it took 16, 20 and 41 decisions where setup C took 10, 9 and 11.
  - *Laya's one different move*: in scene 17 Laya chose MOVE_UP where the rule chose MOVE_RIGHT. The episode still succeeded, two moves longer than in setup D.
  - *Step mode*: a perception answer took a median of 11.0 s, so step mode took 2.9 times as long as setup D and made twice the VLM calls. Its only retry was in scene 7, where the telemetry guard sent RECOVER after the first lift of the pen, and the second grasp held. In Challenge 62, with Qwen3.5-9B on six of these scenes, step mode took 5.7 times as long as direction mode, with perception answers of 15.3 s and 23.3 VLM calls per episode against 13.0 here. Setup B's queries were cheap one at a time, 1.35 s against 11.0 s for a perception answer, but it needed 29.5 of them per episode and finished 3 tasks against 15.
  - *Server*: plans took a median of 8.6 to 8.9 s in every setup, and grounding was off by 3.2 mm on average, with a median of 2.8 mm in every setup and a worst case of 14.5 mm. The balance went from 261.53 compute units before the session to 257.47 after it, and Colab reported 2.73 units per hour while the L4 was attached.
- **Still open**: the move prompt was written before these runs and not tuned on them. A longer prompt, worked examples, or letting the VLM reason before it answers might do better, at the cost of more tokens and time per move. Whether the camera views help or hurt the VLM's choice was not tested. The record rounds distances to 0.1 cm while MOVE_UP's threshold is 0.8 cm, so a planar error of 8.4 mm reads as 0.8 cm and the text alone cannot show why the rule chose MOVE_UP. Laya reads the same text, so this does not favor either decider. Still open from Challenge 63: the 30 mm tolerance of the placement checkpoint, step mode's APPROACH after an empty grasp, a pen size that ignores the pen's yaw, and the AttributeError when the reset key is pressed while a direction-mode decision is pending.

---

## 3. Summary of Created & Modified Files

Rows before Challenge 58 name files at their old paths. Challenge 58 moved the code into the `ddvla` package:

| Old path | Current path |
|---|---|
| `src/so101_interactive_planner.py` | `ddvla/runtime/session.py`, `cli.py` and `console.py` |
| `src/config.py` | `ddvla/config.py` |
| `src/controllers/primitive_controller.py` | `ddvla/control/controller.py` for motion, `ddvla/perception/` for grounding |
| `src/environments/` | `ddvla/sim/`, assets in `ddvla/sim/assets/objects/` |
| `src/planning/task_plan.py` | `ddvla/planning/plan.py`, `ddvla/catalog.py`, `ddvla/decision/step_options.py`, `ddvla/vlm/prompts.py` |
| `src/planning/vlm_planner_engine.py`, `colab_vlm_client.py`, `json_parser.py` | `ddvla/vlm/remote.py`, `client.py`, `parsing.py` |
| `src/planning/laya_decision_client.py`, `state_record.py`, `progression_guard.py` | `ddvla/decision/laya.py`, `state_record.py`, `guard.py` |
| `src/planning/planner_utils.py` | `ddvla/runtime/console.py` and `ddvla/planning/plan.py` |
| `src/teleop/interactive_keyboard.py` | `ddvla/runtime/keyboard.py` |
| `src/evaluation/` | `ddvla/evaluation/`; `results_logger.py` became `results_log.py` and `perturbations.py` became `probes.py`; tests moved to `tests/` |
| `src/evaluation/replay_vlm.py`, `results/vlm_bench/` | removed in Challenge 58 |
| SO-101 files under `robosuite/` | `ddvla/sim/so101.py` and `ddvla/sim/assets/so101/` |

| File | Status | Description |
|---|---|---|
| `ddvla/runtime/direction_session.py`, `ddvla/runtime/cli.py` | **Modified** | Ch. 64: `--decider vlm` is setup B; an answer that is not a move counts as no move, and a query with no answer is retried. |
| `ddvla/vlm/prompts.py`, `parsing.py`, `remote.py`, `mock.py`, `client.py`, `__init__.py` | **Modified** | Ch. 64: the move question, reading its answer, the move query and its call count, and a mock that answers with the rule's move. |
| `ddvla/evaluation/summarize.py` | **Modified** | Ch. 64: setup B's agreement with the rule, its wait per move and its share of invalid answers. |
| `colab/launch_vlm.py` | **Modified** | Ch. 64: remote commands run as `colab exec` cells when Colab refuses ssh, and `--no-hf-token` starts the server without reading or sending the token. |
| `tests/test_setup_b.py` | **Added** | Ch. 64: answers, prompt, command line, the session's handling of each kind of answer, and the summary columns. |
| `results/runs/*_compare-*`, `results/runs/20261206_123705_smoke-B` | **Added** | Ch. 64: the comparison runs of setups A, B, C and D, and the setup B check before them. |
| `results/summary.csv`, `results/summary.tex`, `results/README.md` | **Modified** | Ch. 64: the comparison table, and its entry in the results index. |
| `README.md` | **Modified** | Ch. 64: setup B and its results, and the launcher's fallback when Colab refuses ssh. |
| `ddvla/planning/plan.py`, `ddvla/runtime/session.py`, `ddvla/evaluation/results_log.py` | **Modified** | Ch. 63: a spot whose nearest reachable point overlaps another object refuses the task, and the episode ends as `unreachable`. |
| `ddvla/evaluation/summarize.py`, `label_decisions.py`, `label_moves.py` | **Modified** | Ch. 63: a Refused column, and labelling rebuilds older plans with their clamped spots. |
| `tests/test_plan.py`, `tests/test_task_check.py`, `tests/test_oracle.py` | **Modified** | Ch. 63: tests for the refusal, the plain clamp and refused episodes, with oracle fixtures that rebuild plans the way the labeller does. |
| `results/offline/`, `results/eval/laya/`, `results/eval/ch62/`, `results/README.md` | **Added** | Ch. 63: the runs and labelled rows behind Challenges 59, 60 and 62, saved from temporary folders, with an index. |
| `README.md` | **Modified** | Ch. 63: refused tasks in the session tips and the results section. |
| `colab/vlm_server.py`, `vlm_server.ipynb`, `launch_vlm.py`, `run_server.sh` | **Modified** | Ch. 62: a refused tunnel is logged and retried; child output is read as UTF-8; the server log is unbuffered. |
| `colab/`, `ddvla/vlm/remote.py` | **Modified** | Ch. 62: default VLM back to Qwen3-VL-8B; flash-linear-attention installed only for Qwen3.5. |
| `results/runs/20261129_*_smoke-A`, `_smoke-C`, `_smoke-D` | **Added** | Ch. 62: the first Qwen3.5-9B runs on Colab, in step mode and setups C and D, tagged `smoke`. |
| `ddvla/decision/direction.py`, `ddvla/runtime/direction_session.py` | **Created** | Ch. 59: direction mode, setups C and D: moves, rule, text record, goal tracker, the loop with VLM checkpoints. MOVE_UP worded in the record's terms; a rejected DONE counts toward the idle limit. |
| `ddvla/runtime/session.py` | **Modified** | Ch. 59: a subclass can require Laya, so setup C stops when Laya fails to load instead of running the rule. |
| `ddvla/sim/assets/so101/gripper.xml` | **Modified** | Ch. 60: flat box pads on the finger faces replace the jaw meshes as colliders. |
| `ddvla/control/controller.py`, `ddvla/decision/direction.py`, `ddvla/runtime/direction_session.py` | **Modified** | Ch. 60: `grip_z` and `release_z()`; releases in both modes are set from the measured grip height. |
| `ddvla/evaluation/synth_moves.py`, `tests/test_sim.py` | **Modified** | Ch. 60: release heights drawn from the live range and more release states; a held-cube creep test. |
| `ddvla/runtime/keyboard.py`, `ddvla/runtime/session.py`, `tests/test_keyboard.py` | **Modified** | Ch. 61: keys are ignored while a task is typed at the T prompt; a test for it. |
| `ddvla/control/controller.py` | **Modified** | Ch. 59: `move_straight`, `move_joint`, `move_to_ready`, jaw actions, `jaw_offset_xy`; `ik_seed`, `grip_point` and `preshape_jaws` factored out unchanged; optional IK continuity cost. |
| `ddvla/decision/step_options.py` | **Modified** | Ch. 59: option texts shortened so Laya sees them whole. |
| `ddvla/evaluation/label_moves.py`, `synth_moves.py`, `score_laya.py`, `ddvla/decision/finetune.py` | **Created** | Ch. 59: labels, synthetic training rows with realistic grasp states, checkpoint scoring, fine-tuning with the laptop's micro-batch 1 settings. |
| `ddvla/evaluation/summarize.py`, `results_log.py`, `ddvla/vlm/__init__.py` | **Modified** | Ch. 59: VLM calls per episode, decisions and time per episode, Laya-rule agreement, `--group-by setup`; "Laya accepted" shows a dash when Laya never answered. |
| `tests/test_direction.py`, `tests/test_laya_budget.py` | **Created** | Ch. 59: rule, geometry, tracker, labeller; option budgets. |
| `ddvla/`, `pyproject.toml` | **Created** | Ch. 58: the package, one folder per job, installed with `pip install -e .`. |
| `ddvla/sim/so101.py`, `ddvla/sim/assets/so101/` | **Created** | Ch. 58: SO-101 arm and gripper registered with stock robosuite; meshes moved out of the robosuite copy. |
| `ddvla/sim/scene.py` | **Modified** | Ch. 58: `make_env()`, `render()`, and `noslip_iterations` set on the scene XML. |
| `ddvla/runtime/session.py`, `cli.py`, `console.py` | **Rewritten** | Ch. 58: the live loop as a `Session` class; options renamed to `--vlm`, `--vlm_url`, `--decider`, `--target`; new `--laya_checkpoint`, `--data_dir`, `--results_dir`. |
| `ddvla/perception/camera.py`, `grounding.py` | **Created** | Ch. 58: camera geometry and grounding split out of the controller; Gemini fallback removed. |
| `ddvla/vlm/` | **Rewritten** | Ch. 58: HTTP client, every prompt, the remote VLM and an offline mock. |
| `ddvla/decision/step_options.py`, `laya.py` | **Created** | Ch. 58: step-mode options and Laya question block in one file; the Laya client can load a fine-tuned checkpoint. |
| `ddvla/planning/plan.py` | **Modified** | Ch. 58: reads skills written as text; `parse_instruction()` moved here. |
| `colab/` | **Modified** | Ch. 58: Qwen3.5-9B with thinking off, 32 px image grid, `size` image limits, flash-linear-attention with a warm-up and `--no-fast-kernels`; Molmo removed. |
| `tests/test_plan.py`, `tests/test_sim.py` | **Created** | Ch. 58: plans, guard, mock VLM, SO-101 registration, solver option, seeded layouts. |
| `robosuite/`, `src/evaluation/replay_vlm.py`, `results/vlm_bench/` | **Removed** | Ch. 58: the vendored robosuite and the VLM benchmark. |
| `src/evaluation/task_check.py`, `test_task_check.py` | **Created** | Ch. 56: episode success check from simulator truth, with tests. |
| `src/evaluation/summarize.py`, `results_logger.py` | **Modified** | Ch. 56: only checked successes count, "False success" column, `--per-episode`; `episode_end` logs the final simulator state. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 57: unattended runs freeze the physics while a VLM query is pending. Ch. 56: final simulator state passed to the results log. |
| `src/evaluation/replay_vlm.py` | **Created** | Ch. 55: replays saved frames through a VLM for perception and grounding, scored against simulator truth; resumable; cross-model report. |
| `colab/vlm_server.py`, `run_server.sh`, `launch_vlm.py` | **Modified** | Ch. 55: Molmo 2 family with point grounding through SAM 2, reasoning block stripping, `--model`, HF token passed from .env; foreground heartbeat keep-alive, `--keepalive`, `--no-keepalive`. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 55: empty perception or planning answers count toward `--max_errors`, so a dead server stops the run instead of spending scenes. |
| `src/evaluation/label_decisions.py` | **Modified** | Ch. 55: rows record the focus and reference object. |
| `src/so101_interactive_planner.py`, `src/planning/vlm_planner_engine.py` | **Modified** | Ch. 54: keyboard device takes the controller's joint bounds; a step that runs three times in a row ends an unattended episode; perception prompt no longer includes the instruction. |
| `src/so101_interactive_planner.py`, `planner_utils.py`, `task_plan.py`, `launch_vlm.py` | **Modified** | Ch. 54: `--headless`, `--random_instructions`, `--perturb_per_step`, `--snapshots`, `--max_errors`, `random_instruction()`, JPEG snapshots, `--gpu` and `--high-mem`. |
| `src/evaluation/perturbations.py` | **Created** | Ch. 53: probe faults and exact `MjData` save and restore. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 53: `initialization_noise=None`, `--perturb`, `--episodes`, `--instruction`, `--no_keyboard`, gripper hold in the idle loop. |
| `src/teleop/interactive_keyboard.py` | **Modified** | Ch. 53: continuous gripper command with hold; optional key listener. |
| `src/evaluation/oracle.py`, `results_logger.py`, `summarize.py`, `label_decisions.py` | **Modified** | Ch. 53: REPLAN over the rest of the plan; probe counting; probes left out of episode metrics; per-fault report. |
| `src/controllers/primitive_controller.py` | **Modified** | Ch. 53: `last_gripper_cmd`. Ch. 52: `forget_target()`, called by `recovery_reopen()` so a retry locates the object again. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 52: stores the pose APPROACH found; scene reset uses `forget_target()`. |
| `src/config.py` | **Modified** | Ch. 51: `GRIPPER_OPEN_THRESHOLD` and `GRIPPER_CLAMP_MAX` lowered from 0.800 to 0.650 rad so the pre-shaped jaw counts as open. |
| `src/evaluation/oracle.py` | **Created** | Ch. 50: labels a logged decision from simulator truth and maps it onto Laya's option window; true values of the VLM perception fields. |
| `src/evaluation/label_decisions.py` | **Created** | Ch. 50: logged decisions to a labelled eval JSONL in Laya's format, with class balance and perception accuracy report. |
| `src/evaluation/sim_truth.py` | **Created** | Ch. 50: poses, gripper angle, and jaw and table contacts for the results log. |
| `src/evaluation/test_oracle.py`, `src/evaluation/fixtures/oracle_cases.jsonl` | **Created** | Ch. 50: 20 recorded sim snapshots as labeller regression tests. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 50: contact truth, plan record with placement targets, criteria text and state record in each decision event. |
| `src/planning/laya_decision_client.py` | **Modified** | Ch. 50: `build_questions()` shared with the eval set. |
| `src/evaluation/results_logger.py` | **Created** | Ch. 49: `RunLogger` writing `run.json` + `events.jsonl` per run, episode tracking, git and host info. |
| `src/evaluation/summarize.py` | **Created** | Ch. 49: aggregates `results/runs/*` into CSV, LaTeX and Markdown comparison tables with Wilson intervals. |
| `src/so101_interactive_planner.py` | **Modified** | Ch. 49: structured results logging, episode boundaries, `--seed`, `--max_cycles`, `--tags`, `--notes`. |
| `src/planning/progression_guard.py` | **Modified** | Ch. 49: `decision_source()` shared by `choose()` and the results log. |
| `src/planning/vlm_planner_engine.py`, `src/planning/laya_decision_client.py` | **Modified** | Ch. 49: expose `model_id` for run metadata. |
| `colab/vlm_server.py` | **Modified** | Ch. 48: `/ground` uses Qwen's native `bbox_2d` format, converts to pixels on the server, and returns a SAM 2 mask; shared `run_vlm()` helper for `/ground` and `/generate`. |
| `src/controllers/primitive_controller.py` | **Modified** | Ch. 48: `_contour_pose()` shared by HSV and mask grounding, `_pose_from_box()` with SAM 2 mask, GrabCut fallback and box clipping; VLM yaw no longer used; workspace zoom via `workspace_crop()` and `table_to_pixel()`; appearance-based object queries. |
| `colab/launch_vlm.py` | **Modified** | Ch. 48: banner names SAM 2; prefers Windows OpenSSH so the launcher also works from Git Bash. |
| `src/planning/colab_vlm_client.py` | **Modified** | Ch. 48: `ground()` takes `segment` and documents the box and mask response. |
| `src/environments/objects.py` | **Created** | `PenObject` and `SodaCanObject` mesh objects; `SpacedSectorSampler` with capsule footprints, a 50 mm minimum gap, and a robot-stand keep-out. |
| `src/environments/assets/` | **Created** | `pen.xml` with textured YCB marker visual and hex collision prism; `soda_can.xml` with slimmed robosuite can and original label; meshes and textures. |
| `src/environments/multi_object_lift.py` | **Modified** | Uses the mesh pen and can and the spaced sector sampler. |
| `src/config.py` | **Modified** | Reach sector constants and `in_perception_workspace()` / `clamp_to_reach()` helpers; rectangle bounds removed. |
| `src/controllers/primitive_controller.py` | **Modified** | Ch. 47: sector-based detection filters, park pose moved off the table. Earlier: jaw-axis grasp offset, moving-jaw pre-shape, configurable IK pitch, load-based `is_holding()`, cube face-yaw estimation, grounding X-sign fix, TRANSPORT/LOWER/RELEASE skills. |
| `robosuite/robosuite/models/assets/base.xml` | **Modified** | `noslip_iterations="5"` to stop soft-contact grasp creep. |
| `src/environments/multi_object_lift.py` | **Modified** | `placement_seed` for reproducible scenes. |
| `src/planning/task_plan.py` | **Created** | Object catalog, skill validation, plan expansion, placement geometry, per-cycle Laya option generation, VLM task-planning prompt. Ch. 47: pen and can extents updated, PLACE clamps into the reach sector. |
| `src/so101_interactive_planner.py` | **Rewritten (session loop)** | Plan-driven loop: plan once, perceive → Laya → guard → execute per step, RECOVER/REPLAN handling; reset now clears target caches. |
| `colab/vlm_server.py` | **Modified** | `/plan` replaced by generic `/generate` (images + prompt → text). |
| `src/planning/state_record.py` | **Created** | Laya input record built from VLM perception + telemetry only (no VLM action hint); config-derived gripper labels and primitive criteria. |
| `src/planning/vlm_planner_engine.py` | **Rewritten** | Perception-only System 2 with Colab and Gemini backends; OpenRouter and local Qwen removed. |
| `src/planning/progression_guard.py` | **Modified** | Laya-first decision with rule-table fallback over VLM `visual_state`. |
| `src/planning/h2o_decision_client.py` | **Removed** | H2O-Lightning System 1 client retired; Laya is the sole decision layer. |
| `colab/vlm_server.py` | **Created** | FastAPI server hosting Qwen2.5-VL-7B-Instruct in bfloat16 on NVIDIA L4 GPU with automated Cloudflare tunnel. |
| `src/planning/colab_vlm_client.py` | **Created** | Client connector for querying remote Colab VLM server for 2D visual grounding and System 2 dual-view planning. |
| `src/test_rt2_generalization.py` | **Created** | Full RT-2 generalization benchmark suite testing semantic attribute grounding, negation, and spatial relations with dual-camera VLM perception. |
| `src/test_all_objects_grasp.py` | **Created** | Comprehensive test script sweeping grasp elevations and verifying physical lift delta across all 5 objects. |
| `src/planning/laya_binned_action_client.py` | **Created** | Multi-head binned action client evaluating discrete delta heads in parallel via ModernBERT (~85ms latency). |
| `robosuite/robosuite/models/robots/manipulators/so101_robot.py` | **Created & Fixed** | Robot model for SO-101. Subclasses `ManipulatorModel`. Configured `RethinkMinimalMount` to eliminate pedestal collisions. |
| `robosuite/robosuite/models/assets/robots/so101/robot.xml` | **Created & Fixed** | MJCF definition for 5-DOF arm with Feetech STS3215 torque limits ($\pm 3.35\text{ N}\cdot\text{m}$). Fixed local parent-relative geom coordinates for shoulder bracket and servos. |
| `robosuite/robosuite/models/assets/robots/so101/so101_raw.xml` | **Added** | Canonical upstream MJCF definition from TheRobotStudio repository used as gold standard for mesh transforms and limits. |
| `robosuite/robosuite/models/assets/robots/so101/so101.urdf` | **Added** | Canonical URDF model retained for ROS 2 / external kinematics reference. |
| `robosuite/robosuite/models/grippers/so101_gripper.py` | **Created** | Gripper model for 1-DOF jaw. Implements `format_action` and contact geoms. |
| `robosuite/robosuite/models/assets/grippers/so101_gripper.xml` | **Created** | MJCF definition for gripper, jaw limits, grip sites, and wrist camera mount. |
| `robosuite/robosuite/controllers/config/robots/default_so101.json` | **Created** | Default controller configuration for SO-101. |
| `src/test_so101.py` | **Created & Updated** | Interactive simulation with `JOINT_POSITION` control, custom keyboard layout, infinite horizon, and free 3D camera. |
| `src/controllers/primitive_controller.py` | **Upgraded** | Production controller implementing all 6 motion primitives with line-symmetry oriented IK for slender objects via wrist roll ($q_4$), steady-state gravity droop compensation, zero simulator cheats, and multi-modal perception (`ground_target_vlm()`, `--perception vlm/hsv/hybrid`) with coordinate caching. |
| `src/test_so101_interactive_planner.py` | **Modified & Upgraded** | Interactive teleoperation session with live numeric target switching (`1`-`5`), `--perception` switch (`hsv`, `vlm`, `hybrid`), unoccluded overhead visual grounding, telemetry progression guards, and auto execution. |
| `src/test_primitive_controller.py` | **Upgraded** | Unit test verifying execution of all 6 primitives across cubes and rotated slender pen under both classical HSV and zero-shot VLM perception. |
| `Interim_Report_1.tex` | **Upgraded** | Expanded 5-8 page interim report in IEEEtran one-column format with 25 references, mathematical formulations, and empirical data tables. |

---

## 4. Key Takeaways & Guidelines for Future Extension

1. **Strict Sim-to-Real Compliance**: Always maintain the boundary between simulator observation (`obs`) and physical sensor feedback. Never query `env.sim.data.body_xpos` or object slices in production controller code.
2. **Visual Grounding vs. Oracle Coordinates**: In physical setups, a top-down camera (Intel RealSense, Logitech webcam) calibrated with intrinsic matrix $K$ and height offset $\Delta Z$ delivers reliable 2D-to-3D localization for tabletop pick-and-place.
3. **Decoupled System 1 / System 2 Hierarchy**: High-level semantic planning is too slow for 20 Hz control loops. Delegating per-primitive execution to low-level feedback controllers while using System 1 (<150ms) for primitive arbitration achieves both cognitive reasoning and real-time responsiveness.
4. **Collision Geometries in Robot Assembly**: When integrating custom arms into Robosuite, always inspect initial contacts (`env.sim.data.contact` and `efc_force`). Overlapping mount geometries can create phantom normal forces that freeze joints without generating explicit warnings.
5. **Kinematic Realism for Underactuated Manipulators**: 5-DOF arms cannot execute arbitrary 6D Cartesian poses without compromise. Using joint-space controllers (`JOINT_POSITION`) or specialized 5-DOF IK solvers prevents numerical instability and singularities encountered with standard 6-DOF Operational Space Controllers.
6. **MuJoCo Coordinate Frame Inheritance**: In MuJoCo MJCF files, child `<geom>` and `<body>` tags inherit the local coordinate frame of their immediate parent `<body>`. Never manually apply global or parent inverse offsets to child geoms, as doing so displaces meshes into thin air.
7. **Line-Symmetry Formulation for Parallel Grippers**: Parallel jaw end-effectors possess $180^\circ$ rotational symmetry. Always use absolute inner products ($|\vec{u}_{\text{jaw}} \cdot \vec{u}_{\text{clamp}}| \to 1.0$) rather than direct angular differences to prevent erratic, high-speed $180^\circ$ joint rotation unwinds.
8. **Steady-State Gravity Droop Calibration**: Affordable hobby servos without internal gravity feedforward will sag under physical load ($\Delta z \approx K_p^{-1} g(q)$). Elevate Cartesian setpoints empirically so steady-state contact settles at exact object elevation without forcing the physics engine into contact chatter.
9. **Physical State Progression Guards**: Autonomous agent loops must never rely solely on zero-shot model outputs for transition gating. Always cross-check model predictions with actual physical telemetry (aperture, elevation, contact forces) to prevent deadlocks and infinite loops.
10. **Write Laya's Options in the Record's Words**: Laya scores each option's text against the state text, so an option that shares no words with the facts it depends on is hard to learn, and synthetic rows have to show the states a live run really reaches. The first fine-tuned checkpoint chose MOVE_UP on none of the 22 real states that needed it. After MOVE_UP was rewritten in the record's terms and the synthetic grasp states were made realistic, it chose it on 21 of 22. Every option also has to fit Laya's head budget, or all of them are cut.
11. **Check Where Contacts Land Before Tuning Grip Physics**: MuJoCo collides a mesh as its convex hull, so a jaw that is part of a larger bracket gets a slanted contact face the real part does not have. Friction of 2.5, a saturated servo and `noslip_iterations` had only slowed the slipping. Logging the contact points on the held cube showed the jaws pinching its top edge, and flat pads on the real finger faces stopped it. Retrain Laya after any change that moves the states it reads, as the higher release heights did here.
