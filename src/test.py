import time
import numpy as np
import robosuite as suite

# 1. Create environment instance
env = suite.make(
    env_name="Lift",               # Task: pick and lift the cube
    robots="Panda",                # Robot: Franka Emika Panda
    has_renderer=True,             # Display MuJoCo interactive GUI
    has_offscreen_renderer=False,  
    use_camera_obs=False,          
    control_freq=20,               # Controller updates 20 times per second
    horizon=200,                   # Steps per episode (10 seconds)
)

print("=" * 60)
print("Robosuite Lift Demo Running!")
print("The robot will smoothly reach, grasp, and lift the cube.")
print("Episodes will automatically reset continously.")
print("Press Ctrl+C in this terminal to stop.")
print("=" * 60)

try:
    episode = 1
    while True:
        obs = env.reset()
        print(f"\n--- Starting Episode {episode} ---")
        step = 0

        while True:
            start_time = time.time()
            step += 1

            # Read positions from the observation dictionary
            eef_pos = obs["robot0_eef_pos"]  # End-effector (gripper) [x, y, z]
            cube_pos = obs["cube_pos"]       # Cube position [x, y, z]

            # Simple state machine to pick and lift:
            if step < 40:
                # Phase 1: Move above the cube with gripper open
                target_pos = cube_pos + np.array([0, 0, 0.12])
                gripper_action = -1.0  # Open gripper
            elif step < 75:
                # Phase 2: Lower gripper around the cube
                target_pos = cube_pos + np.array([0, 0, -0.01])
                gripper_action = -1.0  # Open gripper
            elif step < 95:
                # Phase 3: Squeeze and grasp the cube
                target_pos = cube_pos + np.array([0, 0, -0.01])
                gripper_action = 1.0   # Close gripper
            else:
                # Phase 4: Lift the cube straight up
                target_pos = cube_pos + np.array([0, 0, 0.25])
                target_pos[2] = 1.15
                gripper_action = 1.0   # Keep gripper closed

            # Proportional velocity command towards target
            delta_pos = (target_pos - eef_pos) * 6.0

            # Construct action vector (7 dimensions for Panda OSC_POSE):
            # [dx, dy, dz, droll, dpitch, dyaw, gripper]
            action = np.zeros(7)
            action[:3] = np.clip(delta_pos, -1.0, 1.0)
            action[6] = gripper_action

            # Step the simulation
            obs, reward, done, info = env.step(action)

            # Render frame in the visualizer window
            env.render()

            # Maintain real-time playback speed (20 FPS to match control_freq)
            elapsed = time.time() - start_time
            time_to_sleep = (1.0 / 20.0) - elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

            # If episode limit reached or task completed, start new episode
            if done:
                print(f"Episode {episode} finished! (Reward: {reward})")
                episode += 1
                break

except KeyboardInterrupt:
    print("\nStopping simulation...")

finally:
    env.close()
    print("Environment closed.")

