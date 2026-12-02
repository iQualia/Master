"""
Simple demonstration script to run the trained SAC agent.
This script provides a clean visualization of the trained robotic arm.
"""

import argparse
import time
import numpy as np
from stable_baselines3 import SAC
from C1 import CubeTrackingEnv
import pybullet as p
import pybullet_data


def demo_agent(model_path: str, num_episodes: int = 3, max_steps: int = 500):
    """
    Demonstrate the trained agent in GUI mode.

    Args:
        model_path: Path to trained SAC model
        num_episodes: Number of episodes to run
        max_steps: Maximum steps per episode
    """
    print("="*80)
    print("TRAINED SAC AGENT DEMONSTRATION")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Episodes: {num_episodes}")
    print(f"Max Steps: {max_steps}")
    print("="*80)

    # Load model
    print("\nLoading trained model...")
    model = SAC.load(model_path)
    print("✓ Model loaded")

    # Create environment
    print("Creating environment...")
    env = CubeTrackingEnv()

    # Switch to GUI mode
    p.disconnect(env.physics_client)
    env.physics_client = p.connect(p.GUI)
    p.setTimeStep(1.0 / 240.0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)

    # Reload environment
    env.plane_id = p.loadURDF("plane.urdf")
    env.robot_id = p.loadURDF(
        "/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf",
        [-0.1, 0, 0],
        useFixedBase=True
    )
    env.cube_id = p.loadURDF(
        "/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf",
        [0.3, 0, 0.2]
    )

    # Setup camera
    p.resetDebugVisualizerCamera(
        cameraDistance=0.8,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.2, 0, 0.2]
    )

    print("✓ Environment ready\n")
    print("="*80)
    print("CONTROLS:")
    print("  - Mouse: Rotate (left-drag), Pan (right-drag), Zoom (scroll)")
    print("  - Watch the robot track the red cube using learned policy")
    print("="*80)

    # Statistics
    all_rewards = []
    all_distances = []

    # Run episodes
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        step = 0
        done = False

        print(f"\n{'='*60}")
        print(f"EPISODE {episode + 1}/{num_episodes}")
        print(f"{'='*60}")

        min_dist = float('inf')

        while not done and step < max_steps:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)

            # Step
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            step += 1

            # Track distance
            dist = info.get('distance_to_cube', 0)
            min_dist = min(min_dist, dist)
            all_distances.append(dist)

            # Print every 100 steps
            if step % 100 == 0:
                print(f"Step {step:3d} | Reward: {episode_reward:7.1f} | Distance: {dist:.4f}m")

            # Small delay for visualization
            time.sleep(0.01)

        all_rewards.append(episode_reward)

        print(f"\n📊 Episode Results:")
        print(f"   Steps: {step}")
        print(f"   Total Reward: {episode_reward:.2f}")
        print(f"   Min Distance: {min_dist:.4f}m")
        print(f"   Final Distance: {info.get('distance_to_cube', 0):.4f}m")

    # Final statistics
    print(f"\n{'='*80}")
    print("FINAL STATISTICS")
    print(f"{'='*80}")
    print(f"Average Reward per Episode: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Average Distance to Cube: {np.mean(all_distances):.4f}m")
    print(f"Minimum Distance Achieved: {np.min(all_distances):.4f}m")
    print(f"{'='*80}")

    input("\nPress Enter to close...")
    env.close()
    print("✓ Demo complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str,
                        default="curriculum_runs/stage1_demo/sac_stage1_demo_final.zip",
                        help="Path to trained model")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes")
    parser.add_argument("--steps", type=int, default=500,
                        help="Max steps per episode")

    args = parser.parse_args()
    demo_agent(args.model, args.episodes, args.steps)
