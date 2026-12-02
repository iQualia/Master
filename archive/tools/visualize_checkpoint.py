"""
Checkpoint Visualization Tool

Loads a trained SAC checkpoint and runs it in GUI mode for visual verification.
Useful for checking progress during headless training runs.

Usage:
    # Load specific checkpoint
    python visualize_checkpoint.py --checkpoint checkpoints/sac_stage3_100.zip --mode gui --episodes 5

    # Load latest checkpoint from directory
    python visualize_checkpoint.py --checkpoint_dir checkpoints/ --mode gui --episodes 3

    # Quick test of a policy
    python visualize_checkpoint.py --checkpoint models/final_model.zip --mode gui --episodes 1
"""

import argparse
import os
import glob
from stable_baselines3 import SAC
from curriculum_env import CurriculumCubeTrackingEnv


def find_latest_checkpoint(checkpoint_dir):
    """
    Find the most recent checkpoint in a directory.

    Args:
        checkpoint_dir: Directory containing checkpoint files

    Returns:
        str: Path to latest checkpoint, or None if not found
    """
    checkpoint_pattern = os.path.join(checkpoint_dir, "*.zip")
    checkpoints = glob.glob(checkpoint_pattern)

    if not checkpoints:
        return None

    # Sort by modification time (most recent first)
    checkpoints.sort(key=os.path.getmtime, reverse=True)
    return checkpoints[0]


def visualize_checkpoint(checkpoint_path, stage, mode, episodes, max_steps=500):
    """
    Load checkpoint and run episodes in GUI mode.

    Args:
        checkpoint_path: Path to .zip checkpoint file
        stage: Curriculum stage to test on (1-6)
        mode: 'gui' or 'headless'
        episodes: Number of episodes to run
        max_steps: Max steps per episode
    """
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load model
    try:
        model = SAC.load(checkpoint_path)
        print("✓ Checkpoint loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return

    # Create environment
    env = CurriculumCubeTrackingEnv(
        log_dir="visualize_logs",
        enable_curriculum=False,
        mode=mode
    )
    env.curriculum_manager.current_stage = stage

    print(f"\nRunning {episodes} episodes on Stage {stage} in {mode.upper()} mode...")
    print("="*70)

    # Run episodes
    episode_returns = []
    episode_successes = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        episode_return = 0
        step_count = 0
        visibility_count = 0

        while not done and step_count < max_steps:
            # Predict action (deterministic for evaluation)
            action, _ = model.predict(obs, deterministic=True)

            # Step environment
            obs, reward, done, info = env.step(action)

            episode_return += reward
            step_count += 1

            if info.get('cube_visible', False):
                visibility_count += 1

        # Episode summary
        success = info.get('success', False)
        visibility_rate = visibility_count / max(step_count, 1)

        episode_returns.append(episode_return)
        episode_successes.append(success)

        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"Episode {ep+1}/{episodes}: {status}")
        print(f"  Return: {episode_return:>8.1f}")
        print(f"  Steps: {step_count}/{max_steps}")
        print(f"  Final Distance: {info['distance_to_cube']:>6.3f}m")
        print(f"  Alignment: {info['alignment']:>6.3f}")
        print(f"  Visibility: {visibility_rate*100:>5.1f}%")
        print(f"  Termination: {info.get('termination_reason', 'unknown')}")
        print("-"*70)

    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Success Rate: {sum(episode_successes) / episodes * 100:.1f}%")
    print(f"Mean Return: {sum(episode_returns) / episodes:.1f}")
    print(f"Median Return: {sorted(episode_returns)[len(episode_returns)//2]:.1f}")
    print("="*70)

    env.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize trained checkpoint in GUI mode')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint .zip file')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='Directory to search for latest checkpoint')
    parser.add_argument('--stage', type=int, default=3,
                       help='Curriculum stage to test on (1-6)')
    parser.add_argument('--mode', type=str, default='gui',
                       choices=['gui', 'headless'],
                       help='Visualization mode (gui for visual, headless for speed)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to run')
    parser.add_argument('--max_steps', type=int, default=500,
                       help='Max steps per episode')

    args = parser.parse_args()

    # Determine checkpoint path
    checkpoint_path = None

    if args.checkpoint:
        checkpoint_path = args.checkpoint
    elif args.checkpoint_dir:
        checkpoint_path = find_latest_checkpoint(args.checkpoint_dir)
        if checkpoint_path:
            print(f"Found latest checkpoint: {checkpoint_path}")
        else:
            print(f"❌ No checkpoints found in {args.checkpoint_dir}")
            return
    else:
        print("❌ Must provide either --checkpoint or --checkpoint_dir")
        return

    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return

    # Run visualization
    visualize_checkpoint(
        checkpoint_path=checkpoint_path,
        stage=args.stage,
        mode=args.mode,
        episodes=args.episodes,
        max_steps=args.max_steps
    )


if __name__ == "__main__":
    main()
