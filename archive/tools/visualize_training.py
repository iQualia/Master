"""
Visualize curriculum training progress from TensorBoard logs.
Creates plots and prints summary statistics.
"""

import os
import argparse
from pathlib import Path
import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import matplotlib
    matplotlib.use('Agg')  # No display needed
    import matplotlib.pyplot as plt
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False
    print("⚠️  TensorBoard or matplotlib not available")
    print("Install with: pip install tensorboard matplotlib")


def load_tensorboard_data(logdir):
    """Load data from TensorBoard event files."""
    if not HAVE_DEPS:
        return None

    event_acc = EventAccumulator(logdir)
    event_acc.Reload()

    return event_acc


def print_training_summary(run_dir):
    """Print summary of training run."""
    print(f"\n{'='*80}")
    print(f"TRAINING RUN SUMMARY: {os.path.basename(run_dir)}")
    print(f"{'='*80}\n")

    # Check TensorBoard logs
    tensorboard_dir = os.path.join(run_dir, "tensorboard")
    if os.path.exists(tensorboard_dir):
        subdirs = [d for d in os.listdir(tensorboard_dir) if os.path.isdir(os.path.join(tensorboard_dir, d))]
        if subdirs:
            event_dir = os.path.join(tensorboard_dir, subdirs[0])
            print(f"📊 TensorBoard logs found: {event_dir}")

            if HAVE_DEPS:
                try:
                    event_acc = load_tensorboard_data(event_dir)

                    print(f"\nAvailable metrics:")
                    scalars = event_acc.Tags()['scalars']
                    for tag in sorted(scalars):
                        print(f"  - {tag}")

                    # Print some key metrics
                    if 'curriculum/stage' in scalars:
                        stage_data = event_acc.Scalars('curriculum/stage')
                        if stage_data:
                            latest_stage = stage_data[-1].value
                            print(f"\n🎓 Current Stage: {int(latest_stage)}")

                    if 'curriculum/success_rate' in scalars:
                        success_data = event_acc.Scalars('curriculum/success_rate')
                        if success_data:
                            latest_success = success_data[-1].value
                            print(f"✅ Current Success Rate: {latest_success:.2%}")

                    if 'rollout/ep_rew_mean' in scalars:
                        reward_data = event_acc.Scalars('rollout/ep_rew_mean')
                        if reward_data:
                            latest_reward = reward_data[-1].value
                            print(f"🎯 Mean Episode Reward: {latest_reward:.2f}")

                    if 'env/distance_to_cube' in scalars:
                        dist_data = event_acc.Scalars('env/distance_to_cube')
                        if dist_data:
                            latest_dist = dist_data[-1].value
                            print(f"📏 Latest Distance to Cube: {latest_dist:.4f}m")

                    print(f"\nTotal training steps logged: {len(event_acc.Scalars('rollout/ep_rew_mean')) if 'rollout/ep_rew_mean' in scalars else 'N/A'}")

                except Exception as e:
                    print(f"⚠️  Could not load TensorBoard data: {e}")

    # Check curriculum logs
    curriculum_log = os.path.join(run_dir, "curriculum_logs", "stage_transitions.csv")
    if os.path.exists(curriculum_log):
        print(f"\n📋 Curriculum transition log: {curriculum_log}")
        with open(curriculum_log, 'r') as f:
            lines = f.readlines()
            if len(lines) > 1:  # Has data beyond header
                print(f"   Transitions logged: {len(lines) - 1}")
                print(f"\n   Latest entries:")
                for line in lines[-5:]:
                    print(f"     {line.strip()}")

    # Check checkpoints
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.zip')]
        if checkpoints:
            print(f"\n💾 Checkpoints saved: {len(checkpoints)}")
            for cp in sorted(checkpoints):
                print(f"     {cp}")

    print(f"\n{'='*80}\n")


def plot_training_curves(run_dir, output_dir=None):
    """Create training curve plots."""
    if not HAVE_DEPS:
        print("Cannot create plots without matplotlib and tensorboard")
        return

    if output_dir is None:
        output_dir = run_dir

    tensorboard_dir = os.path.join(run_dir, "tensorboard")
    subdirs = [d for d in os.listdir(tensorboard_dir) if os.path.isdir(os.path.join(tensorboard_dir, d))]
    if not subdirs:
        print("No TensorBoard data found")
        return

    event_dir = os.path.join(tensorboard_dir, subdirs[0])
    event_acc = load_tensorboard_data(event_dir)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Training Progress: {os.path.basename(run_dir)}", fontsize=16)

    # Plot 1: Episode reward
    if 'rollout/ep_rew_mean' in event_acc.Tags()['scalars']:
        data = event_acc.Scalars('rollout/ep_rew_mean')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[0, 0].plot(steps, values, 'b-', alpha=0.6)
        axes[0, 0].set_title('Episode Reward Mean')
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Curriculum stage
    if 'curriculum/stage' in event_acc.Tags()['scalars']:
        data = event_acc.Scalars('curriculum/stage')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[0, 1].plot(steps, values, 'g-', linewidth=2)
        axes[0, 1].set_title('Curriculum Stage Progression')
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Stage')
        axes[0, 1].set_yticks([1, 2, 3, 4, 5])
        axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Success rate
    if 'curriculum/success_rate' in event_acc.Tags()['scalars']:
        data = event_acc.Scalars('curriculum/success_rate')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[1, 0].plot(steps, values, 'r-', alpha=0.6)
        axes[1, 0].set_title('Success Rate (Rolling 100 Episodes)')
        axes[1, 0].set_xlabel('Steps')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Distance to cube
    if 'env/distance_to_cube' in event_acc.Tags()['scalars']:
        data = event_acc.Scalars('env/distance_to_cube')
        steps = [d.step for d in data]
        values = [d.value for d in data]
        axes[1, 1].plot(steps, values, 'm-', alpha=0.6)
        axes[1, 1].set_title('Distance to Cube')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Distance (m)')
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = os.path.join(output_dir, "training_curves.png")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"📈 Plots saved to: {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize curriculum training progress")
    parser.add_argument("run_dir", type=str, help="Path to training run directory")
    parser.add_argument("--plot", action="store_true", help="Generate plots (requires matplotlib)")
    parser.add_argument("--output", type=str, help="Output directory for plots")

    args = parser.parse_args()

    if not os.path.exists(args.run_dir):
        print(f"❌ Run directory not found: {args.run_dir}")
        return

    # Print summary
    print_training_summary(args.run_dir)

    # Generate plots if requested
    if args.plot:
        if HAVE_DEPS:
            plot_training_curves(args.run_dir, args.output)
        else:
            print("⚠️  Cannot generate plots without matplotlib and tensorboard")
            print("Install with: pip install tensorboard matplotlib")


if __name__ == "__main__":
    main()
