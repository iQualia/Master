"""
Quick test to verify resume training setup works correctly.
This runs a few episodes to check everything loads properly.
"""

from stable_baselines3 import SAC
from curriculum_env import CurriculumCubeTrackingEnv
import os

print("="*70)
print("TESTING RESUME TRAINING SETUP")
print("="*70)

# Create environment with new 6-stage curriculum
print("\n1. Creating environment...")
env = CurriculumCubeTrackingEnv(log_dir="test_resume_logs", enable_curriculum=True)
print("✓ Environment created")

# Check checkpoint exists
checkpoint_path = "curriculum_runs/20260103_154409/checkpoints/sac_20260103_154409_150000_steps.zip"
replay_buffer_path = "curriculum_runs/20260103_154409/checkpoints/sac_20260103_154409_replay_buffer_150000_steps.pkl"

print(f"\n2. Checking checkpoint files...")
if os.path.exists(checkpoint_path):
    print(f"✓ Model checkpoint found: {checkpoint_path}")
else:
    print(f"✗ Model checkpoint NOT found: {checkpoint_path}")
    exit(1)

if os.path.exists(replay_buffer_path):
    print(f"✓ Replay buffer found: {replay_buffer_path}")
else:
    print(f"⚠ Replay buffer NOT found (will continue without it)")

# Load model
print(f"\n3. Loading model...")
model = SAC.load(checkpoint_path, env=env)
print("✓ Model loaded successfully")

# Load replay buffer if exists
if os.path.exists(replay_buffer_path):
    print(f"\n4. Loading replay buffer...")
    model.load_replay_buffer(replay_buffer_path)
    print("✓ Replay buffer loaded")

# Access the curriculum environment from the vectorized wrapper
# SAC wraps env in Monitor -> DummyVecEnv
# Get the actual curriculum env
actual_env = model.get_env().envs[0].env

# Reset curriculum to Stage 2 (new Stage 1.5)
print(f"\n5. Resetting curriculum to Stage 2...")
print(f"   Current stage: {actual_env.curriculum_manager.current_stage}")
actual_env.curriculum_manager.current_stage = 2
actual_env.curriculum_manager.episode_count = 0
actual_env.curriculum_manager.success_window.clear()
print(f"✓ Curriculum reset to Stage 2")
print(f"   Success criteria: {actual_env.curriculum_manager.stage_criteria[2]}")
print(f"   Success threshold: {actual_env.curriculum_manager.stage_thresholds[2]:.0%}")

# Run a few test episodes
print(f"\n6. Running 3 test episodes...")
for episode in range(3):
    obs = env.reset()
    episode_reward = 0
    done = False
    steps = 0

    while not done and steps < 300:  # Max 300 steps per episode
        action, _states = model.predict(obs, deterministic=False)
        obs, reward, done, info = env.step(action)
        episode_reward += reward
        steps += 1

    print(f"   Episode {episode+1}: {steps} steps, reward={episode_reward:.2f}, "
          f"distance={info.get('distance_to_cube', 0):.3f}m, "
          f"visible={info.get('cube_visible', False)}")

# Check curriculum stats
print(f"\n7. Curriculum status:")
stats = env.get_curriculum_stats()
print(f"   Stage: {stats['stage']}")
print(f"   Success rate: {stats['success_rate']:.2%}")
print(f"   Episodes: {stats['episode_count']}")

env.close()

print("\n" + "="*70)
print("✓ TEST PASSED! Ready to start full training.")
print("="*70)
print("\nTo run full training, use:")
print("python resume_training.py \\")
print("    --checkpoint curriculum_runs/20260103_154409/checkpoints/sac_20260103_154409_150000_steps.zip \\")
print("    --replay_buffer curriculum_runs/20260103_154409/checkpoints/sac_20260103_154409_replay_buffer_150000_steps.pkl \\")
print("    --start_stage 2 \\")
print("    --total_timesteps 500000 \\")
print("    --device cuda")
