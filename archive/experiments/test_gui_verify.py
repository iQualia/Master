"""
Quick test to verify gripper and camera offset in GUI mode.
"""
import sys
sys.path.insert(0, '/home/iqraq/Reinforcement_Learning/Pybullet')

from C1 import CubeTrackingEnv
import time

print("="*60)
print("Testing C1.py environment with updated gripper and camera")
print("="*60)

# Create environment in GUI mode
env = CubeTrackingEnv(mode='gui')
obs = env.reset()

print("\nEnvironment loaded successfully!")
print(f"Observation shape: {obs.shape}")
print("\nRunning for 500 steps with random actions...")
print("Check the PyBullet GUI to see the gripper and camera view.\n")

for i in range(500):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)

    if i % 100 == 0:
        print(f"Step {i}: distance={info.get('distance_to_cube', 'N/A'):.4f}, "
              f"visible={info.get('cube_visible', 'N/A')}")

    if done:
        obs = env.reset()

    time.sleep(0.01)  # Slow down for visualization

print("\nTest complete!")
env.close()
