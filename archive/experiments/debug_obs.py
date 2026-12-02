from C1 import CubeTrackingEnv
import pybullet as p

env = CubeTrackingEnv(mode='headless')
print(f'Expected obs space shape: {env.observation_space.shape}')
print(f'Number of joints in robot: {env.num_joints}')

obs = env.reset()
print(f'\nActual obs shape: {obs.shape}')
print(f'\nObservation breakdown:')
print(f'  ee_pos (3): {obs[0:3]}')
print(f'  cube_pos (3): {obs[3:6]}')
print(f'  joints (7): {obs[6:13]}')
print(f'  distance (1): {obs[13]}')
print(f'  alignment (1): {obs[14]}')
print(f'  visible_flag (1): {obs[15]}')
if len(obs) > 16:
    print(f'  extra value[16]: {obs[16]}')

# Check number of joints in loaded robot
print(f'\nRobot joints in PyBullet: {p.getNumJoints(env.robot_id)}')
env.close()
