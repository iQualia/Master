import gym
from gym import spaces
import numpy as np
import pybullet as p
import pybullet_data


class CubeTrackingEnv(gym.Env):
    def __init__(self):
        super(CubeTrackingEnv, self).__init__()

        # Connect to PyBullet
        self.physics_client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load environment
        self.plane_id = p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
        self.cube_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf", [0.3, 0, 0.2])

        # Camera parameters
        self.camera_width = 480
        self.camera_height = 640
        self.fov = 60
        self.aspect_ratio = self.camera_width / self.camera_height
        self.near_plane = 0.01
        self.far_plane = 10

        # End effector link index
        self.end_effector_index = 6

        # Define observation and action spaces
        self.num_joints = p.getNumJoints(self.robot_id)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 + 3 + self.num_joints,),  # End effector pos, cube pos, joint states
            dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_joints,), dtype=np.float32)

        # Reset environment
        self.reset()

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
        self.cube_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf", [0.3, 0, 0.2])

        # Randomize cube position
        cube_position = np.random.uniform(low=[0.2, -0.2, 0.05], high=[0.4, 0.2, 0.2])
        p.resetBasePositionAndOrientation(self.cube_id, cube_position, [0, 0, 0, 1])

        return self._get_observation()

    def _get_observation(self):
        # End effector state
        end_effector_state = p.getLinkState(self.robot_id, self.end_effector_index)
        end_effector_pos = np.array(end_effector_state[0])

        # Cube position
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id)

        # Joint positions
        joint_positions = np.array([p.getJointState(self.robot_id, i)[0] for i in range(self.num_joints)])

        # Combine into observation (without RGB for simplicity)
        return np.concatenate([end_effector_pos, cube_pos, joint_positions])

    def step(self, action):
        # Apply actions to joints
        for i in range(self.num_joints):
            p.setJointMotorControl2(
                bodyUniqueId=self.robot_id,
                jointIndex=i,
                controlMode=p.POSITION_CONTROL,
                targetPosition=action[i],
                force=50
            )

        # Step simulation
        p.stepSimulation()

        # Get observation
        obs = self._get_observation()

        # Reward and termination logic
        cube_pos = obs[3:6]
        end_effector_pos = obs[:3]
        distance = np.linalg.norm(end_effector_pos - cube_pos)

        reward = -distance  # Penalize distance
        contact_points = p.getContactPoints(bodyA=self.robot_id)
        if contact_points:
            reward -= 10  # Penalize collisions

        # Check if the cube is visible in the segmentation mask
        cube_visible = True  # Simplified for now (add proper logic)
        if cube_visible:
            reward += 10
        else:
            reward -= 10

        # Termination condition
        done = distance < 0.05 or reward < -50

        # Debug info (optional)
        info = {
            "distance_to_cube": distance,
            "cube_visible": cube_visible
        }

        # Return all required elements
        return obs, reward, done, info



    def render(self, mode="human"):
        pass

    def close(self):
        p.disconnect()


# Training Example with Stable-Baselines3
if __name__ == "__main__":
    from stable_baselines3 import SAC

    # Create environment
    env = CubeTrackingEnv()

    # Train SAC
    model = SAC("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=100000)

    # Save the model
    model.save("sac_cube_tracking")



    # env = CubeTrackingEnv()
    # obs = env.reset()
    # for _ in range(50000):
    #     action = env.action_space.sample()  # Random action
    #     obs, reward, done, info = env.step(action)
    #     print(f"Obs: {obs}, Reward: {reward}, Done: {done}, Info: {info}")
    #     if done:
    #         break

