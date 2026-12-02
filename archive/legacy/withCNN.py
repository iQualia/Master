import gym
from gym import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time
import torch
import torch.nn as nn

# CNN for processing the camera image
class CameraCNN(nn.Module):
    def __init__(self):
        super(CameraCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 6, 256),  # Adjust dimensions based on input size
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


class CubeTrackingEnv(gym.Env):
    def __init__(self):
        super(CubeTrackingEnv, self).__init__()

        # Connect to PyBullet
        self.physics_client = p.connect(p.DIRECT)  # Use p.GUI for visualization
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load environment
        self.plane_id = p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
        self.cube_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf", [0.3, 0, 0.2])

        # Camera parameters
        self.camera_width = 64
        self.camera_height = 48
        self.fov = 60
        self.aspect_ratio = self.camera_width / self.camera_height
        self.near_plane = 0.01
        self.far_plane = 10

        # End effector link index
        self.end_effector_index = 6

        # CNN for processing camera input
        self.cnn = CameraCNN()

        # Observation space (cube position, camera features, joint positions)
        self.num_joints = p.getNumJoints(self.robot_id)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 + self.num_joints + 256,),  # 256 = CNN feature size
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
        # End effector position and orientation
        end_effector_state = p.getLinkState(self.robot_id, self.end_effector_index)
        end_effector_pos = np.array(end_effector_state[0])

        # Joint positions
        joint_positions = np.array([p.getJointState(self.robot_id, i)[0] for i in range(self.num_joints)])

        # Camera image
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=end_effector_pos,
            cameraTargetPosition=end_effector_pos + np.array([0, 0, 1]),
            cameraUpVector=[0, 1, 0]
        )
        projection_matrix = p.computeProjectionMatrixFOV(self.fov, self.aspect_ratio, self.near_plane, self.far_plane)
        _, _, rgb_image, _, _ = p.getCameraImage(
            width=self.camera_width,
            height=self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        rgb_image = np.array(rgb_image, dtype=np.float32).reshape(self.camera_height, self.camera_width, 4)[:, :, :3]
        rgb_image = np.transpose(rgb_image, (2, 0, 1)) / 255.0  # Normalize
        rgb_image_tensor = torch.tensor(rgb_image, dtype=torch.float32).unsqueeze(0)

        # Extract features with CNN
        with torch.no_grad():
            camera_features = self.cnn(rgb_image_tensor).numpy().flatten()

        # Combine into observation
        return np.concatenate([end_effector_pos, joint_positions, camera_features])

    def step(self, action):
        # Apply actions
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

        # Reward function
        cube_pos = p.getBasePositionAndOrientation(self.cube_id)[0]
        end_effector_pos = obs[:3]
        distance = np.linalg.norm(np.array(cube_pos) - end_effector_pos)

        # Reward based on distance and camera alignment
        reward = -distance
        contact_points = p.getContactPoints(bodyA=self.robot_id)
        if contact_points:
            reward -= 10  # Penalize collisions

        # Done condition
        done = distance < 0.05 or reward < -50

        return obs, reward, done, {}

    def close(self):
        p.disconnect()
