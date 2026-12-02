import gym
from gym import spaces
import numpy as np
import pybullet as p
import pybullet_data
import cv2


class CubeTrackingEnv(gym.Env):
    def __init__(self):
        super(CubeTrackingEnv, self).__init__()

        # Connect to PyBullet
        self.physics_client = p.connect(p.GUI)
        #self.physics_client = p.connect(p.DIRECT)
        p.setTimeStep(1.0 / 500.0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Load environment
        self.plane_id = p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
        self.cube_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf", [0.3, 0, 0.2])
        object_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.urdf", useFixedBase=True)
        rpy_rotation = [0, 0, 3.142]  # Roll, Pitch, Yaw in radians
        quaternion = p.getQuaternionFromEuler(rpy_rotation)
        position = [0.3, 0, 0.0]  # Set desired position (X, Y, Z)
        p.resetBasePositionAndOrientation(object_id, position, quaternion)
        position_collision = [0.3, 0, 0.03]

        #Tower_Horizontal

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Tower_Horizontal.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #Tower_Vertical
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Tower_Vertical.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )


        #Wall

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Wall.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #Platform

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="Platform.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #PiBOX
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="PiBox.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )
        #Bottom

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Bottom.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )
        #camerabox
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/camerabox.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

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

        self.plane_id = p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
        self.cube_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf", [0.3, 0, 0.2])
        object_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.urdf", useFixedBase=True)
        rpy_rotation = [0, 0, 3.142]  # Roll, Pitch, Yaw in radians
        quaternion = p.getQuaternionFromEuler(rpy_rotation)
        position = [0.3, 0, 0.0]  # Set desired position (X, Y, Z)
        p.resetBasePositionAndOrientation(object_id, position, quaternion)
        position_collision = [0.3, 0, 0.03]

                #Tower_Horizontal

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Tower_Horizontal.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #Tower_Vertical
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Tower_Vertical.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )


        #Wall

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Wall.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #Platform

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="Platform.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )

        #PiBOX
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="PiBox.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )
        #Bottom

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Bottom.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )
        #camerabox
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName="/home/iqraq/Reinforcement_Learning/Pybullet/camerabox.stl",
            meshScale=[1, 1, 1]  # Scale if needed
        )
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=-1,  # Visual shape (if already loaded)
            basePosition=position_collision,  # Position
            baseOrientation=p.getQuaternionFromEuler(rpy_rotation)  # Orientation
        )



        # Randomize cube position
        cube_position = np.random.uniform(low=[0.25, -0.06, 0.1], high=[0.32, 0.06, 00.1])
        p.resetBasePositionAndOrientation(self.cube_id, cube_position, [0, 0, 0, 1])

        return self._get_observation()

    def _get_observation(self):
        # End effector position
        end_effector_state = p.getLinkState(self.robot_id, self.end_effector_index)
        end_effector_pos = np.array(end_effector_state[0])

        # Cube position
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id)

        # Joint states
        joint_positions = np.array([p.getJointState(self.robot_id, i)[0] for i in range(self.num_joints)])

        # Concatenate into a single observation vector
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

        # End effector (camera) state
        end_effector_state = p.getLinkState(self.robot_id, self.end_effector_index)
        end_effector_pos = np.array(end_effector_state[0])
        end_effector_orientation = np.array(end_effector_state[1])

        # Cube state
        cube_state = p.getBasePositionAndOrientation(self.cube_id)
        cube_pos = np.array(cube_state[0])
        cube_orientation = np.array(cube_state[1])

        # Compute rotation matrices
        end_effector_rotation_matrix = np.array(p.getMatrixFromQuaternion(end_effector_orientation)).reshape(3, 3)
        cube_rotation_matrix = np.array(p.getMatrixFromQuaternion(cube_orientation)).reshape(3, 3)

        # Camera Z-axis and Cube X-axis
        camera_z_axis = end_effector_rotation_matrix[:, 2]  # Z-axis of the camera
        cube_x_axis = cube_rotation_matrix[:, 0]  # X-axis of the cube

        # Normalize vectors
        camera_z_axis = camera_z_axis / np.linalg.norm(camera_z_axis)
        cube_x_axis = cube_x_axis / np.linalg.norm(cube_x_axis)

        # Dot product for alignment
        alignment = np.dot(camera_z_axis, cube_x_axis)

        # Compute distance
        distance = np.linalg.norm(end_effector_pos - cube_pos)

        # Reward function
        reward = -np.square(distance) # Penalize distance
        reward += alignment * 10  # Reward for alignment

        # Check if cube is visible in the segmentation frame
        camera_data = self._get_camera_view()
        segmentation_image = camera_data[4]
        cube_visible = np.any(segmentation_image == self.cube_id)
        if cube_visible:
            reward += 10  # Reward if cube is visible
        else:
            reward -= 10  # Penalize if cube is not visible

        # Penalize collisions
        contact_points = p.getContactPoints(bodyA=self.robot_id)
        if contact_points:
            reward -= 10  # Penalize collisions

        # Termination condition
        done = distance < 0.05 or reward < -50

        # Debug info
        info = {
            "distance_to_cube": distance,
            "alignment": alignment,
            "cube_visible": cube_visible,
            "collision_detected": len(contact_points) > 0,
        }

        # Display camera image for debugging
        # rgb_image = camera_data[2]
        # rgb_image = np.reshape(rgb_image, (self.camera_height, self.camera_width, 4))[:, :, :3]  # Remove alpha channel
        # rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV
        # cv2.imshow("Camera View", rgb_image)
        # cv2.waitKey(1)

        return obs, reward, done, info


    def _get_camera_view(self):
        end_effector_state = p.getLinkState(self.robot_id, self.end_effector_index)
        end_effector_pos = np.array(end_effector_state[0])
        end_effector_orientation = np.array(end_effector_state[1])

        rotation_matrix = np.array(p.getMatrixFromQuaternion(end_effector_orientation)).reshape(3, 3)
        forward_vector = rotation_matrix[:, 2]  # Z-axis as forward vector
        up_vector = rotation_matrix[:, 1] 
        up_vector = -up_vector# Y-axis as up vector
        target_position = end_effector_pos + forward_vector

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=end_effector_pos,
            cameraTargetPosition=target_position,
            cameraUpVector=up_vector
        )
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=self.aspect_ratio,
            nearVal=self.near_plane,
            farVal=self.far_plane
        )

        return p.getCameraImage(
            width=self.camera_width,
            height=self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix
        )

    def render(self, mode="human"):
        pass

    def close(self):
        p.disconnect()

import time
from stable_baselines3.common.callbacks import BaseCallback

class TrainingProgressCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TrainingProgressCallback, self).__init__(verbose)
        self.start_time = None  # Initialize the start time

    def _on_training_start(self) -> None:
        # Record the start time when training begins
        self.start_time = time.time()

    def _on_step(self) -> bool:
        # Calculate elapsed time
        elapsed_time = time.time() - self.start_time

        # Log progress every 1000 steps
        if self.n_calls % 10 == 0:  # Every 1000 steps
            print(f"Step: {self.n_calls}, Time Elapsed: {elapsed_time:.2f} seconds")

            # Log episode rewards and length
            ep_rewards = self.locals.get("rewards")
            if ep_rewards:
                avg_reward = sum(ep_rewards) / len(ep_rewards)
                print(f"Average Reward: {avg_reward:.2f}")
        return True



if __name__ == "__main__":
    # env = CubeTrackingEnv()
    # obs = env.reset()

    # for _ in range(5000):
    #     action = env.action_space.sample()  # Random action
    #     obs, reward, done, info = env.step(action)
    #     print(f"Obs: {obs}, Reward: {reward}, Done: {done}, Info: {info}")
    #     if done:
    #         obs = env.reset()

    # env.close()

    from stable_baselines3 import SAC

    # Create environment
    env = CubeTrackingEnv()

    # Create the model
    model = SAC("MlpPolicy", env, verbose=1, ent_coef="auto")

    # Instantiate the callback
    callback = TrainingProgressCallback(verbose=1)

    # Train with the callback
    model.learn(total_timesteps=100000, callback=callback)

    # Save the model
    model.save("sac_cube_tracking")
    
