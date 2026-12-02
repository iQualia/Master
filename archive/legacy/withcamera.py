import pybullet as p
import pybullet_data
import numpy as np
import time

# Connect to PyBullet with GUI
p.connect(p.GUI)

# Set up the environment
p.setAdditionalSearchPath(pybullet_data.getDataPath())
plane_id = p.loadURDF("plane.urdf")
robot_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf", [-0.1, 0, 0], useFixedBase=True)
object_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.urdf", useFixedBase=True)
Cube = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf",[0.32, 0.06, 0.1])

object_id = p.loadURDF("/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.urdf", useFixedBase=True)
rpy_rotation = [0, 0, 3.142]  # Roll, Pitch, Yaw in radians
quaternion = p.getQuaternionFromEuler(rpy_rotation)
position = [0.3, 0, 0.02]  # Set desired position (X, Y, Z)
p.resetBasePositionAndOrientation(object_id, position, quaternion)
position_collision = [0.3, 0, 0.05]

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



# shape_id = p.createCollisionShape(
#     shapeType=p.GEOM_MESH,
#     fileName="/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.stl",
# )
# body_id = p.createMultiBody(
#     baseCollisionShapeIndex=shape_id,
#     basePosition=(5, 0, 5),
#     baseOrientation=(10, 0, 0, 1),
# )
# Get cube position and orientation
cube_pos, cube_orientation = p.getBasePositionAndOrientation(Cube)

# Convert quaternion to rotation matrix
cube_rotation_matrix = np.array(p.getMatrixFromQuaternion(cube_orientation)).reshape(3, 3)

# Define local axes
cube_x_axis = cube_rotation_matrix[:, 0]  # Local X-axis
cube_y_axis = cube_rotation_matrix[:, 1]  # Local Y-axis
cube_z_axis = cube_rotation_matrix[:, 2]  # Local Z-axis

# Define axis length for visualization
axis_length = 0.2

# Draw the cube's X-axis (red)
p.addUserDebugLine(
    lineFromXYZ=cube_pos,
    lineToXYZ=[cube_pos[0] + axis_length * cube_x_axis[0],
               cube_pos[1] + axis_length * cube_x_axis[1],
               cube_pos[2] + axis_length * cube_x_axis[2]],
    lineColorRGB=[1, 0, 0],  # Red
    lineWidth=2
)

# Draw the cube's Y-axis (green)
p.addUserDebugLine(
    lineFromXYZ=cube_pos,
    lineToXYZ=[cube_pos[0] + axis_length * cube_y_axis[0],
               cube_pos[1] + axis_length * cube_y_axis[1],
               cube_pos[2] + axis_length * cube_y_axis[2]],
    lineColorRGB=[0, 1, 0],  # Green
    lineWidth=2
)

# Draw the cube's Z-axis (blue)
p.addUserDebugLine(
    lineFromXYZ=cube_pos,
    lineToXYZ=[cube_pos[0] + axis_length * cube_z_axis[0],
               cube_pos[1] + axis_length * cube_z_axis[1],
               cube_pos[2] + axis_length * cube_z_axis[2]],
    lineColorRGB=[0, 0, 1],  # Blue
    lineWidth=2
)



# Set gravity
p.setGravity(0, 0, -9.8)

# Identify the end effector link index
end_effector_index =  6  # Replace with your end effector's link index from the URDF

# Camera parameters
fov = 60                           # Field of view in degrees
aspect_ratio = 1.0                 # Aspect ratio
near_plane = 0.01                  # Near clipping plane
far_plane = 10                     # Far clipping plane

# Simulation loop
for _ in range(2000):
    # Get the end effector's state
    link_state = p.getLinkState(robot_id, end_effector_index)
    end_effector_pos = link_state[0]  # World position
    end_effector_orientation = link_state[1]  # Quaternion (x, y, z, w)

    # Convert quaternion to rotation matrix
    rotation_matrix = p.getMatrixFromQuaternion(end_effector_orientation)
    rotation_matrixx = np.array(rotation_matrix).reshape(3, 3)

    x_axis = rotation_matrixx[:, 0]  # Local X-axis
    y_axis = rotation_matrixx[:, 1]  # Local Y-axis
    z_axis = rotation_matrixx[:, 2]  # Local Z-axis
    axis_length = 0.2

    # Forward vector (camera's viewing direction)
    forward_vector = z_axis


    # Up vector (perpendicular to the surface, defining "up")
    up_vector = [-y_axis[0], -y_axis[1], -y_axis[2]]

    print(end_effector_pos[0])
    print(end_effector_pos[1])
    print(end_effector_pos[2])

    # Camera position and target
    camera_position = end_effector_pos  # Camera is at the end effector
    target_position = [
        end_effector_pos[0] + forward_vector[0],
        end_effector_pos[1] + forward_vector[1],
        end_effector_pos[2] + forward_vector[2],
    ]



    cube_pos, cube_orientation = p.getBasePositionAndOrientation(Cube)

    # Convert quaternion to rotation matrix
    cube_rotation_matrix = np.array(p.getMatrixFromQuaternion(cube_orientation)).reshape(3, 3)

    # Define local axes
    cube_x_axis = cube_rotation_matrix[:, 0]  # Local X-axis
    cube_y_axis = cube_rotation_matrix[:, 1]  # Local Y-axis
    cube_z_axis = cube_rotation_matrix[:, 2]  # Local Z-axis

    # Define axis length for visualization
    axis_length = 0.2

    # Draw the cube's X-axis (red)
    p.addUserDebugLine(
        lineFromXYZ=cube_pos,
        lineToXYZ=[cube_pos[0] + axis_length * cube_x_axis[0],
                cube_pos[1] + axis_length * cube_x_axis[1],
                cube_pos[2] + axis_length * cube_x_axis[2]],
        lineColorRGB=[1, 0, 0],  # Red
        lineWidth=2
    )

    # Draw the cube's Y-axis (green)
    p.addUserDebugLine(
        lineFromXYZ=cube_pos,
        lineToXYZ=[cube_pos[0] + axis_length * cube_y_axis[0],
                cube_pos[1] + axis_length * cube_y_axis[1],
                cube_pos[2] + axis_length * cube_y_axis[2]],
        lineColorRGB=[0, 1, 0],  # Green
        lineWidth=2
    )

    # Draw the cube's Z-axis (blue)
    p.addUserDebugLine(
        lineFromXYZ=cube_pos,
        lineToXYZ=[cube_pos[0] + axis_length * cube_z_axis[0],
                cube_pos[1] + axis_length * cube_z_axis[1],
                cube_pos[2] + axis_length * cube_z_axis[2]],
        lineColorRGB=[0, 0, 1],  # Blue
        lineWidth=2
    )
    p.addUserDebugLine(
        lineFromXYZ=camera_position,  # Start point (camera position)
        lineToXYZ=target_position,    # End point (target position)
        lineColorRGB=[1, 0, 0],       # Red line (RGB color)
        lineWidth=2                   # Thickness of the line
    )

    # Compute the view and projection matrices
    view_matrix = p.computeViewMatrix(camera_position, target_position, up_vector)
    projection_matrix = p.computeProjectionMatrixFOV(fov, aspect_ratio, near_plane, far_plane)

    # Capture the camera image
    width, height, rgb_image, depth_image, segmentation_image = p.getCameraImage(
        width=480, height=640, viewMatrix=view_matrix, projectionMatrix=projection_matrix)

    # Simulate one step
    p.stepSimulation()
    time.sleep(0.01)

p.disconnect()
