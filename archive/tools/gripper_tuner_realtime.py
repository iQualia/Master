"""
Real-time Gripper Position/Orientation Tuner for PyBullet
Uses PyBullet's built-in debug sliders for live adjustment.

When you find the right values, copy them to your URDF file.
"""

import pybullet as p
import pybullet_data
import time
import math
import os
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: OpenCV not found. Camera view window will be disabled.")
    print("Install with: pip install opencv-python")

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    # Connect to PyBullet with GUI
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # Set up the environment
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # Load your robot (mycobot)
    # The URDF uses package://mycobot/meshes/ but meshes are in ./meshes/
    # We need to create a modified URDF with correct paths
    robot_urdf_original = os.path.join(SCRIPT_DIR, "mycobot_urdf.urdf")
    robot_urdf = os.path.join(SCRIPT_DIR, "mycobot_urdf_tuner_temp.urdf")

    # Read and fix the URDF paths
    with open(robot_urdf_original, 'r') as f:
        urdf_content = f.read()

    # Replace package:// paths with relative paths
    urdf_content = urdf_content.replace('package://mycobot/meshes/', 'meshes/')

    # Remove gripper section from URDF (we load it separately for tuning)
    import re
    urdf_content = re.sub(r'<!-- Gripper attached.*?</link>\s*', '', urdf_content, flags=re.DOTALL)

    # Write temporary URDF
    with open(robot_urdf, 'w') as f:
        f.write(urdf_content)

    try:
        robot_id = p.loadURDF(robot_urdf, [0, 0, 0], useFixedBase=True)
    except Exception as e:
        print(f"Error loading robot URDF: {e}")
        print("Make sure the mesh files are in the correct location.")
        print(f"Expected meshes at: {os.path.join(SCRIPT_DIR, 'meshes')}")
        p.disconnect()
        return

    # Load gripper STL as a separate object for tuning
    gripper_stl = os.path.join(SCRIPT_DIR, "meshes", "Untitled.stl")

    if not os.path.exists(gripper_stl):
        print(f"Warning: Gripper STL not found at {gripper_stl}")
        print("Using a small box as placeholder for the gripper")
        use_placeholder = True
    else:
        use_placeholder = False

    # Create visual shape for gripper (initial scale from tuned URDF)
    initial_scale = 0.115
    if use_placeholder:
        gripper_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[0.02, 0.02, 0.04],
            rgbaColor=[0.6, 0.6, 0.6, 1]
        )
        gripper_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[0.02, 0.02, 0.04]
        )
    else:
        gripper_visual = p.createVisualShape(
            shapeType=p.GEOM_MESH,
            fileName=gripper_stl,
            meshScale=[initial_scale, initial_scale, initial_scale],
            rgbaColor=[0.6, 0.6, 0.6, 1]
        )
        gripper_collision = -1  # No collision for now

    # Create gripper as multi-body (we'll update its position each frame)
    gripper_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=gripper_collision if not use_placeholder else -1,
        baseVisualShapeIndex=gripper_visual,
        basePosition=[0, 0, 0.5]
    )

    # Find the end-effector link index
    num_joints = p.getNumJoints(robot_id)
    end_effector_index = -1

    print("\nRobot joints:")
    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        joint_name = joint_info[1].decode('utf-8')
        link_name = joint_info[12].decode('utf-8')
        print(f"  Joint {i}: {joint_name} -> Link: {link_name}")
        if "flange" in link_name.lower() or "joint6_flange" in link_name.lower():
            end_effector_index = i

    if end_effector_index == -1:
        end_effector_index = num_joints - 1
        print(f"\nUsing last joint as end-effector (index {end_effector_index})")
    else:
        print(f"\nFound end-effector at joint index {end_effector_index}")

    # =========================================
    # CAMERA PARAMETERS (from C1.py) - now adjustable
    # =========================================
    near_plane = 0.01
    far_plane = 10

    # =========================================
    # ADD DEBUG SLIDERS FOR REAL-TIME TUNING
    # =========================================
    print("\n" + "="*50)
    print("GRIPPER TUNER - Adjust sliders in PyBullet GUI")
    print("="*50)

    # Position sliders (initial values from tuned URDF)
    pos_x_slider = p.addUserDebugParameter("Pos X (m)", -0.1, 0.1, 0.0)
    pos_y_slider = p.addUserDebugParameter("Pos Y (m)", -0.1, 0.1, 0.0)
    pos_z_slider = p.addUserDebugParameter("Pos Z (m)", -0.05, 0.15, 0.02)

    # Rotation sliders (in radians) - initial values from tuned URDF
    roll_slider = p.addUserDebugParameter("Roll (rad)", -3.14159, 3.14159, -0.033)
    pitch_slider = p.addUserDebugParameter("Pitch (rad)", -3.14159, 3.14159, 0.033)
    yaw_slider = p.addUserDebugParameter("Yaw (rad)", -3.14159, 3.14159, -3.142)

    # Scale slider - initial value from tuned URDF
    scale_slider = p.addUserDebugParameter("Scale", 0.01, 0.3, 0.115)

    # Robot joint sliders to move the arm
    joint_sliders = []
    movable_joints = []
    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        joint_type = joint_info[2]
        joint_name = joint_info[1].decode('utf-8')
        if joint_type == p.JOINT_REVOLUTE:
            lower = joint_info[8]
            upper = joint_info[9]
            slider = p.addUserDebugParameter(f"Robot {joint_name}", lower, upper, 0.0)
            joint_sliders.append(slider)
            movable_joints.append(i)

    # Text display for current values
    text_id = None
    urdf_text_id = None

    # Toggle for camera view
    show_camera_slider = p.addUserDebugParameter("Show Camera View", 0, 1, 1)

    # Camera position offset sliders (relative to end-effector) - initial Y from tuned value
    cam_offset_x_slider = p.addUserDebugParameter("Cam Offset X", -0.1, 0.1, 0.0)
    cam_offset_y_slider = p.addUserDebugParameter("Cam Offset Y", -0.1, 0.1, -0.018)
    cam_offset_z_slider = p.addUserDebugParameter("Cam Offset Z", -0.1, 0.1, 0.0)
    camera_fov_slider = p.addUserDebugParameter("Camera FOV", 30, 120, 60)

    print("\nControls:")
    print("  - Adjust 'Pos X/Y/Z' sliders to move gripper relative to flange")
    print("  - Adjust 'Roll/Pitch/Yaw' sliders to rotate gripper")
    print("  - Adjust 'Scale' slider to resize gripper")
    print("  - Adjust 'Robot joint*' sliders to move the arm")
    print("  - 'Show Camera View' slider toggles the end-effector camera window")
    print("\nPress 'p' in the PyBullet window to print current URDF code")
    print("Press 'q' to quit\n")

    # Set camera position for better view
    p.resetDebugVisualizerCamera(
        cameraDistance=0.6,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 0.3]
    )

    last_scale = initial_scale

    # Main loop
    while True:
        # Read slider values
        pos_x = p.readUserDebugParameter(pos_x_slider)
        pos_y = p.readUserDebugParameter(pos_y_slider)
        pos_z = p.readUserDebugParameter(pos_z_slider)
        roll = p.readUserDebugParameter(roll_slider)
        pitch = p.readUserDebugParameter(pitch_slider)
        yaw = p.readUserDebugParameter(yaw_slider)
        scale = p.readUserDebugParameter(scale_slider)

        # Update robot joint positions
        for slider, joint_idx in zip(joint_sliders, movable_joints):
            joint_val = p.readUserDebugParameter(slider)
            p.resetJointState(robot_id, joint_idx, joint_val)

        # Get the end-effector (flange) position and orientation
        link_state = p.getLinkState(robot_id, end_effector_index)
        flange_pos = link_state[0]  # World position
        flange_orn = link_state[1]  # World orientation (quaternion)

        # Convert local offset to world coordinates
        local_offset = [pos_x, pos_y, pos_z]
        local_rotation = p.getQuaternionFromEuler([roll, pitch, yaw])

        # Combine flange orientation with local gripper rotation
        gripper_world_orn = p.multiplyTransforms(
            [0, 0, 0], flange_orn,
            [0, 0, 0], local_rotation
        )[1]

        # Transform local offset to world coordinates
        offset_world, _ = p.multiplyTransforms(
            flange_pos, flange_orn,
            local_offset, [0, 0, 0, 1]
        )

        # If scale changed, recreate the gripper visual
        if abs(scale - last_scale) > 0.001 and not use_placeholder:
            p.removeBody(gripper_id)
            gripper_visual = p.createVisualShape(
                shapeType=p.GEOM_MESH,
                fileName=gripper_stl,
                meshScale=[scale, scale, scale],
                rgbaColor=[0.6, 0.6, 0.6, 1]
            )
            gripper_id = p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=gripper_visual,
                basePosition=offset_world,
                baseOrientation=gripper_world_orn
            )
            last_scale = scale
        else:
            # Update gripper position and orientation
            p.resetBasePositionAndOrientation(gripper_id, offset_world, gripper_world_orn)

        # Update debug text display
        if text_id is not None:
            p.removeUserDebugItem(text_id)
        if urdf_text_id is not None:
            p.removeUserDebugItem(urdf_text_id)

        # Show current values
        info_text = f"Position: ({pos_x:.3f}, {pos_y:.3f}, {pos_z:.3f})\n"
        info_text += f"Rotation: ({roll:.2f}, {pitch:.2f}, {yaw:.2f}) rad\n"
        info_text += f"         ({math.degrees(roll):.1f}, {math.degrees(pitch):.1f}, {math.degrees(yaw):.1f}) deg\n"
        info_text += f"Scale: {scale:.2f}"

        text_id = p.addUserDebugText(
            info_text,
            [0.3, 0, 0.5],
            textColorRGB=[0, 0, 0],
            textSize=1.2
        )

        # Show URDF snippet
        urdf_snippet = f'<origin xyz="{pos_x:.2f} {pos_y:.2f} {pos_z:.2f}" rpy="{roll:.4f} {pitch:.4f} {yaw:.4f}"/>'
        urdf_text_id = p.addUserDebugText(
            urdf_snippet,
            [0.3, 0, 0.35],
            textColorRGB=[0, 0.5, 0],
            textSize=1.0
        )

        # =========================================
        # END-EFFECTOR CAMERA VIEW (from C1.py)
        # =========================================
        show_camera = p.readUserDebugParameter(show_camera_slider) > 0.5

        if show_camera and HAS_CV2:
            # Read camera parameters from sliders
            camera_width = 480
            camera_height = 640
            fov = p.readUserDebugParameter(camera_fov_slider)
            aspect_ratio = camera_width / camera_height

            # Read camera position offset
            cam_offset_x = p.readUserDebugParameter(cam_offset_x_slider)
            cam_offset_y = p.readUserDebugParameter(cam_offset_y_slider)
            cam_offset_z = p.readUserDebugParameter(cam_offset_z_slider)

            # Get end-effector state
            ee_state = p.getLinkState(robot_id, end_effector_index)
            ee_pos = np.array(ee_state[0])
            ee_orn = np.array(ee_state[1])

            # Compute view matrix (same as C1.py)
            rotation_matrix = np.array(p.getMatrixFromQuaternion(ee_orn)).reshape(3, 3)

            # Apply camera offset in end-effector local frame
            cam_offset_local = np.array([cam_offset_x, cam_offset_y, cam_offset_z])
            cam_offset_world = rotation_matrix @ cam_offset_local
            cam_pos = ee_pos + cam_offset_world

            forward_vector = rotation_matrix[:, 2]  # Z-axis as forward vector
            up_vector = -rotation_matrix[:, 1]      # -Y-axis as up vector
            target_position = cam_pos + forward_vector

            view_matrix = p.computeViewMatrix(
                cameraEyePosition=cam_pos.tolist(),
                cameraTargetPosition=target_position.tolist(),
                cameraUpVector=up_vector.tolist()
            )
            projection_matrix = p.computeProjectionMatrixFOV(
                fov=fov,
                aspect=aspect_ratio,
                nearVal=near_plane,
                farVal=far_plane
            )

            # Get camera image
            _, _, rgb_pixels, _, _ = p.getCameraImage(
                width=camera_width,
                height=camera_height,
                viewMatrix=view_matrix,
                projectionMatrix=projection_matrix
            )

            # Convert to OpenCV format and display
            rgb_image = np.array(rgb_pixels, dtype=np.uint8).reshape(camera_height, camera_width, 4)
            rgb_image = rgb_image[:, :, :3]  # Remove alpha channel
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

            # Add text overlay
            cv2.putText(bgr_image, "End-Effector Camera View", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(bgr_image, f"Pos: ({pos_x:.3f}, {pos_y:.3f}, {pos_z:.3f})", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(bgr_image, f"RPY: ({math.degrees(roll):.1f}, {math.degrees(pitch):.1f}, {math.degrees(yaw):.1f}) deg", (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(bgr_image, f"Cam Offset: ({cam_offset_x:.3f}, {cam_offset_y:.3f}, {cam_offset_z:.3f})", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(bgr_image, f"FOV: {fov:.0f}", (10, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            cv2.imshow("Camera View", bgr_image)
            cv2.waitKey(1)
        elif not show_camera and HAS_CV2:
            cv2.destroyAllWindows()

        # Check for keyboard input
        keys = p.getKeyboardEvents()
        if ord('p') in keys and keys[ord('p')] & p.KEY_WAS_TRIGGERED:
            print("\n" + "="*60)
            print("COPY THIS TO YOUR URDF FILE (gripper_to_flange joint):")
            print("="*60)
            print(f"""
  <!-- Gripper attached to end-effector flange -->
  <joint name="gripper_to_flange" type="fixed">
    <parent link="joint6_flange"/>
    <child link="gripper"/>
    <origin xyz="{pos_x:.2f} {pos_y:.2f} {pos_z:.2f}" rpy="{roll:.4f} {pitch:.4f} {yaw:.4f}"/>
  </joint>

  <link name="gripper">
    <visual>
      <geometry>
        <mesh filename="meshes/Untitled.stl" scale="{scale:.2f} {scale:.2f} {scale:.2f}"/>
      </geometry>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <material name="gripper_gray">
        <color rgba="0.6 0.6 0.6 1"/>
      </material>
    </visual>
    <collision>
      <geometry>
        <mesh filename="meshes/Untitled.stl" scale="{scale:.2f} {scale:.2f} {scale:.2f}"/>
      </geometry>
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </collision>
    <inertial>
      <mass value="0.1"/>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
    </inertial>
  </link>
""")
            print("="*60 + "\n")

        if ord('q') in keys and keys[ord('q')] & p.KEY_WAS_TRIGGERED:
            print("\nQuitting...")
            break

        # Step simulation (for physics, though we're just doing kinematics)
        p.stepSimulation()
        time.sleep(1./240.)

    # Cleanup
    if HAS_CV2:
        cv2.destroyAllWindows()
    p.disconnect()


if __name__ == "__main__":
    main()
