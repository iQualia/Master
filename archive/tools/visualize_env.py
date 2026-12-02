"""
Simple script to visualize the PyBullet environment in GUI mode.
Shows the robot, cube, and inspection station setup.
"""

import pybullet as p
import pybullet_data
import time
import numpy as np

# Connect to PyBullet in GUI mode
physics_client = p.connect(p.GUI)
p.setTimeStep(1.0 / 240.0)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)

# Configure camera view
p.resetDebugVisualizerCamera(
    cameraDistance=0.8,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0.2, 0, 0.2]
)

print("Loading environment components...")

# Load ground plane
plane_id = p.loadURDF("plane.urdf")
print("✓ Ground plane loaded")

# Load MyCobot robot
robot_id = p.loadURDF(
    "/home/iqraq/Reinforcement_Learning/Pybullet/mycobot_urdf_copy.urdf",
    [-0.1, 0, 0],
    useFixedBase=True
)
print("✓ MyCobot robot loaded at position [-0.1, 0, 0]")

# Load target cube
cube_id = p.loadURDF(
    "/home/iqraq/Reinforcement_Learning/Pybullet/Cube.urdf",
    [0.3, 0, 0.2]
)
print("✓ Target cube loaded at position [0.3, 0, 0.2]")

# Load inspection station
station_id = p.loadURDF(
    "/home/iqraq/Reinforcement_Learning/Pybullet/Inspection_Station.urdf",
    useFixedBase=True
)
rpy_rotation = [0, 0, 3.142]
quaternion = p.getQuaternionFromEuler(rpy_rotation)
position = [0.3, 0, 0.0]
p.resetBasePositionAndOrientation(station_id, position, quaternion)
print("✓ Inspection station loaded at position [0.3, 0, 0.0]")

# Get robot info
num_joints = p.getNumJoints(robot_id)
print(f"\n📊 Robot Information:")
print(f"   - Total joints: {num_joints}")
print(f"   - Controllable joints: 6 (arm joints)")
print(f"   - End-effector link: link 6")

# Print joint info
print(f"\n🔧 Joint Details:")
for i in range(num_joints):
    joint_info = p.getJointInfo(robot_id, i)
    joint_name = joint_info[1].decode('utf-8')
    joint_type = joint_info[2]
    print(f"   Joint {i}: {joint_name} (Type: {joint_type})")

# Get end-effector position
end_effector_link = 6
ee_state = p.getLinkState(robot_id, end_effector_link)
ee_pos = ee_state[0]
print(f"\n📍 Current End-Effector Position: {ee_pos}")

# Get cube position
cube_pos, cube_orn = p.getBasePositionAndOrientation(cube_id)
print(f"📍 Cube Position: {cube_pos}")

# Calculate distance
distance = np.linalg.norm(np.array(ee_pos) - np.array(cube_pos))
print(f"📏 Distance from End-Effector to Cube: {distance:.3f}m")

print("\n" + "="*60)
print("VISUALIZATION CONTROLS:")
print("="*60)
print("🖱️  Mouse:")
print("   - Left click + drag: Rotate view")
print("   - Right click + drag: Pan view")
print("   - Scroll wheel: Zoom in/out")
print("\n⌨️  Keyboard:")
print("   - W/A/S/D: Move camera")
print("   - Q/E: Move camera up/down")
print("\n💡 What you're seeing:")
print("   - Black robotic arm (MyCobot) on the left")
print("   - Red/colored cube (target object)")
print("   - Inspection station platform")
print("   - The robot's goal: move end-effector to track the cube")
print("\nℹ️  This is the INITIAL state before training")
print("="*60)

print("\n🔄 Running simulation... (Press Ctrl+C to stop)")
print("The robot will stay in its initial pose (no training running)")

try:
    # Run simulation loop - just show the static scene
    step = 0
    while True:
        p.stepSimulation()
        time.sleep(1./240.)

        # Every 2 seconds, print current state
        if step % 480 == 0:  # 240Hz * 2 = 480 steps
            ee_state = p.getLinkState(robot_id, end_effector_link)
            ee_pos = ee_state[0]
            cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
            distance = np.linalg.norm(np.array(ee_pos) - np.array(cube_pos))
            print(f"⏱️  Time: {step/240:.1f}s | Distance to cube: {distance:.3f}m")

        step += 1

except KeyboardInterrupt:
    print("\n\n👋 Shutting down visualization...")
    p.disconnect()
    print("✓ Done!")
