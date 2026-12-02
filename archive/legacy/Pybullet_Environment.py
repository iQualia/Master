import pybullet as p
import pybullet_data
import time

# Connect to PyBullet with GUI
p.connect(p.GUI)

# Set search path for PyBullet's default data
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load a plane to set the ground
planeId = p.loadURDF("plane.urdf")

# Load a random robot (r2d2 is available in PyBullet data)
robotId = p.loadURDF("mycobot_urdf_copy.urdf", [0, 0, 0],useFixedBase=True)

# Keep the simulation running for a few seconds

while True:
    p.stepSimulation()
    time.sleep(0.01)  # Sleep to limit the simulation speed

# Disconnect after simulation
p.disconnect()

