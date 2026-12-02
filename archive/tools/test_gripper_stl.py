#!/usr/bin/env python3
"""
Quick test to verify gripper STL loads in PyBullet.
This helps determine the correct scale factor before adding to URDF.
"""
import pybullet as p
import pybullet_data

# Connect to PyBullet with GUI
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load ground plane for reference
p.loadURDF('plane.urdf')

# Set camera view
p.resetDebugVisualizerCamera(
    cameraDistance=0.5,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0.1]
)

print("=" * 60)
print("Testing Gripper STL Load")
print("=" * 60)

# Try different scale factors
test_scales = [
    0.0001,  # 0.1mm = 1 unit (very small)
    0.001,   # 1mm = 1 unit (common for CAD)
    0.01,    # 1cm = 1 unit (larger)
]

for i, scale in enumerate(test_scales):
    print(f"\nTest {i+1}/3: scale = {scale}")

    try:
        # Create visual and collision shapes
        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_MESH,
            fileName='meshes/Untitled.stl',
            meshScale=[scale, scale, scale]
        )

        visual_id = p.createVisualShape(
            shapeType=p.GEOM_MESH,
            fileName='meshes/Untitled.stl',
            meshScale=[scale, scale, scale],
            rgbaColor=[0.6, 0.6, 0.6, 1]  # Gray color
        )

        # Create body at different positions
        body_id = p.createMultiBody(
            baseCollisionShapeIndex=shape_id,
            baseVisualShapeIndex=visual_id,
            basePosition=[i * 0.15, 0, 0.2]  # Spread out horizontally
        )

        # Get AABB (bounding box) to measure size
        aabb_min, aabb_max = p.getAABB(body_id)
        size_x = aabb_max[0] - aabb_min[0]
        size_y = aabb_max[1] - aabb_min[1]
        size_z = aabb_max[2] - aabb_min[2]

        print(f"  ✓ Loaded successfully!")
        print(f"  Size (meters): X={size_x:.3f}, Y={size_y:.3f}, Z={size_z:.3f}")
        print(f"  Size (cm): X={size_x*100:.1f}, Y={size_y*100:.1f}, Z={size_z*100:.1f}")

        # Typical gripper dimensions: 5-10cm fingers, 3-6cm base
        if 0.03 < max(size_x, size_y, size_z) < 0.15:
            print(f"  👍 This scale looks GOOD for a gripper!")
        elif max(size_x, size_y, size_z) > 0.15:
            print(f"  ⚠️  Too large (reduce scale)")
        else:
            print(f"  ⚠️  Too small (increase scale)")

    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "=" * 60)
print("Instructions:")
print("=" * 60)
print("1. Look at the PyBullet GUI window")
print("2. Identify which scale looks best (gripper ~5-10cm)")
print("3. Use that scale value in your URDF file")
print("\nPositions:")
print("  - Left gripper   → scale = 0.0001")
print("  - Middle gripper → scale = 0.001  (most common)")
print("  - Right gripper  → scale = 0.01")
print("\nPress Enter to close...")
input()

p.disconnect()
