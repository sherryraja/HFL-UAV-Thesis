import math
import time
import random
import rclpy
from geometry_msgs.msg import PoseStamped
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

def distance_xy(first, second):
    """Measure the horizontal distance between two positions."""
    return math.hypot(
        first[0] - second[0],
        first[1] - second[1]
    )


def main():
    print("Connecting to CoppeliaSim...")
    client = RemoteAPIClient(
        host="host.docker.internal",
        port=23000
    )
    sim = client.require("sim")
    print("Connected.")

    # The eight target objects controlled by the drones
    target_paths = [f"/target[{i}]" for i in range(8)]

    targets = []
    positions = []
    headings = []

    print("Checking targets...")
    for path in target_paths:
        target = sim.getObject(path)
        position = sim.getObjectPosition(target, -1)

        targets.append(target)
        positions.append([
            float(position[0]),
            float(position[1]),
            float(position[2])
        ])
        headings.append(random.uniform(-math.pi, math.pi))

        print(f"{path} starting position = {position}")

    # ROS publisher for the positions of all eight drones
    rclpy.init()
    ros_node = rclpy.create_node("random_drone_mover")
    pose_pub = ros_node.create_publisher(
        PoseStamped,
        "/telemetry/pose",
        10
    )

    print("\nStarting random movement for all 8 drones.")
    print("Press Ctrl+C to stop the movement.\n")

    # Movement settings
    speed = 0.20
    dt = 0.05
    turn_strength = 0.12
    safe_distance = 0.45

    # Keep drone targets inside the simulation area
    xmin, xmax = -1.85, 1.85
    ymin, ymax = -1.85, 1.85

    try:
        while True:
            frame_positions = [position.copy() for position in positions]

            for i, target in enumerate(targets):
                x, y, z = frame_positions[i]

                # Randomly adjust this drone's direction a little
                headings[i] += random.uniform(
                    -turn_strength,
                    turn_strength
                )

                # Move a small step in its current direction
                x += speed * dt * math.cos(headings[i])
                y += speed * dt * math.sin(headings[i])

                # Reflect the direction if the target reaches an edge
                if x < xmin or x > xmax:
                    headings[i] = math.pi - headings[i]
                    x = max(xmin, min(xmax, x))

                if y < ymin or y > ymax:
                    headings[i] = -headings[i]
                    y = max(ymin, min(ymax, y))

                # Check this proposed step against the other targets
                too_close = False

                for j, other_position in enumerate(frame_positions):
                    if i == j:
                        continue

                    old_distance = distance_xy(
                        frame_positions[i],
                        other_position
                    )

                    new_distance = math.hypot(
                        x - other_position[0],
                        y - other_position[1]
                    )

                    # Block a step that would reduce the gap below the limit
                    if (new_distance < safe_distance
                            and new_distance <= old_distance):
                        too_close = True
                        headings[i] += math.pi
                        break

                if too_close:
                    x = frame_positions[i][0]
                    y = frame_positions[i][1]

                # Save the updated position and move the CoppeliaSim target
                positions[i] = [x, y, z]
                sim.setObjectPosition(target, -1, positions[i])

                # Publish this drone's pose for zone monitoring
                pose_msg = PoseStamped()
                pose_msg.header.stamp = ros_node.get_clock().now().to_msg()
                pose_msg.header.frame_id = f"drone_{i + 1}"
                pose_msg.pose.position.x = x
                pose_msg.pose.position.y = y
                pose_msg.pose.position.z = z
                pose_msg.pose.orientation.w = 1.0
                pose_pub.publish(pose_msg)

            time.sleep(dt)

    except KeyboardInterrupt:
        print("\nRandom movement stopped.")


if __name__ == "__main__":
    main()