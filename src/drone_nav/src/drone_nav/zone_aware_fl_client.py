#!/usr/bin/env python3

import json
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


ASSIGNMENTS_FILE = Path("/ws/results/integration/zone_assignments.json")

VALID_EDGES = {
    "Base 1": "127.0.0.1:9091",
    "Base 2": "127.0.0.1:9092",
    "Base 3": "127.0.0.1:9093",
    "Base 4": "127.0.0.1:9094",
}


class ZoneAssignmentTracker(Node):
    def __init__(self):
        super().__init__("zone_assignment_tracker")

        self.assignments_by_drone = {}

        ASSIGNMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)

        # Remove assignments left over from an earlier run.
        if ASSIGNMENTS_FILE.exists():
            ASSIGNMENTS_FILE.unlink()

        self.subscription = self.create_subscription(
            String,
            "/edge/selected",
            self.edge_callback,
            10,
        )

        self.get_logger().info("Zone assignment tracker started.")
        self.get_logger().info("Listening to /edge/selected")
        self.get_logger().info(f"Saving assignments to {ASSIGNMENTS_FILE}")

    def edge_callback(self, msg: String):
        try:
            assignment = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f"Ignoring non-JSON assignment: {msg.data}")
            return

        drone_id = assignment.get("drone_id")
        base = assignment.get("base")
        edge_address = assignment.get("edge_address")

        valid_drone_ids = {f"drone_{i}" for i in range(1, 9)}

        if drone_id not in valid_drone_ids:
            self.get_logger().warn(f"Ignoring unknown drone ID: {drone_id}")
            return

        if base not in VALID_EDGES or VALID_EDGES[base] != edge_address:
            self.get_logger().warn(
                f"Ignoring invalid base/edge assignment: {assignment}"
            )
            return

        self.assignments_by_drone[drone_id] = {
            "base": base,
            "edge_address": edge_address,
        }

        temporary_file = ASSIGNMENTS_FILE.with_suffix(".tmp")
        temporary_file.write_text(
            json.dumps(self.assignments_by_drone, indent=2)
        )
        temporary_file.replace(ASSIGNMENTS_FILE)

        self.get_logger().info(
            f"Recorded {drone_id} -> {base} -> {edge_address}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = ZoneAssignmentTracker()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()