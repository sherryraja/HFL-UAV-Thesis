#!/usr/bin/env python3
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class DynamicEdgeSelector(Node):
    def __init__(self):
        super().__init__("dynamic_edge_selector")

        # Map each base to its corresponding edge server.
        self.edge_map = {
            "Base 1": "127.0.0.1:9091",
            "Base 2": "127.0.0.1:9092",
            "Base 3": "127.0.0.1:9093",
            "Base 4": "127.0.0.1:9094",
        }

        self.current_base_by_drone = {}

        self.zone_sub = self.create_subscription(
            String,
            "/zone/event",
            self.zone_callback,
            10
        )

        self.edge_pub = self.create_publisher(
            String,
            "/edge/selected",
            10
        )

        self.get_logger().info("Dynamic Edge Selector started.")
        self.get_logger().info("Listening to /zone/event")
        self.get_logger().info("Publishing selected edge on /edge/selected")

    def zone_callback(self, msg: String):
        zone_text = msg.data.strip()
        parts = zone_text.split()

        if (
            len(parts) < 5
            or parts[0].lower() != "drone"
            or parts[2].lower() != "entered"
            or parts[3].lower() != "base"
        ):
            self.get_logger().warn(f"Unknown zone event: {zone_text}")
            return

        drone_id = f"drone_{parts[1]}"
        valid_drone_ids = {f"drone_{i}" for i in range(1, 9)}
        if drone_id not in valid_drone_ids:
            self.get_logger().warn(f"Unknown drone in zone event: {zone_text}")
            return

        selected_base = f"Base {parts[4]}"
        selected_edge = self.edge_map.get(selected_base)
        if selected_edge is None:
            self.get_logger().warn(f"Unknown zone event: {zone_text}")
            return

        if self.current_base_by_drone.get(drone_id) != selected_base:
            self.current_base_by_drone[drone_id] = selected_base
            output = f"{zone_text} -> Selected Edge Server: {selected_edge}"
            self.get_logger().info(output)
            assignment = {
                "drone_id": drone_id,
                "base": selected_base,
                "edge_address": selected_edge,
            }
            self.edge_pub.publish(String(data=json.dumps(assignment)))


def main(args=None):
    rclpy.init(args=args)
    node = DynamicEdgeSelector()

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