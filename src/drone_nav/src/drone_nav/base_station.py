#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration

class BaseStation(Node):
    """
    Minimal base station:
      - Subscribes to /telemetry/pose (read-only)
      - Publishes /cmd/waypoint (PoseStamped) every few seconds (square pattern)
    """
    def __init__(self):
        super().__init__('base_station')
        self.pose_sub = self.create_subscription(PoseStamped, 'telemetry/pose', self._on_pose, 10)
        self.cmd_pub  = self.create_publisher(PoseStamped, 'cmd/waypoint', 10)

        self._waypoints = [(0.0,0.0,1.5),(1.5,0.0,1.5),(1.5,1.5,1.5),(0.0,1.5,1.5)]
        self._idx = 0
        self._period = Duration(seconds=5.0)
        self._last = self.get_clock().now()

        self.timer = self.create_timer(0.5, self._tick)

    def _on_pose(self, msg: PoseStamped):
        # optional: inspect telemetry here
        pass

    def _tick(self):
        now = self.get_clock().now()
        if now - self._last < self._period:
            return

        x,y,z = self._waypoints[self._idx]
        self._idx = (self._idx + 1) % len(self._waypoints)

        goal = PoseStamped()
        goal.header.stamp = now.to_msg()
        goal.header.frame_id = 'world'
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.position.z = z
        goal.pose.orientation.w = 1.0

        self.cmd_pub.publish(goal)
        self.get_logger().info(f"Sent waypoint: ({x:.2f}, {y:.2f}, {z:.2f})")
        self._last = now

def main(args=None):
    rclpy.init(args=args)
    node = BaseStation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
