#!/usr/bin/env python3

from typing import Dict, List
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

class BaseZoneMonitor(Node):
    """
    Splits the floor into 4 quadrants (bases) that cover the whole area.
    When the drone enters a new base, prints a message and publishes a String on /zone/event.
    - Params:
        bounds: JSON string or dict with xmin, xmax, ymin, ymax
        base_names: list[str] names for the 4 bases (default: ["1","2","3","4"])
        hysteresis: float, meters of inner margin to reduce false flips near borders (default: 0.05)
        pose_topic: topic to listen for the drone pose (default: 'telemetry/pose')
        event_topic: topic to publish entry events (default: 'zone/event')
    """
    def __init__(self):
        super().__init__('base_zone_monitor')

        # ---- Parameters ----
        self.declare_parameter('bounds', '{"xmin": -2, "xmax": 2, "ymin": -2, "ymax": 2}')
        self.declare_parameter('base_names', ['1','2','3','4'])
        self.declare_parameter('hysteresis', 0.05)
        self.declare_parameter('pose_topic', 'telemetry/pose')
        self.declare_parameter('event_topic', 'zone/event')

        bounds_param = self.get_parameter('bounds').get_parameter_value()
        if bounds_param.string_value:
            import json as _json
            bounds = _json.loads(bounds_param.string_value)
        else:
            # When provided as a dict directly
            bounds = self.get_parameter('bounds').value

        self.xmin = float(bounds['xmin']); self.xmax = float(bounds['xmax'])
        self.ymin = float(bounds['ymin']); self.ymax = float(bounds['ymax'])
        self.cx = 0.5*(self.xmin + self.xmax)
        self.cy = 0.5*(self.ymin + self.ymax)

        self.base_names: List[str] = list(self.get_parameter('base_names').value)
        # Ensure we have exactly 4 names
        while len(self.base_names) < 4:
            self.base_names.append(str(len(self.base_names)+1))
        self.base_names = self.base_names[:4]

        self.hysteresis: float = float(self.get_parameter('hysteresis').value)
        pose_topic: str = self.get_parameter('pose_topic').value
        event_topic: str = self.get_parameter('event_topic').value

        # ---- Pub/Sub ----
        self.pose_sub = self.create_subscription(PoseStamped, pose_topic, self._on_pose, 10)
        self.event_pub = self.create_publisher(String, event_topic, 10)

        # Track last stable zone to avoid spamming
        self._last_zone_by_drone: Dict[str, int] = {}

        self.get_logger().info(
            f"BaseZoneMonitor ready | bounds=({self.xmin},{self.xmax},{self.ymin},{self.ymax}) | "
            f"center=({self.cx:.2f},{self.cy:.2f}) | names={self.base_names} | hysteresis={self.hysteresis} m | "
            f"pose_topic='{pose_topic}' -> event_topic='{event_topic}'"
        )

    def _which_zone_raw(self, x: float, y: float) -> int:
        # Determine raw zone by center split (quadrants)
        # Zone mapping (x right is +, y forward is +):
        #  0: top-right (x>=cx, y>=cy)   -> Base 1 by default
        #  1: top-left  (x< cx, y>=cy)   -> Base 2
        #  2: bottom-left (x<cx, y<cy)   -> Base 3
        #  3: bottom-right(x>=cx, y<cy)  -> Base 4
        right = x >= self.cx
        top = y >= self.cy
        if right and top:    return 0
        if (not right) and top: return 1
        if (not right) and (not top): return 2
        return 3

    
    def _inside_bounds(self, x: float, y: float) -> bool:
        margin = 1e-6
        return (self.xmin - margin) <= x <= (self.xmax + margin) and (self.ymin - margin) <= y <= (self.ymax + margin)

    def _on_pose(self, msg: PoseStamped):
        drone_id = msg.header.frame_id.strip()

        # Ignore poses that are not tagged as drone_1 through drone_8
        valid_drone_ids = {f"drone_{i}" for i in range(1, 9)}
        if drone_id not in valid_drone_ids:
            return

        x = msg.pose.position.x
        y = msg.pose.position.y

        if not self._inside_bounds(x, y):
            return

        previous_zone = self._last_zone_by_drone.get(drone_id)

        if previous_zone is None:
            zone = self._which_zone_raw(x, y)
        else:
            # Keep each drone in its current zone until it crosses
            # the center line by the hysteresis distance.
            was_right = previous_zone in (0, 3)
            was_top = previous_zone in (0, 1)

            if was_right:
                right = x >= self.cx - self.hysteresis
            else:
                right = x > self.cx + self.hysteresis

            if was_top:
                top = y >= self.cy - self.hysteresis
            else:
                top = y > self.cy + self.hysteresis

            if right and top:
                zone = 0
            elif not right and top:
                zone = 1
            elif not right and not top:
                zone = 2
            else:
                zone = 3

        if zone != previous_zone:
            self._last_zone_by_drone[drone_id] = zone
            base_name = self.base_names[zone]
            drone_label = drone_id.replace("_", " ").title()
            text = f"{drone_label} entered Base {base_name}"
            self.get_logger().info(text)
            self.event_pub.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = BaseZoneMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
        
if __name__ == '__main__':
    main()
