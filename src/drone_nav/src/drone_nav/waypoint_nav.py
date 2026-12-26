#!/usr/bin/env python3
import math
import time
import ast
from typing import List, Tuple, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

try:
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
except ImportError:
    raise ImportError("Missing dependency: pip install coppeliasim-zmqremoteapi-client")


Vec3 = Tuple[float, float, float]


class WaypointNav(Node):
    def __init__(self):
        super().__init__('waypoint_nav')

        # -------- Parameters --------
        self.declare_parameter('coppelia_host', 'host.docker.internal')
        self.declare_parameter('coppelia_port', 23000)
        self.declare_parameter('target_name',   '/Quadcopter/target')
        self.declare_parameter('body_path',     '/Quadcopter/base')
        self.declare_parameter('altitude',      1.20)
        self.declare_parameter('speed',         0.12)
        self.declare_parameter('dt',            0.05)

        # Keep target inside these XY bounds
        self.declare_parameter('bounds',        '')

        # Waypoint controller tweaks
        self.declare_parameter('patrol_margin', 0.05)
        self.declare_parameter('lead_max',      0.30)

        # Base station detection
        self.declare_parameter('base_names',    '')
        self.declare_parameter('trigger_radius', 0.25)
        self.declare_parameter('cooldown_sec',  2.0)

        # -------- Read parameters --------
        self.host        = str(self.get_parameter('coppelia_host').value)
        self.port        = int(self.get_parameter('coppelia_port').value)
        self.target_name = str(self.get_parameter('target_name').value)
        self.body_path   = str(self.get_parameter('body_path').value)
        self.altitude    = float(self.get_parameter('altitude').value)
        self.speed       = float(self.get_parameter('speed').value)
        self.dt          = float(self.get_parameter('dt').value)
        self.margin      = float(self.get_parameter('patrol_margin').value)
        self.lead_max    = float(self.get_parameter('lead_max').value)
        self.trigger_r   = float(self.get_parameter('trigger_radius').value)
        self.cooldown    = float(self.get_parameter('cooldown_sec').value)

        # Flexible bounds parsing
        self.bounds = {}
        b = self.get_parameter('bounds').value

        if isinstance(b, dict):
            try:
                self.bounds = {k: float(v) for k, v in b.items()}
            except Exception:
                self.get_logger().warn(f"Bounds dict has non-numeric values: {b!r}. Ignoring.")
        elif isinstance(b, str) and b.strip():
            try:
                parsed = ast.literal_eval(b)
                if isinstance(parsed, dict):
                    self.bounds = {k: float(v) for k, v in parsed.items()}
            except Exception:
                self.get_logger().warn(f"Could not parse 'bounds' param: {b!r}. Ignoring.")

        # Base-station names parsing
        self.base_names: List[str] = []
        raw_bn = self.get_parameter('base_names').value

        if isinstance(raw_bn, list):
            self.base_names = [str(x) for x in raw_bn]
        elif isinstance(raw_bn, str) and raw_bn.strip():
            try:
                maybe_list = ast.literal_eval(raw_bn)
                if isinstance(maybe_list, list):
                    self.base_names = [str(x) for x in maybe_list]
                else:
                    self.base_names = [s.strip() for s in raw_bn.split(',') if s.strip()]
            except Exception:
                self.base_names = [s.strip() for s in raw_bn.split(',') if s.strip()]

        # -------- Publishers --------
        self.status_pub = self.create_publisher(String, 'drone_nav/status', 10)
        self.pose_pub = self.create_publisher(PoseStamped, 'telemetry/pose', 10)

        # -------- Connect to CoppeliaSim --------
        self.sim, self.simx = self._connect_with_retry(self.host, self.port)

        # Handles
        self.target = self._get_handle(self.target_name)

        self.body: Optional[int] = None
        try:
            self.body = self.sim.getObject(self.body_path)
        except Exception:
            self.get_logger().warn(
                f"Body object '{self.body_path}' not found; falling back to target for position."
            )

        # Align target to current body XY at startup
        init_pos = self._get_body_or_target_position()
        self._set_target_position((init_pos[0], init_pos[1], self.altitude))

        # -------- Waypoints --------
        z = self.altitude

        if self.bounds:
            m = max(0.0, self.margin)

            xmin = float(min(self.bounds.get('xmin', 0.0), self.bounds.get('xmax', 0.0))) + m
            xmax = float(max(self.bounds.get('xmin', 0.0), self.bounds.get('xmax', 0.0))) - m
            ymin = float(min(self.bounds.get('ymin', 0.0), self.bounds.get('ymax', 0.0))) + m
            ymax = float(max(self.bounds.get('ymin', 0.0), self.bounds.get('ymax', 0.0))) - m

            self.waypoints: List[Vec3] = [
                (xmin, ymin, z),
                (xmax, ymin, z),
                (xmax, ymax, z),
                (xmin, ymax, z)
            ]
        else:
            a = 1.5
            self.waypoints = [
                (0.0, 0.0, z),
                (a, 0.0, z),
                (a, a, z),
                (0.0, a, z)
            ]

        self.idx = 0
        self._set_target_position(self.waypoints[0])

        # -------- Base stations --------
        self.base_positions: List[Tuple[str, Vec3]] = []
        self.base_last_hit: List[float] = []

        if self.base_names:
            for nm in self.base_names:
                try:
                    h = self.sim.getObject(nm)
                    p = self.sim.getObjectPosition(h, -1)
                    self.base_positions.append((nm, (float(p[0]), float(p[1]), float(p[2]))))
                except Exception:
                    self.get_logger().warn(f"Base station '{nm}' not found.")

            if not self.base_positions:
                self.get_logger().warn("No base stations found by name; falling back to corners.")

        if not self.base_positions:
            if not self.bounds:
                self.get_logger().warn("No 'bounds' provided; using a 2x2m square for virtual bases.")
                xmin, xmax, ymin, ymax = -1.0, 1.0, -1.0, 1.0
            else:
                xmin = float(min(self.bounds.get('xmin', -1.0), self.bounds.get('xmax', 1.0)))
                xmax = float(max(self.bounds.get('xmin', -1.0), self.bounds.get('xmax', 1.0)))
                ymin = float(min(self.bounds.get('ymin', -1.0), self.bounds.get('ymax', 1.0)))
                ymax = float(max(self.bounds.get('ymin', -1.0), self.bounds.get('ymax', 1.0)))

            self.base_positions = [
                ("Base-NW", (xmin, ymax, 0.0)),
                ("Base-NE", (xmax, ymax, 0.0)),
                ("Base-SE", (xmax, ymin, 0.0)),
                ("Base-SW", (xmin, ymin, 0.0))
            ]

        self.base_last_hit = [0.0 for _ in self.base_positions]

        self.get_logger().info(
            f"Connected {self.host}:{self.port} | target='{self.target_name}' "
            f"| speed={self.speed} m/s | dt={self.dt}s | bases={len(self.base_positions)} "
            f"| trigger_r={self.trigger_r} m | pose_topic='telemetry/pose'"
        )

        self.timer = self.create_timer(self.dt, self._update)

    def _connect_with_retry(self, host, port, retries=20, delay=0.5):
        last_err = None

        for _ in range(retries):
            try:
                client = RemoteAPIClient(host=host, port=port)
                sim = client.require('sim')
                return sim, client
            except Exception as e:
                last_err = e
                time.sleep(delay)

        raise RuntimeError(f"Failed to connect to CoppeliaSim at {host}:{port}: {last_err}")

    def _get_handle(self, name: str):
        try:
            return self.sim.getObject(name)
        except Exception:
            alt = 'Quadricopter_target' if name.endswith('Quadcopter/target') or name == 'Quadcopter_target' else 'Quadcopter_target'
            self.get_logger().warn(f"Object '{name}' not found. Trying '{alt}'...")
            h = self.sim.getObject(alt)
            self.target_name = alt
            return h

    def _get_target_position(self) -> Vec3:
        p = self.sim.getObjectPosition(self.target, -1)
        return (float(p[0]), float(p[1]), float(p[2]))

    def _set_target_position(self, pos: Vec3):
        self.sim.setObjectPosition(
            self.target,
            -1,
            [float(pos[0]), float(pos[1]), float(pos[2])]
        )

    def _get_body_or_target_position(self) -> Vec3:
        if self.body is not None:
            try:
                p = self.sim.getObjectPosition(self.body, -1)
                return (float(p[0]), float(p[1]), float(p[2]))
            except Exception:
                pass

        return self._get_target_position()

    @staticmethod
    def _dist2_xy(a: Vec3, b: Vec3) -> float:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return dx * dx + dy * dy

    @staticmethod
    def _dist(a: Vec3, b: Vec3) -> float:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        dz = a[2] - b[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _clamp_xy(self, pos: Vec3) -> Vec3:
        if not self.bounds:
            return pos

        x, y, z = pos

        xmin = self.bounds.get('xmin', x)
        xmax = self.bounds.get('xmax', x)
        ymin = self.bounds.get('ymin', y)
        ymax = self.bounds.get('ymax', y)

        x = min(max(x, xmin), xmax)
        y = min(max(y, ymin), ymax)

        return (x, y, z)

    def _publish_pose(self, drone_pos: Vec3):
        pose_msg = PoseStamped()

        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "world"

        pose_msg.pose.position.x = float(drone_pos[0])
        pose_msg.pose.position.y = float(drone_pos[1])
        pose_msg.pose.position.z = float(drone_pos[2])

        pose_msg.pose.orientation.x = 0.0
        pose_msg.pose.orientation.y = 0.0
        pose_msg.pose.orientation.z = 0.0
        pose_msg.pose.orientation.w = 1.0

        self.pose_pub.publish(pose_msg)

    def _update(self):
        cx, cy, cz = self._get_target_position()
        tx, ty, tz = self.waypoints[self.idx]

        if self._dist((cx, cy, cz), (tx, ty, tz)) < 0.05:
            self.idx = (self.idx + 1) % len(self.waypoints)
            tx, ty, tz = self.waypoints[self.idx]

            self.get_logger().info(
                f'Next waypoint {self.idx + 1}/{len(self.waypoints)}: ({tx:.2f},{ty:.2f},{tz:.2f})'
            )

        dx = tx - cx
        dy = ty - cy
        dz = tz - cz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)

        lead = 0.0

        if self.body is not None:
            try:
                bx, by, bz = self.sim.getObjectPosition(self.body, -1)
                lead = self._dist((bx, by, bz), (cx, cy, cz))
            except Exception:
                pass

        if d > 1e-9:
            if lead > self.lead_max:
                allowed = max(0.0, d - (lead - self.lead_max))
                step = min(self.speed * self.dt, allowed)
            else:
                step = min(self.speed * self.dt, d)

            nx = cx + (dx / d) * step
            ny = cy + (dy / d) * step
            nz = cz + (dz / d) * step
        else:
            nx, ny, nz = tx, ty, tz

        nx, ny, nz = self._clamp_xy((nx, ny, nz))
        nz = self.altitude

        self._set_target_position((nx, ny, nz))

        drone_pos = self._get_body_or_target_position()
        self._publish_pose(drone_pos)

        now_time = self.get_clock().now()
        sec, nsec = now_time.seconds_nanoseconds()
        now = sec + nsec * 1e-9

        r2 = self.trigger_r * self.trigger_r

        for i, (name, p) in enumerate(self.base_positions):
            if self._dist2_xy(drone_pos, p) <= r2:
                if now - self.base_last_hit[i] >= self.cooldown:
                    self.base_last_hit[i] = now

                    text = f"PASS: Drone passed base '{name}' at ({p[0]:.2f},{p[1]:.2f})"
                    self.get_logger().info(text)
                    self.status_pub.publish(String(data=text))

        hb = (
            f'wp={self.idx} '
            f'target=({nx:.2f},{ny:.2f},{nz:.2f}) '
            f'drone=({drone_pos[0]:.2f},{drone_pos[1]:.2f},{drone_pos[2]:.2f}) '
            f'speed={self.speed:.2f} '
            f'lead_max={self.lead_max:.2f}'
        )

        self.status_pub.publish(String(data=hb))


def main(args=None):
    rclpy.init(args=args)
    node = WaypointNav()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
