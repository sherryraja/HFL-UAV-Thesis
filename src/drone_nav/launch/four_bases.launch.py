from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # Prefer source YAML (no build needed after YAML edits); fallback to installed one
    src_yaml = "/ws/src/drone_nav/params/waypoint_nav.yaml"
    if os.path.exists(src_yaml):
        yaml_path = src_yaml
    else:
        pkg_share = get_package_share_directory('drone_nav')
        yaml_path = os.path.join(pkg_share, 'params', 'waypoint_nav.yaml')

    return LaunchDescription([
        Node(
            package='drone_nav',
            executable='waypoint_nav',
            name='waypoint_nav',
            output='screen',
            parameters=[yaml_path],
        ),
        Node(
            package='drone_nav',
            executable='base_zone_monitor',
            name='base_zone_monitor',
            output='screen',
            parameters=[yaml_path],
        ),
    ])
