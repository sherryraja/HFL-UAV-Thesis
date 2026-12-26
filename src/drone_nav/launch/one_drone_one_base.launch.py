from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    coppelia_host = LaunchConfiguration('coppelia_host')
    coppelia_port = LaunchConfiguration('coppelia_port')
    target_name   = LaunchConfiguration('target_name')
    speed         = LaunchConfiguration('speed')
    dt            = LaunchConfiguration('dt')
    altitude      = LaunchConfiguration('altitude')
    log_level     = LaunchConfiguration('log_level')

    return LaunchDescription([
        DeclareLaunchArgument('coppelia_host', default_value='host.docker.internal'),
        DeclareLaunchArgument('coppelia_port', default_value='23000'),
        DeclareLaunchArgument('target_name',   default_value='Quadcopter_target'),
        DeclareLaunchArgument('speed',         default_value='0.10'),
        DeclareLaunchArgument('dt',            default_value='0.10'),
        DeclareLaunchArgument('altitude',      default_value='1.5'),
        DeclareLaunchArgument('log_level',     default_value='info'),

        Node(
            package='drone_nav',
            executable='waypoint_nav',
            name='waypoint_nav',
            output='screen',
            parameters=[{
                'coppelia_host': coppelia_host,
                'coppelia_port': coppelia_port,
                'target_name':   target_name,
                'speed':         speed,
                'dt':            dt,
                'altitude':      altitude,
            }],
            arguments=['--ros-args', '--log-level', log_level],
        ),

        Node(
            package='drone_nav',
            executable='base_station',
            name='base_station',
            output='screen',
            arguments=['--ros-args', '--log-level', log_level],
        ),
    ])
