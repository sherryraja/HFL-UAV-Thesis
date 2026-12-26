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
        DeclareLaunchArgument('speed',         default_value='0.30'),   # m/s
        DeclareLaunchArgument('dt',            default_value='0.05'),   # s
        DeclareLaunchArgument('altitude',      default_value='1.50'),
        DeclareLaunchArgument('log_level',     default_value='info'),

        Node(
            package='drone_nav',
            executable='waypoint_nav',
            name='waypoint_nav',
            output='screen',
            emulate_tty=True,
            arguments=['--ros-args', '--log-level', log_level],
            parameters=[{
                'coppelia_host': coppelia_host,
                'coppelia_port': coppelia_port,
                'target_name':   target_name,
                'speed':         speed,
                'dt':            dt,
                'altitude':      altitude,
                # Optional rectangular bounds (meters); comment out to disable
                # 'bounds': {'xmin': -2.0, 'xmax': 2.0, 'ymin': -2.0, 'ymax': 2.0}
            }],
            respawn=True,
            respawn_delay=2.0,
        )
    ])
