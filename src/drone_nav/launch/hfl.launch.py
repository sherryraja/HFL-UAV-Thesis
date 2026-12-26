from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction


SRC = "/ws/src/drone_nav/src/drone_nav"
PARAMS = "/ws/src/drone_nav/params/waypoint_nav.yaml"


def generate_launch_description():
    random_mover = ExecuteProcess(
        cmd=["python3", "-u", f"{SRC}/move_all_8_drones_demo.py"],
        output="screen",
        name="move_all_8_drones",
    )

    zone_monitor = ExecuteProcess(
        cmd=[
            "python3", "-u", f"{SRC}/base_zone_monitor.py",
            "--ros-args", "--params-file", PARAMS,
        ],
        output="screen",
        name="base_zone_monitor",
    )

    edge_selector = ExecuteProcess(
        cmd=["python3", "-u", f"{SRC}/dynamic_edge_selector.py"],
        output="screen",
        name="dynamic_edge_selector",
    )

    assignment_tracker = ExecuteProcess(
        cmd=["python3", "-u", f"{SRC}/zone_aware_fl_client.py"],
        output="screen",
        name="zone_assignment_tracker",
    )

    # This runner starts the global server, four edge servers,
    # and eight clients in pairs. Their edge assignments stay fixed.
    hfl_runner = TimerAction(
        period=10.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    "python3", "-u",
                    f"{SRC}/run_hfl_8_drones_15rounds_seeded.py",
                ],
                output="screen",
                name="hfl_integration_runner",
            )
        ],
    )

    return LaunchDescription([
        random_mover,
        zone_monitor,
        edge_selector,
        assignment_tracker,
        hfl_runner,
    ])