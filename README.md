# Hierarchical Federated Learning for Classification Tasks on Simulated Unmanned Aerial Vehicles Using Flower and CoppeliaSim

Source code of the Bachelor's thesis (Computer Science L31, Curriculum: Data Analysis), University of Messina, A.Y. 2025/2026.

- **Candidate:** Shehryar Raja
- **Supervisor:** Prof. Lorenzo Carnevale

## System overview

Three-level hierarchical federated learning (HFL) on MNIST, with simulated drones:

| Level | Count | Role |
|---|---|---|
| Drone clients | 8 | Local training (Flower + PyTorch) |
| Edge servers / base stations | 4 | Aggregate their 2 drones (ports 9091–9094) |
| Global server | 1 | Aggregates the 4 edge models (port 8080) |

Fixed pairing: Edge 1 ← drones 1–2, Edge 2 ← drones 3–4, Edge 3 ← drones 5–6, Edge 4 ← drones 7–8.

CoppeliaSim only provides the visual drone simulation; model training runs in the backend. ROS 2 connects movement to zone monitoring:
`waypoint_nav` / `move_all_8_drones_demo` → `/telemetry/pose` → `base_zone_monitor` → `/zone/event` → `dynamic_edge_selector` → `/edge/selected` → `zone_aware_fl_client`.
Zone events are recorded but do not change client-to-edge assignments (see thesis, Sections 3.2 and 4.2).

## Folder structure

```
HFL_UAV_Thesis_Source_Code/
├── README.md
├── docker-compose.yml          ROS 2 Humble container (project root is mounted at /ws)
├── docker/                     Dockerfile and requirements.txt
├── coppeliasim_scene/          8_drone_scene.ttt  (8 drones, 4 base stations)
├── data/MNIST/raw/             MNIST files (the code loads them offline, download=False)
├── src/drone_nav/              ROS 2 package
│   ├── launch/                 hfl.launch.py (full system) + navigation launch files
│   ├── params/                 waypoint_nav.yaml
│   └── src/drone_nav/          Python sources (see table below)
└── results/                    CSV results, CodeCarbon emissions, comparison figure
```

The `/ws/...` paths used in the code assume the project root is mounted at `/ws` (done by `docker-compose.yml`). Keep the folder layout unchanged.

## Source files

| File(s) | Purpose |
|---|---|
| `model.py` | Neural network, weight get/set, train and test functions |
| `fl_drone_client_seeded.py`, `fl_edge_server_seeded.py`, `global_server_seeded.py` | Drone client, edge server and global server (final seeded version) |
| `run_hfl_8_drones_15rounds_seeded.py` | Runs the 15-round seeded experiment with CodeCarbon |
| `fl_drone_client.py`, `fl_edge_server.py`, `global_server.py` | Earlier (non-seeded) versions, used by the 10-round standalone run |
| `global_server_integration.py` | Global server for the 10-round integrated run |
| `run_hfl_8_drones_10rounds_standalone.py` | 10-round standalone run (HFL only, no simulation) |
| `run_hfl_8_drones_10rounds_integration.py` | 10-round integrated run (with drone movement and zone monitoring) |
| `waypoint_nav.py`, `move_all_8_drones_demo.py` | Drone movement in CoppeliaSim, telemetry publishing |
| `base_station.py`, `base_zone_monitor.py` | Base stations and zone detection |
| `dynamic_edge_selector.py`, `zone_aware_fl_client.py` | Edge selection and zone-assignment tracking |
| `plot_hfl_comparison.py` | Generates the three-run comparison figure |

## How to run

Requirements: Docker, and CoppeliaSim on the host with the ZMQ remote API on port 23000.
Note: `docker-compose.yml` sets `platform: linux/arm64/v8` (Apple Silicon). On Intel/AMD machines change it to `linux/amd64`.

1. Open `coppeliasim_scene/8_drone_scene.ttt` in CoppeliaSim and start the simulation.
2. Build and enter the container:
   ```bash
   docker compose up -d --build
   docker exec -it drone_nav_ros2 bash
   ```
3. Inside the container, build the package:
   ```bash
   source /opt/ros/humble/setup.bash
   cd /ws && colcon build --packages-select drone_nav
   source install/setup.bash
   ```
4. Run the full system (movement, zone monitoring, then the 15-round HFL experiment):
   ```bash
   ros2 launch drone_nav hfl.launch.py
   ```
   The standalone and integrated 10-round runs are started directly:
   ```bash
   python3 -u /ws/src/drone_nav/src/drone_nav/run_hfl_8_drones_10rounds_standalone.py
   python3 -u /ws/src/drone_nav/src/drone_nav/run_hfl_8_drones_10rounds_integration.py
   ```
5. Regenerate the comparison figure:
   ```bash
   python3 /ws/src/drone_nav/src/drone_nav/plot_hfl_comparison.py
   ```

## Results (thesis Table 4.2)

| Run | Rounds | Final accuracy | Time (min) | Energy (Wh) | CO2e (g) | Results file |
|---|---|---|---|---|---|---|
| Standalone | 10 | 82.48% | 20.70 | 4.671 | 1.330 | `global_results_k1_12_k2_5_g10.csv` |
| Integrated | 10 | 68.83% | 20.71 | 4.684 | 1.334 | `global_results_integration_k1_12_k2_5_g10.csv` |
| Seeded integrated | 15 | 82.64% | 30.00 | 6.755 | 1.924 | `global_results_seed2026_k1_12_k2_5_g15.csv` |

Settings: K1 = 12 local updates, K2 = 5 edge rounds, up to 2,000 samples per drone, random seed 2026.
CodeCarbon files are in `results/codecarbon*/`.

`global_results_fixedpair_recovery_seed2026_k1_12_k2_5_g15.csv` (with its emissions file) is a second complete 15-round run with the same settings, produced by the scripts exactly as included here (final accuracy 80.62%, best 85.76%; 34.58 min, 7.909 Wh, 2.252 g CO2e).
