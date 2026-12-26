import os
import time
import signal
import subprocess
from pathlib import Path
from codecarbon import OfflineEmissionsTracker

ROOT = Path("/ws/src/drone_nav/src/drone_nav")
RESULTS_DIR = Path("/ws/results/codecarbon_integration")
LOG_DIR = Path("/ws/results/codecarbon_logs_8drones_integration_k1_12_k2_5_g10")

NUM_GLOBAL_ROUNDS = 10

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

PYTHON = "python3"

ENV = {
    **os.environ,
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}

processes = []


def start_process(name, cmd):
    log_path = LOG_DIR / f"{name}.log"
    log_file = open(log_path, "w")

    print(f"Starting {name}: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=ENV,
        preexec_fn=os.setsid,
    )

    processes.append((name, proc, log_file))
    return proc


def read_log(name):
    p = LOG_DIR / f"{name}.log"
    if not p.exists():
        return ""
    return p.read_text(errors="ignore")


def count_text(name, text):
    return read_log(name).count(text)


def wait_for_count(name, text, target_count, timeout=1200):
    print(f"Waiting for {name}: '{text}' count {target_count}")
    start = time.time()

    while time.time() - start < timeout:
        current = count_text(name, text)

        if current >= target_count:
            print(f"{name} reached count {current}.")
            return True

        content = read_log(name)
        if "Address already in use" in content or "unrecognized arguments" in content:
            print(f"{name} failed:")
            print(content[-3000:])
            return False

        time.sleep(2)

    print(f"TIMEOUT waiting for {name}")
    print(read_log(name)[-3000:])
    return False


def stop_all():
    for name, proc, log_file in processes:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass

    time.sleep(3)

    for name, proc, log_file in processes:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

    for name, proc, log_file in processes:
        try:
            log_file.close()
        except Exception:
            pass


def drone_done_count(drone_id):
    total = 0
    for p in LOG_DIR.glob(f"drone_{drone_id}_r*.log"):
        if "Done! Sending weights back" in p.read_text(errors="ignore"):
            total += 1
    return total


tracker = OfflineEmissionsTracker(
    project_name="hfl_8drones_integration_k1_12_k2_5_g10",
    output_dir=str(RESULTS_DIR),
    output_file="hfl_8drones_integration_k1_12_k2_5_g10_emissions.csv",
    country_iso_code="ITA",
)

emissions = None

try:
    print("\nSTARTING LOW-LOAD 8-DRONE HFL — 10 GLOBAL ROUNDS + CODECARBON\n")

    tracker.start()

    global_proc = start_process(
        "global_server",
        [PYTHON, "-u", "global_server_integration.py"],
    )

    time.sleep(8)

    edge_cmds = [
        ("edge_1", "1", "0.0.0.0:9091"),
        ("edge_2", "2", "0.0.0.0:9092"),
        ("edge_3", "3", "0.0.0.0:9093"),
        ("edge_4", "4", "0.0.0.0:9094"),
    ]

    for name, edge_id, edge_addr in edge_cmds:
        start_process(
            name,
            [
                PYTHON, "-u", "fl_edge_server.py",
                "--edge-id", edge_id,
                "--edge-address", edge_addr,
                "--global-address", "127.0.0.1:8080",
            ],
        )
        time.sleep(2)

    drone_pairs = {
        1: [("1", "127.0.0.1:9091"), ("2", "127.0.0.1:9091")],
        2: [("3", "127.0.0.1:9092"), ("4", "127.0.0.1:9092")],
        3: [("5", "127.0.0.1:9093"), ("6", "127.0.0.1:9093")],
        4: [("7", "127.0.0.1:9094"), ("8", "127.0.0.1:9094")],
    }

    for round_id in range(1, NUM_GLOBAL_ROUNDS + 1):
        print(f"\n========== GLOBAL ROUND {round_id}/{NUM_GLOBAL_ROUNDS} ==========\n")

        for edge_id in range(1, 5):
            edge_name = f"edge_{edge_id}"

            ok = wait_for_count(edge_name, "Ready! Waiting for drones", round_id, timeout=1200)
            if not ok:
                raise RuntimeError(f"{edge_name} was not ready for round {round_id}")

            print(f"\nStarting 2 drones for Edge {edge_id}, Round {round_id}\n")

            for drone_id, edge_addr in drone_pairs[edge_id]:
                start_process(
                    f"drone_{drone_id}_r{round_id}",
                    [
                        PYTHON, "-u", "fl_drone_client.py",
                        "--drone-id", drone_id,
                        "--edge-address", edge_addr,
                    ],
                )
                time.sleep(8)

            ok = wait_for_count(edge_name, "Edge aggregation complete!", round_id, timeout=1200)
            if not ok:
                raise RuntimeError(f"{edge_name} did not aggregate round {round_id}")

            time.sleep(5)

        ok = wait_for_count("global_server", "Global model updated", round_id, timeout=1200)
        if not ok:
            raise RuntimeError(f"Global model was not updated for round {round_id}")

    print("\nAll 10 global rounds completed. Waiting for global server to finish...\n")
    global_proc.wait(timeout=900)

    time.sleep(10)

finally:
    emissions = tracker.stop()
    stop_all()

print("\n8-DRONE 10-ROUND LOW-LOAD CODECARBON TRACKING FINISHED")
print(f"Estimated emissions: {emissions} kg CO2")
print(f"Emissions CSV: {RESULTS_DIR / 'hfl_8drones_integration_k1_12_k2_5_g10_emissions.csv'}")
print(f"Logs folder: {LOG_DIR}")

print("\nVALIDATION CHECK")

for i in range(1, 9):
    print(f"Drone {i} completed rounds: {drone_done_count(i)}/{NUM_GLOBAL_ROUNDS}")

for i in range(1, 5):
    print(f"Edge {i} aggregation rounds: {count_text(f'edge_{i}', 'Edge aggregation complete!')}/{NUM_GLOBAL_ROUNDS}")

print(f"Global model updates: {count_text('global_server', 'Global model updated')}/{NUM_GLOBAL_ROUNDS}")
print("Global training complete:", "Training COMPLETE" in read_log("global_server"))
