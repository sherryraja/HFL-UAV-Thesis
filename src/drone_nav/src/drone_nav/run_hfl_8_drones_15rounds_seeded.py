#!/usr/bin/env python3

import os
import signal
import subprocess
import time
from pathlib import Path

from codecarbon import OfflineEmissionsTracker


ROOT = Path("/ws/src/drone_nav/src/drone_nav")
RESULTS_DIR = Path("/ws/results/codecarbon_seeded")
LOG_DIR = Path(
    "/ws/results/codecarbon_logs_8drones_fixedpair_recovery_seed2026_k1_12_k2_5_g15"
)
GLOBAL_RESULTS_FILE = Path(
    "/ws/results/global_results_fixedpair_recovery_seed2026_k1_12_k2_5_g15.csv"
)

NUM_GLOBAL_ROUNDS = 15
KAPPA_2 = 5
EXPECTED_FITS_PER_DRONE_ROUND = KAPPA_2

PROJECT_NAME = "hfl_8drones_fixedpair_recovery_seed2026_k1_12_k2_5_g15"
EMISSIONS_FILE = (
    "hfl_8drones_fixedpair_recovery_seed2026_k1_12_k2_5_g15_emissions.csv"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

PYTHON = "python3"

ENV = {
    **os.environ,
    "PYTHONUNBUFFERED": "1",
    "PYTHONHASHSEED": "2026",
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

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=ENV,
            preexec_fn=os.setsid,
        )
    except Exception:
        log_file.close()
        raise

    processes.append((name, proc, log_file))
    return proc


def read_log(name):
    log_path = LOG_DIR / f"{name}.log"
    if not log_path.exists():
        return ""
    return log_path.read_text(errors="ignore")


def count_text(name, text):
    return read_log(name).count(text)


def get_process(name):
    for process_name, proc, _ in processes:
        if process_name == name:
            return proc
    return None


def wait_for_count(name, text, target_count, timeout=1200):
    print(f"Waiting for {name}: '{text}' count {target_count}")
    start_time = time.time()

    while time.time() - start_time < timeout:
        content = read_log(name)
        current = content.count(text)

        if current >= target_count:
            print(f"{name} reached count {current}.")
            return True

        error_markers = (
            "Address already in use",
            "unrecognized arguments",
            "Traceback (most recent call last)",
        )
        if any(marker in content for marker in error_markers):
            print(f"{name} reported an error:")
            print(content[-3000:])
            return False

        proc = get_process(name)
        if proc is not None and proc.poll() is not None:
            print(
                f"{name} exited with code {proc.returncode} "
                "before reaching the target."
            )
            print(content[-3000:])
            return False

        time.sleep(2)

    print(f"TIMEOUT waiting for {name}")
    print(read_log(name)[-3000:])
    return False


def stop_all():
    for _, proc, _ in processes:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception as exc:
                print(f"Could not send SIGTERM to process {proc.pid}: {exc}")

    time.sleep(3)

    for _, proc, _ in processes:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as exc:
                print(f"Could not send SIGKILL to process {proc.pid}: {exc}")

    for _, _, log_file in processes:
        try:
            log_file.close()
        except Exception:
            pass


def drone_done_count(drone_id):
    completed_rounds = 0

    for round_id in range(1, NUM_GLOBAL_ROUNDS + 1):
        log_path = LOG_DIR / f"drone_{drone_id}_r{round_id}.log"
        if not log_path.exists():
            continue

        fit_count = log_path.read_text(errors="ignore").count(
            "Done! Sending weights back"
        )

        if fit_count == EXPECTED_FITS_PER_DRONE_ROUND:
            completed_rounds += 1

    return completed_rounds


tracker = OfflineEmissionsTracker(
    project_name=PROJECT_NAME,
    output_dir=str(RESULTS_DIR),
    output_file=EMISSIONS_FILE,
    country_iso_code="ITA",
)

emissions = None
tracker_started = False

try:
    print(
        "\nSTARTING SEEDED 8-DRONE HFL — "
        "15 GLOBAL ROUNDS, K1=12, K2=5 + CODECARBON\n"
    )

    tracker.start()
    tracker_started = True

    global_proc = start_process(
        "global_server",
        [PYTHON, "-u", "global_server_seeded.py"],
    )

    time.sleep(8)

    edge_cmds = [
        ("edge_1", "1", "0.0.0.0:9091"),
        ("edge_2", "2", "0.0.0.0:9092"),
        ("edge_3", "3", "0.0.0.0:9093"),
        ("edge_4", "4", "0.0.0.0:9094"),
    ]

    for name, edge_id, edge_address in edge_cmds:
        start_process(
            name,
            [
                PYTHON,
                "-u",
                "fl_edge_server_seeded.py",
                "--edge-id",
                edge_id,
                "--edge-address",
                edge_address,
                "--global-address",
                "127.0.0.1:8080",
            ],
        )
        time.sleep(2)

    # Fixed balanced assignment: two drones per edge for every global round.
    drone_pairs = {
        1: [("1", "127.0.0.1:9091"), ("2", "127.0.0.1:9091")],
        2: [("3", "127.0.0.1:9092"), ("4", "127.0.0.1:9092")],
        3: [("5", "127.0.0.1:9093"), ("6", "127.0.0.1:9093")],
        4: [("7", "127.0.0.1:9094"), ("8", "127.0.0.1:9094")],
    }

    for round_id in range(1, NUM_GLOBAL_ROUNDS + 1):
        print(
            f"\n========== GLOBAL ROUND "
            f"{round_id}/{NUM_GLOBAL_ROUNDS} ==========\n"
        )

        for edge_id in range(1, 5):
            edge_name = f"edge_{edge_id}"

            ready = wait_for_count(
                edge_name,
                "gRPC server running",
                round_id,
                timeout=1200,
            )
            if not ready:
                raise RuntimeError(
                    f"{edge_name} was not ready for round {round_id}"
                )

            print(
                f"\nStarting 2 drones for Edge {edge_id}, "
                f"Round {round_id}\n"
            )

            for drone_id, edge_address in drone_pairs[edge_id]:
                start_process(
                    f"drone_{drone_id}_r{round_id}",
                    [
                        PYTHON,
                        "-u",
                        "fl_drone_client_seeded.py",
                        "--drone-id",
                        drone_id,
                        "--edge-address",
                        edge_address,
                    ],
                )
                time.sleep(8)

            aggregated = wait_for_count(
                edge_name,
                "Edge aggregation complete!",
                round_id,
                timeout=1200,
            )
            if not aggregated:
                raise RuntimeError(
                    f"{edge_name} did not aggregate round {round_id}"
                )

            time.sleep(5)

        updated = wait_for_count(
            "global_server",
            "Global model updated",
            round_id,
            timeout=1200,
        )
        if not updated:
            raise RuntimeError(
                f"Global model was not updated for round {round_id}"
            )

    print(
        f"\nAll {NUM_GLOBAL_ROUNDS} global rounds completed. "
        "Waiting for the global server to finish...\n"
    )

    global_proc.wait(timeout=900)
    time.sleep(10)

finally:
    try:
        if tracker_started:
            emissions = tracker.stop()
    finally:
        stop_all()


print(
    f"\n8-DRONE {NUM_GLOBAL_ROUNDS}-ROUND SEEDED "
    "CODECARBON RUN FINISHED"
)
print(f"Estimated emissions: {emissions} kg CO2")
print(f"Emissions CSV: {RESULTS_DIR / EMISSIONS_FILE}")
print(f"Global results CSV: {GLOBAL_RESULTS_FILE}")
print(f"Logs folder: {LOG_DIR}")

print("\nVALIDATION CHECK")

for drone_id in range(1, 9):
    completed = drone_done_count(drone_id)
    print(
        f"Drone {drone_id} completed rounds with all "
        f"{EXPECTED_FITS_PER_DRONE_ROUND} fits: "
        f"{completed}/{NUM_GLOBAL_ROUNDS}"
    )

for edge_id in range(1, 5):
    count = count_text(
        f"edge_{edge_id}",
        "Edge aggregation complete!",
    )
    print(
        f"Edge {edge_id} aggregation rounds: "
        f"{count}/{NUM_GLOBAL_ROUNDS}"
    )

global_updates = count_text(
    "global_server",
    "Global model updated",
)
print(f"Global model updates: {global_updates}/{NUM_GLOBAL_ROUNDS}")
print(
    "Global training complete:",
    "Training COMPLETE" in read_log("global_server"),
)