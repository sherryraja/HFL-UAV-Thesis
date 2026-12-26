# fl_drone_client.py
import random
import flwr as fl
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from typing import List, Tuple, Dict
from model import DroneNet, get_weights, set_weights, train, test


# ── Argument Parser ──────────────────────────────────────────────
# This lets the launch file pass drone-id and edge-address
parser = argparse.ArgumentParser()
parser.add_argument('--drone-id',      type=int, default=0)
parser.add_argument('--edge-address',  type=str, default='127.0.0.1:9091')
args = parser.parse_args()

DRONE_ID             = args.drone_id
EDGE_SERVER_ADDRESS  = args.edge_address
KAPPA_1 = 12  # local mini-batch updates per client fit


# ── Data Loading ─────────────────────────────────────────────────
def load_drone_data(drone_id: int, total_drones: int = 8):
    """
    Each drone gets its OWN non-IID slice of MNIST.

    8-drone split:
    Drone 1 -> digits 0,1
    Drone 2 -> digit 2
    Drone 3 -> digit 3
    Drone 4 -> digit 4
    Drone 5 -> digit 5
    Drone 6 -> digit 6
    Drone 7 -> digit 7
    Drone 8 -> digits 8,9

    This simulates a realistic non-IID drone scenario,
    where each drone observes different local data.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    full_dataset = datasets.MNIST(
        root='/ws/data',
        train=True,
        download=False,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root='/ws/data',
        train=False,
        download=False,
        transform=transform
    )

    digit_map = {
        1: [0, 1],
        2: [2],
        3: [3],
        4: [4],
        5: [5],
        6: [6],
        7: [7],
        8: [8, 9],
    }

    if drone_id not in digit_map:
        raise ValueError(
            f"Invalid drone_id={drone_id}. For 8-drone experiment, use drone IDs 1 to 8."
        )

    selected_digits = digit_map[drone_id]
    print(f"[Drone {drone_id}] Non-IID MNIST digits: {selected_digits}")

    # Fast label-based indexing.
    # This avoids loading every MNIST image just to check its label.
    targets = full_dataset.targets

    train_indices = [
        i for i, label in enumerate(targets)
        if int(label) in selected_digits
    ]

    # Select up to 2,000 matching examples per drone reproducibly
    MAX_SAMPLES_PER_DRONE = 2000
    if len(train_indices) > MAX_SAMPLES_PER_DRONE:
        rng = np.random.default_rng(seed=2026 + drone_id)
        train_indices = rng.choice(
            train_indices,
            size=MAX_SAMPLES_PER_DRONE,
            replace=False
        ).tolist()

    print(f"[Drone {drone_id}] Training samples: {len(train_indices)}")

    train_subset = Subset(full_dataset, train_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=20,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=20,
        shuffle=False
    )

    return train_loader, test_loader


# ── Flower Client ────────────────────────────────────────────────
class DroneFlowerClient(fl.client.NumPyClient):
    """
    Flower client running on each drone.
    Uses updated Flower API (not deprecated).
    """

    def __init__(self, drone_id: int):
        self.drone_id    = drone_id
        self.model       = DroneNet()
        self.train_loader, self.test_loader = load_drone_data(drone_id)
        print(f"[Drone {drone_id}] Ready! Connecting to {EDGE_SERVER_ADDRESS}")

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        print(f"[Drone {self.drone_id}] Sending weights to edge server...")
        return get_weights(self.model)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        # Receive global model
        set_weights(self.model, parameters)
        print(f"[Drone {self.drone_id}] Training locally "
              f"({KAPPA_1} iterations)...")

        # Train locally — κ1 iterations
        train(self.model, self.train_loader, iterations=KAPPA_1)
        print(f"[Drone {self.drone_id}] Done! Sending weights back...")

        return get_weights(self.model), len(self.train_loader.dataset), {}

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict
    ) -> Tuple[float, int, Dict]:
        set_weights(self.model, parameters)
        loss, accuracy = test(self.model, self.test_loader)
        print(f"[Drone {self.drone_id}] Accuracy: {accuracy:.4f}")
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}


# ── Main ─────────────────────────────────────────────────────────
def main():
    print(f"[Drone {DRONE_ID}] Starting...")
    print(f"[Drone {DRONE_ID}] Connecting to edge server "
          f"at {EDGE_SERVER_ADDRESS}")

    seed = 2026 + DRONE_ID
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Updated Flower API — no deprecation warning!
    fl.client.start_client(
        server_address=EDGE_SERVER_ADDRESS,
        client=DroneFlowerClient(drone_id=DRONE_ID).to_client(),
    )


if __name__ == "__main__":
    main()