# global_server.py
import random
import json
import torch
import csv
from pathlib import Path
from datetime import datetime
import flwr as fl
import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg
from model import DroneNet, get_weights, set_weights, test
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Configuration ────────────────────────────────────────────────
NUM_GLOBAL_ROUNDS = 15  # complete global rounds
NUM_EDGE_SERVERS  = 4    # one per zone
GLOBAL_ADDRESS    = "0.0.0.0:8080"

RESULTS_DIR = Path("/ws/results")
GLOBAL_RESULTS_FILE = Path(
    "/ws/results/global_results_fixedpair_recovery_seed2026_k1_12_k2_5_g15.csv"
)


# ── Test Data ────────────────────────────────────────────────────
def load_test_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST(
        root='/ws/data',
        train=False,
        download=False,
        transform=transform
    )
    return DataLoader(test_dataset, batch_size=20, shuffle=False)


def save_global_result(round_number, accuracy, loss):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    file_exists = GLOBAL_RESULTS_FILE.exists()

    with open(GLOBAL_RESULTS_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "round",
                "accuracy",
                "loss",
                "num_edge_servers",
                "timestamp"
            ])

        writer.writerow([
            round_number,
            accuracy,
            loss,
            NUM_EDGE_SERVERS,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])


# ── Global Strategy ──────────────────────────────────────────────
class GlobalAggregationStrategy(FedAvg):
    """
    Cloud server strategy.
    Collects edge models from all 4 base stations.
    Averages them into one global model.
    This is Equation 3 from the DHFL paper!
    Runs for 25 global rounds.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model        = DroneNet()
        self.test_loader  = load_test_data()
        self.best_acc     = 0.0
        print("=" * 55)
        print("   DRONE HFL GLOBAL SERVER — Based on DHFL paper")
        print(f"   {NUM_GLOBAL_ROUNDS} global rounds | "
              f"{NUM_EDGE_SERVERS} edge servers")
        print("=" * 55)

    def aggregate_fit(self, server_round, results, failures):
        """
        Aggregate all edge models into one global model.
        Equation 3 from the paper!
        """
        print(f"\n[Global] ── Round {server_round}/"
            f"{NUM_GLOBAL_ROUNDS} ──")
        print(f"[Global] Received models from "
            f"{len(results)} edge servers")

        aggregated = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated is None:
            print("[Global] No aggregation result this round.")
            return aggregated

        parameters, metrics = aggregated

        if parameters is not None:
            weights = parameters_to_ndarrays(parameters)
            set_weights(self.model, weights)
            print("[Global] Global model updated!")
            print("[Global] Sending back to all edge servers...")
        else:
            print("[Global] Aggregated parameters are empty.")

        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        """
        Track accuracy across all zones after each round.
        """
        if not results:
            print("[Global] No evaluation results this round.")
            return None, {}

        total = 0
        acc_sum = 0.0

        for _, evaluate_res in results:
            total += evaluate_res.num_examples
            acc_sum += evaluate_res.num_examples * evaluate_res.metrics.get("accuracy", 0.0)

        acc = acc_sum / total if total > 0 else 0.0

        if acc > self.best_acc:
            self.best_acc = acc
            print(f"[Global] NEW BEST accuracy: {acc:.4f} !")
        else:
            print(f"[Global] Round {server_round} "
                f"accuracy: {acc:.4f}")

        print(f"[Global] Best accuracy so far: {self.best_acc:.4f}")
        print("-" * 55)

        return super().aggregate_evaluate(
        server_round, results, failures
    )

    def evaluate(self, server_round, parameters):
        """
        Test global model on full MNIST test set
        after every round.
        """
        weights = parameters_to_ndarrays(parameters)
        set_weights(self.model, weights)
        loss, accuracy = test(self.model, self.test_loader)
        print(f"[Global] Round {server_round} — "
              f"Test accuracy: {accuracy:.4f} | "
              f"Loss: {loss:.4f}")
        save_global_result(server_round, accuracy, loss)
        return loss, {"accuracy": accuracy}


# ── Main ─────────────────────────────────────────────────────────
def main():
    print("\n[Global Server] Initializing...")

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    # Fresh model for initial weights
    initial_model = DroneNet()

    
    strategy = GlobalAggregationStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_EDGE_SERVERS,
        min_evaluate_clients=NUM_EDGE_SERVERS,
        min_available_clients=NUM_EDGE_SERVERS,
        initial_parameters=ndarrays_to_parameters(
            get_weights(initial_model)
        ),
        
    )

    print(f"[Global Server] Listening on {GLOBAL_ADDRESS}")
    print(f"[Global Server] Waiting for {NUM_EDGE_SERVERS} "
          f"edge servers...\n")

    

    fl.server.start_server(
        server_address=GLOBAL_ADDRESS,
        strategy=strategy,
        config=fl.server.ServerConfig(
            num_rounds=NUM_GLOBAL_ROUNDS
        ),
    )

    print("\n" + "=" * 55)
    print("[Global Server] Training COMPLETE!")
    print(f"[Global Server] Best accuracy: "
          f"{strategy.best_acc:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
