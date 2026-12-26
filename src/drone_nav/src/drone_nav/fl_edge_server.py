# fl_edge_server.py
import flwr as fl
import numpy as np
import argparse
import time
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg
from model import DroneNet, get_weights, set_weights, test
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from typing import List, Tuple, Dict


# ── Argument Parser ──────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--edge-id',        type=int, default=1)
parser.add_argument('--edge-address',   type=str, default='0.0.0.0:9091')
parser.add_argument('--global-address', type=str, default='127.0.0.1:8080')
args = parser.parse_args()

EDGE_ID               = args.edge_id
EDGE_ADDRESS          = args.edge_address
GLOBAL_SERVER_ADDRESS = args.global_address
KAPPA_2 = 5  # edge aggregations per global round
NUM_DRONES            = 2   # drones per edge server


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


# ── Edge Aggregation Strategy ────────────────────────────────────
class EdgeAggregationStrategy(FedAvg):
    """
    Runs on edge server — collects weights from drones.
    Aggregates them using FedAvg — Equation 2 from paper!
    Runs κ2 times before sending up to global server.
    """

    def __init__(self, edge_id: int,model: DroneNet, **kwargs):
        super().__init__(**kwargs)
        self.edge_id = edge_id
        self.model = model
        print(f"[Edge {edge_id}] Ready! Waiting for drones...")

    def aggregate_fit(self, server_round, results, failures):
        print(
        f"[Edge {self.edge_id}] Round {server_round}: "
        f"Aggregating {len(results)} drones..."
    )

        aggregated = super().aggregate_fit(
        server_round, results, failures
    )

        if aggregated is not None:
            parameters, metrics = aggregated

            if parameters is not None:
                weights = parameters_to_ndarrays(parameters)
                set_weights(self.model, weights)
                print(
                f"[Edge {self.edge_id}] Round {server_round}: "
                f"Edge model updated!"
            )

        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            print(f"[Edge {self.edge_id}] Round {server_round}: "
                f"No drone evaluation results.")
            return None, {}

        total = 0
        acc_sum = 0.0

        for _, evaluate_res in results:
            total += evaluate_res.num_examples
            acc_sum += evaluate_res.num_examples * evaluate_res.metrics.get("accuracy", 0.0)

        acc = acc_sum / total if total > 0 else 0.0

        print(f"[Edge {self.edge_id}] Round {server_round}: "
          f"Zone accuracy = {acc:.4f}")

        return super().aggregate_evaluate(
            server_round, results, failures
        )


# ── Edge Server as Client to Global ─────────────────────────────
class EdgeAsGlobalClient(fl.client.NumPyClient):
    """
    Edge server acts as CLIENT toward global server.
    This creates the two-level HFL hierarchy!

    Drones → Edge Server (server to drones)
                  ↓
    Edge Server → Global Server (client to global)
    """

    def __init__(self, edge_id: int):
        self.edge_id     = edge_id
        self.model       = DroneNet()
        self.test_loader = load_test_data()
        print(f"[Edge {edge_id}] Initialized!")

    def get_parameters(self, config: Dict):
        print(f"[Edge {self.edge_id}] Sending model to global server...")
        return get_weights(self.model)

    def fit(self, parameters, config):
        """
        1. Receive global model from cloud
        2. Run edge server for κ2 rounds with drones
        3. Send aggregated edge model back up
        """
        print(f"[Edge {self.edge_id}] Received global model!")
        set_weights(self.model, parameters)

        print(f"[Edge {self.edge_id}] Starting edge aggregation "
              f"({KAPPA_2} rounds)...")

        # Run edge server to collect from drones
        strategy = EdgeAggregationStrategy(
            edge_id=self.edge_id,
            model=self.model,
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=NUM_DRONES,
            min_evaluate_clients=NUM_DRONES,
            min_available_clients=NUM_DRONES,
            initial_parameters=ndarrays_to_parameters(
                get_weights(self.model)
            ),
        )

        fl.server.start_server(
            server_address=EDGE_ADDRESS,
            strategy=strategy,
            config=fl.server.ServerConfig(num_rounds=KAPPA_2),
        )

        print(f"[Edge {self.edge_id}] Edge aggregation complete!")
        return get_weights(self.model), 1, {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loss, accuracy = test(self.model, self.test_loader)
        print(f"[Edge {self.edge_id}] Accuracy: {accuracy:.4f}")
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}


# ── Main ─────────────────────────────────────────────────────────
def main():
    print(f"\n[Edge Server {EDGE_ID}] Starting...")
    print(f"[Edge Server {EDGE_ID}] Listening for drones on {EDGE_ADDRESS}")
    print(f"[Edge Server {EDGE_ID}] Connecting to global: "
          f"{GLOBAL_SERVER_ADDRESS}")

    # Wait for global server to be ready
    print(f"[Edge Server {EDGE_ID}] Waiting for global server...")
    time.sleep(5)

    # Connect to global server using updated API
    fl.client.start_client(
        server_address=GLOBAL_SERVER_ADDRESS,
        client=EdgeAsGlobalClient(edge_id=EDGE_ID).to_client(),
    )


if __name__ == "__main__":
    main()