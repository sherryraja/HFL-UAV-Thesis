# fl_edge_server_seeded.py

import argparse
import time
from typing import Dict

import flwr as fl
from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedAvg
from model import DroneNet, get_weights, set_weights, test
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Argument Parser ──────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--edge-id", type=int, default=1)
parser.add_argument("--edge-address", type=str, default="0.0.0.0:9091")
parser.add_argument(
    "--global-address",
    type=str,
    default="127.0.0.1:8080",
)
args = parser.parse_args()

EDGE_ID = args.edge_id
EDGE_ADDRESS = args.edge_address
GLOBAL_SERVER_ADDRESS = args.global_address

KAPPA_2 = 5
NUM_DRONES = 2


# ── Test Data ────────────────────────────────────────────────────

def load_test_data():
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    test_dataset = datasets.MNIST(
        root="/ws/data",
        train=False,
        download=False,
        transform=transform,
    )

    return DataLoader(
        test_dataset,
        batch_size=20,
        shuffle=False,
    )


# ── Edge Aggregation Strategy ────────────────────────────────────

class EdgeAggregationStrategy(FedAvg):
    """Aggregate updates from the two drones assigned to this edge."""

    def __init__(self, edge_id: int, model: DroneNet, **kwargs):
        super().__init__(**kwargs)
        self.edge_id = edge_id
        self.model = model
        print(f"[Edge {edge_id}] Ready! Waiting for drones...")

    def aggregate_fit(self, server_round, results, failures):
        print(
            f"[Edge {self.edge_id}] Round {server_round}: "
            f"aggregating {len(results)} drones..."
        )

        aggregated = super().aggregate_fit(
            server_round,
            results,
            failures,
        )

        if aggregated is not None:
            parameters, _metrics = aggregated

            if parameters is not None:
                weights = parameters_to_ndarrays(parameters)
                set_weights(self.model, weights)
                print(
                    f"[Edge {self.edge_id}] Round {server_round}: "
                    "edge model updated!"
                )

        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            print(
                f"[Edge {self.edge_id}] Round {server_round}: "
                "no drone evaluation results."
            )
            return None, {}

        total_examples = 0
        accuracy_sum = 0.0

        for _, evaluate_res in results:
            examples = evaluate_res.num_examples
            total_examples += examples
            accuracy_sum += (
                examples * evaluate_res.metrics.get("accuracy", 0.0)
            )

        accuracy = (
            accuracy_sum / total_examples
            if total_examples > 0
            else 0.0
        )

        print(
            f"[Edge {self.edge_id}] Round {server_round}: "
            f"zone accuracy = {accuracy:.4f}"
        )

        return super().aggregate_evaluate(
            server_round,
            results,
            failures,
        )


# ── Edge Server as Client to Global Server ───────────────────────

class EdgeAsGlobalClient(fl.client.NumPyClient):
    """The edge aggregates drone updates, then returns its model globally."""

    def __init__(self, edge_id: int):
        self.edge_id = edge_id
        self.model = DroneNet()
        self.test_loader = load_test_data()
        print(f"[Edge {edge_id}] Initialized!")

    def get_parameters(self, config: Dict):
        print(
            f"[Edge {self.edge_id}] Sending model to global server..."
        )
        return get_weights(self.model)

    def fit(self, parameters, config):
        print(f"[Edge {self.edge_id}] Received global model!")
        set_weights(self.model, parameters)

        print(
            f"[Edge {self.edge_id}] Starting edge aggregation "
            f"({KAPPA_2} rounds)..."
        )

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

        # Preserve the same equal edge weighting as the successful run.
        return get_weights(self.model), 1, {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loss, accuracy = test(self.model, self.test_loader)

        print(
            f"[Edge {self.edge_id}] Accuracy: {accuracy:.4f}"
        )

        return (
            loss,
            len(self.test_loader.dataset),
            {"accuracy": accuracy},
        )


# ── Main ─────────────────────────────────────────────────────────

def main():
    print(f"\n[Edge Server {EDGE_ID}] Starting...")
    print(
        f"[Edge Server {EDGE_ID}] "
        f"Listening for drones on {EDGE_ADDRESS}"
    )
    print(
        f"[Edge Server {EDGE_ID}] "
        f"Connecting to global: {GLOBAL_SERVER_ADDRESS}"
    )
    print(f"[Edge Server {EDGE_ID}] Waiting for global server...")

    time.sleep(5)

    fl.client.start_client(
        server_address=GLOBAL_SERVER_ADDRESS,
        client=EdgeAsGlobalClient(edge_id=EDGE_ID).to_client(),
    )


if __name__ == "__main__":
    main()