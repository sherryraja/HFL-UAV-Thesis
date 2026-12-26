#!/usr/bin/env python3

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR = Path("/ws/results")

STANDALONE_FILE = RESULTS_DIR / "global_results_k1_12_k2_5_g10.csv"
INTEGRATED_FILE = (
    RESULTS_DIR / "global_results_integration_k1_12_k2_5_g10.csv"
)
SEEDED_FILE = (
    RESULTS_DIR / "global_results_seed2026_k1_12_k2_5_g15.csv"
)

OUTPUT_FILE = RESULTS_DIR / "hfl_three_run_comparison.png"


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)

    required_columns = {"round", "accuracy", "loss"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df["round"] = pd.to_numeric(df["round"], errors="raise")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="raise")
    df["loss"] = pd.to_numeric(df["loss"], errors="raise")

    return df.sort_values("round").reset_index(drop=True)


def main():
    standalone = load_results(STANDALONE_FILE)
    integrated = load_results(INTEGRATED_FILE)
    seeded = load_results(SEEDED_FILE)

    runs = [
        ("Nov 29 standalone — 10 rounds", standalone),
        ("Nov 29 integrated — 10 rounds", integrated),
        ("Nov 29 seeded integrated — 15 rounds", seeded),
    ]

    for label, df in runs:
        if df.empty:
            raise ValueError(f"No results found for: {label}")

    fig, (ax_accuracy, ax_loss) = plt.subplots(
        1, 2, figsize=(15, 7)
    )

    for label, df in runs:
        ax_accuracy.plot(
            df["round"].to_numpy(),
            df["accuracy"].to_numpy() * 100,
            marker="o",
            label=label,
        )
        ax_loss.plot(
            df["round"].to_numpy(),
            df["loss"].to_numpy(),
            marker="o",
            label=label,
        )

    ax_accuracy.axhline(
        80, color="gray", linestyle="--", label="80% target"
    )
    ax_accuracy.set_xlabel("Global round")
    ax_accuracy.set_ylabel("Test accuracy (%)")
    ax_accuracy.set_title("Accuracy")
    ax_accuracy.grid(True)
    ax_accuracy.legend(fontsize=8)

    ax_loss.set_xlabel("Global round")
    ax_loss.set_ylabel("Test loss")
    ax_loss.set_title("Loss")
    ax_loss.grid(True)
    ax_loss.legend(fontsize=8)

    seeded_best = seeded.loc[seeded["accuracy"].idxmax()]
    seeded_final = seeded.iloc[-1]

    fig.suptitle(
        "8-Drone, 4-Edge HFL on MNIST: Three-Run Comparison",
        fontsize=15,
    )

    notes = (
        "Standalone 10 rounds: K1=12, K2=5, up to 2,000 samples/drone; "
        "82.48%; 20.70 min, 4.671 Wh, 1.330 g CO2.\n"
        "Integrated 10 rounds: same HFL settings, with movement and zone "
        "tracking; 68.83%; 20.71 min, 4.684 Wh, 1.334 g CO2.\n"
        f"Seeded 15 rounds: final {seeded_final['accuracy'] * 100:.2f}% "
        f"at round {int(seeded_final['round'])}; best "
        f"{seeded_best['accuracy'] * 100:.2f}% at round "
        f"{int(seeded_best['round'])}; 30.00 min, 6.755 Wh, 1.924 g CO2.\n"
        "The comparison is descriptive: runs differ, and zone tracking did "
        "not dynamically reroute HFL clients. Client pairs stayed fixed "
        "at two drones per edge."
    )

    fig.text(
        0.04,
        0.015,
        notes,
        fontsize=8,
        va="bottom",
        wrap=True,
    )

    fig.tight_layout(rect=[0, 0.16, 1, 0.93])
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Three-run comparison saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()