# /// script
# dependencies = ["matplotlib", "numpy"]
# ///
"""Run with uv run --no-project compare_difficulty_reweights.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def main():
    eta = np.linspace(0, 1, 10001)[1:-1]
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.plot(eta, np.ones_like(eta), label="y = 1")
    ax.plot(eta, 1 / eta, label="y = 1 / η")
    ax.plot(eta, 1 / np.sqrt(eta * (1 - eta)), label="y = 1 / √(η(1 - η))")
    # (1, 1) marks the limiting value at the open right endpoint.
    ax.scatter([0.5, 1], [2, 1], color="red", s=32, zorder=3)
    ax.text(0.53, 2.3, "(0.5, 2)")
    ax.text(0.9, 1.3, "(1, 1)")
    ax.set(
        xlim=(0, 1.05),
        ylim=(0, 10),
        xlabel="η",
        ylabel="y",
        title="Comparison of 1, 1/η, and 1/√(η(1-η)) on η ∈ (0, 1)",
    )
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper center")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
