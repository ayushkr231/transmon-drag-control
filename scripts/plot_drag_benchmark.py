"""Plot the saved physical-transmon benchmark."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_pair(data, labels, x, xlabel, reference, path, title):
    """Compare gate error and final leakage on common horizontal axes."""
    fig, axes = plt.subplots(2, 1, figsize=(6, 5.8), sharex=True, layout="constrained")
    for ax, key, ylabel in zip(
        axes,
        ("gate_error", "final_leakage"),
        (r"Gate error $1-F_g$", r"$P_2(t_g\mid 0)$"),
    ):
        for (name, label), style, color in zip(
            labels.items(), ("-", "--", "-."), ("#17466c", "#c25121", "#168473")
        ):
            rows = data[data["pulse"] == name]
            ax.semilogy(rows[x], rows[key], style, color=color, label=label)
        ax.set_ylabel(ylabel)
        ax.axvline(reference, color="0.5", ls=":", lw=1)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title(title)
    axes[1].set_xlabel(xlabel)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=220)
    plt.close(fig)


def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def results_root():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    return parser.parse_args().results


if __name__ == "__main__":
    root = results_root()
    data = read_csv(root / "data/drag_benchmark/results.csv")
    plot_pair(
        data,
        {
            "gaussian": "Gaussian",
            "drag_first": "First-order DRAG",
            "drag_fifth": "Fifth-order DRAG",
        },
        "tg_ns",
        r"Gate duration $t_g$ (ns)",
        6,
        root / "figures/drag_benchmark/benchmark",
        "Physical-Transmon study",
    )
