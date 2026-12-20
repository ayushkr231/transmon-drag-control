"""Plot normalized pulse transfer from saved CSVs without running dynamics."""

import matplotlib.pyplot as plt
import numpy as np
from plot_drag_benchmark import plot_pair, read_csv, results_root


def main():
    root = results_root()
    folder = root / "data/pulse_transfer"
    output = root / "figures/pulse_transfer"
    data = read_csv(folder / "gate_time_sweep.csv")
    fixed = data[data["pulse"] == "fixed_drag"]
    labels = {"fixed_drag": "Reference DRAG", "native_drag": "Device DRAG"}
    plot_pair(
        read_csv(folder / "anharmonicity_sweep.csv"),
        labels,
        "anharmonicity_mhz",
        r"Anharmonicity $\Delta/2\pi$ (MHz)",
        -400,
        output / "anharmonicity",
        "Normalized DRAG transfer at 6 ns",
    )
    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained", figsize=(6, 6))
    for a in np.unique(fixed["anharmonicity_mhz"]):
        rows = data[data["anharmonicity_mhz"] == a]
        plot_pair(
            rows,
            {**labels, "gaussian": "Gaussian"},
            "tg_ns",
            "Gate duration (ns)",
            6,
            output / f"device_{a:.0f}",
            rf"$\Delta/2\pi = {a:.0f}$ MHz",
        )
        rows = rows[rows["pulse"] == "fixed_drag"]
        for ax, key in zip(axes, ("gate_error", "final_leakage")):
            ax.semilogy(rows["tg_ns"], rows[key], label=f"{a:.0f} MHz")
    axes[0].legend(ncol=2, frameon=False, fontsize=8)
    axes[0].set_title("Reference DRAG across five transmons")
    axes[0].set_ylabel(r"Gate error $1-F_g$")
    axes[1].set_ylabel(r"$P_2(t_g\mid 0)$")
    axes[1].set_xlabel("Gate duration (ns)")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"comparison.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
