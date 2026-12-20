"""Rebuild the three report figures from a saved benchmark and transfer sweep."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from sqc.pulses import FifthOrderDRAG, FirstOrderDRAG, GaussianPulse
from sqc.units import mhz_to_omega, ns_to_seconds, omega_to_mhz, seconds_to_ns

ROOT = Path(__file__).resolve().parents[1]
# Pulse ID, legend, colour, line style, marker.
BENCHMARK = [
    ("gaussian", "Gaussian", "#195487", "-", "o"),
    ("drag_first", "First-order DRAG", "#c04b16", "--", "s"),
    ("drag_fifth", "Fifth-order DRAG", "#007960", "-.", "^"),
]
TRANSFER = [
    ("fixed_drag", "Reference calibration", "#c04b16", "--", "o"),
    ("native_drag", "Device-specific calibration", "#644798", "-", "s"),
]
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "axes.labelsize": 10,
    "xtick.top": True,
    "ytick.right": True,
}


def save(fig, path: Path) -> None:
    for ax in fig.axes:
        ax.tick_params(pad=4, length=3)
        ax.tick_params(which="minor", length=1.6, direction="in")
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=3.1,
        columnspacing=2.5,
        borderaxespad=0,
    )
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    if path.name == "gate-duration":
        fig.savefig(path.with_suffix(".png"), dpi=240)
    plt.close(fig)


def waveforms(meta: dict, duration_ns: float, output: Path) -> None:
    """Figure 1 uses the fitted reference spectrum and analytic controls."""
    ref = meta["reference"]
    gaussian = GaussianPulse(ns_to_seconds(duration_ns))
    if gaussian.sigma_fraction != meta["gaussian_sigma_fraction"]:
        raise ValueError("The saved Gaussian width differs from the pulse model.")
    calibration = mhz_to_omega(ref["anharmonicity_mhz"]), ref["coupling_ratio"]
    pulses = [
        gaussian,
        FirstOrderDRAG(gaussian, *calibration),
        FifthOrderDRAG(gaussian, *calibration),
    ]
    t = np.linspace(0, gaussian.tg, 401)
    fig, axes = plt.subplots(1, 3, figsize=(6.58, 1.72))
    fig.subplots_adjust(left=0.064, right=0.985, bottom=0.241, top=0.74, wspace=0.32)
    panels = [
        ("ex", r"(a)   $\mathcal{E}_x/2\pi$  (MHz)"),
        ("ey", r"(b)   $\mathcal{E}_y/2\pi$  (MHz)"),
        ("detuning", r"(c)   $\delta_1/2\pi$  (MHz)"),
    ]
    for ax, (component, title) in zip(axes, panels, strict=True):
        for j, (pulse, style) in enumerate(zip(pulses, BENCHMARK, strict=True)):
            _, label, color, line, _ = style
            ax.plot(
                seconds_to_ns(t),
                omega_to_mhz(getattr(pulse, component)(t)),
                line,
                lw=1.45 - 0.12 * j,
                color=color,
                label=label,
            )
        ax.set(
            xlim=(0, duration_ns),
            xticks=np.linspace(0, duration_ns, 4),
            xlabel="$t$ (ns)",
        )
        ax.set_title(title, fontsize=10, pad=3)
    save(fig, output / "pulse-waveforms")


def observables(csv_path: Path, output: Path, x: str, reference: float) -> None:
    """Figures 2 and 3 use the saved samples without fitting curves."""
    data = np.genfromtxt(
        csv_path, delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    duration = x == "tg_ns"
    styles = BENCHMARK if duration else TRANSFER
    fig, axes = plt.subplots(1, 2, figsize=(6.58, 2.04 if duration else 2.47))
    fig.subplots_adjust(
        left=0.078,
        right=0.985,
        top=0.78 if duration else 0.81,
        bottom=0.21 if duration else 0.18,
        wspace=0.24,
    )
    panels = [
        ("gate_error", r"(a)   Gate error  $1-F_g$"),
        ("final_leakage", r"(b)   Final leakage  $P_2(t_g\mid 0)$"),
    ]
    for ax, (y, title) in zip(axes, panels, strict=True):
        ax.axvline(reference, color="0.45", lw=0.85, ls=":")
        for j, (key, label, color, line, marker) in enumerate(styles):
            rows = data[data["pulse"] == key]
            if not len(rows):
                raise ValueError(f"Missing {key} in {csv_path}")
            ax.semilogy(
                rows[x],
                rows[y],
                line,
                color=color,
                label=label,
                lw=1.25,
                marker=marker,
                ms=2.9,
                mfc="white",
                mew=0.7,
                markevery=(j, 5) if duration else 1,
            )
        ax.set_title(title, fontsize=10, pad=3)
        ax.grid(axis="y", lw=0.4, color=".90")
        if duration:
            ax.set_xlabel(r"Gate duration $t_g$ (ns)")
            ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
            ax.set(ylim=(6e-10, 1), yticks=10.0 ** np.arange(-9, 0, 2))
        else:
            ax.set_xlabel(r"Anharmonicity $\Delta/2\pi$ (MHz)")
            ax.set_xticks([-500, -400, -300, -200])
            ax.yaxis.set_major_locator(LogLocator(numticks=8))
    save(fig, output / ("gate-duration" if duration else "pulse-transfer"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/report")
    args = parser.parse_args()
    benchmark = args.data / "drag_benchmark"
    transfer = args.data / "pulse_transfer"
    meta = json.loads((benchmark / "parameters.json").read_text())
    grids = json.loads((transfer / "parameters.json").read_text())["grids"]
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        waveforms(meta, grids["benchmark_ns"], args.output)
        observables(
            benchmark / "results.csv", args.output, "tg_ns", grids["benchmark_ns"]
        )
        observables(
            transfer / "anharmonicity_sweep.csv",
            args.output,
            "anharmonicity_mhz",
            grids["reference_mhz"],
        )


if __name__ == "__main__":
    main()
