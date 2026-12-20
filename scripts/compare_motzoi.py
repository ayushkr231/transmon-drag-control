"""Compare simulated errors with digitized estimates from Motzoi et al., Fig. 1."""

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from sqc.dynamics.evolution import propagator
from sqc.experiments.motzoi2009 import reference_transmon
from sqc.hamiltonian.drive import NearestNeighborDrive
from sqc.hamiltonian.rotating_frame import RotatingFrameRWA
from sqc.metrics import gate_fidelity
from sqc.pulses import FifthOrderDRAG, FirstOrderDRAG, GaussianPulse
from sqc.units import ghz_to_omega, ns_to_seconds

ROOT = Path(__file__).resolve().parents[1]


def estimates(times):
    """Interpolate in the logarithmic coordinates of the published plot."""
    points = np.genfromtxt(
        ROOT / "data/validation/motzoi_fig1.csv",
        names=True,
        delimiter=",",
        dtype=None,
        encoding="utf8",
    )
    for curve in ("gaussian", "drag"):
        rows = points[points["curve"] == curve]
        t = rows["tg_ns"]
        if not np.all(np.diff(t) > 0) or t[0] > times[0] or t[-1] < times[-1]:
            raise ValueError(f"Invalid time grid for {curve}")
        yield 10 ** np.interp(times, t, np.log10(rows["gate_error_estimate"]))


def simulate(device, times, lam):
    """Use the same coupling ratio for the pulse calibration and the drive."""
    drive = NearestNeighborDrive(lam)
    errors = []
    for t in times:
        g = GaussianPulse(ns_to_seconds(t))
        # Use the nominal detuning from the paper for both calibrations.
        calibration = g, ghz_to_omega(-0.4), lam
        pulses = g, FirstOrderDRAG(*calibration), FifthOrderDRAG(*calibration)
        frames = [RotatingFrameRWA(device, drive, p) for p in pulses]
        errors.append(
            [1 - gate_fidelity(propagator(frame.H, g.tg)) for frame in frames]
        )
    return np.array(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/validation")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    device = reference_transmon()
    times = np.linspace(3, 8.4, 28)
    gaussian, drag = estimates(times)
    paper = simulate(device, times, np.sqrt(2))
    physical = simulate(device, times, device.coupling_ratio())
    data = np.column_stack([times, gaussian, drag, paper, physical])
    np.savetxt(
        output / "figure1.csv",
        data,
        delimiter=",",
        comments="",
        header="tg_ns,figure_gaussian_est,figure_drag_est,sqrt2_gaussian,sqrt2_eq9,sqrt2_eq10,physical_gaussian,physical_eq9,physical_eq10",
        fmt=["%.1f", "%.4g", "%.4g"] + ["%.12g"] * 6,
    )
    write_report(output / "numerical-verification.pdf", data, device.coupling_ratio())
    print(output)


def sci(value, digits=3):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa} × 10{power}"


def write_report(path, data, lam):
    """Recalculate page one. Page two records the original verification run."""
    ink = "#152e43"
    teal = "#007263"
    grey = "#44586b"
    rust = "#ad4820"

    def txt(x, y, s, size=10, c=ink, b=False):
        f.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            fontweight="bold" if b else "normal",
            va="top",
            linespacing=1.4,
        )

    def line(y):
        f.add_artist(
            Line2D(
                [0.075, 0.925],
                [y, y],
                transform=f.transFigure,
                lw=0.65,
                color="#c7d3d8",
            )
        )

    def page(i, title):
        nonlocal f
        f = plt.figure(figsize=(8.27, 11.69))

        txt(
            0.075,
            0.961,
            "QUANTUM CONTROL     /     NUMERICAL VERIFICATION",
            9,
            teal,
            True,
        )
        txt(0.90, 0.961, f"{i:02d}", 9, teal, True)
        line(0.938)
        txt(0.075, 0.918, title, 17, ink, True)
        line(0.072)
        txt(
            0.075,
            0.058,
            "F. Motzoi et al., Phys. Rev. Lett. 103, 110501 (2009)     •     doi.org/10.1103/PhysRevLett.103.110501",
            8,
            grey,
        )
        txt(
            0.075,
            0.041,
            "Reference run     /     83cc075     •     Python 3.12.3     /     QuTiP 5.3.1     /     SciPy 1.13.1     /     scqubits 4.3.1",
            7.8,
            grey,
        )

    def para(y, s):
        txt(0.075, y, textwrap.fill(s, 99), 9.35, grey)

    def row(y, vals, b=False):
        for x, v in zip([0.075, 0.415, 0.62, 0.795], vals):
            txt(x, y, v, 9, ink, b)

    f = None
    with (
        plt.rc_context(
            {
                "pdf.fonttype": 42,
                "font.size": 9,
                "axes.spines.right": False,
                "axes.spines.top": False,
            }
        ),
        PdfPages(
            path,
            metadata={
                "Title": "DRAG numerical verification",
                "Author": "Ayush Kumar",
                "CreationDate": None,
            },
        ) as pdf,
    ):
        page(1, "DRAG gate error and the published curves")
        para(
            0.871,
            "The solid and dashed lines use the published coupling ratio λ = √2. The dotted line uses the fitted transmon ratio. The Gaussian calculation closely follows Figure 1. The fifth-order calculation shows a larger discrepancy.",
        )

        t, g, r, ga, d1, d5, _, _, p5 = data.T
        a = f.add_axes([0.16, 0.553, 0.735, 0.224])
        for v, color, style, label in [
            (ga, ink, "-", "Gaussian"),
            (d1, "#8b6d2b", "--", "Eq. (9)"),
            (d5, rust, "-", "Eq. (10)"),
            (p5, teal, ":", "Physical Eq. (10)"),
        ]:
            a.semilogy(t, v, style, color=color, label=label, lw=1.7)
        for v, color, name in [(g, ink, "Fig. 1 Gaussian"), (r, rust, "Fig. 1 DRAG")]:
            a.semilogy(t, v, "o", mfc="white", ms=3.7, mec=color, label=name)
        a.set(
            xlabel="Gate duration (ns)",
            ylabel="Gate error  $1-F_g$",
            xlim=(2.94, 8.48),
            ylim=(1e-7, 0.25),
        )
        a.grid(axis="y", alpha=0.22)
        a.legend(
            ncol=3,
            loc="lower left",
            bbox_to_anchor=(-0.06, 1.01),
            frameon=False,
            fontsize=8.1,
        )
        txt(0.075, 0.486, "Gate error at 6 ns", 12, teal, True)
        row(0.457, ["Control", "Figure 1 estimate", "λ = √2", f"λ = {lam:.5f}"], True)
        line(0.439)
        reference = data[t == 6][0]
        blue, red = reference[1:3]
        paper, physical = reference[3:6], reference[6:]
        row(0.429, ["Gaussian", sci(blue, 2), sci(paper[0]), sci(physical[0])])
        row(0.403, ["First-order DRAG, Eq. (9)", "—", sci(paper[1]), sci(physical[1])])
        row(
            0.377,
            [
                "Fifth-order DRAG, Eq. (10)",
                sci(red, 2) + "*",
                sci(paper[2]),
                sci(physical[2]),
            ],
        )
        line(0.353)
        para(
            0.338,
            f"* The caption identifies Gaussian DRAG without specifying its order. The red curve is shown against Eq. (10) as a comparison. At 6 ns Eq. (9) gives about {paper[1] / red:.0f} times the plotted error. With the physical coupling, Eq. (10) reduces error by a factor of {physical[1] / physical[2]:.0f} relative to Eq. (9).",
        )
        txt(0.075, 0.255, "How the comparison was made", 12, teal, True)
        para(
            0.227,
            "The blue and red vector paths were read from page 2 of the published PRL PDF. Tick positions set a linear time axis and a logarithmic error axis. We interpolated the log error at 28 durations from 3.0 to 8.4 ns in 0.2 ns steps. The markers show estimates from the published figure.",
        )
        gaussian = abs(ga / g - 1)
        fifth = abs(d5 / r - 1)
        para(
            0.151,
            f"At λ = √2, the median and maximum absolute relative differences from the plotted curves were {np.median(gaussian):.1%} and {max(gaussian):.1%} for Gaussian, and {np.median(fifth):.1%} and {max(fifth):.1%} for Eq. (10). No parameters were adjusted to fit the plot. The remaining discrepancy cannot be assigned a unique cause from the figure.",
        )
        pdf.savefig(f)
        plt.close(f)
        page(2, "Equation and numerical checks  ·  20 Dec 2026")
        details = [
            (
                "01   Three levels and coupling  ·  Eq. (1)",
                "Independent charge-basis diagonalization gave 0, 5.0 and 9.6 GHz relative to ground. |n₀₁| = 0.972868, |n₁₂| = 1.319024 and λ = 1.355810. The relative 0–2 coupling was below 10⁻¹⁶. Across five devices, changing the cutoff from 30 to 40 moved Δ/2π by less than 0.001 Hz.",
            ),
            (
                "02   Drive quadratures  ·  Eq. (2)",
                "Carrier averaging at fixed envelope verified both quadrature signs. The code takes the interior endpoint values of the derivative. At 6 ns the Y envelope is ±0.1691 rad/ns there. Eq. (2) sets the drive to zero at the endpoints. This only affects explicitly sampled boundaries.",
            ),
            (
                "03   Rotating frame  ·  Eq. (3)",
                "Verified the diagonal (0, δ₁, Δ + 2δ₁), upper coupling (Ex − iEy)/2, λ scaling and Hermiticity. The maximum element difference from an independent matrix was 4.4 × 10⁻¹⁵ rad/ns or less.",
            ),
            (
                "04   Target and Gaussian  ·  Eqs. (4)–(5)",
                "The shifted Gaussian with σ = tg/2 integrated to π within 10⁻¹³ for all 31 durations. For zero leakage coupling an independent test recovered −iX and the free third-level phase within 8.5 × 10⁻¹⁰ per matrix element.",
            ),
            (
                "05   Fidelity  ·  Eq. (6)",
                "For the computational block A, the six-state average agreed with (Tr A†A + |Tr XA|²)/6 within 6.7 × 10⁻¹⁶. No projection renormalization was used. Reported leakage is |U₂₀|² for input |0⟩.",
            ),
            (
                "06   Adiabatic transformation  ·  Eqs. (7)–(8)",
                "A symbolic expansion of VHV† + i(dV/dt)V† through second order in the pulse scale, counting Ey and δ₁ as second order, reproduced the Stark shifts and induced 0–2 coupling λEx²/(8Δ) after removing a scalar phase. V is identity at the Gaussian boundaries.",
            ),
            (
                "07   First-order DRAG  ·  Eq. (9)",
                "The negative derivative quadrature and detuning (λ² − 4)Ex²/(4Δ) cancel the inertial and computational shift terms of Eq. (8). Residual higher-order errors remain.",
            ),
            (
                "08   Fifth-order DRAG  ·  Eq. (10)",
                "All three printed expressions matched, including the 33/24 derivative coefficient. The largest control discrepancy over 101 points per duration and pulse was below 2.3 × 10⁻¹⁵ rad/ns.",
            ),
            (
                "09   Solver and archives  ·  34 tests passed",
                "All 610 archived matrices were reproduced exactly. An independent SciPy integration in scaled time agreed within 4.7 × 10⁻¹² in gate error and 3.3 × 10⁻¹² in leakage. The largest Frobenius unitarity defect was 2.2 × 10⁻¹⁰. RK45 also checked the reference at 2, 6 and 15 ns.",
            ),
            (
                "10   Interpretation  ·  Figure 1",
                "The physical-transmon benchmark uses a fitted charge ratio. Its 5 GHz frequency is a project choice. This audit covers continuous Gaussian controls in the closed three-level RWA model. It does not establish higher-level accuracy, laboratory transfer or topology dependence.",
            ),
        ]
        for i, (h, s) in enumerate(details):
            y = 0.869 - 0.079 * i
            txt(0.075, y, h, 10.5, teal, True)
            para(y - 0.021, s)
        pdf.savefig(f)
        plt.close(f)


if __name__ == "__main__":
    main()
