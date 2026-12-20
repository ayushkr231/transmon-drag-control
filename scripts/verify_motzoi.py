"""Independent checks of Motzoi et al. (2009), Eqs. (1)–(10), and saved gates."""

from math import exp, pi, tau
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal

from sqc.experiments.motzoi2009 import (
    GATE_TIMES_NS,
    benchmark_pulses,
    frame,
    reference_transmon,
)
from sqc.experiments.pulse_transfer import DEVICES_MHZ
from sqc.models import fit_transmon
from sqc.results import load_results

DATA = Path(__file__).resolve().parents[1] / "data"
AREA = quad(lambda s: exp(-2 * (s - 0.5) ** 2) - exp(-0.5), 0, 1)[0]


def fields(s, duration, pulse, lam, delta):
    """Controls in rad/ns, with s = t / duration. Normalize by quadrature."""
    u = exp(-2 * (s - 0.5) ** 2)
    g = pi * (u - exp(-0.5)) / (duration * AREA)
    if pulse == "gaussian":
        return g, 0.0, 0.0
    dg = -4 * (s - 0.5) * pi * u / (duration**2 * AREA)
    r, a = g / delta, lam**2
    x, y, z = g, -dg / delta, (a - 4) * g * r / 4
    if pulse == "drag_fifth":
        x += g * ((a - 4) * r**2 / 8 - (13 * a * a - 76 * a + 112) * r**4 / 128)
        y *= 1 - 11 * (a - 2) * r**2 / 8
        z -= g * (a - 3) * (a - 4) * r**3 / 16
    elif pulse not in ("drag_first", "fixed_drag", "native_drag"):
        raise ValueError(pulse)
    return x, y, z


def matrix(controls, lam, delta):
    x, y, z = controls
    c = (x - 1j * y) / 2
    return np.array(
        [
            [0, c, 0],
            [c.conjugate(), z, lam * c],
            [0, lam * c.conjugate(), delta + 2 * z],
        ]
    )


def evolve(duration, pulse, device, calibration, method="DOP853"):
    def rhs(s, state):
        h = matrix(fields(s, duration, pulse, *calibration), *device)
        return (-1j * duration * h @ state.reshape(3, 3)).ravel()

    solution = solve_ivp(
        rhs,
        (0, 1),
        np.eye(3, dtype=complex).ravel(),
        rtol=2e-13,
        atol=2e-15,
        method=method,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1].reshape(3, 3)


def error(u):
    a = u[:2, :2]
    return 1 - (np.vdot(a, a).real + abs(a[0, 1] + a[1, 0]) ** 2) / 6


def check_transformation():
    """Expand the transformed Hamiltonian through second order, removing its scalar phase."""
    d, l, x, y, z, dx = sp.symbols("Delta lambda Ex Ey delta1 dEx", real=True)
    upper = sp.Matrix([[0, 1, 0], [0, 0, l], [0, 0, 0]])
    Y = sp.I * (upper.T - upper)
    generator = -sp.I * x * Y / (2 * d)

    def comm(h):
        return generator * h - h * generator

    h0, h1 = sp.diag(0, 0, d), x * (upper + upper.T) / 2
    second = (
        sp.diag(0, z, 2 * z)
        + y * Y / 2
        + comm(h1)
        + comm(comm(h0)) / 2
        + dx * Y / (2 * d)
    )
    second -= second[0, 0] * sp.eye(3)
    shift = sp.diag(
        0, z + (4 - l**2) * x**2 / (4 * d), 2 * z + (l**2 + 2) * x**2 / (4 * d)
    )
    shift[0, 2] = shift[2, 0] = l * x**2 / (8 * d)
    if sp.simplify(second - shift - (y + dx / d) * Y / 2) != sp.zeros(3):
        raise ValueError("Second-order transformation disagrees with Eq. (8)")
    corrected = second.subs({y: -dx / d, z: (l**2 - 4) * x**2 / (4 * d)})
    if sp.simplify(corrected[:2, :2]) != sp.zeros(2):
        raise ValueError("Eq. (9) failed to cancel the computational correction")
    print("Second-order transformation and DRAG cancellation passed")


def check_controls(device):
    lam, delta = device.coupling_ratio(), device.anharmonicity() * 1e-9
    phase = np.arange(64) * tau / 64
    drive = np.diag([1.0, lam], 1)
    n = np.arange(3)
    for x, y in [(1, 0), (0, 1)]:
        avg = np.mean(
            [
                (x * np.cos(p) + y * np.sin(p))
                * (drive + drive.T)
                * np.exp(1j * p * (n[:, None] - n))
                for p in phase
            ],
            axis=0,
        )
        np.testing.assert_allclose(avg, matrix((x, y, 0), lam, 0), atol=1e-14, rtol=0)
    limits = np.zeros(3)
    for duration in GATE_TIMES_NS:
        pulses = benchmark_pulses(device, duration)
        g = pulses["gaussian"]
        np.testing.assert_allclose(quad(g.ex, 0, g.tg)[0], pi, atol=1e-13, rtol=0)
        free = evolve(duration, "gaussian", (0, delta), (0, delta))
        expected = np.array(
            [[0, -1j, 0], [-1j, 0, 0], [0, 0, np.exp(-1j * duration * delta)]]
        )
        for name, pulse in pulses.items():
            h = frame(device, pulse).H
            for t in np.linspace(0, g.tg, 101):
                actual = np.array([pulse.ex(t), pulse.ey(t), pulse.detuning(t)]) * 1e-9
                target = fields(t / g.tg, duration, name, lam, delta)
                limits = np.maximum(
                    limits,
                    [
                        abs(actual - target).max(),
                        abs(h(t).full() * 1e-9 - matrix(target, lam, delta)).max(),
                        abs(free - expected).max(),
                    ],
                )
    print("Max control, Hamiltonian (rad/ns) and uncoupled gate differences", limits)
    np.testing.assert_allclose(limits, 0, atol=1e-9)


def check_spectrum():
    shifts = []
    for target in DEVICES_MHZ:
        model = fit_transmon(5, target)
        p = model.parameters
        frequencies = []
        for cutoff in (30, 40):
            n = np.arange(-cutoff, cutoff + 1)
            energies, vectors = eigh_tridiagonal(
                4 * (p.EC / (tau * 1e9)) * n**2,
                np.full(2 * cutoff, -p.EJ / (tau * 1e9) / 2),
                select="i",
                select_range=(0, 2),
            )
            frequencies.append(energies[2] - 2 * energies[1] + energies[0])
            if cutoff == 30:
                charge = abs(vectors.T @ (n[:, None] * vectors))
                np.testing.assert_allclose(
                    charge, abs(model.charge_operator()), atol=1e-12
                )
                np.testing.assert_allclose(
                    energies - energies[0],
                    model.eigenenergies() / (tau * 1e9),
                    atol=1e-12,
                    rtol=0,
                )
                if target == -400:
                    print(
                        "Reference |n01|, |n12|, |n02/n01|",
                        charge[0, 1],
                        charge[1, 2],
                        charge[0, 2] / charge[0, 1],
                    )
        shifts.append(abs(frequencies[1] - frequencies[0]) * 1e9)
    print("Max anharmonicity shift (Hz)", max(shifts))


def check_archives(reference):
    differences = []
    for path in sorted(DATA.glob("*/*.npz")):
        rows, matrices = load_results(path)
        for row, u in zip(rows, matrices, strict=True):
            duration, pulse = row["tg_ns"], row["pulse"]
            device = row["coupling_ratio"], tau * row["anharmonicity_mhz"] / 1000
            calibration = reference if pulse == "fixed_drag" else device
            v = evolve(duration, pulse, device, calibration)
            differences.append(
                [
                    abs(v - u).max(),
                    abs(error(v) - row["gate_error"]),
                    abs(abs(v[2, 0]) ** 2 - row["final_leakage"]),
                    abs(error(u) - row["gate_error"]),
                    np.linalg.norm(u.conj().T @ u - np.eye(3)),
                ]
            )
            if path.stem == "results" and duration in (2, 6, 15):
                rk = evolve(duration, pulse, device, calibration, "RK45")
                np.testing.assert_allclose(rk, u, atol=1e-8, rtol=0)
    print(
        len(differences),
        "gates. Max differences in U, error, leakage, fidelity formula and unitarity defect",
        np.max(differences, axis=0),
    )
    if len(differences) != 610 or not np.all(
        np.array(differences) < [1e-8, 1e-10, 1e-10, 1e-14, 1e-8]
    ):
        raise ValueError("Reference archive check failed")


if __name__ == "__main__":
    device = reference_transmon()
    check_transformation()
    check_spectrum()
    check_controls(device)
    check_archives((device.coupling_ratio(), device.anharmonicity() * 1e-9))
