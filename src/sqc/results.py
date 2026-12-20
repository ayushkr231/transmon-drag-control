"""Portable sweep tables and final propagators indexed by simulation ID."""

import csv
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .dynamics.evolution import ATOL, METHOD, RTOL, STEPS, unitarity_error
from .metrics import final_leakage, gate_fidelity
from .models import Transmon
from .pulses import GaussianPulse
from .units import omega_to_ghz, omega_to_mhz


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def device_parameters(device: Transmon) -> dict:
    p = device.parameters
    return {
        "ej_ghz": omega_to_ghz(p.EJ),
        "ec_ghz": omega_to_ghz(p.EC),
        "ej_ec_ratio": p.EJ / p.EC,
        "frequency_ghz": omega_to_ghz(device.omega_01()),
        "anharmonicity_mhz": omega_to_mhz(device.anharmonicity()),
        "coupling_ratio": device.coupling_ratio(),
        "ncut": p.ncut,
        "ng": p.ng,
        "levels": p.levels,
    }


def revision(root: Path) -> dict:
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def start_run(directory: Path, reference: Transmon, **grids) -> None:
    """Create a fresh directory. Existing reference data are never overwritten."""
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "experiment": directory.name,
        "reference": device_parameters(reference),
        "grids": grids,
        "model": "three-level transmon",
        "frame": "rotating RWA",
        "drive": "unit 01 coupling per device",
        "decoherence": False,
        "target": "X_pi",
        "leakage": "P2 given initial |0>",
        "gaussian_sigma_fraction": GaussianPulse.sigma_fraction,
        "units": "seconds, H/hbar in rad/s",
        "solver": "qutip.propagator",
        "method": METHOD,
        "rtol": RTOL,
        "atol": ATOL,
        "max_step_fraction": 1 / STEPS,
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("numpy", "scipy", "qutip", "scqubits", "matplotlib")
        },
        "source": revision(Path(__file__).parent),
    }
    (directory / "parameters.json").write_text(json.dumps(metadata, indent=2) + "\n")


def save_results(path: Path, simulations) -> list[dict]:
    """Save observables and complex matrices in matching simulation order."""
    rows, matrices = [], []
    for index, (device, tg_ns, pulse, U) in enumerate(simulations):
        fidelity = gate_fidelity(U)
        rows.append(
            dict(
                simulation_id=index,
                **device_parameters(device),
                tg_ns=tg_ns,
                pulse=pulse,
                gate_fidelity=fidelity,
                gate_error=1 - fidelity,
                final_leakage=final_leakage(U),
                unitarity_error=unitarity_error(U),
            )
        )
        matrices.append(U)
    with path.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(
            stream, simulation_id=np.arange(len(rows)), unitaries=matrices
        )
    write_csv(path.with_suffix(".csv"), rows)
    return rows


def load_results(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the table and reject mismatched or reordered propagators."""
    rows = np.atleast_1d(
        np.genfromtxt(
            path.with_suffix(".csv"),
            names=True,
            dtype=None,
            encoding="utf-8",
            delimiter=",",
        )
    )
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        matrices = data["unitaries"]
        if matrices.shape != (len(rows), 3, 3) or not np.array_equal(
            rows["simulation_id"], data["simulation_id"]
        ):
            raise ValueError("Sweep and propagator identifiers disagree.")
    return rows, matrices
