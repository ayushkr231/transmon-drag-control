"""Check the charge cutoff and propagator tolerances at fixed circuit energies."""

import argparse
from pathlib import Path

import numpy as np

from sqc.dynamics.evolution import propagator, unitarity_error
from sqc.experiments.motzoi2009 import benchmark_pulses, frame
from sqc.experiments.pulse_transfer import DEVICES_MHZ
from sqc.metrics import final_leakage, gate_fidelity
from sqc.models import Transmon, fit_transmon
from sqc.results import device_parameters, write_csv


def convergence():
    cutoffs, solvers = [], []
    for a in DEVICES_MHZ:
        device = fit_transmon(5, a)
        p = device.parameters
        for ncut in (15, 20, 25, 30, 40):
            model = Transmon(p.EJ, p.EC, ncut=ncut)
            cutoffs.append(dict(target_mhz=a, **device_parameters(model)))
        for tg_ns in (2, 6, 15):
            for name, pulse in benchmark_pulses(device, tg_ns).items():
                H = frame(device, pulse).H
                reference = propagator(H, pulse.tg, rtol=1e-12, atol=1e-14, steps=128)
                for rtol, steps in [
                    (1e-6, 32),
                    (1e-8, 32),
                    (1e-10, 32),
                    (1e-12, 32),
                    (1e-10, 64),
                    (1e-12, 128),
                ]:
                    U = propagator(H, pulse.tg, rtol=rtol, atol=rtol / 100, steps=steps)
                    row = {
                        "target_mhz": a,
                        "tg_ns": tg_ns,
                        "pulse": name,
                        "rtol": rtol,
                        "atol": rtol / 100,
                        "steps": steps,
                        "unitarity_error": unitarity_error(U),
                    }
                    for key, metric in [
                        ("gate_error", lambda u: 1 - gate_fidelity(u)),
                        ("final_leakage", final_leakage),
                    ]:
                        value, ref = metric(U), metric(reference)
                        row[key] = value
                        row[key + "_abs"] = abs(value - ref)
                        row[key + "_rel"] = (
                            abs(value - ref) / abs(ref) if ref else np.nan
                        )
                    solvers.append(row)
    return cutoffs, solvers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/data",
    )
    directory = parser.parse_args().output / "convergence"
    directory.mkdir(parents=True, exist_ok=False)
    cutoffs, solvers = convergence()
    write_csv(directory / "charge_cutoff.csv", cutoffs)
    write_csv(directory / "solver.csv", solvers)
    print(directory)
