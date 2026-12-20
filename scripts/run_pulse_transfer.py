"""Compare reference and device-specific DRAG at a common 5 GHz transition."""

import argparse
from pathlib import Path

from sqc.experiments.motzoi2009 import GATE_TIMES_NS
from sqc.experiments.pulse_transfer import (
    DEVICES_MHZ,
    SWEEP_MHZ,
    scan_pulse_transfer,
    transfer_devices,
)
from sqc.results import device_parameters, save_results, start_run, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/data",
    )
    directory = parser.parse_args().output / "pulse_transfer"
    devices = transfer_devices()
    reference = devices[-400]
    start_run(
        directory,
        reference,
        gate_times_ns=GATE_TIMES_NS.tolist(),
        devices_mhz=DEVICES_MHZ,
        sweep_mhz=SWEEP_MHZ.tolist(),
        reference_mhz=-400,
        benchmark_ns=6,
    )
    write_csv(
        directory / "transmons.csv",
        [dict(target_mhz=a, **device_parameters(d)) for a, d in devices.items()],
    )
    rows = save_results(
        directory / "gate_time_sweep",
        scan_pulse_transfer([devices[a] for a in DEVICES_MHZ], reference),
    )
    save_results(
        directory / "anharmonicity_sweep",
        scan_pulse_transfer(
            [devices[a] for a in SWEEP_MHZ],
            reference,
            times_ns=[6.0],
            include_gaussian=False,
        ),
    )
    print("Reference DRAG, 6 ns\nDelta/2pi (MHz)    Gate error   P2 given |0>")
    for row in rows:
        if row["tg_ns"] == 6 and row["pulse"] == "fixed_drag":
            print(
                f"{row['anharmonicity_mhz']:14.2f}     {row['gate_error']:.5e}  {row['final_leakage']:.5e}"
            )
    print(directory)


if __name__ == "__main__":
    main()
