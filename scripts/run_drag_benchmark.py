"""Run the physical-transmon X-pi benchmark."""

import argparse
from pathlib import Path

from sqc.experiments.motzoi2009 import (
    GATE_TIMES_NS,
    reference_transmon,
    scan_gate_duration,
)
from sqc.results import save_results, start_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/data",
    )
    directory = parser.parse_args().output / "drag_benchmark"
    device = reference_transmon()
    start_run(directory, device, gate_times_ns=GATE_TIMES_NS.tolist())
    rows = save_results(directory / "results", scan_gate_duration(device))
    print("Physical-Transmon study, 6 ns\nPulse          Gate error   P2 given |0>")
    for row in rows:
        if row["tg_ns"] == 6:
            print(
                f"{row['pulse']:<14} {row['gate_error']:.5e}  {row['final_leakage']:.5e}"
            )
    print(directory)


if __name__ == "__main__":
    main()
