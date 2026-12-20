# DRAG control and pulse transfer in superconducting transmons

**Ayush Kumar** · Indian Institute of Science Education and Research Bhopal

How accurately can a short microwave pulse flip a transmon qubit? Can the same calibration work on a second device with the same qubit frequency?

[Two-page report](docs/report/DRAG-transmons.pdf) · [Numerical verification](docs/validation/numerical-verification.pdf) · [Reference data](data/) · [LaTeX source](docs/report/DRAG-transmons.tex)

## Results

For a 6 ns $X_\pi$ gate on a 5 GHz transmon with −400 MHz anharmonicity, the simulated gate error fell from **1.48%** with a Gaussian pulse to **0.0592%** with first-order DRAG and **0.000362%** with fifth-order DRAG.

![Gate error and final leakage versus gate duration for Gaussian, first-order DRAG and fifth-order DRAG pulses](docs/report/figures/gate-duration.png)

The dotted line marks 6 ns. Gate error averages over six input states. Leakage measures the final population of the third level for an initial ground state.

Matching the qubit frequency alone did not preserve gate performance. At −200 MHz, recalculating the first-order DRAG correction for that device reduced gate error from 5.80% to 2.36%. At −300 MHz, the reference calibration performed slightly better.

The model uses scqubits for the transmon spectrum and QuTiP for three-level dynamics in the rotating-wave approximation. It excludes decoherence. All devices share one circuit topology, with the drive coupling normalized separately for each device. Transfer of a fixed laboratory voltage remains an open question.

## Reproduce the report

Run these commands from the repository root on macOS or Linux. The tested environment uses Python 3.12.3 on Apple silicon.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt -e ".[dev]"
python -m pytest -q
python scripts/plot_report_figures.py
```

The last command rebuilds [all three figures](docs/report/figures/) in `results/report/` from the included reference data and pulse functions. To compile the report with the supplied vector figures, run `cd docs/report && tectonic DRAG-transmons.tex` in a separate shell with Tectonic installed.

For other supported Python versions (3.12 or later), install with `python -m pip install -e ".[dev]"` to let pip resolve compatible versions.

## Run the simulations

```bash
python scripts/run_drag_benchmark.py
python scripts/run_pulse_transfer.py
python scripts/validate_convergence.py
python scripts/plot_drag_benchmark.py
python scripts/plot_pulse_transfer.py
python scripts/plot_report_figures.py --data results/data --output results/report-rerun
```

New runs write to `results/`. The simulation scripts protect existing data. For a repeat run, pass `--output results/run2/data` to the first three commands, `--results results/run2` to the next two, and `--data results/run2/data --output results/run2/report` to the last.

The [reference datasets](data/) contain 610 simulations from commit `888060e`. Each sweep pairs a CSV of observables with an NPZ of complex evolution matrices by `simulation_id`. The JSON files record the calibration, grids, solver settings and software versions.

## Check the comparison with Motzoi et al.

```bash
python scripts/compare_motzoi.py
python scripts/verify_motzoi.py
```

The first command interpolates [estimates digitized from Figure 1](data/validation/motzoi_fig1.csv) on the plot’s logarithmic error axis. It compares the published coupling ratio with the fitted transmon ratio and writes `figure1.csv` and `numerical-verification.pdf` to `results/validation/`. The paper’s caption does not specify the DRAG order, so Eq. (10) serves as a comparison.

The PDF’s second page records the original checks. The second command repeats the symbolic and numerical checks and prints the differences from an independent SciPy integration of all 610 gates.

## References

- [Koch et al., Physical Review A 76, 042319 (2007)](https://doi.org/10.1103/PhysRevA.76.042319)
- [Motzoi et al., Physical Review Letters 103, 110501 (2009)](https://doi.org/10.1103/PhysRevLett.103.110501)
