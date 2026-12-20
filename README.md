# DRAG control and pulse transfer in superconducting transmons

How accurately can a short microwave pulse flip a transmon qubit? Can a pulse calibrated for one device work on another with the same qubit frequency?

This project compares Gaussian, first-order DRAG and fifth-order DRAG pulses for an $X_\pi$ gate. It uses scqubits to calculate the transmon spectrum and QuTiP to simulate the three lowest energy levels without decoherence.

[Two-page report](docs/report/DRAG-transmons.pdf) · [LaTeX source](docs/report/DRAG-transmons.tex) · [Figures](docs/report/figures/)

## Results

For a 6 ns gate on the 5 GHz reference transmon with −400 MHz anharmonicity, the simulated gate error fell from 1.48% with a Gaussian pulse to 0.0592% with first-order DRAG and 0.000362% with fifth-order DRAG.

Matching the qubit frequency alone did not preserve gate performance. We varied the parameters of a single transmon design and normalized the drive coupling for each device. The study leaves open how the devices would respond to the same laboratory voltage.

## Run the simulations

Use Python 3.12 or later. On macOS or Linux, run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/run_drag_benchmark.py
python scripts/run_pulse_transfer.py
```

The scripts save numerical results, calibration settings and final evolution operators in `results/data/`. For a repeat run, pass a fresh directory to both simulation scripts with `--output` to preserve earlier results.

## References

- [Koch et al., Physical Review A 76, 042319 (2007)](https://doi.org/10.1103/PhysRevA.76.042319)
- [Motzoi et al., Physical Review Letters 103, 110501 (2009)](https://doi.org/10.1103/PhysRevLett.103.110501)
