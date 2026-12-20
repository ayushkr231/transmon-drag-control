import json

import numpy as np
import pytest

from sqc.experiments.motzoi2009 import reference_transmon, scan_gate_duration
from sqc.metrics import final_leakage, gate_fidelity
from sqc.results import load_results, save_results, start_run


def test_archive_round_trip(tmp_path):
    device = reference_transmon()
    directory = tmp_path / "benchmark"
    start_run(directory, device, gate_times_ns=[6])
    with pytest.raises(FileExistsError):
        start_run(directory, device)
    params = json.loads((directory / "parameters.json").read_text())
    assert params["reference"]["coupling_ratio"] == device.coupling_ratio()
    sims = list(scan_gate_duration(device, [6]))
    path = directory / "results"
    save_results(path, sims)
    rows, U = load_results(path)
    for i, (row, matrix) in enumerate(zip(rows, U, strict=True)):
        assert row["simulation_id"] == i
        np.testing.assert_array_equal(matrix, sims[i][-1])
        assert row["gate_fidelity"] == gate_fidelity(matrix)
        assert row["final_leakage"] == final_leakage(matrix)
