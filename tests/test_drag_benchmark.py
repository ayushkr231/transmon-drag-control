import numpy as np

from sqc.experiments.motzoi2009 import (
    GATE_TIMES_NS,
    reference_transmon,
    scan_gate_duration,
)
from sqc.metrics import final_leakage, gate_fidelity


def test_six_ns_regression():
    expected = {
        "gaussian": (0.01475251997, 0.00295173821),
        "drag_first": (0.000591627044, 1.18796844e-5),
        "drag_fifth": (3.62177540e-6, 3.61976680e-6),
    }
    assert len(GATE_TIMES_NS) == 31 and np.count_nonzero(GATE_TIMES_NS == 6) == 1
    for _, _, name, U in scan_gate_duration(reference_transmon(), [6]):
        np.testing.assert_allclose(
            [1 - gate_fidelity(U), final_leakage(U)],
            expected.pop(name),
            rtol=1e-6,
            atol=1e-12,
        )
    assert not expected
