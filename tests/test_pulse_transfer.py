import numpy as np

from sqc.experiments import pulse_transfer as transfer
from sqc.metrics import final_leakage, gate_fidelity


def test_fixed_calibration_and_transfer_regression(monkeypatch):
    devices = transfer.transfer_devices()
    assert (
        len(transfer.SWEEP_MHZ) == 26
        and np.count_nonzero(transfer.SWEEP_MHZ == -400) == 1
    )
    reference = devices[-400]
    expected = {
        -400: (0.000591627044, 1.18796844e-5),
        -200: (0.05801354, 0.05003245),
        -250: (0.0137364866, 0.009484307),
        -300: (0.00255442145, 0.0008027864),
        -500: (0.0012769461, 6.11360455e-5),
    }
    original = transfer.frame
    pulses = []

    def record(device, pulse):
        pulses.append(pulse)
        return original(device, pulse)

    monkeypatch.setattr(transfer, "frame", record)
    rows = list(
        transfer.scan_pulse_transfer([devices[a] for a in expected], reference, [6])
    )
    np.testing.assert_allclose(rows[0][-1], rows[1][-1])
    assert len(rows) == 15
    assert all(p is pulses[0] for p in pulses[::3])
    for (_, _, name, U), values in zip(rows[::3], expected.values(), strict=True):
        assert name == "fixed_drag"
        np.testing.assert_allclose(
            [1 - gate_fidelity(U), final_leakage(U)], values, rtol=2e-6, atol=1e-12
        )
