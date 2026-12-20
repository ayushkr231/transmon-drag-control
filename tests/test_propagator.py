import numpy as np
import pytest
import qutip as qt

from sqc.dynamics.evolution import propagator, unitarity_error
from sqc.experiments.motzoi2009 import benchmark_pulses, frame, reference_transmon
from sqc.experiments.pulse_transfer import DEVICES_MHZ, calibrated_drag
from sqc.metrics import final_leakage, gate_fidelity
from sqc.metrics.fidelity import AXIAL_STATES, X
from sqc.models import fit_transmon


def test_free_evolution():
    delta = reference_transmon().anharmonicity()
    tg = 6e-9
    U = propagator(qt.QobjEvo(qt.Qobj(np.diag([0, 0, delta]))), tg)
    np.testing.assert_allclose(
        U, np.diag([1, 1, np.exp(-1j * delta * tg)]), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("a", DEVICES_MHZ)
@pytest.mark.parametrize("tg_ns", [2, 6, 15])
def test_basis_evolution_against_six_independent_states(a, tg_ns):
    device = fit_transmon(5, a)
    pulses = benchmark_pulses(device, tg_ns)
    pulses["fixed"] = calibrated_drag(pulses["gaussian"], reference_transmon())
    for pulse in pulses.values():
        H = frame(device, pulse).H
        U = propagator(H, pulse.tg)
        assert unitarity_error(U) < 1e-8
        A = U[:2, :2]
        trace_fidelity = (np.linalg.norm(A) ** 2 + abs(np.trace(X @ A)) ** 2) / 6
        assert abs(gate_fidelity(U) - trace_fidelity) < 1e-14
        reference = propagator(H, pulse.tg, rtol=1e-12, atol=1e-14, steps=128)
        for metric in (lambda u: 1 - gate_fidelity(u), final_leakage):
            np.testing.assert_allclose(
                metric(U), metric(reference), atol=1e-13, rtol=2e-5
            )
        for state in AXIAL_STATES:
            initial = np.append(state, 0)
            evolved = qt.sesolve(
                H,
                qt.Qobj(initial),
                np.linspace(0, pulse.tg, 100),
                options={
                    "method": "adams",
                    "rtol": 1e-12,
                    "atol": 1e-14,
                    "max_step": pulse.tg / 64,
                },
            )
            np.testing.assert_allclose(
                evolved.states[-1].full().ravel(), U @ initial, atol=5e-8, rtol=0
            )
