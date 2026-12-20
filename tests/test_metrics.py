import numpy as np
import pytest

from sqc.metrics import final_leakage, gate_fidelity
from sqc.metrics.fidelity import X


def test_analytical_gates_and_global_phase():
    U = np.eye(3, dtype=complex)
    for gate in (X, -1j * X, np.exp(0.42j) * X):
        U[:2, :2] = gate
        assert gate_fidelity(U) == pytest.approx(1)
    for gate in (np.eye(2), np.diag([1, -1]), [[0, -1j], [1j, 0]]):
        U[:2, :2] = gate
        assert gate_fidelity(U) == pytest.approx(1 / 3)


def test_trace_formula_including_leakage():
    U = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    A = U[:2, :2]
    assert final_leakage(U) == 1
    assert gate_fidelity(U) == pytest.approx(
        (np.trace(A.T @ A) + abs(np.trace(X @ A)) ** 2) / 6
    )
