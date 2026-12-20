import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
AXIAL_STATES = np.array(
    [[1, 1], [1, -1], [1, 1j], [1, -1j], [1, 0], [0, 1]], dtype=complex
)
AXIAL_STATES[:4] /= np.sqrt(2)


def gate_fidelity(U: np.ndarray, target: np.ndarray = X) -> float:
    """Six-state fidelity for the projected gate, Motzoi et al. (2009), Eq. (6)."""
    if U.shape != (3, 3) or target.shape != (2, 2):
        raise ValueError("Expected a three-level propagator and a qubit target.")
    # Projection without renormalization retains leakage losses.
    A = U[:2, :2]
    return float(np.mean([abs(np.vdot(target @ s, A @ s)) ** 2 for s in AXIAL_STATES]))
