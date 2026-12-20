"""Closed-system evolution in the rotating frame."""

import numpy as np
import qutip as qt

RTOL = 1e-10
ATOL = 1e-12
METHOD = "dop853"
STEPS = 32


def propagator(
    H: qt.QobjEvo,
    tg: float,
    *,
    rtol: float = RTOL,
    atol: float = ATOL,
    steps: int = STEPS,
) -> np.ndarray:
    """Return U(tg) with columns ordered by initial energy eigenstate.

    The maximum internal step is tg/steps, independent of the output grid.
    """
    options = {
        "method": METHOD,
        "rtol": rtol,
        "atol": atol,
        "max_step": tg / steps,
        "normalize_output": False,
    }
    return qt.propagator(H, tg, options=options).full()


def unitarity_error(U: np.ndarray) -> float:
    """Frobenius norm of the unitarity defect."""
    return float(np.linalg.norm(U.conj().T @ U - np.eye(len(U))))
