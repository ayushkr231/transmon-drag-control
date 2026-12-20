import numpy as np


def final_leakage(U: np.ndarray) -> float:
    """Final |2> population for an initial |0> state."""
    if U.shape != (3, 3):
        raise ValueError("Expected a three-level propagator.")
    return float(abs(U[2, 0]) ** 2)
