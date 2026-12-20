import numpy as np

from ..models import BareHamiltonian
from .protocol import DriveCoupling


class NearestNeighborDrive(DriveCoupling):
    """Charge ladder with unit computational coupling."""

    def __init__(self, lam: float):
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("Expected a positive finite coupling ratio.")
        self.lam = lam

    def matrix(self, system: BareHamiltonian) -> np.ndarray:
        if system.dimension != 3:
            raise ValueError("Expected a three-level system.")
        upper = np.diag([1.0, self.lam], 1)
        return upper + upper.T
