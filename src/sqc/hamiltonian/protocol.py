from typing import Protocol

import numpy as np

from ..models.protocol import BareHamiltonian


class DriveCoupling(Protocol):
    """Normalized nearest-neighbour drive operator for the Motzoi ladder."""

    def matrix(self, system: BareHamiltonian) -> np.ndarray:
        """Return the dimensionless drive operator in the energy eigenbasis."""
        ...
