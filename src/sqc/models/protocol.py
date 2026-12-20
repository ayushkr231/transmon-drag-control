from typing import Protocol

import numpy as np


class BareHamiltonian(Protocol):
    """Static single-qubit circuit data in its working energy eigenbasis."""

    @property
    def dimension(self) -> int:
        """The number of levels retained in the truncated basis."""
        ...

    def eigenenergies(self) -> np.ndarray:
        """Return ordered energies, relative to the ground state."""
        ...

    def hamiltonian(self) -> np.ndarray:
        """Return the bare Hamiltonian in the working eigenbasis."""
        ...

    def operator(self, name: str) -> np.ndarray:
        """Return a named physical operator in the working eigenbasis."""
        ...

    def transition_frequency(self, lower: int, upper: int) -> float:
        """Return the energy difference between two retained levels."""
        ...
