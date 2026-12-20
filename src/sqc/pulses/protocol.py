from typing import Protocol

import numpy as np


class Pulse(Protocol):
    """Motzoi pulse envelopes in the rotating-frame convention."""

    @property
    def tg(self) -> float:
        """Total gate time."""
        ...

    def ex(self, t: float | np.ndarray) -> float | np.ndarray:
        """In-phase (X) envelope."""
        ...

    def ey(self, t: float | np.ndarray) -> float | np.ndarray:
        """Quadrature (Y) envelope."""
        ...

    def detuning(self, t: float | np.ndarray) -> float | np.ndarray:
        """Motzoi detuning delta_1 = omega_01 - omega_d."""
        ...
