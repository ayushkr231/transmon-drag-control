import numpy as np
from scipy.special import erf

from .protocol import Pulse


class GaussianPulse(Pulse):
    """Motzoi's truncated Gaussian X-pi pulse with sigma = 0.5 * tg."""

    area = np.pi
    sigma_fraction = 0.5

    def __init__(self, tg: float):
        if not np.isfinite(tg) or tg <= 0:
            raise ValueError("Gate time must be positive.")
        self._tg = tg
        self.sigma = self.sigma_fraction * tg
        self.t_center = tg / 2.0

        tc = self.t_center
        sig = self.sigma
        integral = (
            np.sqrt(np.pi / 2)
            * sig
            * (erf(tc / (np.sqrt(2) * sig)) - erf(-tc / (np.sqrt(2) * sig)))
        )
        self.B_factor = np.exp(-(tc**2) / (2 * sig**2))
        self.A = self.area / (integral - self.B_factor * tg)
        self.B = self.A * self.B_factor

    @property
    def tg(self) -> float:
        return self._tg

    def _gaussian(self, t: float | np.ndarray) -> np.ndarray:
        t = np.asarray(t)
        return (
            self.A * np.exp(-((t - self.t_center) ** 2) / (2 * self.sigma**2)) - self.B
        )

    def ex(self, t: float | np.ndarray) -> float | np.ndarray:
        t = np.asarray(t)
        val = self._gaussian(t)
        result = np.where((t >= 0) & (t <= self._tg), val, 0.0)
        return float(result) if result.ndim == 0 else result

    def derivative_ex(self, t: float | np.ndarray) -> float | np.ndarray:
        """Analytic derivative of the truncated Gaussian envelope."""
        t = np.asarray(t)
        derivative = (
            -(t - self.t_center)
            / self.sigma**2
            * self.A
            * np.exp(-((t - self.t_center) ** 2) / (2 * self.sigma**2))
        )
        result = np.where((t >= 0) & (t <= self._tg), derivative, 0.0)
        return float(result) if result.ndim == 0 else result

    def ey(self, t: float | np.ndarray) -> float | np.ndarray:
        t = np.asarray(t)
        result = np.zeros_like(t, dtype=float)
        return float(result) if result.ndim == 0 else result

    def detuning(self, t: float | np.ndarray) -> float | np.ndarray:
        t = np.asarray(t)
        result = np.zeros_like(t, dtype=float)
        return float(result) if result.ndim == 0 else result
