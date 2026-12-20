"""Analytical DRAG corrections in the convention of Motzoi et al. (2009)."""

from math import isfinite

from .gaussian import GaussianPulse


class DRAGBase:
    """Calibration parameters shared by the two DRAG approximations."""

    def __init__(self, gaussian: GaussianPulse, anharmonicity: float, lam: float):
        if not isfinite(anharmonicity) or anharmonicity == 0:
            raise ValueError("DRAG requires a nonzero finite anharmonicity.")
        if not isfinite(lam) or lam <= 0:
            raise ValueError("The coupling ratio must be positive and finite.")
        self.gaussian = gaussian
        self.anharmonicity = anharmonicity
        self.lam = lam
        self.lam2 = lam**2

    @property
    def tg(self) -> float:
        return self.gaussian.tg


class FirstOrderDRAG(DRAGBase):
    """First-order DRAG, Eq. (9)."""

    def ex(self, t):
        return self.gaussian.ex(t)

    def ey(self, t):
        return -self.gaussian.derivative_ex(t) / self.anharmonicity

    def detuning(self, t):
        return (self.lam2 - 4) * self.ex(t) ** 2 / (4 * self.anharmonicity)


class FifthOrderDRAG(DRAGBase):
    """Fifth-order DRAG, Eq. (10)."""

    def ex(self, t):
        E = self.gaussian.ex(t)
        D, L = self.anharmonicity, self.lam2
        return (
            E
            + (L - 4) * E**3 / (8 * D**2)
            - (13 * L**2 - 76 * L + 112) * E**5 / (128 * D**4)
        )

    def ey(self, t):
        E = self.gaussian.ex(t)
        dE = self.gaussian.derivative_ex(t)
        D = self.anharmonicity
        return -dE / D + 33 * (self.lam2 - 2) * E**2 * dE / (24 * D**3)

    def detuning(self, t):
        E = self.gaussian.ex(t)
        D, L = self.anharmonicity, self.lam2
        return (L - 4) * E**2 / (4 * D) - (L**2 - 7 * L + 12) * E**4 / (16 * D**3)
