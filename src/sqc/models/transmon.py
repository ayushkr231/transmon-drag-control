from dataclasses import dataclass
from math import isfinite

import numpy as np
import scqubits as scq
from scipy.optimize import root

from ..units import ghz_to_omega, omega_to_ghz, omega_to_mhz
from .protocol import BareHamiltonian


@dataclass(frozen=True, slots=True)
class TransmonParameters:
    """Parameters for a charge-basis transmon model in rad/s (EJ and EC divided by hbar)."""

    EJ: float
    EC: float
    ng: float = 0.0
    ncut: int = 30
    levels: int = 3

    def __post_init__(self) -> None:
        if not isfinite(self.EJ) or self.EJ <= 0:
            raise ValueError("EJ must be a positive, finite energy.")
        if not isfinite(self.EC) or self.EC <= 0:
            raise ValueError("EC must be a positive, finite energy.")
        if not isfinite(self.ng):
            raise ValueError("ng must be finite.")
        if self.ncut < 1:
            raise ValueError("ncut must be at least 1.")
        if self.levels < 2:
            raise ValueError("levels must be at least 2.")
        if self.levels > 2 * self.ncut + 1:
            raise ValueError("levels cannot exceed the charge-basis dimension.")


class Transmon(BareHamiltonian):
    """
    ``scqubits.Transmon`` projected into a truncated energy eigenbasis.

    See Koch et al., Phys. Rev. A 76, 042319 (2007).
    All energies use the project's angular-frequency convention. The class returns
    raw physical operators (for example, the dimensionless charge operator); drive
    normalization or calibration belongs outside the model.
    """

    def __init__(
        self, EJ: float, EC: float, ng: float = 0.0, ncut: int = 30, levels: int = 3
    ):
        self.parameters = TransmonParameters(
            EJ=EJ, EC=EC, ng=ng, ncut=ncut, levels=levels
        )
        self.levels = self.parameters.levels
        self.transmon = scq.Transmon(
            EJ=self.parameters.EJ,
            EC=self.parameters.EC,
            ng=self.parameters.ng,
            ncut=self.parameters.ncut,
        )

        self._evals, self._evecs = self.transmon.eigensys(evals_count=self.levels)
        self._energies = np.asarray(self._evals - self._evals[0], dtype=float)
        if np.any(np.diff(self._energies) <= 0):
            raise ValueError("Transmon eigenenergies must be strictly increasing.")

        charge_operator = (
            self._evecs.T.conj() @ self.transmon.n_operator() @ self._evecs
        )
        if not np.allclose(charge_operator, charge_operator.conj().T):
            raise ValueError("Projected charge operator must be Hermitian.")
        self._charge_operator = np.asarray(charge_operator, dtype=complex)

    @property
    def dimension(self) -> int:
        return self.levels

    def eigenenergies(self) -> np.ndarray:
        """Return ordered energies relative to the ground state."""
        return self._energies.copy()

    def hamiltonian(self) -> np.ndarray:
        """Return the diagonal bare Hamiltonian in the energy eigenbasis."""
        return np.diag(self._energies)

    def matrix(self) -> np.ndarray:
        """Compatibility alias for :meth:`hamiltonian`."""
        return self.hamiltonian()

    def operator(self, name: str) -> np.ndarray:
        """Return a named projected physical operator."""
        if name in {"charge", "n"}:
            return self.charge_operator()
        raise KeyError(f"Unknown transmon operator: {name!r}")

    def charge_operator(self) -> np.ndarray:
        """Return the raw dimensionless charge operator in the truncated eigenbasis."""
        return self._charge_operator.copy()

    def n_operator(self) -> np.ndarray:
        """Compatibility alias for :meth:`charge_operator`."""
        return self.charge_operator()

    def transition_frequency(self, lower: int, upper: int) -> float:
        """Return the positive transition frequency between retained levels."""
        if not (0 <= lower < upper < self.dimension):
            raise ValueError("Expected retained level indices with lower < upper.")
        return float(self._energies[upper] - self._energies[lower])

    def omega_01(self) -> float:
        """Return the 0-to-1 transition frequency."""
        return self.transition_frequency(0, 1)

    def anharmonicity(self) -> float:
        """Return the 1-to-2 detuning relative to the 0-to-1 transition."""
        if self.dimension < 3:
            raise ValueError(
                "At least three retained levels are required for anharmonicity."
            )
        return self.transition_frequency(1, 2) - self.transition_frequency(0, 1)

    def coupling_ratio(self) -> float:
        """Return |n12| / |n01| in the device energy basis."""
        if self.dimension < 3:
            raise ValueError("Three levels are required for the coupling ratio.")
        n = self._charge_operator
        return float(abs(n[1, 2]) / abs(n[0, 1]))


def fit_transmon(
    frequency_ghz: float, anharmonicity_mhz: float, ncut: int = 30, levels: int = 3
) -> Transmon:
    """Fit EJ/h and EC/h in GHz using the charge-basis spectrum.

    The large-EJ/EC approximation of Koch et al. (2007) supplies only
    the starting point. The fitted frequencies use numerical eigenvalues.
    """
    if not (
        isfinite(frequency_ghz)
        and isfinite(anharmonicity_mhz)
        and frequency_ghz > 0
        and anharmonicity_mhz < 0
    ):
        raise ValueError("Expected positive frequency and negative anharmonicity.")
    ec = -anharmonicity_mhz / 1000
    ej = (frequency_ghz + ec) ** 2 / (8 * ec)

    def device(log_energies):
        EJ, EC = ghz_to_omega(np.exp(log_energies))
        return Transmon(EJ, EC, ncut=ncut, levels=levels)

    def residual(log_energies):
        model = device(log_energies)
        return [
            omega_to_ghz(model.omega_01()) - frequency_ghz,
            (omega_to_mhz(model.anharmonicity()) - anharmonicity_mhz) / 1000,
        ]

    solution = root(residual, np.log([ej, ec]), tol=1e-10)
    if not solution.success or not np.allclose(solution.fun, 0, atol=1e-9):
        raise RuntimeError(f"Transmon fit failed: {solution.message}, {solution.fun}")
    return device(solution.x)
