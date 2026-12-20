import numpy as np
import qutip as qt

from ..models import BareHamiltonian
from ..pulses import Pulse
from .protocol import DriveCoupling


class RotatingFrameRWA:
    """Three-level rotating-frame H/hbar in rad/s, Motzoi et al. (2009)."""

    def __init__(self, system: BareHamiltonian, drive: DriveCoupling, pulse: Pulse):
        if system.dimension != 3:
            raise ValueError("The rotating frame requires three levels.")
        self.pulse = pulse
        matrix = drive.matrix(system)
        upper = np.diag(np.diag(matrix, 1).real, 1)
        if matrix.shape != (3, 3) or not np.allclose(matrix, upper + upper.T):
            raise ValueError("Expected real symmetric nearest-neighbour couplings.")
        number = np.arange(3)
        energies = system.eigenenergies() - number * system.transition_frequency(0, 1)
        # delta_1 = omega_01 - omega_d shifts level j by j * delta_1.
        self.H = qt.QobjEvo(
            [
                qt.Qobj(np.diag(energies)),
                [qt.Qobj(matrix / 2), lambda t: float(pulse.ex(t))],
                [qt.Qobj((upper.T - upper) * 0.5j), lambda t: float(pulse.ey(t))],
                [qt.Qobj(np.diag(number)), lambda t: float(pulse.detuning(t))],
            ]
        )
