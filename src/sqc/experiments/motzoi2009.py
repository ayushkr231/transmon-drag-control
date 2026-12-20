"""Physical-transmon X-pi benchmark using device-specific charge ratios."""

import numpy as np

from ..dynamics.evolution import propagator
from ..hamiltonian.drive import NearestNeighborDrive
from ..hamiltonian.rotating_frame import RotatingFrameRWA
from ..models import Transmon, fit_transmon
from ..pulses import FifthOrderDRAG, FirstOrderDRAG, GaussianPulse, Pulse
from ..units import ns_to_seconds

GATE_TIMES_NS = np.union1d(np.linspace(2, 15, 30), [6.0])


def reference_transmon() -> Transmon:
    return fit_transmon(5.0, -400.0)


def frame(device: Transmon, pulse: Pulse) -> RotatingFrameRWA:
    drive = NearestNeighborDrive(device.coupling_ratio())
    return RotatingFrameRWA(device, drive, pulse)


def benchmark_pulses(device: Transmon, tg_ns: float) -> dict[str, Pulse]:
    gaussian = GaussianPulse(ns_to_seconds(tg_ns))
    calibration = device.anharmonicity(), device.coupling_ratio()
    return {
        "gaussian": gaussian,
        "drag_first": FirstOrderDRAG(gaussian, *calibration),
        "drag_fifth": FifthOrderDRAG(gaussian, *calibration),
    }


def scan_gate_duration(device: Transmon, times_ns=GATE_TIMES_NS):
    """Yield a device, duration, pulse label and final propagator per simulation."""
    for tg_ns in times_ns:
        for name, pulse in benchmark_pulses(device, tg_ns).items():
            yield device, tg_ns, name, propagator(frame(device, pulse).H, pulse.tg)
