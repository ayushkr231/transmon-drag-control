"""Transfer of a normalized DRAG envelope within one transmon topology."""

import numpy as np

from ..dynamics.evolution import propagator
from ..models import Transmon, fit_transmon
from ..pulses import FirstOrderDRAG, GaussianPulse
from ..units import ns_to_seconds
from .motzoi2009 import GATE_TIMES_NS, frame

DEVICES_MHZ = (-400, -200, -250, -300, -500)
SWEEP_MHZ = np.union1d(np.linspace(-500, -180, 25), [-400.0])


def calibrated_drag(gaussian: GaussianPulse, device: Transmon) -> FirstOrderDRAG:
    return FirstOrderDRAG(gaussian, device.anharmonicity(), device.coupling_ratio())


def scan_pulse_transfer(
    devices, reference, times_ns=GATE_TIMES_NS, include_gaussian=True
):
    """Reuse one reference pulse per duration. Normalize the drive per device."""
    for tg_ns in times_ns:
        gaussian = GaussianPulse(ns_to_seconds(tg_ns))
        fixed = calibrated_drag(gaussian, reference)
        for device in devices:
            pulses = {
                "fixed_drag": fixed,
                "native_drag": calibrated_drag(gaussian, device),
            }
            if include_gaussian:
                pulses["gaussian"] = gaussian
            for name, pulse in pulses.items():
                yield device, tg_ns, name, propagator(frame(device, pulse).H, pulse.tg)


def transfer_devices():
    """Fit each target once, including the shared reference point."""
    return {a: fit_transmon(5.0, a) for a in np.union1d(DEVICES_MHZ, SWEEP_MHZ)}
