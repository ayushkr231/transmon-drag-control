"""Time in seconds, angular frequency and H/hbar in rad/s."""

from math import tau


def ghz_to_omega(f_ghz: float) -> float:
    return tau * f_ghz * 1e9


def mhz_to_omega(f_mhz: float) -> float:
    return tau * f_mhz * 1e6


def omega_to_ghz(omega: float) -> float:
    return omega / (tau * 1e9)


def omega_to_mhz(omega: float) -> float:
    return omega / (tau * 1e6)


def ns_to_seconds(t_ns: float) -> float:
    return t_ns * 1e-9


def seconds_to_ns(t: float) -> float:
    return t * 1e9
