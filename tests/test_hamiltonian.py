import numpy as np

from sqc.experiments.motzoi2009 import benchmark_pulses, frame, reference_transmon


def test_rotating_frame_couplings_and_quadrature_sign():
    d = reference_transmon()
    for pulse in benchmark_pulses(d, 6).values():
        H = frame(d, pulse).H
        for t in np.linspace(0, pulse.tg, 11):
            h = H(t).full()
            z = pulse.detuning(t)
            np.testing.assert_allclose(h, h.conj().T)
            np.testing.assert_allclose(
                h.diagonal(), [0, z, d.anharmonicity() + 2 * z], atol=1e-5
            )
            assert h[0, 2] == 0
            np.testing.assert_allclose(h[0, 1], (pulse.ex(t) - 1j * pulse.ey(t)) / 2)
            np.testing.assert_allclose(h[1, 2], d.coupling_ratio() * h[0, 1])
