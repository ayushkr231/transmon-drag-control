import numpy as np

from sqc.pulses.drag import FifthOrderDRAG, FirstOrderDRAG
from sqc.pulses.gaussian import GaussianPulse


def test_gaussian_properties():
    tg = 10e-9
    pulse = GaussianPulse(tg=tg)

    assert np.isclose(pulse.ex(0), 0.0, atol=1e-6)
    assert np.isclose(pulse.ex(tg), 0.0, atol=1e-6)

    # Area should implement the Motzoi X-pi gate.
    tlist = np.linspace(0, tg, 1000)
    ex_vals = pulse.ex(tlist)
    numerical_area = np.trapezoid(ex_vals, x=tlist)
    assert np.isclose(numerical_area, np.pi, rtol=1e-3)

    assert np.allclose(pulse.ey(tlist), 0.0)
    assert np.allclose(pulse.detuning(tlist), 0.0)


def test_drag_properties():
    tg = 10e-9
    base_pulse = GaussianPulse(tg=tg)
    delta = -400.0 * 2 * np.pi * 1e6
    lam = np.sqrt(2)

    drag_pulse = FirstOrderDRAG(base_pulse, anharmonicity=delta, lam=lam)

    tlist = np.linspace(0, tg, 1000)
    ex_vals = drag_pulse.ex(tlist)
    ey_vals = drag_pulse.ey(tlist)
    det_vals = drag_pulse.detuning(tlist)

    # The first-order quadrature uses the Gaussian's analytic derivative.
    A = base_pulse.A
    tc = base_pulse.t_center
    sig = base_pulse.sigma
    analytical_dex = (
        -(tlist - tc) / (sig**2) * A * np.exp(-((tlist - tc) ** 2) / (2 * sig**2))
    )
    expected_ey_analytical = -analytical_dex / delta
    assert np.allclose(ey_vals, expected_ey_analytical)

    # Detuning should be (lambda^2 - 4) * Ex^2 / (4 Delta)
    expected_det = (lam**2 - 4.0) * (ex_vals**2) / (4.0 * delta)
    assert np.allclose(det_vals, expected_det)


def test_fifth_order_drag_matches_motzoi_equation_10():
    base_pulse = GaussianPulse(tg=10e-9)
    delta = -400.0 * 2 * np.pi * 1e6
    lam = 1.35581
    pulse = FifthOrderDRAG(base_pulse, anharmonicity=delta, lam=lam)
    tlist = np.linspace(0.0, base_pulse.tg, 100)
    envelope = base_pulse.ex(tlist)
    derivative = base_pulse.derivative_ex(tlist)

    expected_x = (
        envelope
        + (lam**2 - 4.0) * envelope**3 / (8.0 * delta**2)
        - (13.0 * lam**4 - 76.0 * lam**2 + 112.0) * envelope**5 / (128.0 * delta**4)
    )
    expected_y = -derivative / delta + 33.0 * (
        lam**2 - 2.0
    ) * envelope**2 * derivative / (24.0 * delta**3)
    expected_detuning = (lam**2 - 4.0) * envelope**2 / (4.0 * delta) - (
        lam**4 - 7.0 * lam**2 + 12.0
    ) * envelope**4 / (16.0 * delta**3)

    assert np.allclose(pulse.ex(tlist), expected_x)
    assert np.allclose(pulse.ey(tlist), expected_y)
    assert np.allclose(pulse.detuning(tlist), expected_detuning)


def test_gaussian_derivative_symmetry_and_quadrature_area():
    from scipy.integrate import quad

    for tg in (2e-9, 6e-9, 15e-9):
        g = GaussianPulse(tg)
        t = np.linspace(0.05, 0.95, 20) * tg
        h = tg * 1e-6
        np.testing.assert_allclose(g.ex(t), g.ex(tg - t))
        np.testing.assert_allclose(g.derivative_ex(t), -g.derivative_ex(tg - t))
        np.testing.assert_allclose(
            g.derivative_ex(t), (g.ex(t + h) - g.ex(t - h)) / (2 * h), rtol=1e-8
        )
        assert abs(quad(g.ex, 0, tg)[0] - np.pi) < 1e-12
        for delta in (-2 * np.pi * 400e6, -2 * np.pi * 200e6):
            pulse = FirstOrderDRAG(g, delta, 1.356)
            assert abs(quad(pulse.ey, 0, tg)[0]) < 1e-12
            np.testing.assert_allclose(pulse.ey(t), -g.derivative_ex(t) / delta)
