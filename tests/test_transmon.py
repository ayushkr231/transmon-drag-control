import numpy as np
import pytest

from sqc.models.transmon import Transmon, TransmonParameters


def test_transmon_model_exposes_valid_energy_basis_data():
    model = Transmon(EJ=20.0, EC=0.4, ncut=20, levels=3)

    energies = model.eigenenergies()
    charge = model.charge_operator()

    assert model.parameters == TransmonParameters(EJ=20.0, EC=0.4, ncut=20, levels=3)
    assert model.dimension == 3
    assert np.isclose(energies[0], 0.0)
    assert np.all(np.diff(energies) > 0)
    assert np.allclose(model.hamiltonian(), np.diag(energies))
    assert np.allclose(charge, charge.conj().T)
    assert np.allclose(model.operator("charge"), charge)
    assert np.isclose(model.transition_frequency(0, 1), model.omega_01())
    assert np.isclose(
        model.transition_frequency(1, 2) - model.omega_01(), model.anharmonicity()
    )


def test_transmon_model_rejects_invalid_requests():
    with pytest.raises(ValueError, match="positive"):
        TransmonParameters(EJ=0.0, EC=0.4)

    model = Transmon(EJ=20.0, EC=0.4, ncut=20, levels=2)
    with pytest.raises(ValueError, match="three retained levels"):
        model.anharmonicity()
    with pytest.raises(ValueError, match="lower < upper"):
        model.transition_frequency(1, 1)


@pytest.mark.parametrize("a", [-500, -400, -300, -250, -200, -180])
def test_fit_and_charge_cutoff(a):
    from sqc.models import fit_transmon
    from sqc.units import omega_to_ghz, omega_to_mhz

    model = fit_transmon(5, a)
    assert abs(omega_to_ghz(model.omega_01()) - 5) < 1e-9
    assert abs(omega_to_mhz(model.anharmonicity()) - a) < 1e-6
    p = model.parameters
    larger = Transmon(p.EJ, p.EC, ncut=40)
    np.testing.assert_allclose(
        model.eigenenergies(), larger.eigenenergies(), rtol=1e-10
    )
    assert abs(model.coupling_ratio() - larger.coupling_ratio()) < 1e-10
    if a == -400:
        np.testing.assert_allclose(
            [omega_to_ghz(p.EJ), omega_to_ghz(p.EC), model.coupling_ratio()],
            [10.8630441611, 0.3298949651, 1.3558096769],
            rtol=1e-9,
        )
