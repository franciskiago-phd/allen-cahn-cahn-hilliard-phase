import numpy as np
from phase_field import solve_cahn_hilliard_2d


def test_cahn_hilliard_dissipates_energy_and_conserves_mass():
    phi, energies, mass0 = solve_cahn_hilliard_2d(N=48, eps=0.14, dt=1e-3, steps=150, seed=11)
    assert energies[-1] < energies[0]
    # Monotonic decay of stabilized free energy
    assert np.all(np.diff(energies) <= 1e-7)
    assert abs(float(np.mean(phi)) - mass0) < 1e-12
