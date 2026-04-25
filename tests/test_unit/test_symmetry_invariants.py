from rcwa.rcwa import Simulation, Modes, Layer
import unittest
import numpy as np
import sys
import os

# Ensure we can import rcwa
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../..')))


class TestSymmetryInvariants(unittest.TestCase):
    """
    Concept: Mathematical and Physical Invariants.
    Verifies that the simulation results are invariant under coordinate 
    transformations (XY swap) and inversion, ensuring bulletproof logic.
    """

    def test_xy_swap_invariance(self):
        """
        Scenario: XY Symmetry.
        A grating periodic in X with period P and harmonics N should give 
        the same efficiency as a grating periodic in Y with same period and harmonics,
        provided the incidence angles are swapped.
        """
        wl = 0.5
        period = 0.6
        harmonics = 3
        aoi = 15

        # Scenario 1: X-periodic grating
        modes_x = Modes(wl, kx0=np.sin(np.radians(aoi)), ky0=0,
                        period_x=period, period_y=1.0,
                        harmonics_x=harmonics, harmonics_y=0)

        # 1D Grating distribution (Isotropic)
        nx = 100
        x = np.linspace(0, 1, nx)
        er_x = np.where(x < 0.5, 1.0, 2.25)  # Square grating

        layers_x = [Layer(n=1), Layer(er=er_x, t=0.2), Layer(n=1)]
        sim_x = Simulation(modes_x, layers_x)

        # Scenario 2: Y-periodic grating (Rotated 90 degrees)
        modes_y = Modes(wl, kx0=0, ky0=np.sin(np.radians(aoi)),
                        period_x=1.0, period_y=period,
                        harmonics_x=0, harmonics_y=harmonics)

        # Same distribution but in Y
        er_y = er_x[:, None]  # Shape [NY, 1]

        layers_y = [Layer(n=1), Layer(er=er_y, t=0.2), Layer(n=1)]
        sim_y = Simulation(modes_y, layers_y)
        # Run simulations
        r_x, t_x = sim_x.run(Ex=1, Ey=0).get_efficiency()
        r_y, t_y = sim_y.run(Ex=0, Ey=1).get_efficiency()

        # Total Reflectance/Transmittance must be identical
        np.testing.assert_allclose(np.sum(r_x), np.sum(r_y), atol=1e-12)
        np.testing.assert_allclose(np.sum(t_x), np.sum(t_y), atol=1e-12)

    def test_inversion_symmetry(self):
        """
        Scenario: k-vector inversion.
        For a symmetric structure, (kx, ky) should yield same efficiency as (-kx, -ky).
        """
        wl = 0.5
        modes_pos = Modes(wl, kx0=0.1, ky0=0.05, period_x=0.5,
                          period_y=0.5, harmonics_x=2, harmonics_y=2)
        modes_neg = Modes(wl, kx0=-0.1, ky0=-0.05, period_x=0.5,
                          period_y=0.5, harmonics_x=2, harmonics_y=2)

        # Symmetric 2D grating
        er = np.ones((20, 20))
        er[5:15, 5:15] = 4.0

        layers = [Layer(n=1), Layer(er=er, t=0.1), Layer(n=1.5)]

        sim_pos = Simulation(modes_pos, layers)
        sim_neg = Simulation(modes_neg, layers)
        # Run simulations
        r_pos, t_pos = sim_pos.run(Ex=1, Ey=0).get_efficiency()
        r_neg, t_neg = sim_neg.run(Ex=1, Ey=0).get_efficiency()

        np.testing.assert_allclose(np.sum(r_pos), np.sum(r_neg), atol=1e-12)
        np.testing.assert_allclose(np.sum(t_pos), np.sum(t_neg), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
