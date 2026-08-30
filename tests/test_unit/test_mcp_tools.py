"""
Unit tests for the RCWA FastMCP Server tools.
"""

import unittest
import numpy as np

from rcwa_mcp.materials import get_refractive_index, get_permittivity
from rcwa_mcp.server import material_lookup, simulate_thin_film_stack, simulate_1d_grating


class TestMCPTools(unittest.TestCase):
    """
    Verifies that FastMCP exposed simulation tools return accurate, physically valid JSON structures.
    """

    def test_material_lookup(self):
        res = material_lookup("Si", 1.55)
        self.assertAlmostEqual(res["n_real"], 3.5, delta=0.1)
        self.assertIn("eps_real", res)
        
        # Test SiO2 Sellmeier lookup
        res_sio2 = material_lookup("SiO2", 1.55)
        self.assertAlmostEqual(res_sio2["n_real"], 1.444, places=2)

    def test_thin_film_stack_bragg(self):
        """Quarter-wave high-reflector (DBR) mirror test via MCP tool."""
        n_high = 2.4  # TiO2 approx
        n_low = 1.45  # SiO2 approx
        wl = 1.0      # 1.0 um
        t_high = wl / (4 * n_high)
        t_low = wl / (4 * n_low)

        layers = [{"material": "Air", "thickness_um": 0.0}]
        for _ in range(4):
            layers.append({"material": "TiO2", "thickness_um": t_high})
            layers.append({"material": "SiO2", "thickness_um": t_low})
        layers.append({"material": "Glass", "thickness_um": 0.0})

        res = simulate_thin_film_stack(layers=layers, wavelengths_um=wl, aoi_deg=0.0, polarization="TE")
        spec = res["spectrum"]
        self.assertGreater(spec["reflectance"], 0.85, "DBR mirror must exhibit strong reflection at center wavelength")
        self.assertAlmostEqual(spec["reflectance"] + spec["transmittance"], 1.0, places=4)

    def test_1d_grating_diffraction_conservation(self):
        """Simulate a dielectric grating and verify energy conservation."""
        res = simulate_1d_grating(
            period_um=1.0,
            groove_depth_um=0.3,
            duty_cycle=0.5,
            grating_material="Si",
            substrate_material="SiO2",
            wavelength_um=1.55,
            harmonics=3,
            aoi_deg=10.0,
            polarization="TE"
        )
        total_energy = res["total_reflectance"] + res["total_transmittance"] + res["total_absorbance"]
        self.assertAlmostEqual(total_energy, 1.0, places=3)
        self.assertIn("order_0", res["diffraction_orders_T"])


if __name__ == "__main__":
    unittest.main()
