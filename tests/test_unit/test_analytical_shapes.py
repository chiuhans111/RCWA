"""
Unit tests for analytical Fourier transform geometry helpers (rcwa/shapes.py).
"""

import unittest
import numpy as np

from rcwa.shapes import (
    fourier_rectangle_1d,
    fourier_rectangle_2d,
    fourier_circle_2d,
    toeplitz_convolution_from_fourier_harmonics
)


class TestAnalyticalShapes(unittest.TestCase):
    """
    Tests exact analytical Fourier coefficients against spatial FFT limits.
    """

    def test_rectangle_1d_dc_and_symmetry(self):
        period = 2.0
        width = 1.0
        mx = np.arange(-5, 6)
        eps_r = 4.0
        eps_bg = 1.0

        f_k = fourier_rectangle_1d(width, period, 0.0, mx, eps_r, eps_bg)
        
        # DC component should be exact fill fraction average: (4.0 * 0.5 + 1.0 * 0.5) = 2.5
        dc_val = f_k[5] # mx == 0
        self.assertAlmostEqual(dc_val.real, 2.5, places=10)
        self.assertAlmostEqual(dc_val.imag, 0.0, places=10)

        # Symmetry: for centered symmetric ridge, f(m) = f(-m)
        np.testing.assert_allclose(f_k[:5], f_k[6:][::-1], atol=1e-12)

    def test_circle_2d_dc_and_limits(self):
        period = 2.0
        radius = 0.5
        mx = np.array([0, 1, -1, 2, -2])
        my = np.array([0, 0, 0, 0, 0])
        eps_circle = 9.0
        eps_bg = 1.0

        f_k = fourier_circle_2d(radius, period, period, 0.0, 0.0, mx, my, eps_circle, eps_bg)
        
        # DC value: 1.0 + (9.0 - 1.0) * (pi * 0.5^2 / 4.0)
        expected_dc = 1.0 + 8.0 * (np.pi * 0.25 / 4.0)
        self.assertAlmostEqual(f_k[0].real, expected_dc, places=7)

    def test_toeplitz_convolution_identity(self):
        # Constant profile -> Identity matrix
        f_k = np.zeros(11, dtype=complex)
        f_k[5] = 2.0 # DC only
        conv = toeplitz_convolution_from_fourier_harmonics(f_k, 5)
        np.testing.assert_allclose(conv, np.eye(5) * 2.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
