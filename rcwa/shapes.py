"""
Analytical Fourier transforms for canonical geometric shapes.

Provides exact 2D Fourier coefficients for rectangular blocks, cylinders (circles),
and ellipses without spatial grid pixelation or staircasing artifacts.
"""

from typing import Tuple, List, Union
import numpy as np


def fourier_rectangle_1d(
    width: float,
    period_x: float,
    center_x: float,
    mx: np.ndarray,
    eps_ridge: complex,
    eps_background: complex = 1.0 + 0.0j
) -> np.ndarray:
    """
    Computes exact 1D Fourier series coefficients for a rectangular ridge of width w.
    
    f(x) = eps_ridge inside [-w/2 + x0, w/2 + x0], eps_background elsewhere.
    """
    diff = eps_ridge - eps_background
    fill_fraction = width / period_x
    
    # Base DC component
    f_k = np.zeros_like(mx, dtype=complex)
    is_dc = (mx == 0)
    f_k[is_dc] = eps_background + diff * fill_fraction

    # Non-DC components: delta * fill * sinc(pi * m * fill) * exp(-2j * pi * m * x0 / period)
    non_dc = ~is_dc
    m = mx[non_dc]
    # np.sinc(x) is defined as sin(pi * x) / (pi * x)
    f_k[non_dc] = diff * fill_fraction * np.sinc(m * fill_fraction) * np.exp(-2j * np.pi * m * (center_x / period_x))

    return f_k


def fourier_rectangle_2d(
    width_x: float,
    width_y: float,
    period_x: float,
    period_y: float,
    center_x: float,
    center_y: float,
    mx: np.ndarray,
    my: np.ndarray,
    eps_block: complex,
    eps_background: complex = 1.0 + 0.0j
) -> np.ndarray:
    """
    Computes exact 2D Fourier series coefficients for a 2D rectangular block.
    """
    diff = eps_block - eps_background
    fx = width_x / period_x
    fy = width_y / period_y
    
    f_k = np.zeros_like(mx, dtype=complex)
    is_dc = (mx == 0) & (my == 0)
    f_k[is_dc] = eps_background + diff * (fx * fy)

    non_dc = ~is_dc
    m_x = mx[non_dc]
    m_y = my[non_dc]

    phase = np.exp(-2j * np.pi * (m_x * (center_x / period_x) + m_y * (center_y / period_y)))
    f_k[non_dc] = diff * (fx * fy) * np.sinc(m_x * fx) * np.sinc(m_y * fy) * phase

    return f_k


def fourier_circle_2d(
    radius: float,
    period_x: float,
    period_y: float,
    center_x: float,
    center_y: float,
    mx: np.ndarray,
    my: np.ndarray,
    eps_circle: complex,
    eps_background: complex = 1.0 + 0.0j
) -> np.ndarray:
    """
    Computes exact 2D Fourier series coefficients for a circular pillar/hole of given radius.
    Uses analytical Fourier transform: F(k_r) = 2 * pi * R^2 * [J1(k_r * R) / (k_r * R)].
    """
    from scipy.special import j1

    diff = eps_circle - eps_background
    unit_cell_area = period_x * period_y
    circle_area = np.pi * (radius ** 2)
    fill = circle_area / unit_cell_area

    f_k = np.zeros_like(mx, dtype=complex)
    is_dc = (mx == 0) & (my == 0)
    f_k[is_dc] = eps_background + diff * fill

    non_dc = ~is_dc
    m_x = mx[non_dc]
    m_y = my[non_dc]

    # Transverse spatial frequencies
    gx = 2 * np.pi * m_x / period_x
    gy = 2 * np.pi * m_y / period_y
    g_rho = np.sqrt(gx**2 + gy**2)

    arg = g_rho * radius
    bessel_factor = 2.0 * j1(arg) / arg
    phase = np.exp(-2j * np.pi * (m_x * (center_x / period_x) + m_y * (center_y / period_y)))

    f_k[non_dc] = diff * fill * bessel_factor * phase

    return f_k


def toeplitz_convolution_from_fourier_harmonics(
    fourier_1d_coeffs: np.ndarray,
    n_modes: int
) -> np.ndarray:
    """
    Builds a 1D Toeplitz convolution matrix from precomputed Fourier harmonics.
    """
    matrix = np.zeros((n_modes, n_modes), dtype=complex)
    # mx spans from -harmonics to +harmonics
    # For a harmonic index (p - q), we lookup the difference
    mid = len(fourier_1d_coeffs) // 2
    for p in range(n_modes):
        for q in range(n_modes):
            diff_idx = (p - q) + mid
            if 0 <= diff_idx < len(fourier_1d_coeffs):
                matrix[p, q] = fourier_1d_coeffs[diff_idx]
    return matrix
