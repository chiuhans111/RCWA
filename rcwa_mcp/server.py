"""
FastMCP Server for RCWA (Rigorous Coupled-Wave Analysis).

Exposes high-level tools to simulate 1D/2D diffraction gratings, multilayer thin-film stacks,
near-field cross-sectional profiles, and optical material lookups.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
from mcp.server.fastmcp import FastMCP

from rcwa.modes import Modes
from rcwa.layer import Layer
from rcwa.rcwa import Simulation, get_k_from_angle
from .materials import get_refractive_index, get_permittivity

# Initialize FastMCP Server
mcp = FastMCP("RCWA-Optics-Server")


@mcp.tool()
def material_lookup(material: str, wavelength_um: float = 1.55) -> Dict[str, Any]:
    """
    Look up the complex refractive index (n, k) and permittivity (eps_r) for an optical material.
    
    Args:
        material: Name of the material (e.g. 'Si', 'SiO2', 'TiO2', 'Au', 'Air') or numeric value.
        wavelength_um: Wavelength in micrometers (default: 1.55 um).
    """
    n_complex = get_refractive_index(material, wavelength_um)
    eps_complex = n_complex ** 2
    return {
        "material": material,
        "wavelength_um": wavelength_um,
        "n_real": float(np.real(n_complex)),
        "k_imag": float(np.imag(n_complex)),
        "eps_real": float(np.real(eps_complex)),
        "eps_imag": float(np.imag(eps_complex))
    }


@mcp.tool()
def simulate_thin_film_stack(
    layers: List[Dict[str, Any]],
    wavelengths_um: Union[float, List[float]],
    aoi_deg: float = 0.0,
    poi_deg: float = 0.0,
    polarization: str = "TE"
) -> Dict[str, Any]:
    """
    Simulates a homogeneous multi-layer optical thin-film stack (e.g., Bragg mirrors, anti-reflective coatings).
    
    Args:
        layers: List of dicts specifying each layer in order from superstrate (reflection) to substrate (transmission).
                Example: [
                    {"material": "Air", "thickness_um": 0.0},
                    {"material": "TiO2", "thickness_um": 0.12},
                    {"material": "SiO2", "thickness_um": 0.20},
                    {"material": "Glass", "thickness_um": 0.0}
                ]
        wavelengths_um: Single wavelength or list of wavelengths in micrometers.
        aoi_deg: Angle of incidence in degrees (0 = normal incidence).
        poi_deg: Plane of incidence angle in degrees.
        polarization: Polarization state: 'TE' (Ex=1, Ey=0), 'TM' (Ex=0, Ey=1), or 'UNPOLARIZED'.
    """
    if isinstance(wavelengths_um, (int, float)):
        wl_list = [float(wavelengths_um)]
    else:
        wl_list = [float(wl) for wl in wavelengths_um]

    aoi_rad = np.deg2rad(aoi_deg)
    poi_rad = np.deg2rad(poi_deg)
    kx0, ky0, kz0 = get_k_from_angle(aoi_rad, poi_rad)

    results = []

    for wl in wl_list:
        # Build Layer instances for this wavelength
        rcwa_layers = []
        for l_spec in layers:
            mat = l_spec.get("material", "Air")
            t = float(l_spec.get("thickness_um", 0.0))
            eps = get_permittivity(mat, wl)
            rcwa_layers.append(Layer(er=eps, ur=1.0, t=t))

        # Single harmonic for homogeneous planar stack
        modes = Modes(wl, kx0, ky0, period_x=1.0, period_y=1.0, harmonics_x=0, harmonics_y=0)
        sim = Simulation(modes, rcwa_layers)

        pol = polarization.upper()
        if pol == "TE":
            sim.run(Ex=np.array([1.0]), Ey=np.array([0.0]))
            R_arr, T_arr = sim.get_efficiency()
            R, T = float(np.sum(R_arr)), float(np.sum(T_arr))
        elif pol == "TM":
            sim.run(Ex=np.array([0.0]), Ey=np.array([1.0]))
            R_arr, T_arr = sim.get_efficiency()
            R, T = float(np.sum(R_arr)), float(np.sum(T_arr))
        else: # Unpolarized average
            sim.run(Ex=np.array([1.0]), Ey=np.array([0.0]))
            R1, T1 = sim.get_efficiency()
            sim.run(Ex=np.array([0.0]), Ey=np.array([1.0]))
            R2, T2 = sim.get_efficiency()
            R = float(0.5 * (np.sum(R1) + np.sum(R2)))
            T = float(0.5 * (np.sum(T1) + np.sum(T2)))

        A = float(max(0.0, 1.0 - R - T))
        results.append({
            "wavelength_um": wl,
            "reflectance": round(R, 6),
            "transmittance": round(T, 6),
            "absorbance": round(A, 6)
        })

    return {
        "aoi_deg": aoi_deg,
        "poi_deg": poi_deg,
        "polarization": polarization,
        "spectrum": results if len(results) > 1 else results[0]
    }


@mcp.tool()
def simulate_1d_grating(
    period_um: float,
    groove_depth_um: float,
    duty_cycle: float,
    grating_material: str,
    substrate_material: str,
    superstrate_material: str = "Air",
    wavelength_um: float = 1.55,
    harmonics: int = 5,
    aoi_deg: float = 0.0,
    polarization: str = "TE"
) -> Dict[str, Any]:
    """
    Simulates a 1D binary diffraction grating and computes efficiency per diffraction order.
    
    Args:
        period_um: Grating pitch/period in micrometers.
        groove_depth_um: Height/thickness of the grating bars in micrometers.
        duty_cycle: Fraction of period occupied by the grating material (0.0 to 1.0).
        grating_material: Material of the grating ridge (e.g. 'Si', 'TiO2', 'Gold').
        substrate_material: Material of the underlying substrate (e.g. 'SiO2', 'Glass').
        superstrate_material: Material of incidence (default: 'Air').
        wavelength_um: Wavelength in micrometers.
        harmonics: Number of Fourier harmonics (positive orders, total = 2*harmonics + 1).
        aoi_deg: Angle of incidence in degrees.
        polarization: 'TE' or 'TM'.
    """
    aoi_rad = np.deg2rad(aoi_deg)
    kx0, ky0, kz0 = get_k_from_angle(aoi_rad, 0.0)

    # Permittivities
    eps_sup = get_permittivity(superstrate_material, wavelength_um)
    eps_sub = get_permittivity(substrate_material, wavelength_um)
    eps_ridge = get_permittivity(grating_material, wavelength_um)

    # 1D binary pattern array across period
    nx_pts = 256
    ridge_pts = int(round(nx_pts * duty_cycle))
    grating_slice = np.ones(nx_pts, dtype=complex) * eps_sup
    grating_slice[:ridge_pts] = eps_ridge

    # Create Modes and Layers
    modes = Modes(wavelength_um, kx0, ky0, period_x=period_um, period_y=1.0, 
                  harmonics_x=harmonics, harmonics_y=0)

    l_ref = Layer(er=eps_sup, ur=1.0, t=0.0)
    l_grat = Layer(er=grating_slice, ur=1.0, t=groove_depth_um)
    l_sub = Layer(er=eps_sub, ur=1.0, t=0.0)

    sim = Simulation(modes, [l_ref, l_grat, l_sub])

    pol = polarization.upper()
    if pol == "TM":
        sim.run(Ex=np.zeros(modes.n_modes), Ey=np.ones(modes.n_modes))
    else: # TE
        sim.run(Ex=np.ones(modes.n_modes), Ey=np.zeros(modes.n_modes))

    R_orders, T_orders = sim.get_efficiency()
    
    # Extract order labels
    order_labels = [int(ox) for ox in modes.mx]
    
    reflection_breakdown = {}
    transmission_breakdown = {}
    for idx, order in enumerate(order_labels):
        r_val = float(R_orders[idx])
        t_val = float(T_orders[idx])
        if r_val > 1e-5:
            reflection_breakdown[f"order_{order}"] = round(r_val, 6)
        if t_val > 1e-5:
            transmission_breakdown[f"order_{order}"] = round(t_val, 6)

    total_R = float(np.sum(R_orders))
    total_T = float(np.sum(T_orders))
    total_A = float(max(0.0, 1.0 - total_R - total_T))

    return {
        "wavelength_um": wavelength_um,
        "period_um": period_um,
        "groove_depth_um": groove_depth_um,
        "duty_cycle": duty_cycle,
        "polarization": polarization,
        "total_reflectance": round(total_R, 6),
        "total_transmittance": round(total_T, 6),
        "total_absorbance": round(total_A, 6),
        "diffraction_orders_R": reflection_breakdown,
        "diffraction_orders_T": transmission_breakdown
    }


def run_server():
    """Main entrypoint to run the FastMCP stdio server."""
    mcp.run()


if __name__ == "__main__":
    run_server()
