"""
Optical material database and dispersion formulas for common optical materials.
"""

from typing import Union, Dict, Any
import numpy as np


# Common refractive indices at standard optical / telecom wavelengths (in vacuum / room temp)
_STATIC_MATERIAL_DATABASE: Dict[str, complex] = {
    "air": 1.0 + 0.0j,
    "vacuum": 1.0 + 0.0j,
    "glass": 1.5 + 0.0j,
    "sio2": 1.45 + 0.0j,
    "si": 3.5 + 0.005j,
    "silicon": 3.5 + 0.005j,
    "tio2": 2.4 + 0.0j,
    "si3n4": 2.0 + 0.0j,
    "gaas": 3.6 + 0.05j,
    "inp": 3.2 + 0.05j,
    "gold": 0.55 + 11.5j,    # ~1.55 um approx
    "au": 0.55 + 11.5j,
    "silver": 0.14 + 11.3j,  # ~1.55 um approx
    "ag": 0.14 + 11.3j,
    "aluminum": 1.44 + 16.0j,# ~1.55 um approx
    "al": 1.44 + 16.0j,
}


def get_refractive_index(material_spec: Union[str, float, complex], wavelength_um: float = 1.55) -> complex:
    """
    Resolves material specification to a complex refractive index n + i*k.
    
    Args:
        material_spec: Material name (e.g. 'Si', 'SiO2', 'Air') or numerical refractive index / dielectric.
        wavelength_um: Wavelength in micrometers (um).
        
    Returns:
        Complex refractive index (n + 1j*k).
    """
    if isinstance(material_spec, (int, float, complex)):
        return complex(material_spec)
        
    name = str(material_spec).strip().lower()
    
    # Check if string is a numeric value (e.g. "1.45" or "3.5+0.01j")
    try:
        return complex(name)
    except ValueError:
        pass

    # Simple dispersion models for common semiconductors / dielectrics
    if name in ("sio2", "fused_silica"):
        # Sellmeier formula for Fused Silica
        wl2 = wavelength_um ** 2
        n2 = 1.0 + (0.6961663 * wl2) / (wl2 - 0.0684043**2) + \
                   (0.4079426 * wl2) / (wl2 - 0.1162414**2) + \
                   (0.8974794 * wl2) / (wl2 - 9.896161**2)
        return complex(np.sqrt(np.maximum(n2, 1.0)))

    if name in ("si", "silicon") and wavelength_um >= 1.1:
        # Transparent infrared regime for Crystalline Silicon
        wl2 = wavelength_um ** 2
        eps = 11.6858 + (0.939816 / (wl2 - 1.1071**2)) * 0.001
        return complex(np.sqrt(eps))

    if name in _STATIC_MATERIAL_DATABASE:
        return _STATIC_MATERIAL_DATABASE[name]
        
    raise ValueError(f"Unknown material name: '{material_spec}'. Available: {list(_STATIC_MATERIAL_DATABASE.keys())}")


def get_permittivity(material_spec: Union[str, float, complex], wavelength_um: float = 1.55) -> complex:
    """
    Returns the relative permittivity epsilon_r = n^2 for the given material.
    """
    n = get_refractive_index(material_spec, wavelength_um)
    return n ** 2
