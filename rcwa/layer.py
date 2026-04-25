from typing import Any, Tuple
import numpy as np
from .scattermatrix import (build_scatter_side, build_scatter_from_homo, 
                             build_scatter_from_omega2, build_scatter_from_omega)
from .modes import Modes, build_omega, build_omega2_diagonal, build_omega2_isotropic
from .utils import logger


class Layer:
    """
    Defines a physical layer within the RCWA stack.
    
    Attributes:
        er, ur: Relative permittivity and permeability (Fourier convolution matrices or scalars).
        t: Thickness of the layer (um).
        n: Effective refractive index (derived).
    """
    def __init__(self, **kwargs: Any):
        """
        Initializes a Layer.

        Args:
            n: Refractive index. 
            er: Permittivity. 
            ur: Permeability. 
            t: Thickness of the layer.

        Note:
            Input tensors can be:
            - Scalar: Homogeneous media.
            - [NY, NX]: Isotropic patterned media.
            - [3, NY, NX]: Diagonal anisotropic patterned media.
            - [3, 3, NY, NX]: General anisotropic patterned media.
        """
        self.n = kwargs.get('n', 1)
        self.er = kwargs.get('er', self.n**2)
        self.ur = kwargs.get('ur', 1)
        self.t = kwargs.get('t', 0)
        self.n = np.sqrt(self.er * self.ur)

        # Normalize dimensional shapes for consistent processing in solvers
        if not np.isscalar(self.er):
            if self.er.ndim == 1:
                self.er = self.er[None, :]
            if self.er.ndim == 2 or self.er.ndim == 3:
                if np.isscalar(self.ur):
                    self.ur = np.ones_like(self.er) * self.ur
            if self.er.ndim == 4:
                if np.isscalar(self.ur):
                    self.ur = np.eye(3)[:, :, None, None] * np.ones_like(self.er) * self.ur

    def build_scatter_side(self, modes: Modes, transmission_side: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Constructs the half-infinite scattering matrix for boundary layers (incidence/transmission).
        """
        logger.info(
            f"building {'transmission' if transmission_side else 'reflection'} side scatter matrix, er={self.er}, ur={self.ur}")
        return build_scatter_side(self.er, self.ur, modes.kx, modes.ky, modes.W0, transmission_side=transmission_side)

    def build_scatter(self, modes: Modes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Dispatches the appropriate solver based on the dimensionality and anisotropy of the material tensors.
        """
        if np.isscalar(self.er):
            logger.info(f'building homogeneous layer, er={self.er}, ur={self.ur}')
            return build_scatter_from_homo(self.er, self.ur, modes.kx, modes.ky, modes.W0, modes.k0 * self.t)
        
        if self.er.ndim == 2:
            logger.info('building isotropic layer')
            P, Q = build_omega2_isotropic(self.er, self.ur, modes)
            return build_scatter_from_omega2(P, Q, modes.W0, modes.k0 * self.t)
        
        if self.er.ndim == 3:
            logger.info('building diagonal anisotropic layer')
            P, Q = build_omega2_diagonal(self.er, self.ur, modes)
            return build_scatter_from_omega2(P, Q, modes.W0, modes.k0 * self.t)
        
        if self.er.ndim == 4:
            logger.info('building anisotropic layer')
            omega = build_omega(self.er, self.ur, modes)
            return build_scatter_from_omega(omega, modes.W0, modes.k0 * self.t)
        
        raise ValueError(f"Unsupported permittivity tensor shape: {self.er.shape}")
