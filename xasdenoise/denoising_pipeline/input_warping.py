"""
Input Warping Module

This module handles the transformation of input coordinates (energy grid) 
from original domain to warped domain.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union

from scipy.constants import alpha


def _ramp(d, boundary, width):
    """C1 cosine ramp from 0 (d << boundary) to 1 (d >> boundary) over ``width``."""
    if width <= 0:
        return (d >= boundary).astype(float)
    t = np.clip((d - boundary) / width + 0.5, 0.0, 1.0)
    return 0.5 * (1 - np.cos(np.pi * t))


class InputWarper:
    """
    Handles input coordinate warping for XAS data processing.
    
    This class transforms energy grids using various warping methods
    (k-space, smoothness-based) to create more stationary representations
    for improved denoising performance.
    """
    
    def __init__(self, method: str = 'kspace', verbose: int = 0,
                 kspace_softening_energy: float = 30.0, feature_windows=None):
        """
        Initialize the input warper.
        
        Args:
            method: Warping method ('kspace', 'smoothness', 'kspace_exafs_smoothness_xanes', etc.)
            verbose: Verbosity level (0=quiet, 1=basic info, 2=detailed with plots)
            kspace_softening_energy: Softening energy Es (eV) of the k-space warp. Within ~Es of the
                edge the warp is approximately linear in energy, far from the edge it tends to the
                standard k = sqrt(0.2625*|E-E0|). Es = 0 gives the unsoftened (singular) k-space warp.
            feature_windows: Optional list of (start, end, boost[, width]) in eV relative to the edge.
                Inside each window the local stretch of the warp is multiplied by ``boost``, so
                narrow features there (e.g. pre-edge peaks) are smoothed less by the denoiser,
                without changing the warp elsewhere. Window edges are blended over ``width``
                (default 2 eV). Applied on top of any warping method; requires the edge energy.
        """
        self.method = method
        self.verbose = verbose
        if kspace_softening_energy is None:
            kspace_softening_energy = 0.0
        if kspace_softening_energy < 0:
            raise ValueError("kspace_softening_energy must be non-negative")
        self.kspace_softening_energy = float(kspace_softening_energy)
        self.feature_windows = self._validate_feature_windows(feature_windows)
        
        # State variables
        self.x_original = None
        self.x_warped = None
        self.edge_energy = None
        self.smoothness = None
        self.initialized = False
        
    def initialize(self, x: np.ndarray, edge_energy: Optional[float] = None, 
                   smoothness: Optional[np.ndarray] = None) -> 'InputWarper':
        """
        Initialize warping with input coordinates and parameters.
        
        Args:
            x: Original x-coordinates (energy grid)
            edge_energy: Edge energy for k-space warping
            smoothness: Smoothness values for smoothness-based warping
            
        Returns:
            Self for method chaining
        """
        self.x_original = x.copy()
        self.edge_energy = edge_energy
        self.smoothness = smoothness
        
        # Apply the warping transformation
        self.x_warped = self._apply_warping(x, edge_energy, smoothness)
        if self.feature_windows:
            self.x_warped = self._apply_feature_windows(x, self.x_warped, edge_energy)
        self.initialized = True
        
        
        if self.verbose > 0:
            self.visualize_warping() 
            if callable(self.method):
                print(f"Input warping initialized using custom callable method")
            else:
                print(f"Input warping initialized using '{self.method}' method")
            print(f"Original x range: [{x.min():.4f}, {x.max():.4f}]")
            print(f"Warped x range: [{self.x_warped.min():.4f}, {self.x_warped.max():.4f}]")
            
        return self
    
    def get_warped_coordinates(self) -> np.ndarray:
        """Get the warped coordinates."""
        if not self.initialized:
            raise ValueError("Must call initialize() before getting warped coordinates")
        return self.x_warped.copy()
    
    def get_original_coordinates(self) -> np.ndarray:
        """Get the original coordinates."""
        if not self.initialized:
            raise ValueError("Must call initialize() before getting original coordinates")
        return self.x_original.copy()
    
    def _apply_warping(self, x: np.ndarray, edge_energy: Optional[float], 
                      smoothness: Optional[np.ndarray]) -> np.ndarray:
        """
        Apply the selected warping method to coordinates.
        
        Args:
            x: Original coordinates
            edge_energy: Edge energy for k-space methods
            smoothness: Smoothness values for smoothness methods
            
        Returns:
            Warped coordinates
        """
        # check if self.method is a function
        if callable(self.method):
            return self.method(x, edge_energy)

        if self.method == 'kspace':
            if edge_energy is None:
                raise ValueError("Edge energy must be provided for k-space warping")
            return self._energy_to_wavenumber(x, edge_energy)
        
        elif self.method == 'kspace_exafs':
            if edge_energy is None:
                raise ValueError("Edge energy must be provided for k-space warping")
            return self._energy_to_wavenumber(x, edge_energy, mode='linear_pre_edge')
        
        elif self.method == 'smoothness':
            if smoothness is None:
                raise ValueError("Smoothness values must be provided for smoothness warping")
            # Ensure smoothness is properly shaped
            smoothness_1d = np.asarray(smoothness).squeeze()
            if smoothness_1d.ndim != 1:
                raise ValueError(f"Smoothness must be 1D after squeezing, got shape {smoothness_1d.shape}")
            return self._smoothness_warping(x, smoothness_1d)
        
        elif self.method == 'kspace_exafs_smoothness_xanes':
            if edge_energy is None or smoothness is None:
                raise ValueError("Both edge energy and smoothness must be provided")
            # Ensure smoothness is properly shaped
            smoothness_1d = np.asarray(smoothness).squeeze()
            if smoothness_1d.ndim != 1:
                raise ValueError(f"Smoothness must be 1D after squeezing, got shape {smoothness_1d.shape}")
            return self._combined_warping(x, edge_energy, smoothness_1d)

        elif self.method is None or self.method == 'none':
            return x.copy()
        
        else:
            raise ValueError(f"Unknown warping method: {self.method}")
    
    @staticmethod
    def _validate_feature_windows(windows):
        """Normalise feature windows to a list of (start, end, boost, width) tuples."""
        if not windows:
            return []
        out = []
        for w in windows:
            if len(w) not in (3, 4):
                raise ValueError("feature_windows entries must be (start, end, boost) or (start, end, boost, width)")
            start, end, boost = float(w[0]), float(w[1]), float(w[2])
            width = float(w[3]) if len(w) == 4 else 2.0
            if not start < end:
                raise ValueError(f"feature window start must be below end, got {w}")
            if boost <= 0:
                raise ValueError(f"feature window boost must be positive, got {w}")
            if width < 0:
                raise ValueError(f"feature window width must be non-negative, got {w}")
            out.append((start, end, boost, width))
        return out

    def stretch_multiplier(self, dE: np.ndarray) -> np.ndarray:
        """Local stretch multiplier of the feature windows at energies dE relative to the edge."""
        dE = np.asarray(dE, dtype=float)
        m = np.ones_like(dE)
        for start, end, boost, width in self.feature_windows:
            m += (boost - 1.0) * _ramp(dE, start, width) * (1.0 - _ramp(dE, end, width))
        return np.maximum(m, 1e-6)

    def _apply_feature_windows(self, x: np.ndarray, x_warped: np.ndarray,
                               edge_energy: Optional[float]) -> np.ndarray:
        """
        Multiply the local increments of the warped coordinate by the feature-window stretch
        multiplier (evaluated at the interval midpoints). The coordinate at the edge is unchanged
        and the result remains monotonic.
        """
        if edge_energy is None:
            raise ValueError("feature_windows require the edge energy")
        order = np.argsort(x, kind='stable')
        xs, ws = x[order], x_warped[order]
        mid = 0.5 * (xs[1:] + xs[:-1]) - edge_energy
        u = np.concatenate([[0.0], np.cumsum(np.diff(ws) * self.stretch_multiplier(mid))])
        # keep the warped value at the edge unchanged
        u += np.interp(edge_energy, xs, ws) - np.interp(edge_energy, xs, u)
        out = np.empty_like(x_warped, dtype=float)
        out[order] = u
        return out

    def _energy_to_wavenumber(self, energy: np.ndarray, edge: float, 
                             mode: Optional[str] = None) -> np.ndarray:
        """
        Transform energy values to (softened) wavenumber (k-space) values.
        
        The standard transform k = sign(dE) * sqrt(0.2625*|dE|) has an infinite slope at the edge
        (dk/dE ~ 1/sqrt|dE|). Points near the edge are then spread so far apart in the warped domain
        that the uniform grid is mostly empty there, noise is interpolated into low-frequency
        features the denoiser cannot remove, and any residual is mapped back as a step at the edge.
        With a softening energy Es > 0 the smooth, monotonic transform
        
            k = sign(dE) * sqrt(0.2625 * (sqrt(dE^2 + Es^2) - Es))
        
        is used instead: approximately linear for |dE| << Es (slope sqrt(0.2625 / (2 Es))) and
        tending to the standard k-space transform for |dE| >> Es.
        
        Args:
            energy: Array of energy values
            edge: Edge energy
            mode: Special handling modes ('linear_pre_edge': the pre-edge region is linear in energy)
            
        Returns:
            K-space values
        """
        # Calculate energy difference relative to the edge
        dE = energy - edge
        Es = self.kspace_softening_energy
        
        if Es > 0:
            # Softened k-space transformation (smooth through the edge)
            k = np.sign(dE) * np.sqrt(0.2625 * (np.sqrt(dE ** 2 + Es ** 2) - Es))
        else:
            # Standard k-space transformation
            k = np.sign(dE) * (np.sqrt(0.2625 * np.abs(dE)))
        
        # Apply special handling for different modes if specified
        if mode == 'linear_pre_edge':
            idx_pre = np.where(energy < edge)[0]
            if len(idx_pre) > 0:
                if Es > 0:
                    # Linear in energy, continuing the slope of the softened transform at the edge
                    # (k is odd and linear around the edge, so the join is smooth)
                    k[idx_pre] = dE[idx_pre] * np.sqrt(0.2625 / (2 * Es))
                else:
                    # Unsoftened: evenly spaced pre-edge points
                    k[idx_pre] = np.linspace(k[idx_pre].min(), k[idx_pre].max(), len(idx_pre))
        
        return k
    
    def _smoothness_warping(self, x: np.ndarray, smoothness: np.ndarray) -> np.ndarray:
        """
        Warp coordinates based on smoothness values.
        
        Args:
            x: Original x-coordinates
            smoothness: Smoothness values
                        
        Returns:
            Warped coordinates
        """
        # Ensure smoothness is 1D and has the right length
        smoothness = np.asarray(smoothness).squeeze()
        if smoothness.ndim != 1:
            raise ValueError(f"Smoothness must be 1D after squeezing, got shape {smoothness.shape}")
        
        # Get warping factors from smoothness
        factors = self._get_smoothness_compression_factors(smoothness)
        
        # Apply warping using compression factors
        return self._warp_with_compression_factors(x, factors)
    
    def _combined_warping(self, x: np.ndarray, edge_energy: float, 
                         smoothness: np.ndarray) -> np.ndarray:
        """
        Apply combined k-space and smoothness warping.
        
        Args:
            x: Original coordinates
            edge_energy: Edge energy
            smoothness: Smoothness values
            
        Returns:
            Combined warped coordinates
        """
        # Start with k-space warping
        x_kspace = self._energy_to_wavenumber(x, edge_energy)
        
        # For pre-edge/XANES region, use smoothness warping
        # For EXAFS region, use k-space
        pre_edge_mask = x < edge_energy
        
        if np.any(pre_edge_mask):
            x_smooth = self._smoothness_warping(
                x_kspace[pre_edge_mask], 
                smoothness[pre_edge_mask]
            )
            x_warped = x_kspace.copy()
            x_warped[pre_edge_mask] = x_smooth
        else:
            x_warped = x_kspace
        
        return x_warped

    def _warp_with_compression_factors(self, x: np.ndarray, factors: np.ndarray) -> np.ndarray:
        """
        Get a warping function from the compression factors.
        
        Args:
            x: Original x-coordinates
            factors: Grid compression factors
            
        Returns:
            Warped coordinates
        """
        # Compute intervals between points
        dX = np.diff(x, prepend=x[0])
        
        # The coordinate transformation function is given by the integral
        # of the inverse of the compression factors
        intervals_warped = dX / factors
        
        # Compute cumulative sum to get the new grid
        x_warped = np.cumsum(intervals_warped)
        
        # Normalize to preserve original range
        x_warped = (x_warped - x_warped[0]) / (x_warped[-1] - x_warped[0])
        x_warped = x_warped * (x[-1] - x[0]) + x[0]
        
        return x_warped

    def _get_smoothness_compression_factors(self, smoothness: np.ndarray) -> np.ndarray:
        """
        Calculate compression factors from smoothness values.

        Args:
            smoothness: Smoothness values for each point
            
        Returns:
            Warping factors derived from smoothness
        """
        # Apply square root to smoothness (Hessian) to get the compression factors
        factors = smoothness**0.5
        
        # Normalize
        # factors = factors / np.max(factors)
        # factors = factors / np.mean(factors)        
        
        # Compression factors are inverse of the Hessian
        factors = 1 / (factors+1e-6)

        factors = factors / np.max(factors)

        return factors

    def visualize_warping(self, title: str = "Input Warping Results", figsize: tuple = (8, 6)):
        """
        Visualize the warping transformation.
        
        Args:
            title: Plot title
        """
        if not self.initialized:
            raise ValueError("Must call initialize() before visualizing")

        plt.figure(figsize=figsize)

        plt.plot(self.x_original, self.x_warped, 'o-', markersize=2)
        plt.xlabel('Original coordinates')
        plt.ylabel('Warped coordinates')
        plt.title('Warping Function')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
