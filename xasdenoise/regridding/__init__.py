"""
XAS regridding utilities.

Generate XAS-appropriate energy grids and resample spectra onto them, so that every data
file in a dataset ends up with exactly the same sampling.

Grids:
- xas_grid: pre-edge / XANES constant energy steps + EXAFS constant k steps, smooth transitions
- soft_kspace_grid: uniform in the softened, reflected k-space coordinate
- grid_from_step_function: any grid defined by a step-size function
- suggest_xanes_step: XANES step from the core-hole width and monochromator resolution
- grid_info, save_grid, load_grid: inspect, store and reload a grid

Resampling:
- Regridder: resampling operator (local polynomial, bin, linear, localised RBF, pchip, cubic)
- regrid_spectrum, regrid_spectra: regrid Spectrum objects (masks, I0/I1, noise propagation)
"""

from .grids import (ETOK, energy_to_k, k_to_energy, soft_k, soft_k_inverse,
                    grid_from_step_function, plateau_step_function, step_coordinate,
                    xas_grid, soft_kspace_grid, suggest_xanes_step,
                    grid_info, save_grid, load_grid)
from .regrid import Regridder, regrid_spectrum, regrid_spectra

__all__ = [
    'ETOK', 'energy_to_k', 'k_to_energy', 'soft_k', 'soft_k_inverse',
    'grid_from_step_function', 'plateau_step_function', 'step_coordinate', 'xas_grid', 'soft_kspace_grid', 'suggest_xanes_step',
    'grid_info', 'save_grid', 'load_grid',
    'Regridder', 'regrid_spectrum', 'regrid_spectra',
]
