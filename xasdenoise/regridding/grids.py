"""
Energy grid generation for XAS.

All grids are anchored on the edge energy E0 (a grid point lies exactly on E0) and are
returned as absolute energies (pass ``e0=0`` for energies relative to the edge). The same
parameters always produce exactly the same grid, so a grid can be shared across many data
files (or saved with :func:`save_grid` and reloaded with :func:`load_grid`) to give every
spectrum in a dataset identical sampling.

Grid types:

* :func:`xas_grid` - the conventional region grid: coarse constant energy steps in the
  pre-edge, fine constant energy steps through the XANES, constant k steps in the EXAFS.
  Step sizes change smoothly over a transition width instead of jumping.
* :func:`soft_kspace_grid` - uniform in the softened (and reflected) k-space coordinate
  used for k-space warping. Two parameters give step sizes that grow smoothly away from
  the edge on both sides and become constant-k in the EXAFS.
* :func:`grid_from_step_function` - any grid defined by a step-size function dE(E - E0).
"""

import json
import numpy as np

# k[1/A] = sqrt(ETOK * (E - E0)[eV]),  ETOK = 2 m_e / hbar^2
ETOK = 0.2624682843


# ----------------------------------------------------------------------------
# k-space helpers
# ----------------------------------------------------------------------------

def energy_to_k(dE):
    """Signed wavenumber k (1/A) for energies relative to the edge, dE (eV)."""
    dE = np.asarray(dE, dtype=float)
    return np.sign(dE) * np.sqrt(ETOK * np.abs(dE))


def k_to_energy(k):
    """Energy relative to the edge (eV) for a signed wavenumber k (1/A)."""
    k = np.asarray(k, dtype=float)
    return np.sign(k) * k ** 2 / ETOK


def soft_k(dE, softening_energy):
    """
    Softened, reflected k-space coordinate (same form as the k-space input warping).

        k_s = sign(dE) * sqrt(ETOK * (sqrt(dE^2 + Es^2) - Es))

    Linear in dE within ~Es of the edge, standard k for |dE| >> Es, odd-symmetric about E0.
    """
    dE = np.asarray(dE, dtype=float)
    Es = float(softening_energy)
    return np.sign(dE) * np.sqrt(ETOK * (np.sqrt(dE ** 2 + Es ** 2) - Es))


def soft_k_inverse(ks, softening_energy):
    """Inverse of :func:`soft_k`: energy relative to the edge for a softened k value."""
    ks = np.asarray(ks, dtype=float)
    u = ks ** 2 / ETOK
    return np.sign(ks) * np.sqrt(u ** 2 + 2 * u * float(softening_energy))


# ----------------------------------------------------------------------------
# Grid generators
# ----------------------------------------------------------------------------

def grid_from_step_function(step_function, e_min, e_max, e0=0.0, oversampling=40, fit_limits=False):
    """
    Build a grid whose local step size follows ``step_function``.

    The grid points are the integer level sets of u(E) = integral of dE / step(E),
    with u(E0) = 0, so a grid point lies exactly on E0 and the grid is reproducible.
    Where step(E) is proportional to dE/dk (constant-k region) the points are exactly
    uniform in k.

    With ``fit_limits`` the grid instead starts exactly at ``e_min`` and ends exactly at ``e_max``:
    the points are equally spaced in u between u(e_min) and u(e_max), with a whole number of
    steps, so every step is the nominal step times the same factor (1 + eps), with |eps| at most
    half a step divided by the number of steps (e.g. < 0.1 % for 800 points). All steps stay
    uniform (no short first or last step) and constant-k regions stay exactly uniform in k, with
    k_step scaled by the same factor; E0 is then in general not a grid point.

    Args:
        step_function (callable): step size (eV, > 0) as a function of dE = E - E0 (array in, array out).
        e_min, e_max (float): grid limits relative to E0 (eV), e_min < 0 < e_max not required.
        e0 (float): edge energy (eV). The returned grid is e0 + dE.
        oversampling (int): integration points per smallest step.
        fit_limits (bool): start and end the grid exactly at ``e0 + e_min`` and ``e0 + e_max``
            (see above). Default False: anchored on E0, the grid stops at the last whole step
            inside the limits.

    Returns:
        np.ndarray: absolute energy grid (eV), strictly increasing.
    """
    if e_max <= e_min:
        raise ValueError("e_max must be larger than e_min")
    lo, hi = min(e_min, 0.0), max(e_max, 0.0)
    probe = np.linspace(lo, hi, 20001)
    h_probe = np.asarray(step_function(probe), dtype=float)
    if np.any(~np.isfinite(h_probe)) or np.any(h_probe <= 0):
        raise ValueError("step_function must return finite, positive step sizes")
    n_fine = int(np.ceil((hi - lo) / (h_probe.min() / oversampling))) + 1
    n_fine = min(max(n_fine, 20001), 5_000_001)
    d = np.linspace(lo, hi, n_fine)
    inv_h = 1.0 / np.asarray(step_function(d), dtype=float)
    u = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[1:] + inv_h[:-1]) * np.diff(d))])
    u -= np.interp(0.0, d, u)                      # anchor: u(E0) = 0
    u_min, u_max = np.interp([e_min, e_max], d, u)
    if fit_limits:
        n_steps = max(1, int(round(u_max - u_min)))
        dE = np.interp(np.linspace(u_min, u_max, n_steps + 1), u, d)
        dE[0], dE[-1] = e_min, e_max                 # exactly, without interpolation rounding
        return e0 + dE
    n = np.arange(np.ceil(u_min - 1e-9), np.floor(u_max + 1e-9) + 1)
    dE = np.interp(n, u, d)
    dE[n == 0] = 0.0
    return e0 + dE


def _ramp(d, boundary, width):
    """C1 cosine ramp from 0 (d << boundary) to 1 (d >> boundary) over ``width``."""
    if width <= 0:
        return (d >= boundary).astype(float)
    t = np.clip((d - boundary) / width + 0.5, 0.0, 1.0)
    return 0.5 * (1 - np.cos(np.pi * t))


def xas_grid(e0=0.0, e_min=-200.0, pre_edge_end=-30.0, pre_edge_step=5.0,
             xanes_end=50.0, xanes_step=0.1, k_step=0.05, k_max=None, e_max=None,
             transition_width=10.0, fit_limits=False):
    """
    Conventional XAS region grid with smooth step-size transitions.

    * pre-edge  (e_min .. pre_edge_end):  constant energy step ``pre_edge_step``
    * XANES     (pre_edge_end .. xanes_end): constant energy step ``xanes_step``
    * EXAFS     (xanes_end .. end):  constant k step ``k_step`` (energy step 2 k dk / ETOK),
      never finer than ``xanes_step``

    Step sizes are blended geometrically over ``transition_width`` (eV) around each region
    boundary, avoiding the abrupt jumps in sampling density of a piecewise grid; outside the
    transitions each region is exactly constant-energy or exactly constant-k.
    ``transition_width=0`` gives sharp region boundaries.

    Args:
        e0 (float): edge energy (eV).
        e_min (float): start of the grid relative to E0 (eV, negative).
        pre_edge_end (float): end of the coarse pre-edge region relative to E0 (eV).
        pre_edge_step (float): pre-edge energy step (eV).
        xanes_end (float): end of the fine XANES region relative to E0 (eV).
        xanes_step (float): XANES energy step (eV). Should resolve the narrowest XANES features,
            which depends on the edge (see :func:`suggest_xanes_step`).
        k_step (float): EXAFS k step (1/A).
        k_max (float): end of the grid in k (1/A). Alternative to ``e_max``.
        e_max (float): end of the grid relative to E0 (eV). Alternative to ``k_max``.
        transition_width (float): width (eV) of the smooth step-size transitions.
        fit_limits (bool): start and end exactly at ``e_min`` and ``e_max`` (or ``k_max``) with a
            whole number of uniform steps, all scaled by the same small factor (see
            :func:`grid_from_step_function`). Default False: anchored on E0.

    Returns:
        np.ndarray: absolute energy grid (eV).
    """
    if (k_max is None) == (e_max is None):
        raise ValueError("Specify exactly one of k_max or e_max")
    if k_max is not None:
        e_max = k_to_energy(k_max)
    if not (e_min < pre_edge_end < 0 < xanes_end < e_max):
        raise ValueError("Require e_min < pre_edge_end < 0 < xanes_end < e_max (energies relative to E0)")
    if min(pre_edge_step, xanes_step, k_step) <= 0:
        raise ValueError("Step sizes must be positive")
    w = float(transition_width)
    if w > 0 and (pre_edge_end + w / 2 > 0 or xanes_end - w / 2 < 0):
        raise ValueError("transition_width too large for the region boundaries")

    log_pre, log_xanes = np.log(pre_edge_step), np.log(xanes_step)

    def step(d):
        d = np.asarray(d, dtype=float)
        h_k = 2.0 * k_step * np.sqrt(np.clip(d, 0, None) / ETOK)   # constant-k energy step
        log_exafs = np.log(np.maximum(h_k, xanes_step))
        s1 = _ramp(d, pre_edge_end, w)
        s2 = _ramp(d, xanes_end, w)
        return np.exp((1 - s1) * log_pre + s1 * ((1 - s2) * log_xanes + s2 * log_exafs))

    return grid_from_step_function(step, e_min, e_max, e0=e0, fit_limits=fit_limits)


def plateau_step_function(min_step, k_step=0.05, plateau=(-20.0, 40.0), transition_width=10.0,
                          softening_energy=0.0):
    """
    Step-size function dE(E - E0) of a XANES-plateau k-space grid.

    Constant ``min_step`` across ``plateau`` (eV relative to E0); outside it the (softened)
    k-space energy step for ``k_step`` on both sides (mirrored in the pre-edge, constant-k in the
    EXAFS), blended geometrically over ``transition_width`` and never finer than ``min_step``.
    Used by :func:`soft_kspace_grid` (plateau mode) and by the 'kspace_plateau' input warping.
    """
    lo, hi = plateau
    w = float(transition_width)
    if not lo < 0 < hi:
        raise ValueError("plateau must contain the edge: plateau[0] < 0 < plateau[1]")
    if min_step <= 0 or k_step <= 0:
        raise ValueError("Step sizes must be positive")
    Es = float(softening_energy)
    log_min = np.log(min_step)

    def step(d):
        d = np.asarray(d, dtype=float)
        a = np.abs(d)
        if Es > 0:
            ks = np.sqrt(ETOK * (np.sqrt(a ** 2 + Es ** 2) - Es))
            dks = ETOK * a / np.sqrt(a ** 2 + Es ** 2) / (2 * np.maximum(ks, 1e-12))
        else:
            dks = 0.5 * np.sqrt(ETOK / np.maximum(a, 1e-12))
        h_k = k_step / np.maximum(dks, 1e-12)                  # (softened) k-space energy step
        log_out = np.log(np.maximum(h_k, min_step))
        inside = _ramp(d, lo, w) * (1 - _ramp(d, hi, w))
        return np.exp(inside * log_min + (1 - inside) * log_out)

    return step


def step_coordinate(step_function, dE, oversampling=40):
    """
    Monotonic coordinate u(dE) = integral_0^dE dE' / step(dE') (u(0) = 0).

    A grid uniform in u (unit spacing) has local energy steps ``step_function``; used as a
    warping coordinate it gives the denoiser a local resolution proportional to the step.
    """
    dE = np.asarray(dE, dtype=float)
    lo, hi = min(float(dE.min()), 0.0), max(float(dE.max()), 0.0)
    probe = np.linspace(lo, hi, 20001)
    h_min = float(np.min(step_function(probe)))
    n_fine = min(max(int(np.ceil((hi - lo) / (h_min / oversampling))) + 1, 20001), 5_000_001)
    d = np.linspace(lo, hi, n_fine)
    inv_h = 1.0 / np.asarray(step_function(d), dtype=float)
    u = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[1:] + inv_h[:-1]) * np.diff(d))])
    u -= np.interp(0.0, d, u)
    return np.interp(dE, d, u)


def soft_kspace_grid(e0=0.0, e_min=-200.0, e_max=None, k_max=None, k_step=0.05,
                     softening_energy=None, edge_step=0.1, min_step=None,
                     plateau=(-20.0, 40.0), transition_width=10.0, fit_limits=False):
    """
    Grid based on the softened, reflected k-space coordinate :func:`soft_k`.

    Without ``min_step`` the grid is uniform in k_s: energy steps are smallest at the edge
    (``edge_step``), grow smoothly on both sides and become constant-k steps (``k_step``) in the
    EXAFS; the pre-edge mirrors this with growing steps away from the edge. The edge step and
    the k step are linked through the softening energy Es (edge_step = k_step * sqrt(2 Es / ETOK)),
    so the fine sampling is confined to a few eV around the edge: with edge_step = 0.1 eV and
    k_step = 0.05 1/A (Es ~ 0.5 eV) the step already reaches ~0.6 eV 10 eV above the edge.

    With ``min_step`` the grid has a XANES plateau: a constant step ``min_step`` across
    ``plateau`` (eV relative to E0), and outside it the (softened) k-space steps for ``k_step``
    on both sides - mirrored, growing steps in the pre-edge and constant-k steps in the EXAFS.
    Steps are blended geometrically over ``transition_width`` and are never finer than
    ``min_step``. Beyond the plateau (plus half the transition) the EXAFS is exactly uniform in
    k when ``softening_energy`` is 0 (the default in this mode).

    Args:
        e0 (float): edge energy (eV).
        e_min (float): start of the grid relative to E0 (eV, negative).
        e_max (float) / k_max (float): end of the grid relative to E0 (eV) or in k (1/A).
        k_step (float): k step (1/A) in the k-space part of the grid.
        softening_energy (float): Es (eV). Without ``min_step`` it overrides ``edge_step``;
            with ``min_step`` it defaults to 0 (standard k outside the plateau).
        edge_step (float): energy step at the edge (eV) when ``min_step`` is None.
        min_step (float): minimum energy step (eV) on the XANES plateau. Enables plateau mode.
        plateau (tuple): (start, end) of the plateau relative to E0 (eV).
        transition_width (float): width (eV) of the step-size transitions at the plateau edges.
        fit_limits (bool): start and end exactly at ``e_min`` and ``e_max`` (or ``k_max``) with a
            whole number of uniform steps, all scaled by the same small factor (see
            :func:`grid_from_step_function`). Default False: anchored on E0.

    Returns:
        np.ndarray: absolute energy grid (eV).
    """
    if (k_max is None) == (e_max is None):
        raise ValueError("Specify exactly one of k_max or e_max")
    if k_max is not None:
        e_max = k_to_energy(k_max)
    if not e_min < 0 < e_max:
        raise ValueError("Require e_min < 0 < e_max (energies relative to E0)")

    if min_step is None:
        if softening_energy is None:
            softening_energy = 0.5 * ETOK * (edge_step / k_step) ** 2
        ks_min, ks_max = soft_k([e_min, e_max], softening_energy)
        if fit_limits:
            n_steps = max(1, int(round((ks_max - ks_min) / k_step)))
            grid = e0 + soft_k_inverse(np.linspace(ks_min, ks_max, n_steps + 1), softening_energy)
            grid[0], grid[-1] = e0 + e_min, e0 + e_max
            return grid
        n = np.arange(np.ceil(ks_min / k_step - 1e-9), np.floor(ks_max / k_step + 1e-9) + 1)
        return e0 + soft_k_inverse(n * k_step, softening_energy)

    # plateau mode
    step = plateau_step_function(min_step, k_step, plateau=plateau,
                                 transition_width=transition_width,
                                 softening_energy=0.0 if softening_energy is None else softening_energy)
    return grid_from_step_function(step, e_min, e_max, e0=e0, fit_limits=fit_limits)


# Grid-locking of point estimators of the edge position (half-step energy, energy at fixed mu):
# worst-case error ~ _LOCK_COEFF * step^2 / broadening (fitted to simulations of lifetime-broadened
# edges with a white line, 1.6 and 5.5 eV broadening, regridded with the default local_rbf).
_LOCK_COEFF = 0.07


def suggest_xanes_step(element, edge='K', purpose='shifts', mono_resolution=1.4e-4,
                       core_width=None, fraction=0.1, shift_tolerance=0.5e-3,
                       min_step=0.02, max_step=0.5, verbose=True):
    """
    Suggest a XANES energy step for an absorption edge.

    The intrinsic broadening is the core-hole lifetime width (from xraydb, or ``core_width``)
    combined in quadrature with the monochromator resolution. It depends on the element and the
    shell, not on the edge energy: L3 edges of heavy elements (e.g. Ce, Pt) are several eV broad,
    K edges of 3d metals 1-2 eV.

    purpose='features'
        Resolve the spectral features: step = ``fraction`` x broadening (default 1/10).
    purpose='shifts' (default)
        Track small edge shifts (e.g. large QEXAFS datasets); never coarser than 'features'. Point estimators of the edge
        position (half-step energy, energy at fixed mu) lock onto the grid with a worst-case
        error of about 0.07 x step^2 / broadening, so the step is also limited to
        sqrt(shift_tolerance x broadening / 0.07). Fit-based estimators (least squares to a
        reference, linear combination, cross-correlation) on data regridded with the default
        averaging 'local_rbf' are essentially insensitive to the step; never use plain
        interpolation ('linear') for shift work, it discards the oversampled information.

    Args:
        element (str): element symbol, e.g. 'Fe'.
        edge (str): absorption edge, e.g. 'K', 'L3'.
        purpose (str): 'shifts' (default) or 'features'.
        mono_resolution (float): relative monochromator resolution dE/E (Si(111) ~1.4e-4,
            Si(311) ~3e-5). 0 to ignore.
        core_width (float): override the core-hole width (eV), e.g. ~1 eV for HERFD, where the
            lifetime broadening is largely removed.
        fraction (float): step as a fraction of the broadening ('features').
        shift_tolerance (float): acceptable grid-locking error of point shift estimators (eV,
            default 0.5 meV) for purpose='shifts'.
        min_step, max_step (float): limits for the suggestion (eV).

    Returns:
        float: suggested XANES step (eV), rounded to 0.01 eV.
    """
    if purpose not in ('features', 'shifts'):
        raise ValueError("purpose must be 'features' or 'shifts'")
    import xraydb
    e_edge = xraydb.xray_edge(element, edge).energy
    if core_width is None:
        gamma = xraydb.core_width(element, edge)
        gamma = float(np.atleast_1d(gamma)[0]) if gamma is not None else 0.0
        source = 'core-hole width'
    else:
        gamma, source = float(core_width), 'core width (user)'
    mono = e_edge * mono_resolution
    width = float(np.hypot(gamma, mono))
    step = fraction * width
    limit = ''
    if purpose == 'shifts':
        step_lock = np.sqrt(shift_tolerance * width / _LOCK_COEFF)
        if step_lock < step:
            step, limit = step_lock, f", limited by {shift_tolerance * 1000:.2g} meV shift tolerance"
    step = float(np.clip(np.round(step, 2), min_step, max_step))
    if verbose:
        lock = _LOCK_COEFF * step ** 2 / width * 1000
        print(f"{element} {edge} edge at {e_edge:.1f} eV: {source} {gamma:.2f} eV, mono {mono:.2f} eV "
              f"-> broadening {width:.2f} eV -> XANES step {step:.2f} eV ({purpose}{limit}; "
              f"point-estimator grid locking ~{lock:.2f} meV)")
    return step


# ----------------------------------------------------------------------------
# Inspection and persistence
# ----------------------------------------------------------------------------

def grid_info(energy, e0, verbose=True):
    """
    Summarise the sampling of an energy grid by region.

    Returns a dict with the number of points and the min/max energy step (eV) for the
    pre-edge (< -30 eV), edge (-30..+50 eV) and EXAFS (> +50 eV) regions, and the min/max
    k step in the EXAFS region.
    """
    energy = np.asarray(energy, dtype=float)
    d = energy - e0
    steps = np.diff(energy)
    mid = 0.5 * (d[1:] + d[:-1])
    info = {'n_points': len(energy), 'e_min': float(d[0]), 'e_max': float(d[-1])}
    for name, sel in [('pre_edge', mid < -30), ('edge', (mid >= -30) & (mid <= 50)), ('exafs', mid > 50)]:
        if np.any(sel):
            info[name] = {'n_steps': int(sel.sum()), 'dE_min': float(steps[sel].min()),
                          'dE_max': float(steps[sel].max())}
    exafs = d > 50
    if exafs.sum() > 2:
        dk = np.diff(energy_to_k(d[exafs]))
        info['exafs']['dk_min'] = float(dk.min())
        info['exafs']['dk_max'] = float(dk.max())
        info['k_max'] = float(energy_to_k(d[-1]))
    if verbose:
        print(f"{info['n_points']} points, E-E0 from {info['e_min']:.1f} to {info['e_max']:.1f} eV")
        for name in ('pre_edge', 'edge', 'exafs'):
            if name in info:
                r = info[name]
                line = f"  {name:9s} {r['n_steps']:5d} steps, dE {r['dE_min']:.3f} - {r['dE_max']:.3f} eV"
                if 'dk_min' in r:
                    line += f", dk {r['dk_min']:.4f} - {r['dk_max']:.4f} 1/A"
                print(line)
    return info


def save_grid(path, energy, **metadata):
    """
    Save an energy grid to a text file (one energy per line, eV) with its parameters.

    Extra keyword arguments (e.g. e0, the generator parameters) are stored as JSON in the
    header so the grid can be documented and regenerated.
    """
    energy = np.asarray(energy, dtype=float)
    header = "xasdenoise energy grid (eV)\n" + json.dumps(metadata, default=float)
    np.savetxt(path, energy, fmt='%.6f', header=header)


def load_grid(path):
    """Load an energy grid saved with :func:`save_grid`. Returns (energy, metadata)."""
    metadata = {}
    with open(path, 'r') as f:
        for line in f:
            if not line.startswith('#'):
                break
            text = line[1:].strip()
            if text.startswith('{'):
                metadata = json.loads(text)
    energy = np.loadtxt(path, comments='#', ndmin=1)
    return energy, metadata
