"""
Regridding of XAS spectra onto a user-defined energy grid.

Most methods are linear in the data, so they are built once as a sparse weight matrix W
(``y_new = W @ y``). The same operator is then applied to every column of a time-resolved
dataset, reused for every file that shares the original energy axis, and used to propagate
point-wise uncertainties exactly (``sigma_new**2 = W**2 @ sigma**2``).

Methods
-------
``'local_poly'``
    Local weighted polynomial regression (LOESS-like) centred on each target point with a
    kernel half-width equal to the local target-grid step (times ``window_scale``). Where the
    original data are oversampled relative to the target grid, all points within the target
    cell contribute, so the noise is averaged (anti-aliased downsampling) while linear
    (``degree=1``) or quadratic (``degree=2``) trends are reproduced without bias. Where the
    target grid is finer than the data it falls back to linear interpolation.
``'bin'``
    Mean of the original points falling in each target cell (cell edges at the midpoints
    between target points). Maximum noise averaging, but biased on curved features.
``'linear'``
    Linear interpolation (no noise averaging).
``'local_rbf'`` (default)
    Localised radial basis function fit (after the ProQEXAFS method): the data are split into
    overlapping windows of ``rbf_window_points`` points and an RBF with a linear polynomial
    term is fitted in each. With the default cubic kernel (r^3) the exact fit is a natural
    cubic spline through the data; with ``rbf_kernel='linear'`` it is piecewise-linear
    interpolation (identical to ProQEXAFS ``Rbf(function='linear', smooth=0)``).
    Smoothing turns the fit into a smoothing spline, minimising
    ``sum (y - f)^2 + rho * h^(2m) * integral (f^(m))^2`` (m = 2 cubic, m = 1 linear), which
    acts as a low-pass filter with gain ``1 / (1 + (omega h)^(2m))``:
    ``rbf_smoothing_length=h`` (eV) sets the smoothing length directly (features narrower
    than ~h are averaged, the noise is averaged over ~h * points-per-eV points), and
    ``rbf_smoothing_length='auto'`` uses the local target-grid step (times ``window_scale``),
    i.e. it averages the oversampled data down to the target sampling. ``rbf_smoothing`` is the
    raw regularisation added to the kernel matrix (physical units, kernel dependent).
``'pchip'``, ``'cubic'``
    Shape-preserving / cubic spline interpolation (no noise averaging, not linear operators:
    no noise propagation).
"""

import copy
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator, CubicSpline

LINEAR_METHODS = ('local_poly', 'bin', 'linear', 'local_rbf')
NONLINEAR_METHODS = ('pchip', 'cubic')

_KERNELS = {
    'tricube': lambda t: (1 - np.abs(t) ** 3) ** 3,
    'triangular': lambda t: 1 - np.abs(t),
    'epanechnikov': lambda t: 1 - t ** 2,
    'boxcar': lambda t: np.ones_like(t),
}

_RBF_KERNELS = {
    'linear': lambda r: -r,
    'thin_plate_spline': lambda r: np.where(r > 0, r ** 2 * np.log(np.where(r > 0, r, 1.0)), 0.0),
    'cubic': lambda r: r ** 3,
}

# power of the length scale in each kernel (phi(s*r) = s**p * phi(r) up to polynomial terms):
# used to apply the smoothing in physical (eV) units independently of the window size
_RBF_SCALING = {'linear': 1, 'cubic': 3}

# smoothing-spline equivalence: (order m, constant c) such that rbf smoothing lambda = c * h**(2m) * rho
# gives the penalised fit  sum (y - f)^2 + rho*h^(2m) * int (f^(m))^2, i.e. a low-pass with
# gain 1 / (1 + (omega*h)^(2m)) for smoothing length h (eV) and data density rho (points / eV)
# (constants verified numerically: measured gain matches 1/(1+(omega h)^2m) within 0.3%)
_RBF_PENALTY = {'linear': (1, 2.0), 'cubic': (2, 12.0)}


class Regridder:
    """
    Resampling operator from an original energy axis onto a target energy grid.

    Args:
        energy (np.ndarray): original energies (1D, eV). Need not be sorted.
        new_energy (np.ndarray): target energies (1D, strictly increasing, eV).
        method (str): 'local_rbf' (default), 'local_poly', 'bin', 'linear', 'pchip', 'cubic'.
        mask (np.ndarray, optional): boolean, True for original points to use (e.g. exclude
            glitches). Masked points get zero weight.
        degree (int): polynomial degree for 'local_poly' (0, 1 or 2).
        window_scale (float): smoothing scale in units of the local target step: kernel
            half-width for 'local_poly', smoothing length for 'local_rbf' with 'auto'.
        kernel (str): 'local_poly' kernel: 'tricube' (default), 'triangular', 'epanechnikov', 'boxcar'.
        rbf_kernel (str): 'local_rbf' kernel: 'cubic' (default, natural cubic spline), 'linear'
            (piecewise linear, as ProQEXAFS), 'thin_plate_spline'.
        rbf_smoothing_length (float or 'auto'): 'local_rbf' smoothing length h in eV (low-pass
            with gain 1/(1+(omega h)^(2m))). 'auto' (default) = local target step x window_scale,
            i.e. the oversampled data are averaged down to the target sampling. None = exact
            interpolation (with rbf_kernel='linear' this is the ProQEXAFS method).
        rbf_smoothing (float): raw 'local_rbf' regularisation (alternative to rbf_smoothing_length).
        rbf_window_points (int): 'local_rbf' window size in original points.

    Target points outside the range of the (unmasked) original data are returned as NaN.
    """

    def __init__(self, energy, new_energy, method='local_rbf', mask=None, degree=1,
                 window_scale=1.0, kernel='tricube', rbf_kernel='cubic', rbf_smoothing=0.0,
                 rbf_smoothing_length='auto', rbf_window_points=200):
        energy = np.asarray(energy, dtype=float).ravel()
        new_energy = np.asarray(new_energy, dtype=float).ravel()
        if np.any(np.diff(new_energy) <= 0):
            raise ValueError("new_energy must be strictly increasing")
        if method not in LINEAR_METHODS + NONLINEAR_METHODS:
            raise ValueError(f"Unknown method '{method}'. Use one of {LINEAR_METHODS + NONLINEAR_METHODS}")
        if mask is None:
            mask = np.ones(energy.shape, dtype=bool)
        mask = np.asarray(mask, dtype=bool).ravel() & np.isfinite(energy)
        if mask.sum() < 2:
            raise ValueError("Need at least 2 valid original points")

        self.energy = energy
        self.new_energy = new_energy
        self.method = method
        self.params = dict(degree=degree, window_scale=window_scale, kernel=kernel,
                           rbf_kernel=rbf_kernel, rbf_smoothing=rbf_smoothing,
                           rbf_smoothing_length=rbf_smoothing_length,
                           rbf_window_points=rbf_window_points)

        # sorted, unmasked original points (merge exact duplicates by keeping their order)
        self._src_idx = np.where(mask)[0][np.argsort(energy[mask], kind='stable')]
        x = energy[self._src_idx]
        if np.any(np.diff(x) == 0):
            warnings.warn("Original energies contain duplicates; they are treated as separate samples.")
        self._x = x
        self.valid = (new_energy >= x[0]) & (new_energy <= x[-1])

        self.W = None
        if method in LINEAR_METHODS:
            builder = {'local_poly': self._build_local_poly, 'bin': self._build_bin,
                       'linear': self._build_linear, 'local_rbf': self._build_local_rbf}[method]
            rows, cols, vals = builder()
            W = sp.csr_matrix((vals, (rows, cols)), shape=(len(new_energy), len(x)))
            W.sum_duplicates()
            self.W = W
            self.valid &= np.diff(W.indptr) > 0

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def __call__(self, y):
        """Regrid data ``y`` with shape (n,) or (n, m) (columns = spectra). Returns (N,) or (N, m)."""
        y = np.asarray(y)
        if y.shape[0] != len(self.energy):
            raise ValueError(f"y has {y.shape[0]} rows but the original energy axis has {len(self.energy)} points")
        ys = y[self._src_idx]
        if self.W is not None:
            out = self.W @ ys
            out = np.asarray(out, dtype=np.result_type(ys.dtype, float))
        else:
            out = self._apply_nonlinear(ys)
        out[~self.valid] = np.nan
        return out

    def propagate_noise(self, sigma):
        """
        Propagate independent point-wise standard deviations ``sigma`` ((n,) or (n, m)) to the
        target grid: sigma_new = sqrt(W**2 @ sigma**2). Only for linear methods.
        """
        if self.W is None:
            raise NotImplementedError(f"Noise propagation is not available for method '{self.method}'")
        s = np.abs(np.asarray(sigma, dtype=float))[self._src_idx]
        out = np.sqrt(self.W.multiply(self.W) @ s ** 2)
        out = np.asarray(out, dtype=float)
        out[~self.valid] = np.nan
        return out

    @property
    def n_effective(self):
        """Effective number of averaged original points per target point (1 / sum w^2)."""
        if self.W is None:
            raise NotImplementedError(f"Not available for method '{self.method}'")
        w2 = np.asarray(self.W.multiply(self.W).sum(axis=1)).ravel()
        with np.errstate(divide='ignore'):
            n = np.where(w2 > 0, 1.0 / w2, np.nan)
        return n

    def same_axis(self, energy, mask=None):
        """True if this operator can be reused for data on ``energy`` (with ``mask``)."""
        energy = np.asarray(energy, dtype=float).ravel()
        if energy.shape != self.energy.shape or not np.array_equal(energy, self.energy):
            return False
        src = np.where(np.ones(energy.shape, bool) if mask is None else np.asarray(mask, bool).ravel())[0]
        return np.array_equal(np.sort(src), np.sort(self._src_idx))

    # ------------------------------------------------------------------
    # operator builders (return COO triplets in sorted-source indexing)
    # ------------------------------------------------------------------
    def _linear_rows(self, targets):
        """Linear-interpolation weights for the given target indices."""
        x, xn = self._x, self.new_energy
        rows, cols, vals = [], [], []
        for i in targets:
            xi = xn[i]
            if xi < x[0] or xi > x[-1]:
                continue
            j = int(np.searchsorted(x, xi, side='right'))
            if j >= len(x):
                rows.append(i); cols.append(len(x) - 1); vals.append(1.0)
                continue
            j0, j1 = j - 1, j
            dx = x[j1] - x[j0]
            t = 0.0 if dx == 0 else (xi - x[j0]) / dx
            rows += [i, i]; cols += [j0, j1]; vals += [1 - t, t]
        return rows, cols, vals

    def _build_linear(self):
        return self._linear_rows(range(len(self.new_energy)))

    def _cell_edges(self):
        xn = self.new_energy
        if len(xn) == 1:
            return np.array([-np.inf, np.inf])
        mids = 0.5 * (xn[1:] + xn[:-1])
        return np.concatenate([[xn[0] - (mids[0] - xn[0])], mids, [xn[-1] + (xn[-1] - mids[-1])]])

    def _build_bin(self):
        """Mean of the original points in each target cell.

        A point lying exactly on the boundary between two cells (within floating-point rounding)
        is shared between them with half weight each. Previously the cells were half-open, so
        when the original points coincided with the cell edges (e.g. a 1 eV target grid on 0.1 eV
        data) every cell took the point on its lower edge but not the one on its upper edge: the
        cell's points were centred half an original step low, biasing sloped data by
        0.5 * step * slope.
        """
        x = self._x
        edges = self._cell_edges()
        dx = np.diff(x)
        dx = dx[dx > 0]
        tol = 1e-9 * (float(np.median(dx)) if dx.size else 1.0)   # "on the edge": rounding level
        lo = np.searchsorted(x, edges[:-1] - tol, side='left')
        hi = np.searchsorted(x, edges[1:] + tol, side='right')
        rows, cols, vals, empty = [], [], [], []
        for i, (a, b) in enumerate(zip(lo, hi)):
            if not self.valid[i]:
                continue
            if b > a:
                xs = x[a:b]
                w = np.ones(b - a)
                w[np.abs(xs - edges[i]) <= tol] = 0.5        # on the lower boundary
                w[np.abs(xs - edges[i + 1]) <= tol] = 0.5    # on the upper boundary
                w /= w.sum()
                rows += [i] * (b - a); cols += list(range(a, b)); vals += list(w)
            else:
                empty.append(i)
        r, c, v = self._linear_rows(empty)
        return rows + r, cols + c, vals + v

    def _build_local_poly(self):
        x, xn = self._x, self.new_energy
        deg = int(self.params['degree'])
        if deg not in (0, 1, 2):
            raise ValueError("degree must be 0, 1 or 2")
        kern = _KERNELS.get(self.params['kernel'])
        if kern is None:
            raise ValueError(f"Unknown kernel '{self.params['kernel']}'. Use one of {list(_KERNELS)}")
        steps = np.diff(xn)
        if len(xn) > 1:
            left = np.concatenate([[steps[0]], steps])
            right = np.concatenate([steps, [steps[-1]]])
            half = self.params['window_scale'] * np.maximum(left, right)
        else:
            half = np.array([np.inf])
        lo = np.searchsorted(x, xn - half, side='left')
        hi = np.searchsorted(x, xn + half, side='right')
        rows, cols, vals, fallback = [], [], [], []
        for i in range(len(xn)):
            if not self.valid[i]:
                continue
            a, b = lo[i], hi[i]
            t = (x[a:b] - xn[i]) / half[i]
            w = kern(np.clip(t, -1, 1))
            keep = w > 0
            # need points on both sides and enough points for the fit, else interpolate
            if keep.sum() < deg + 2 or not (np.any(t[keep] < 0) and np.any(t[keep] > 0)) and not np.any(t[keep] == 0):
                fallback.append(i)
                continue
            t, w, idx = t[keep], w[keep], np.arange(a, b)[keep]
            X = np.vander(t, deg + 1, increasing=True)          # [1, t, t^2]
            XtW = X.T * w
            try:
                coef = np.linalg.solve(XtW @ X, XtW)            # (deg+1, n)
            except np.linalg.LinAlgError:
                fallback.append(i)
                continue
            row = coef[0]
            rows += [i] * len(idx); cols += list(idx); vals += list(row)
        r, c, v = self._linear_rows(fallback)
        return rows + r, cols + c, vals + v

    @staticmethod
    def _rbf_window_weights(phi, xs, counts, lam, scale_power, targets):
        """
        Weights (len(targets) x len(xs)) of a 1D RBF fit with a linear polynomial term.
        ``counts`` are fidelity weights (number of raw points averaged into each xs), ``lam`` the
        regularisation in physical units: (Phi + lam * diag(1 / counts)) a + P b = y.
        """
        scale = max(xs[-1] - xs[0], 1e-12)
        centre = 0.5 * (xs[0] + xs[-1])
        t = (xs - centre) / scale
        m = len(t)
        lam_n = lam / scale ** scale_power
        Phi = phi(np.abs(t[:, None] - t[None, :])) + np.diag(lam_n / counts)
        Pm = np.vstack([np.ones(m), t]).T
        M = np.block([[Phi, Pm], [Pm.T, np.zeros((2, 2))]])
        tt = (targets - centre) / scale
        V = np.hstack([phi(np.abs(tt[:, None] - t[None, :])), np.ones((len(tt), 1)), tt[:, None]])
        return np.linalg.solve(M, V.T)[:m].T        # M is symmetric

    def _build_local_rbf(self):
        x, xn = self._x, self.new_energy
        kname = self.params['rbf_kernel']
        phi = _RBF_KERNELS.get(kname)
        if phi is None:
            raise ValueError(f"Unknown rbf_kernel '{kname}'. Use one of {list(_RBF_KERNELS)}")
        length = self.params['rbf_smoothing_length']
        lam_raw = float(self.params['rbf_smoothing'])
        if lam_raw != 0:
            if length not in (None, 'auto'):
                raise ValueError("Give either rbf_smoothing or rbf_smoothing_length, not both")
            length = None                                   # explicit raw regularisation
        if length is not None:
            if kname not in _RBF_PENALTY:
                raise ValueError(f"rbf_smoothing_length is only available for rbf_kernel in {list(_RBF_PENALTY)}")
            return self._build_local_rbf_smoothing(phi, kname, length)

        # exact interpolation / raw regularisation: ProQEXAFS-style windows of P points
        n = len(x)
        P = max(int(self.params['rbf_window_points']), 4)
        overlap = max(5, P // 10)
        n_win = max(1, int(np.ceil(n / P)))
        core_edges = np.linspace(0, n, n_win + 1).astype(int)
        p_scale = _RBF_SCALING.get(kname, 0)
        rows, cols, vals = [], [], []
        for w in range(n_win):
            c0, c1 = core_edges[w], core_edges[w + 1]
            x_lo = x[c0] if w > 0 else -np.inf
            x_hi = x[c1] if w < n_win - 1 else np.inf
            tgt = np.where(self.valid & (xn >= x_lo) & (xn < x_hi if w < n_win - 1 else xn <= x_hi))[0]
            if len(tgt) == 0:
                continue
            a, b = max(0, c0 - overlap), min(n, c1 + overlap)
            Wblk = self._rbf_window_weights(phi, x[a:b], np.ones(b - a), lam_raw, p_scale, xn[tgt])
            rr, cc = np.meshgrid(tgt, np.arange(a, b), indexing='ij')
            rows += list(rr.ravel()); cols += list(cc.ravel()); vals += list(Wblk.ravel())
        return rows, cols, vals

    def _build_local_rbf_smoothing(self, phi, kname, length):
        """
        Smoothing-spline RBF with smoothing length h (eV, fixed or 'auto' = local target step).

        Windows are defined in energy: the core is ~10 h wide (h nearly constant across it) with
        5 h of context on each side. Raw points are pre-averaged into bins of h/8 (a negligible
        smoothing compared with h) and fitted with their counts as weights, which keeps the
        systems small for large h without changing the fit.
        """
        x, xn = self._x, self.new_energy
        order, const = _RBF_PENALTY[kname]
        p_scale = _RBF_SCALING[kname]
        n = len(x)
        dx_med = float(np.median(np.diff(x))) if n > 1 else 1.0
        rho_raw = 1.0 / max(dx_med, 1e-12)                     # raw points per eV
        if length == 'auto':
            steps = np.gradient(xn) if len(xn) > 1 else np.array([x[-1] - x[0]])
            scale_f = float(self.params['window_scale'])
            h_of = lambda e: scale_f * np.interp(e, xn, steps)
        else:
            h_fixed = float(length)
            if h_fixed <= 0:
                raise ValueError("rbf_smoothing_length must be positive")
            h_of = lambda e: np.full(np.shape(e), h_fixed) if np.ndim(e) else h_fixed
        min_core = 20 * dx_med
        rows, cols, vals = [], [], []
        e = x[0]
        first = True
        while e <= x[-1]:
            # core width ~10 h, shrunk so that h does not vary strongly across the core
            width = max(10 * float(h_of(e)), min_core)
            for _ in range(5):
                probe = np.linspace(e, min(e + width, x[-1]), 50)
                h_min = float(np.min(h_of(probe)))
                new_width = max(10 * h_min, min_core)
                if new_width >= width * 0.999:
                    break
                width = new_width
            core_hi = e + width
            last = core_hi >= x[-1]
            h = float(np.min(h_of(np.linspace(e, min(core_hi, x[-1]), 50))))
            tgt_sel = self.valid & (xn >= e if not first else xn >= -np.inf) & (xn < core_hi if not last else xn <= np.inf)
            tgt = np.where(tgt_sel)[0]
            if len(tgt):
                a = int(np.searchsorted(x, e - 5 * h, side='left'))
                b = int(np.searchsorted(x, core_hi + 5 * h, side='right'))
                a, b = max(0, a), min(n, max(b, a + 3))
                if b - a < 3:
                    a, b = max(0, a - 2), min(n, b + 2)
                xs = x[a:b]
                bw = h / 8.0
                if bw > 1.5 * dx_med:
                    bidx = np.floor((xs - xs[0]) / bw).astype(int)
                    _, inv, counts = np.unique(bidx, return_inverse=True, return_counts=True)
                    xb = np.bincount(inv, weights=xs) / counts
                else:
                    inv = np.arange(len(xs)); counts = np.ones(len(xs)); xb = xs
                lam = const * h ** (2 * order) * rho_raw
                Wb = self._rbf_window_weights(phi, xb, counts.astype(float), lam, p_scale, xn[tgt])
                # spread bin weights back onto the raw points (bin mean = sum / count)
                Wraw = Wb[:, inv] / counts[inv][None, :]
                rr, cc = np.meshgrid(tgt, np.arange(a, b), indexing='ij')
                rows += list(rr.ravel()); cols += list(cc.ravel()); vals += list(Wraw.ravel())
            if last:
                break
            e = core_hi
            first = False
        return rows, cols, vals

    # ------------------------------------------------------------------
    def _apply_nonlinear(self, ys):
        x, xn = self._x, self.new_energy
        complex_in = np.iscomplexobj(ys)
        parts = [ys.real, ys.imag] if complex_in else [ys]
        outs = []
        for part in parts:
            part = np.asarray(part, dtype=float)
            if self.method == 'pchip':
                f = PchipInterpolator(x, part, axis=0, extrapolate=False)
            else:
                f = CubicSpline(x, part, axis=0, extrapolate=False)
            outs.append(f(xn))
        return outs[0] + 1j * outs[1] if complex_in else outs[0]


# ----------------------------------------------------------------------------
# Spectrum-level helpers
# ----------------------------------------------------------------------------

def regrid_spectrum(spectrum, new_energy, method='local_rbf', noise=None, use_masks=True,
                    regridder=None, **kwargs):
    """
    Regrid a :class:`~xasdenoise.xas_data.spectrum.Spectrum` onto ``new_energy``.

    The spectrum and any I0, I1 and background arrays (all time columns) are regridded with
    the same operator. With ``use_masks`` original points with ``data_mask == False`` or
    ``glitch_mask == True`` are excluded. The returned spectrum's ``data_mask`` marks target
    points that have data support; its ``glitch_mask`` is all False.

    Args:
        spectrum (Spectrum): spectrum to regrid.
        new_energy (np.ndarray): target energy grid (absolute energies, eV).
        method (str): regridding method (see :class:`Regridder`).
        noise (np.ndarray, optional): point-wise noise std ((n,) or (n, m)) to propagate.
        use_masks (bool): exclude masked / glitch points.
        regridder (Regridder, optional): reuse a pre-built operator (must match the energy axis and mask).
        **kwargs: options passed to :class:`Regridder`.

    Returns:
        Spectrum, or (Spectrum, noise_new) when ``noise`` is given.
    """
    from xasdenoise.xas_data.spectrum import Spectrum

    mask = None
    if use_masks:
        mask = np.asarray(spectrum.data_mask, bool).ravel() & ~np.asarray(spectrum.glitch_mask, bool).ravel()
    if regridder is None or not regridder.same_axis(spectrum.energy, mask):
        regridder = Regridder(spectrum.energy, new_energy, method=method, mask=mask, **kwargs)

    def _regrid(arr):
        if arr is None:
            return None
        arr = np.asarray(arr)
        if arr.shape[0] != len(spectrum.energy):
            return None
        return regridder(arr)

    metadata = copy.deepcopy(spectrum.metadata)
    metadata['regridding'] = {'method': regridder.method, 'n_points': int(len(new_energy)),
                              'e_min': float(new_energy[0]), 'e_max': float(new_energy[-1]),
                              **{k: v for k, v in regridder.params.items()}}
    out = Spectrum(
        np.asarray(new_energy, dtype=float).copy(),
        _regrid(spectrum.spectrum),
        metadata=metadata,
        I0=_regrid(spectrum.I0),
        I1=_regrid(spectrum.I1),
        background=_regrid(spectrum.background),
        glitch_mask=np.zeros(len(new_energy), dtype=bool),
        data_mask=regridder.valid.copy(),
    )
    if noise is not None:
        return out, regridder.propagate_noise(noise)
    return out


def regrid_spectra(spectra, new_energy, method='local_rbf', use_masks=True, verbose=True, **kwargs):
    """
    Regrid a list of spectra onto the same ``new_energy`` grid.

    A resampling operator is built once per distinct energy axis (and mask) and reused for
    every spectrum that shares it, so datasets recorded on a common energy axis are fast.

    Returns:
        list of Spectrum on the common grid.
    """
    out, built = [], []
    for s in spectra:
        mask = None
        if use_masks:
            mask = np.asarray(s.data_mask, bool).ravel() & ~np.asarray(s.glitch_mask, bool).ravel()
        regridder = next((r for r in built if r.same_axis(s.energy, mask)), None)
        if regridder is None:
            regridder = Regridder(s.energy, new_energy, method=method, mask=mask, **kwargs)
            built.append(regridder)
        out.append(regrid_spectrum(s, new_energy, use_masks=use_masks, regridder=regridder))
    if verbose:
        n_built = len(built)
        print(f"Regridded {len(spectra)} spectra onto {len(new_energy)} points "
              f"({n_built} resampling operator{'s' if n_built != 1 else ''} built, method '{method}')")
    return out
