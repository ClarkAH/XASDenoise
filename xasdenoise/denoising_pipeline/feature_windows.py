"""
Calibration of feature windows for the denoising warp.

A feature window (``PipelineConfig(warping_feature_windows=[(start, end, boost)])``) multiplies the
local stretch of the input warp so that narrow features in the window are smoothed less. How much
boost is needed to keep a feature's peak height depends on the feature width and on the denoiser
and its settings. :func:`calibrate_feature_window` measures this directly: it adds a synthetic peak
of the given width to a baseline spectrum, runs the actual pipeline configuration and denoiser on
it without noise, and returns the smallest boost that keeps the peak height within ``target``.
"""

import contextlib
import copy
import io
import warnings

import numpy as np


def _peak(energy, centre, fwhm, shape):
    x = (energy - centre) / fwhm
    if shape == 'gaussian':
        return np.exp(-4 * np.log(2) * x ** 2)
    if shape == 'lorentzian':
        return 1.0 / (1.0 + 4 * x ** 2)
    raise ValueError("shape must be 'gaussian' or 'lorentzian'")


def calibrate_feature_window(energy, edge, window, fwhm, make_denoiser, config=None,
                             baseline=None, peak_centre=None, peak_height=0.1,
                             shape='gaussian', target=0.995,
                             boosts=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0),
                             width=2.0, verbose=True):
    """
    Find the smallest feature-window boost that preserves the height of a peak of width ``fwhm``.

    The response of the configured pipeline to a synthetic peak is measured as the difference
    between denoising ``baseline + peak`` and ``baseline`` alone (both noise-free), so the result
    applies to the actual energy axis, warping, denoiser and denoiser settings.

    Args:
        energy (np.ndarray): energy axis of the data (eV).
        edge (float): edge energy used by the pipeline (eV).
        window (tuple): (start, end) of the feature window relative to the edge (eV).
        fwhm (float): full width at half maximum of the feature to preserve (eV).
        make_denoiser (callable): returns a fresh denoiser instance with the settings to be used,
            e.g. ``lambda: RegularDenoiser('butterworth', cutoff=0.02)``.
        config (PipelineConfig, optional): pipeline configuration (default: k-space warping).
            Its ``warping_feature_windows`` is replaced during the calibration.
        baseline (np.ndarray, optional): spectrum the peak is added to, e.g. a time-averaged or
            reference spectrum on ``energy`` (1D). Default: zeros.
        peak_centre (float, optional): peak position relative to the edge (default: window centre).
        peak_height (float): height of the synthetic peak.
        shape (str): 'gaussian' or 'lorentzian'.
        target (float): required fraction of the peak height (default 0.995).
        boosts (sequence): boost values to test, in increasing order.
        width (float): blending width of the window edges (eV).
        verbose (bool): print the retention for each boost.

    Returns:
        (best_boost, table): the smallest boost reaching ``target`` (or the best tested one, with a
        warning, if none does) and a list of (boost, retained_fraction).
    """
    from xasdenoise.xas_data.spectrum import Spectrum
    from .config import PipelineConfig
    from .pipeline import DenoisingPipeline

    energy = np.asarray(energy, dtype=float)
    start, end = window
    if peak_centre is None:
        peak_centre = 0.5 * (start + end)
    base = np.zeros_like(energy) if baseline is None else np.asarray(baseline, dtype=float).ravel()
    peak = peak_height * _peak(energy, edge + peak_centre, fwhm, shape)
    if config is None:
        config = PipelineConfig(input_warping_method='kspace')
    i_peak = int(np.argmax(peak))

    def denoise(y, boost):
        cfg = copy.deepcopy(config)
        cfg.verbose = 0
        cfg.warping_feature_windows = None if boost == 1.0 else [(start, end, float(boost), width)]
        s = Spectrum(energy, y[:, None], metadata={'edge': edge, 'compound': 'calibration'})
        p = DenoisingPipeline(cfg)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            den = make_denoiser()
            if hasattr(den, 'verbose'):
                den.verbose = 0
            p.load_data(s).process(den)
        return np.asarray(p.get_results()[0])[:, 0]

    table, best = [], None
    for boost in boosts:
        response = denoise(base + peak, boost) - denoise(base, boost)
        # peak height of the response near the true peak position
        sel = np.abs(energy - energy[i_peak]) <= fwhm
        retained = float(np.max(response[sel]) / peak_height)
        table.append((float(boost), retained))
        if verbose:
            print(f"  boost x{boost:<4g} peak height retained {retained * 100:6.1f}%")
        if best is None and retained >= target:
            best = float(boost)
            break
    if best is None:
        best = max(table, key=lambda t: t[1])[0]
        warnings.warn(f"No tested boost reached {target * 100:.1f}% peak height "
                      f"(best x{best:g}: {max(t[1] for t in table) * 100:.1f}%). "
                      f"Use larger boosts, a wider window or gentler denoising.")
    elif verbose:
        print(f"-> smallest boost keeping >= {target * 100:.1f}% of a {fwhm:g} eV FWHM peak: x{best:g}")
    return best, table


# ----------------------------------------------------------------------------------------------
# Finding and optimising feature windows from the data (no prior knowledge of the regions)
# ----------------------------------------------------------------------------------------------

def _denoise_block(energy, spectra, edge, make_denoiser, config, windows):
    """Denoise a block of spectra (energy x scans) with ``windows`` (list or None), silently."""
    from xasdenoise.xas_data.spectrum import Spectrum
    from .config import PipelineConfig
    from .pipeline import DenoisingPipeline

    cfg = copy.deepcopy(config) if config is not None else PipelineConfig(input_warping_method='kspace')
    cfg.verbose = 0
    cfg.warping_feature_windows = list(windows) if windows else None
    s = Spectrum(np.asarray(energy, float), np.asarray(spectra, float),
                 metadata={'edge': edge, 'compound': 'feature-window optimisation'})
    p = DenoisingPipeline(cfg)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        den = make_denoiser()
        if hasattr(den, 'verbose'):
            den.verbose = 0
        p.load_data(s).process(den)
    return np.asarray(p.get_results()[0])


def residual_bias_map(energy, spectra, edge, make_denoiser, config=None, windows=None,
                      n_blocks=3, smooth_ev=0.5, denoised=None):
    """
    Map the systematic denoising bias from the residuals of many scans.

    For every scan the residual raw - denoised is formed. Averaged over the scans of a block the
    noise averages out (as 1/sqrt(N)) while any systematic bias of the denoiser (e.g. flattening of
    a narrow feature) remains. The mean residual is smoothed over ``smooth_ev`` and divided by its
    standard error, giving a z-score per energy point. Because each residual is taken against its
    own scan, this also works for evolving (operando) data. Splitting the scans into ``n_blocks``
    consecutive blocks catches features that are only present in part of the experiment.

    A single low-noise reference spectrum can be passed as a 1D array; the z-score is then not
    defined (NaN) and only the bias (denoised - reference) is returned.

    Args:
        energy (np.ndarray): energy axis (eV).
        spectra (np.ndarray): raw spectra, energy x scans (or 1D for a single reference).
        edge (float): edge energy used by the pipeline (eV).
        make_denoiser (callable): returns a fresh denoiser instance with the chosen settings.
        config (PipelineConfig, optional): pipeline configuration (default: k-space warping).
        windows (list, optional): feature windows to apply.
        n_blocks (int): number of consecutive blocks of scans.
        smooth_ev (float): smoothing width (eV) of the mean residual before testing.
        denoised (np.ndarray, optional): pre-computed denoised spectra (skips denoising).

    Returns:
        dict with 'mean_residual' (energy x blocks), 'bias' (= -mean_residual), 'z' (energy x
        blocks), 'z_max' (max |z| over blocks), 'denoised' and 'blocks' (scan indices per block).
    """
    energy = np.asarray(energy, float)
    Y = np.asarray(spectra, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if denoised is None:
        denoised = _denoise_block(energy, Y, edge, make_denoiser, config, windows)
    R = Y - denoised
    n = R.shape[1]
    n_blocks = max(1, min(int(n_blocks), n))
    dx = float(np.median(np.diff(energy)))
    k = max(1, int(round(smooth_ev / dx)))
    kernel = np.ones(k) / k
    smooth = lambda v: np.convolve(v, kernel, mode='same')
    blocks = np.array_split(np.arange(n), n_blocks)
    mean_r = np.empty((len(energy), len(blocks)))
    z = np.full((len(energy), len(blocks)), np.nan)
    for b, idx in enumerate(blocks):
        rb = R[:, idx]
        mean_r[:, b] = smooth(rb.mean(axis=1))
        if len(idx) > 1:
            # standard error of the smoothed mean (point noise averaged over k points and N scans)
            sem = smooth(rb.std(axis=1, ddof=1)) / np.sqrt(len(idx) * k)
            z[:, b] = mean_r[:, b] / np.maximum(sem, 1e-12)
    if n > 1:
        z_max = np.nanmax(np.abs(z), axis=1)
    else:
        z_max = np.full(len(energy), np.nan)
    return {'energy': energy, 'mean_residual': mean_r, 'bias': -mean_r, 'z': z, 'z_max': z_max,
            'denoised': denoised, 'blocks': blocks}


def _regions(mask, d, merge_gap, pad, min_width):
    """Contiguous True regions of ``mask`` as (start, end) in ``d`` units, merged, padded, filtered."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[splits + 1]]
    ends = np.r_[idx[splits], idx[-1]]
    # pad first, then merge regions that overlap or are closer than merge_gap
    runs = [(d[a] - pad, d[b] + pad) for a, b in zip(starts, ends)]
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(float(a), float(b)) for a, b in merged if b - a >= min_width]


def _bias_mask(bmap, edge, region, z_threshold, bias_tolerance):
    d = bmap['energy'] - edge
    mask = (d >= region[0]) & (d <= region[1])
    single = np.all(np.isnan(bmap['z_max']))
    if single and bias_tolerance is None:
        raise ValueError("For a single reference spectrum give bias_tolerance (absolute, e.g. 0.005)")
    if not single:
        mask &= bmap['z_max'] > z_threshold
    if bias_tolerance is not None:
        mask &= np.max(np.abs(bmap['mean_residual']), axis=1) > bias_tolerance
    return mask


def find_feature_windows(energy, edge, spectra, make_denoiser, config=None, z_threshold=4.0,
                         bias_tolerance=None, region=(-30.0, 60.0), n_blocks=3, smooth_ev=0.5,
                         merge_gap=1.0, pad=1.0, min_width=1.0, windows=None, denoised=None):
    """
    Locate energy regions where the denoiser biases the spectra (candidate feature windows).

    Regions are where the block-averaged residual is significant (|z| > ``z_threshold`` in any
    block) and, if given, larger than ``bias_tolerance`` in absolute terms. For a single reference
    spectrum only ``bias_tolerance`` is used. Only ``region`` (eV relative to the edge) is searched.
    Neighbouring regions closer than ``merge_gap`` are merged, regions are widened by ``pad`` on each
    side and regions narrower than ``min_width`` (after padding) are dropped.

    Returns:
        (windows, bias_map): list of (start, end) in eV relative to the edge, and the map from
        :func:`residual_bias_map`.
    """
    bmap = residual_bias_map(energy, spectra, edge, make_denoiser, config, windows=windows,
                             n_blocks=n_blocks, smooth_ev=smooth_ev, denoised=denoised)
    mask = _bias_mask(bmap, edge, region, z_threshold, bias_tolerance)
    return _regions(mask, bmap['energy'] - edge, merge_gap, pad, min_width), bmap


def optimise_feature_windows(energy, edge, spectra, make_denoiser, config=None, z_threshold=4.0,
                             bias_tolerance=None, region=(-30.0, 60.0), n_blocks=3, smooth_ev=0.5,
                             boosts=(1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0), max_rounds=3,
                             merge_gap=1.0, pad=1.0, min_width=1.0, verbose=True):
    """
    Find feature windows and the smallest boost for each that removes the systematic bias.

    1. Denoise the calibration spectra without windows and locate significant bias regions
       (:func:`find_feature_windows`).
    2. For each region, increase the boost through ``boosts`` until the bias inside the region is
       no longer significant (|z| <= ``z_threshold``, and <= ``bias_tolerance`` if given).
    3. Re-check the searched region with the windows applied; new regions are added and optimised
       in the next round (up to ``max_rounds``).

    The calibration spectra should cover all states of the experiment (e.g. blocks of raw scans from
    the start, middle and end of an operando series, >= 30 scans each), or be a low-noise reference
    spectrum (then give ``bias_tolerance``).

    Returns:
        (windows, report): list of (start, end, boost) in eV relative to the edge - pass it to
        ``PipelineConfig(warping_feature_windows=...)`` - and a dict with the final bias map
        ('bias_map'), the bias map without windows ('bias_map_initial') and a log of tested boosts.
    """
    log, windows = [], []
    single = np.ndim(spectra) == 1 or np.shape(spectra)[1] == 1

    def window_ok(bm, a, b):
        d = bm['energy'] - edge
        sel = (d >= a) & (d <= b)
        ok = True
        if not single:
            ok = ok and np.nanmax(bm['z_max'][sel]) <= z_threshold
        if bias_tolerance is not None:
            ok = ok and np.max(np.abs(bm['mean_residual'][sel])) <= bias_tolerance
        return ok, (float(np.nanmax(bm['z_max'][sel])) if not single
                    else float(np.max(np.abs(bm['mean_residual'][sel]))))

    kw = dict(z_threshold=z_threshold, bias_tolerance=bias_tolerance, region=region, n_blocks=n_blocks,
              smooth_ev=smooth_ev, merge_gap=merge_gap, pad=pad, min_width=min_width)
    initial = None
    for rnd in range(max_rounds):
        found, bmap = find_feature_windows(energy, edge, spectra, make_denoiser, config,
                                           windows=windows, **kw)
        if initial is None:
            initial = bmap
        found = [(a, b) for a, b in found
                 if not any(a >= wa - 1e-9 and b <= wb + 1e-9 for wa, wb, _ in windows)]
        if not found:
            break
        if verbose:
            print(f"round {rnd + 1}: significant bias in " + ", ".join(f"[{a:+.1f}, {b:+.1f}] eV" for a, b in found))
        for a, b in found:
            overlap = [w for w in windows if not (b < w[0] or a > w[1])]
            for w in overlap:
                windows.remove(w)
            a = min([a] + [w[0] for w in overlap])
            b = max([b] + [w[1] for w in overlap])
            start_boost = max([1.0] + [w[2] for w in overlap])
            chosen = None
            for boost in [x for x in boosts if x > start_boost]:
                trial = windows + [(a, b, boost)]
                bm = residual_bias_map(energy, spectra, edge, make_denoiser, config, windows=trial,
                                       n_blocks=n_blocks, smooth_ev=smooth_ev)
                ok, metric = window_ok(bm, a, b)
                log.append({'round': rnd + 1, 'window': (a, b), 'boost': boost, 'metric': metric})
                if verbose:
                    print(f"   window [{a:+.1f}, {b:+.1f}] eV, boost x{boost:<4g}: "
                          + (f"max |z| {metric:5.1f}" if not single else f"max |bias| {metric:.4f}"))
                if ok:
                    chosen = boost
                    break
            if chosen is None:
                chosen = boosts[-1]
                warnings.warn(f"Bias in [{a:+.1f}, {b:+.1f}] eV not removed with boost x{chosen:g}; "
                              f"use gentler denoising or larger boosts.")
            windows.append((float(a), float(b), float(chosen)))
    windows.sort()
    final = residual_bias_map(energy, spectra, edge, make_denoiser, config, windows=windows,
                              n_blocks=n_blocks, smooth_ev=smooth_ev)
    if verbose:
        d = final['energy'] - edge
        sel = (d >= region[0]) & (d <= region[1])
        if single:
            res = f"max |bias| in the searched region {np.max(np.abs(final['mean_residual'][sel])):.4f}"
        else:
            res = f"max |z| in the searched region {np.nanmax(final['z_max'][sel]):.1f}"
        print("windows: " + (", ".join(f"({a:+.1f}, {b:+.1f}, x{c:g})" for a, b, c in windows) or "none needed")
              + f"; after optimisation: {res}")
    return windows, {'bias_map': final, 'bias_map_initial': initial, 'log': log}
