# Changelog

All notable changes to this fork of XASDenoise are listed here.

## [Unreleased] — Parameter optimisation from the noise in the data

### New: noise-based objectives for `RegularDenoiser` parameter optimisation
- **The problem:** the grid search minimised (mean squared difference to the noisy data) + `tv_lambda` x
  (total variation) with a fixed `tv_lambda` = 1e-4, on the first spectrum only. The fidelity term alone
  always prefers no smoothing, so the fixed weight decided the result: for a Butterworth filter it chose a
  cutoff of 0.02–0.03 whatever the noise level (the same for a clean NiO K-edge scan and for the same scan
  with 10x the noise), which flattened weak pre-edge peaks.
- **The change:** `optimize_params_objective` selects the objective:
  - `'cross_validation'`: every spectrum used is denoised and compared with a neighbouring spectrum (same
    signal, independent noise). The mean squared difference is (distortion)^2 + (noise left) + a constant,
    so its minimum is the best trade-off; no noise estimate is needed. Needs two or more spectra.
  - `'discrepancy'`: the parameters whose residual matches the given noise (mean (residual/noise)^2 closest
    to `optimize_params_discrepancy_target`, default 1). For a single spectrum; relies on correct errors.
  - `'auto'`: cross-validation with two or more spectra, else discrepancy with noise, else `'tv'`.
  - `'tv'`: the original objective, **still the default**, so existing code behaves as before.
- The noise-based objectives search a geometric grid (`optimize_params_grid_num` values over
  `params_bounds`), compute losses in the original units of the data, use up to
  `optimize_params_max_spectra` (30) spectra spread over the series, warn when the optimum lies at a bound,
  and store what they did in `optimize_params_report` (objective, spectra used, grid, losses, value).
- **Checked** (`tests/test_optimizer.py`, the first tests of the package): the cutoff falls as the noise
  rises; the error against the true signal at the chosen cutoff is within 25 % of the best over the grid
  (in practice within a few %); the discrepancy objective gives chi^2 ~ 1; invalid uses raise clear errors.
  On the NiO example (S04301) the chosen cutoffs are 0.063 (clean), 0.049 (3x noise) and 0.036 (10x noise),
  against 0.020 for each with the old objective; rms error against the truth at 3x noise 0.32 sigma (old
  objective: 2.9 sigma).

## [Unreleased] — Minimum-version requirements; PyTorch optional

### Changed: requirements are minimum versions instead of exact pins
- **The problem:** `requirements.txt` pinned exact versions (`numpy==2.2.5`, `scipy==1.16.1`, ...). Installing
  XASDenoise into an existing environment, or as a dependency of another package (ProQexafs), downgraded
  numpy, scipy, h5py and others, and could conflict with anything needing newer versions.
- **The change:** every pin became a lower bound at the previously pinned version (`numpy>=2.2.5`, ...),
  so the versions that were tested remain the minimum and newer versions are allowed.
- **Checked:** the same set of operations (nine regular denoisers through the pipeline, baseline
  removal incl. pybaselines, k-space warping, parameter optimisation, `xas_grid` / `soft_kspace_grid`,
  all regridding methods with noise propagation) gives identical results, within 1e-13, with the
  previously pinned versions and with the newest available (numpy 2.5.5, scipy 1.18.1, pandas 3.1.2,
  scikit-learn 1.9.1, scikit-image 0.26.0, statsmodels 0.15.0, numba 0.68.1, PyWavelets 1.10.0,
  plotly 7.2.0). The example notebooks that do not need PyTorch run with the newest versions.

### Changed: PyTorch and GPyTorch are an optional extra (`ml`)
- They are only needed by the Gaussian-process and autoencoder denoisers, which already import them
  conditionally and raise a clear error when they are missing. They are now in `requirements-ml.txt` and
  installed with `pip install ".[ml]"` (or, as before, `XASDENOISE_WITH_ML=1 pip install .`).
- **Different from before:** a plain `pip install .` no longer installs PyTorch (it used to by default).
  Everything except those two denoisers works without it.

## [Unreleased] — Grids that start and end at their limits (needed by ProQexafs v2)

### New: `fit_limits` option for `xas_grid`, `soft_kspace_grid` and `grid_from_step_function`
- **The problem:** the grids are anchored on E0 (a point lies exactly on E0) and stop at the last whole step inside `e_min`/`e_max`. Asking for 8140-9100 eV around a Ni K edge (E0 = 8344.3 eV, 2 eV pre-edge steps) gave a grid from 8141.8 to 9097.7 eV.
- **The option:** with `fit_limits=True` the grid starts exactly at `e_min` and ends exactly at `e_max`, with a whole number of steps between them. Every step is the nominal step times the same factor (1 + eps), |eps| <= 0.5 / number of steps (0.06 % for the 820-point grid above: 2.0012 eV pre-edge steps). All steps stay uniform, with no short first or last step, and constant-k regions stay exactly uniform in k (k_step scaled by the same factor). E0 is then in general not a grid point.
- **Unchanged by default:** `fit_limits=False` gives the same grids as before.

## [Unreleased] — Changes needed by ProQexafs v2

### New: `RegularDenoiser(..., print_params=True)`
- The denoiser printed its method and parameters on creation in every case. With `print_params=False` it stays silent, for use inside other code such as ProQexafs batch processing. The default is unchanged (it still prints).

### Fixed: `'bin'` regridding was biased when data points fall exactly on cell edges
- **The problem:** cells were half-open, so a point on the boundary between two cells always went to the upper cell. When the original points coincide with the cell edges (e.g. 0.1 eV data on a 1 eV grid), every cell took the point on its lower edge but not the one on its upper edge. The cell's points were then centred half an original step low, so sloped data was biased by 0.5 × step × slope. On a line of slope 0.01 per eV regridded from 0.1 eV to 1 eV steps, the error was 5e-4 at every point.
- **The fix:** a point on a cell boundary (within rounding) is shared between the two cells, with half weight in each. A straight line is now reproduced exactly (error 4e-16).
- **Unchanged otherwise:** data with no points exactly on the cell edges gives the same plain cell mean as before.

### Added: `.gitignore`
- Ignores Python caches, build output and `*.egg-info/`. An editable install (`pip install -e .`) creates `XASDenoise.egg-info/` next to `setup.py`, and it must stay there for the install to work.

### Fixed: `Spectrum` metadata defaults are applied whenever a key is missing
- The defaults (`edge_step_func`, pre/post-edge regions and fit functions, `compound`, `element`, `edge_type`) were applied only when no metadata was given. Passing any metadata, for example only the element and edge, silently dropped them, and the baseline options that use them could then fail. Defaults now fill in any missing keys; given values are kept. Calls without metadata behave as before.

## [Unreleased] — Default softening energy 10 eV; tutorial notebooks

### Changed: default `kspace_softening_energy` is now 10 eV (was 30 eV)
- **What changed:** with the softened k-space warp, the default softening energy is now 10 eV. This gives the region within about ±10 eV of the edge more warped-axis length, so narrow XANES features such as pre-edge peaks are smoothed less by default.
- **The rising-edge artefact stays suppressed.** Synthetic test from example 6 (σ = 0.02, Butterworth cutoff 0.05):

  | Warp | Largest jump at the edge | Edge RMSE | EXAFS RMSE |
  |---|---|---|---|
  | Unsoftened | 0.032 | 0.0084 | 0.0031 |
  | Es = 10 (new default) | 0.0041 | 0.0074 | 0.0032 |
  | Es = 30 (old default) | 0.0016 | 0.0054 | 0.0031 |

- **Pre-edge peaks are preserved better without windows.** For the V2O5 peak at cutoff 0.02, the bias without a window falls from −0.102 to −0.036. In the operando example it falls from −0.092 to −0.021 at the start of the series. Feature windows still remove the rest, now with smaller boosts (about ×1.5–2 instead of ×3–4).
- **Trade-off:** slightly more noise remains across the edge region. Use `kspace_softening_energy=20`–`30` for noisy data where the edge needs stronger smoothing. `0` still gives the old unsoftened warp.
- **Older figures:** the numbers in the sections below were measured with the previous default of 30 eV.

### New: tutorial notebooks (examples 6–10)
- **example6:** softened k-space warping and the edge-step baseline option.
- **example7:** designing energy grids.
- **example8:** regridding methods.
- **example9:** feature windows and their calibration.
- **example10:** finding, optimising and freezing feature windows for operando data.

All five run offline, apart from examples 9 and 10, which download the XASLIB vanadium spectra used in example 5.

## [Unreleased] — Feature windows for the denoising warp, vanadium example

### New option: `PipelineConfig(warping_feature_windows=[(start, end, boost[, width]), ...])`

The k-space warp (Es = 30 eV) treats the whole region within about ±30 eV of the edge alike. Narrow features there, such as sharp pre-edge peaks, are therefore smoothed as much as the rising edge. A feature window adds extra warp stretch, meaning less smoothing, only where it is needed:

- **Windows** are given in eV relative to the edge.
- **Inside a window**, the local stretch of the warp is multiplied by `boost`. Window edges are blended over `width` (default 2 eV), so the warp stays smooth.
- **Outside the windows**, the warp is unchanged.
- **It works on top of any warping method** and needs the edge energy. With no windows set, results are identical to before.

**Synthetic test** (1.4 eV-wide pre-edge peak, noise σ = 0.02). RMS errors are against the true spectrum, ×10⁻³.

| Warp | Peak height kept | Pre-edge | Edge | EXAFS |
|---|---|---|---|---|
| Es = 30 | 88% | 6.1 | 5.8 | 2.9 |
| Es = 10 (global alternative) | 98% | 6.4 | 7.6 | 2.9 |
| Es = 30 + window (−13, −3, ×2) | 99% | 7.4 | 6.1 | 2.9 |

**Measured V2O5 reference with QEXAFS-like noise:**
- With gentle denoising (Butterworth cutoff 0.05), the peak survives either way.
- With stronger denoising, which improves the edge and EXAFS, the peak height falls to 86% (cutoff 0.02) without a window, against 97% with a ×2 window. The peak error drops from 0.046 to 0.011.

So the window lets you denoise strongly without biasing pre-edge intensities.

### New: `calibrate_feature_window(energy, edge, window, fwhm, make_denoiser, config=None, baseline=None, target=0.995)`
- **What it does:** finds the smallest window boost that keeps at least `target` of the height of a peak with the given FWHM. It adds a synthetic peak on top of `baseline` (for example a time-averaged or reference spectrum) and runs the actual configuration and denoiser without noise, so the answer holds for that energy axis, warp, denoiser and settings.
- **Why it's needed:** the required boost depends on all of these. For the 1.5 eV V2O5 pre-edge peak on a 0.05 eV axis, it gave ×2 at cutoff 0.03, ×2.5 at 0.02 and ×4 at 0.015. In each case the real peak height was then preserved at 100.1–100.5% with no noise.
- **Peak-maximum consistency** (V2O5 with QEXAFS-like noise, cutoff 0.02, 50 noise realisations; local quadratic fit at the maximum; reference 0.7353):

  | Estimate | Peak maximum |
  |---|---|
  | Raw data | 0.7367 ± 0.0122 |
  | Denoised, no window | 0.6328 ± 0.0053 (−14%) |
  | Denoised, calibrated ×4 window | 0.7325 ± 0.0093 (within noise of the reference, with less scatter than the raw data) |

- **Recalibrate** whenever the denoiser, its settings, the energy axis or the feature width change.

### New: finding feature windows when the regions are not known in advance
- **`residual_bias_map(energy, spectra, edge, make_denoiser, config, n_blocks=3)`**
  - Averages the residuals (raw − denoised) over blocks of scans. The noise averages away and the systematic denoising bias remains.
  - Returns a z-score per energy point. It needs no reference spectrum and works for evolving operando data, because each residual is taken against its own scan.
  - A single low-noise reference spectrum can be used instead; the bias is then denoised − reference.
- **`find_feature_windows(...)`:** turns the regions of significant bias (|z| > 4, or above `bias_tolerance` for a reference) into candidate windows.
- **`optimise_feature_windows(...)`:** finds the regions, raises each window's boost until its bias is no longer significant, and re-checks the whole searched region. It returns the windows, ready for `PipelineConfig(warping_feature_windows=...)`.
- **`PipelineConfig.save_json(path, **extra)` / `PipelineConfig.load_json(path)`:** freeze the settings (windows, warping and the rest of the configuration, plus any extra information such as denoiser parameters) and reload them unchanged.
- **Test:** a simulated operando V2O5 → VO2 → V2O3 series (120 scans, built from measured references with noise).
  - Optimised on three raw blocks of 30 scans, it found the pre-edge window (+1.5 to +10.2 eV, ×3) and a white-line window (+18.4 to +20.8 eV, ×1.5).
  - With the frozen settings applied to all scans, the pre-edge maximum error went from −0.042 (−0.092 at the start, −0.006 at the end, so a distorted trend) to +0.001. The scatter was 0.008, against 0.015 for the raw data.
  - The full-dataset bias map fell from a maximum |z| of 44 to 3.8.
- **Guidelines:** see `examples/example10_optimising_feature_windows_operando.ipynb`.

### New example: `examples/example5_regridding_vanadium_oxides.ipynb`
The example uses measured V K-edge spectra of V foil, VO, V2O3, VO2 and V2O5 from the IXAS XASLIB, downloaded at runtime and not stored in the repository. It shows how to:
- choose a step with `suggest_xanes_step`, then design, save and reload a plateau grid;
- regrid all oxides onto that grid and compare edge position and pre-edge peak against oxidation state;
- denoise with and without a feature window, including a scan of denoising strength;
- process a simulated QEXAFS V2O5 → VO2 reduction series on the common grid, tracking the edge shift and recovering the V⁵⁺ fraction by linear combination fitting (RMS error 0.018).

## [Unreleased] — Regridding onto user-defined energy grids

New subpackage `xasdenoise.regridding`. It builds energy grids that make sense for XAS analysis and resamples spectra onto them, so that every file in a dataset ends up with exactly the same sampling.

### Energy grids
- **`xas_grid(e0, e_min, pre_edge_end, pre_edge_step, xanes_end, xanes_step, k_step, k_max | e_max, transition_width)`**
  - Coarse constant-energy steps in the pre-edge (default 5 eV up to −30 eV).
  - Fine constant-energy steps through the XANES (default **0.1 eV** up to +50 eV).
  - Constant k steps in the EXAFS (default 0.05 Å⁻¹).
  - Step sizes change smoothly over `transition_width` (default 10 eV) instead of jumping. `transition_width=0` gives sharp boundaries, the same as the ProQEXAFS `xnew` grid.
  - Outside the transitions, each region is exactly constant in energy or exactly constant in k (k-step error about 1e-10).
- **`suggest_xanes_step(element, edge, purpose='shifts', shift_tolerance=0.5e-3, mono_resolution=1.4e-4, core_width=None)`**
  - **Broadening:** the edge's core-hole lifetime width (from xraydb) combined with the monochromator resolution. `core_width` overrides the lifetime width, for example about 1 eV for HERFD.
  - **The broadening depends on the element and shell, not the edge energy.** Ce L3 (5.7 keV) and Pt L3 (11.6 keV) are 3.6 and 5.6 eV broad, against 1.6 eV for Fe K.
  - **`purpose='features'`:** step = broadening/10, about 10 points across the narrowest feature.
  - **`purpose='shifts'` (default):** also caps the step so that point estimators of the edge position (half-step energy, energy at fixed μ) lock onto the grid by no more than `shift_tolerance`.
    - The worst-case locking error is about 0.07·step²/broadening, fitted to simulated edges of 1.6 and 5.5 eV broadening.
    - Suggested steps at 0.5 meV: Ti K 0.09, Fe K 0.11, Cu K 0.12, Ce L3 0.16, Pt L3 0.20 eV.
    - At 0.1 meV: Fe K 0.05, Pt L3 0.09 eV.
  - **Shift-tracking simulation:** raw data at 0.03 eV, 300 spectra, shifts of 0–0.3 eV.
    - Fitting a reference to data regridded with the default `local_rbf` gives the same shift precision as the raw data at every step from 0.05 to 0.5 eV, with grid-locking below 0.15 meV.
    - Regridding with plain `linear` interpolation was 1.6–2.7 times less precise, because it discards the oversampled information.
    - Derivative-maximum estimators are dominated by noise on fine grids.
- **`soft_kspace_grid(e0, e_min, k_max | e_max, k_step, edge_step=0.1 | softening_energy, min_step=None, plateau=(-20, 40), transition_width=10)`**
  - **Without `min_step`:** uniform in the softened, reflected k coordinate used for k-space warping. Steps are finest at the edge and grow smoothly on both sides into constant-k steps.
  - **Limitation without `min_step`:** the edge step and the k step are linked through Es (edge_step = k_step·√(2Es/ETOK)). With a 0.11 eV edge step and 0.05 Å⁻¹ k step, the step is already 0.41 eV at ±5 eV and 0.86 eV at ±20 eV.
  - **With `min_step` (XANES plateau mode):**
    - A constant `min_step` across `plateau`.
    - Outside the plateau, k-space steps on both sides: mirrored, growing steps in the pre-edge, and exactly constant-k in the EXAFS.
    - Smooth step changes over `transition_width`.
  - **Fe K shift-tracking test** (0.11 eV minimum step, k up to 14):

    | Grid | Points | Step at −150 / −20 / ±5 / +20 / +100 eV | Half-step locking, edge at E0 / 3 eV away |
    |---|---|---|---|
    | `xas_grid` | 940 | 5.0 / 0.11 / 0.11 / 0.11 / 1.95 | 0.67 / 0.60 meV |
    | `soft_kspace_grid` | 424 | 2.4 / 0.86 / 0.41 / 0.86 / 1.95 | 0.70 / **3.77** meV |
    | `soft_kspace_grid(min_step=0.11)` | 839 | 2.4 / 0.31 / 0.11 / 0.11 / 1.95 | 0.67 / 0.61 meV |
- **`grid_from_step_function(step_function, e_min, e_max, e0)`**: builds a grid from any step-size function.
- **Behaviour common to all grids:**
  - A point always lies exactly on E0.
  - The same parameters always produce exactly the same grid.
  - `grid_info` summarises the steps in each region.
  - `save_grid` / `load_grid` store a grid in a text file together with its parameters.

### Resampling
- **`Regridder(energy, new_energy, method=..., mask=...)`**
  - Builds the resampling once as a sparse weight matrix.
  - The same matrix is then applied to every time column and every file that shares the original energy axis.
  - It also propagates point-wise noise exactly (`propagate_noise`) and reports how many original points contribute to each new one (`n_effective`).
  - Masked points, such as glitches, are excluded.
  - Target points outside the data range are returned as NaN rather than extrapolated.
- **`'local_rbf'` (default): localised radial basis functions in overlapping windows, after the ProQEXAFS method.**
  - **Cubic kernel (the default).** The exact fit is a natural cubic spline. With smoothing, it becomes a smoothing spline that minimises `Σ(y−f)² + ρ·h⁴·∫f''²`. This acts as a low-pass filter with gain `1/(1+(ωh)⁴)`; the linear kernel gives `1/(1+(ωh)²)`. Both responses were checked against measurements to within about 1%.
  - **`rbf_smoothing_length` sets h in eV.** `'auto'` (the default) uses the local target step, so the oversampled data are averaged down to the target sampling. `None` gives exact interpolation.
  - **ProQEXAFS behaviour:** `rbf_kernel='linear', rbf_smoothing_length=None` reproduces ProQEXAFS (`Rbf(function='linear', smooth=0)`) to within 1e-12. That is identical to straight-line interpolation, so it does not average noise.
  - **`rbf_smoothing`:** the raw regularisation, now applied in physical units so every window is smoothed equally.
- **Other methods:**
  - `'local_poly'`: local weighted linear or quadratic regression over the target cell.
  - `'bin'`: average of the points in each target cell.
  - `'linear'`, `'pchip'` and `'cubic'`.
- **Spectrum helpers:**
  - `regrid_spectrum(spectrum, grid, noise=...)` regrids the spectrum together with I0, I1 and background, and carries the masks over.
  - `regrid_spectra(list, grid)` regrids many files, reusing one operator per distinct energy axis.

```python
from xasdenoise.regridding import xas_grid, suggest_xanes_step, save_grid, load_grid, regrid_spectra

step = suggest_xanes_step('Fe', 'K')                                   # 0.16 eV for Si(111)
grid = xas_grid(e0=7112.0, e_min=-150, xanes_step=step, k_max=14)      # define once for the dataset
save_grid('Fe_K_grid.txt', grid, e0=7112.0, generator='xas_grid', xanes_step=step, k_max=14)
grid, _ = load_grid('Fe_K_grid.txt')                                   # reuse in later sessions
regridded = regrid_spectra(spectra, grid)                              # identical sampling for every file
```

**Benchmark:** synthetic spectrum recorded at 0.03 eV steps with noise σ = 0.02, regridded onto the default `xas_grid` (1008 points). Figures are the RMS error against the true spectrum.

| Method | Pre-edge | Edge/XANES | EXAFS |
|---|---|---|---|
| `linear` / ProQEXAFS-equivalent RBF | 0.0134 | 0.0178 | 0.0159 |
| `local_poly` | 0.0017 | 0.0097 | 0.0018 |
| `local_rbf`, cubic, `'auto'` (default) | **0.0010** | **0.0063** | **0.0012** |

With no noise, every method's error is below 0.0003, including on a 0.8 eV-wide pre-edge peak. The propagated noise matches repeated simulated runs to within 1%. Building the operator for 32,400 raw points takes about 0.4 s, and applying it to 579 spectra is near-instant.

## [Unreleased] — Softened k-space warping

### Fixed: step artefact at the rising edge with k-space warping

The k-space warp `k = sign(E−E0)·√(0.2625·|E−E0|)` has an infinite slope at the edge, which causes two problems:

1. Points near E0 end up far apart on the warped axis, so most of the uniform grid there is empty. On a 0.08 eV grid, 93% of bins are empty within |k| < 0.5. Those bins are filled by drawing straight lines between single noisy points, which turns the noise into slow, low-frequency wiggles that the denoiser cannot remove.
2. When the result is mapped back to energy, any leftover error becomes a near-vertical feature at E0.

Together these produce a step-like discontinuity on the rising edge, and it grows with the noise level.

### New option: `kspace_softening_energy` (default **30 eV** at the time; now 10 eV, see above)

`'kspace'` warping now uses a smooth version of the transform:

```
k = sign(ΔE) · √( 0.2625 · ( √(ΔE² + Es²) − Es ) )
```

- **Near the edge (|ΔE| ≪ Es):** k is proportional to ΔE, so the warp is linear and its slope stays finite.
- **Far from the edge (|ΔE| ≫ Es):** it matches standard k-space, so EXAFS oscillations still have a near-constant frequency.
- **Settings:**
  - `PipelineConfig(kspace_softening_energy=30.0)` is the default.
  - `0` restores the previous unsoftened warp exactly.
- **Other warping methods:**
  - **`'kspace_exafs'`:** with Es > 0, the pre-edge is now linear in energy. Its slope continues smoothly from the softened warp at E0; before, evenly spaced pre-edge points left a kink at the edge.
  - **`'kspace_exafs_smoothness_xanes'`:** uses the softened warp above the edge.
- **New warning:** the interpolator now warns (`RuntimeWarning`) when the warped data are much sparser than the uniform grid, meaning more than 8 consecutive empty bins. This catches the condition behind this artefact for any warping method.

**Effect** (synthetic spectrum, Butterworth denoiser, noise σ = 0.02). "Edge" is |E−E0| < 10 eV; "beyond the edge" is |E−E0| > 30 eV.

| Warping | Largest point-to-point jump at the edge | RMS error at the edge | RMS error beyond the edge |
|---|---|---|---|
| none | 0.0010 | 0.0042 | 0.0041 |
| `kspace`, Es = 0 (old) | 0.0481 | 0.0089 | 0.0031 |
| `kspace`, Es = 30 (new) | 0.0020 | 0.0053 | 0.0030 |
| `kspace`, Es = 30, `warping_interpolation_method='optimize'` | 0.0010 | 0.0042 | 0.0025 |

Results with k-space warping change: the most near the edge, very little in the EXAFS region.

## [Unreleased] — 2026-12-02

This release does two things:

1. Lets the package run on the latest matplotlib.
2. Fixes about 70 bugs found in a full code review.

Most of the fixes deal with crashes, or with wrong results that gave no warning. A few results change on purpose; they are listed under **Changes in results** so you can check your own analyses.

---

### Dependencies

- **matplotlib**: `matplotlib==3.10.5` is now `matplotlib>=3.9`.
  - No code changes were needed. The example notebooks run on matplotlib 3.11.2 with deprecation warnings treated as errors.
  - 3.9 is the lowest supported version, because older releases have no NumPy 2 wheels.
- **ipywidgets** and **ipython** are now listed in `requirements.txt`. The database GUI (`XASDatabase.launch_gui()`) needs both, but they were missing, so a clean install failed when you opened the GUI.

---

### New options

- **Edge-step fit: say whether your data is normalised.**
  - The step fit used for baseline removal, background estimation and edge centring normally assumes normalised data: the step goes from 0 to 1. On raw data, that assumption placed the edge at the first energy point.
  - You can now tell it whether the data is normalised:
    - `baseline_estimation.fit_edge_step(..., normalized=True)`. If `True` (the default), the step is fixed to 0 → 1. If `False`, the step height and offset are fitted too.
    - Pipeline: `PipelineConfig(baseline_data_normalized=True)`.
    - Spectrum and database helpers: `estimate_background(data, normalized=...)`, `center_edge(data, normalized=...)`, `processing_utils.center_edges(spectra, normalized=...)`, `XASDatabase.process_xas_spectra(..., data_normalized=...)`.
  - `None` means "use the spectrum's `metadata['normalized']` flag". `normalize_spectrum` now sets this flag to `True` and `undo_spectrum_normalization` sets it to `False`. If the flag is missing, the data is assumed to be normalised.
  - ⚠️ In `process_xas_spectra`, edge centring runs *before* normalisation. When you load **raw** spectra and use `center_edges=True`, pass `data_normalized=False`.
- **`processing_utils.get_spectra(..., default=None)`**: a new value to compare against when a spectrum lacks the metadata key. The GUI's "Unknown" monochromator option uses it.

---

### Changes in results

These changes are intended, but they can change numbers compared with the previous version.

| Area | What changed | Typical size |
|---|---|---|
| Pipeline with `input_warping_method='kspace'` (or any warping) | Two fixes: the last bin of the uniform grid is no longer dropped, and the noise is scaled correctly when several points are averaged into one bin. Before, the denoiser was told the noise was about √n times too large, which caused over-smoothing. | ~1% of the signal |
| `normalize_spectrum(..., reference=ref, fit_individual=False)` | The reference is now used. Before, it was silently ignored and the data's own average was fitted. | Any amount, when a reference is passed |
| Regular denoiser, total-variation parameter search | The search grid now spans the bounds you set. Before, it ran from about 1e‑7 and, for `total_variation_2d`, could go past the upper bound or round to 0. | Different optimal parameter |
| Regular denoiser, `lowess` parameter search | Each candidate is now scored against the original data. Before, it was scored against its own output, so the data-fit term was always 0. Expect smaller `frac` values to be chosen. | Different optimal `frac` |
| Autoencoder, "best" checkpoint (`*_best.pth`) | The best model is now really kept (before, it was always the final model). It is chosen by validation loss when a validation set exists. | Different saved model |
| Glitch detection with asymmetric Gaussian/Lorentzian models | The glitch width now uses the correct fit parameters. | Different mask widths |
| `Spectrum.max_derivative` / automatic `metadata['edge']` | Off by one point before; at index 0 it wrapped round to the last energy. | 1 energy step |

The plain pipeline on normalised data, with no warping, gives the same results as before (differences of about 1e‑7).

---

### Fixed

#### Crashes

- `training_utils` could not be imported: it imported `TemporalAutoencoderDenoiser`, which is not part of the repository. That import is now optional, and `train_temporal_autoencoder_model` raises a clear error if the class is missing.
- `train_autoencoder_model()` / `train_temporal_autoencoder_model()` crashed with their default arguments. They also passed settings (`dilation`, `layers`, `input_channels`) that `AutoencoderDenoiser` does not accept. Unsupported settings are now dropped with a warning, and `layers` is passed on as `channels`.
- `find_glitches(split_data=True)` always crashed: there was a typo (`crop_arr  [...]`).
- `find_glitches(plot=True)` crashed as soon as it found a glitch.
- `resample_spectra_onto_a_new_energy_grid(...)` always raised `TypeError`.
- `XASDatabase.get_metadata_as_dataframe(fields)` crashed whenever a list of fields was passed.
- `create_glitch_metadata_from_masks()` crashed, or reused the previous spectrum's glitches, when a spectrum had no glitch mask.
- `kspace` downsampling stopped with `AssertionError: Smoothness must be 1D`.
- `PipelineConfig(input_warping_method='log')` was accepted, then failed later. `'kspace_exafs'` was the reverse: implemented but rejected by the config. The config now accepts exactly the methods that are implemented.
- The regular denoiser crashed when downsampling and parameter optimisation were combined with a reference spectrum.
- GPU selection with `gpu_index=None` (or a negative index) crashed both the GP and autoencoder denoisers.
- The GP denoiser crashed when its sliding windows did not cover the last data points.
- Database GUI: clicking **Normalize** before touching any slider crashed.
- Database GUI: choosing a monochromator crashed when some spectra had no `monochromator` metadata.
- `save_to_h5("db.h5")` (a filename with no folder) crashed.
- `split_by_compounds` crashed when the forced test compounds left no room for a random test split.
- Plotting:
  - `plot_spectrum(time_index=<int>)` crashed.
  - `plot_spectrum_time_instances` crashed when time binning was used.
  - `plot_spectrum_edge()` with default arguments drew an empty plot.
- Baseline estimation crashed (`UnboundLocalError`) when the spectrum contained a NaN.
- Undoing a normalisation that used the `'CS'` (cubic spline) fit crashed.
- Glitch detection crashed on flat fit windows, when fewer than two peaks were found, or when `process=False`.

#### Wrong results that gave no warning

- **Database**
  - `delete_spectrum` deleted the wrong spectra, or crashed.
  - `load_from_h5` lost the saved metadata, including the `processed`/`resampled` flags. Appending to a reloaded database then ran every processing step a second time: data was cropped, normalised and resampled twice.
  - `resample_xas_spectra()` with default arguments did nothing but marked every spectrum as resampled. The default method is now `'interpolate'`, and an unknown method raises an error.
  - Edits made in the GUI (glitches, normalisation settings) never reached the database metadata, so CSV and h5 exports were out of date. They are now synced.
  - Infinite pre-/post-edge limits were written back into the metadata as absolute energies when you opened the GUI.
  - In the glitch editor, clicks could change the committed masks without **Update** being pressed.
  - `time_pts_keep` larger than the number of time points kept the wrong columns. It also cropped only the spectrum, leaving I0, I1 and background at the old size.
  - `'False'` strings loaded from CSV were read as `True`.
  - `XASMetadata.copy()` lost fields that were set to `None`.
- **Spectrum operations**
  - Binning destroyed boolean masks: for example, an all-valid `data_mask` could become all-invalid.
  - `bin_spectrum(resolution=...)` was rejected.
  - Binning onto a grid dropped the last bin.
  - Removing energy points did not trim extra arrays such as `original_spectrum`, so they no longer lined up with the energy axis.
  - `remove_glitches` turned boolean masks into floats, and some modes changed the caller's array in place.
  - `remove_glitches(crop_edges=True)` ignored the mask you passed in.
  - `normalize_spectrum` overwrote the caller's input array.
- **Pipeline**
  - `denoise_energy_and_time=True` denoised the time axis using the energy axis as its coordinate.
  - `split_xanes_exafs=True` with input warping split the data at the wrong place, and the error was caught and hidden.
  - The `'optimize'` interpolation grid picked the *worst*-aligned grid instead of the best.
  - With warping, complex-valued data lost its imaginary part.
  - The `downsampling_pts` setting was ignored during smoothness estimation.
  - `'poly'` and `'smooth'` baselines were given 2D data they could not handle.
  - The temporary settings used during smoothness estimation were not restored afterwards, so they leaked into the main run.
- **Files**
  - CSV files saved by the package could not be read back correctly. Loading also silently dropped the first data row of headerless files.
  - `save_spectra_to_h5(..., element=...)` wiped every other spectrum in the file.
  - Two spectra with the same compound name overwrote each other in h5 files.
- **Denoisers**
  - `lowess` modified its input data.
  - GP refinement threw away the learned length scale.
  - The GP's local noise estimate used a window that looked only forwards.
  - The autoencoder's loss weights were not cropped together with padded regions.
  - The autoencoder now rejects complex input with a clear error. Before, it silently dropped the imaginary part.

#### Smaller fixes

- Several bare `except:` blocks that hid errors now catch specific errors and report them.
- A misspelled attribute (`noise_redict`) meant the predicted noise was never cleared between runs.
- Removed dead variables: `lengthscale_guess`, `best_width`/`best_edge_shift`, `vlines_labels`, among others.

---

### Known limitations

- Updating one element in an h5 file (`element=...`) leaves that element's old groups in place if they were not rewritten.
- The autoencoder does not support complex or multi-channel input yet. This depends on the upstream temporal-autoencoder work.
- The GP and autoencoder fixes were checked without torch or gpytorch installed. They passed compile checks and standalone numerical tests, but have not been run end to end.
