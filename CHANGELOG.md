# Changelog

All notable changes to this fork of XASDenoise are listed here.

## [Unreleased] — Softened k-space warping

### Fixed: step artefact at the rising edge with k-space warping

The k-space warp `k = sign(E−E0)·√(0.2625·|E−E0|)` has an infinite slope at the edge, which causes two problems:

1. Points near E0 end up far apart on the warped axis, so most of the uniform grid there is empty. On a 0.08 eV grid, 93% of bins are empty within |k| < 0.5. Those bins are filled by drawing straight lines between single noisy points, which turns the noise into slow, low-frequency wiggles that the denoiser cannot remove.
2. When the result is mapped back to energy, any leftover error becomes a near-vertical feature at E0.

Together these produce a step-like discontinuity on the rising edge, and it grows with the noise level.

### New option: `kspace_softening_energy` (default **30 eV**)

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
