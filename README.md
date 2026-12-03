# XASDenoise

**XASDenoise** is a Python package for denoising and preprocessing **X-ray Absorption Spectroscopy (XAS)** data.  
It implements a data preprocessing method called **stationarity warping**, which aims at mitigating signal non-stationarity.
The package also includes advanced denoising techniques based on **Gaussian Processes** and **convolutional autoencoders**. The package comes with ready-to-run Jupyter notebook examples and example XAS datasets.

---

## Features
- **Gaussian Process**-based denoising for probabilistic signal recovery
- **Convolutional autoencoder** training and denoising pipeline utilizing autoencoder architecture
- **Stationarity warping** to mitigate signal non-stationarity and improve performance of any denoising method
- Preprocessing utilities for XAS data
- Example datasets and Jupyter notebooks included

---

## Installation
```
pip install git+https://github.com/tomasaidukas/XASDenoise.git
```

or

```
git clone https://github.com/tomasaidukas/XASDenoise.git
cd XASDenoise
pip install -e .
```

The machine-learning denoisers (Gaussian process, autoencoder) need PyTorch and GPyTorch, which are
an optional extra:

```
pip install -e ".[ml]"
```

## Examples & Data

The repository includes:

* **`examples/`** — Jupyter notebooks:

  * `example0_spectrum_object_and_preprocessing.ipynb` — creating and processing spectrum objects
  * `example1_regular_denoiser.ipynb` — basic denoising
  * `example2_gaussian_process_denoiser.ipynb` — Gaussian Process denoising
  * `example3_autoencoder_denoiser.ipynb` — autoencoder denoising
  * `example4_time_resolved_data_denoising.ipynb` — time-resolved spectra denoising
  * `example5_regridding_vanadium_oxides.ipynb` — case study with measured V oxide spectra (XASLIB, downloaded at runtime): common grid, regridding, feature-preserving denoising, QEXAFS-like series
  * `example6_softened_kspace_warping.ipynb` — softened k-space warping (`kspace_softening_energy`) and the edge-step baseline for normalised/raw data
  * `example7_energy_grids.ipynb` — designing a common energy grid (`suggest_xanes_step`, `xas_grid`, `soft_kspace_grid`, custom grids, save/load)
  * `example8_regridding_methods.ipynb` — regridding spectra onto a grid (`Regridder`, methods, noise propagation, masks, time-resolved data, shift tracking)
  * `example9_feature_windows.ipynb` — preserving narrow features while denoising (`warping_feature_windows`, `calibrate_feature_window`), incl. tracking the pre-edge intensity of a V₂O₅ → VO₂ series (XASLIB data, downloaded at runtime)
  * `example10_optimising_feature_windows_operando.ipynb` — finding, optimising and freezing feature windows for an operando dataset when the feature regions are not known in advance (`optimise_feature_windows`, `residual_bias_map`, `PipelineConfig.save_json`)
* **`examples/data/`** — example XAS datasets

--- 

## Requirements

* Python >= 3.11
* See [`requirements.txt`](requirements.txt) for core dependencies (minimum versions; newer versions work)
* Optional, for the machine-learning denoisers: [`requirements-ml.txt`](requirements-ml.txt) (PyTorch, GPyTorch)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.