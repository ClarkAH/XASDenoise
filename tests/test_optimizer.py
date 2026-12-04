"""Parameter optimisation of RegularDenoiser: the noise-based objectives ('cross_validation',
'discrepancy', 'auto') and the original 'tv' objective (still the default)."""
import warnings

import numpy as np
import pytest

from xasdenoise.denoising_methods.regular_denoiser import RegularDenoiser

X = np.linspace(0.0, 100.0, 1500)
TRUTH = (0.5 * (1 + np.tanh((X - 30) / 1.5))                       # an edge
         + 0.15 * np.exp(-0.5 * ((X - 24) / 0.6) ** 2)               # a narrow pre-edge-like peak
         + 0.05 * np.sin(X / 4.0) * (X > 35))                        # slow oscillations


def noisy(sigma, n=8, seed=0):
    rng = np.random.default_rng(seed)
    return TRUTH[:, None] + sigma * rng.standard_normal((X.size, n))


def optimise(y, objective="cross_validation", noise=None, **settings):
    den = RegularDenoiser("butterworth", print_params=False)
    den.optimize_params_flag = True
    den.optimize_params_objective = objective
    for k, v in settings.items():
        setattr(den, f"optimize_params_{k}", v)
    den.initialize_denoiser(x=X, y=y, noise=noise)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_den, _, _ = den.denoise()
    return den, np.asarray(y_den)


def fixed(y, cutoff):
    den = RegularDenoiser("butterworth", print_params=False, cutoff=float(cutoff))
    den.initialize_denoiser(x=X, y=y)
    return np.asarray(den.denoise()[0])


def rms_error(y_den):
    return float(np.sqrt(np.mean((y_den - TRUTH[:, None]) ** 2)))


def test_default_objective_is_unchanged():
    den = RegularDenoiser("butterworth", print_params=False)
    assert den.optimize_params_objective == "tv" and den.optimize_params_report is None
    den, _ = optimise(noisy(0.02), objective="tv")
    assert den.optimize_params_report is None                       # the tv path keeps its old behaviour


def test_cross_validation_follows_the_noise():
    low, _ = optimise(noisy(0.01))
    high, _ = optimise(noisy(0.05))
    c_low, c_high = low.params["cutoff"], high.params["cutoff"]
    assert c_high < c_low                                           # noisier data: smoother
    assert low.optimize_params_report["objective"] == "cross_validation"


@pytest.mark.parametrize("sigma", [0.01, 0.05])
def test_cross_validation_is_close_to_the_best_possible(sigma):
    """The cutoff chosen without knowing the truth gives nearly the smallest error against the truth."""
    y = noisy(sigma)
    den, y_den = optimise(y)
    grid = den.optimize_params_report["params"]["cutoff"]["grid"]
    errors = [rms_error(fixed(y, c)) for c in grid]
    assert rms_error(y_den) <= 1.25 * min(errors)
    assert rms_error(y_den) < 0.5 * rms_error(y)                    # and much better than no denoising


def test_report_records_the_search():
    den, _ = optimise(noisy(0.02, n=40), max_spectra=10, grid_num=30)
    rep = den.optimize_params_report
    r = rep["params"]["cutoff"]
    assert len(r["grid"]) == len(r["loss"]) == 30
    ratios = np.diff(np.log(r["grid"]))
    assert np.allclose(ratios, ratios[0])                           # geometric grid
    assert r["grid"][0] == pytest.approx(den.params_bounds["cutoff"][0])
    assert r["value"] == den.params["cutoff"] and not r["at_bound"]
    assert len(rep["spectra_used"]) <= 20 and max(rep["spectra_used"]) <= 39


def test_discrepancy_matches_the_noise():
    sigma = 0.02
    y = noisy(sigma, n=1)
    den, y_den = optimise(y, objective="discrepancy", noise=np.full_like(y, sigma))
    chi2 = np.mean(((y - y_den.reshape(y.shape)) / sigma) ** 2)
    assert abs(chi2 - 1.0) < 0.15
    assert den.optimize_params_report["objective"] == "discrepancy"


def test_auto_objective():
    den, _ = optimise(noisy(0.02, n=3), objective="auto")
    assert den.optimize_params_report["objective"] == "cross_validation"
    one = noisy(0.02, n=1)
    den, _ = optimise(one, objective="auto", noise=np.full_like(one, 0.02))
    assert den.optimize_params_report["objective"] == "discrepancy"
    den, _ = optimise(one, objective="auto")                        # nothing to judge the noise by: tv
    assert den.optimize_params_report is None


@pytest.mark.parametrize("objective, y, noise, message", [
    ("cross_validation", noisy(0.02, n=1), None, "two or more spectra"),
    ("discrepancy", noisy(0.02, n=1), None, "needs the noise"),
    ("smoothest", noisy(0.02), None, "must be one of"),
])
def test_invalid_objectives(objective, y, noise, message):
    with pytest.raises(ValueError, match=message):
        optimise(y, objective=objective, noise=noise)


def test_noise_based_objectives_refuse_2d_methods():
    den = RegularDenoiser("gaussian_filter_2d", print_params=False)
    den.optimize_params_flag = True
    den.optimize_params_objective = "cross_validation"
    den.initialize_denoiser(x=X, y=noisy(0.02))
    with pytest.raises(ValueError, match="1D methods"):
        den.denoise()


def test_optimum_at_the_edge_of_the_range_is_reported():
    den = RegularDenoiser("butterworth", print_params=False)
    den.params_bounds = {"cutoff": [0.3, 0.5]}                      # far too weak for this noise
    den.optimize_params_flag = True
    den.optimize_params_objective = "cross_validation"
    den.initialize_denoiser(x=X, y=noisy(0.05))
    with pytest.warns(UserWarning, match="lies at the bound"):
        den.denoise()
    assert den.optimize_params_report["params"]["cutoff"]["at_bound"]
