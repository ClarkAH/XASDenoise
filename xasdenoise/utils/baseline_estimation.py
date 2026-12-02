"""
Functions used to estimate the baseline of the spectrum. 

In most cases these functions should return a step-like function to obtain a zero mean signal.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from xasdenoise.utils import normalization
from scipy.optimize import curve_fit, least_squares


def estimate_polynomial_baseline(x, y, glitch_mask=None):
    """
    Estimate the smooth baseline of the spectrum using polynomial fitting.

    Args:
        x (np.ndarray): The energy array.
        y (np.ndarray): The spectrum array.
        glitch_mask (np.ndarray, optional): Boolean array indicating artifact data points. Defaults to None.

    Returns:
        np.ndarray: The smooth baseline of the spectrum.
    """
    from pybaselines import Baseline
    baseline_fitter = Baseline(x_data=x)
    baseline, params = baseline_fitter.poly(y, weights=glitch_mask, poly_order=3)
    return baseline


def estimate_smooth_baseline(x, y, glitch_mask=None, lam=1e3):
    """
    Estimate the smooth baseline of the spectrum using iterative asymmetric least squares.

    Args:
        x (np.ndarray): The energy array.
        y (np.ndarray): The spectrum array.
        glitch_mask (np.ndarray, optional): Boolean array indicating artifact data points. Defaults to None.
        lam (float, optional): Smoothing parameter. Defaults to 1e3.

    Returns:
        np.ndarray: The smooth baseline of the spectrum.
    """
    from pybaselines import Baseline
    baseline_fitter = Baseline(x_data=x)
    baseline, params = baseline_fitter.iasls(y, weights=glitch_mask, lam=lam, p=0.01)
    return baseline

def fit_edge_step_not_normalized(x, y, edge, pre_edge_idx, post_edge_idx, 
                           fitting_funcs=['V','V'], downsample=0, beta=10,
                           robust_metric='mad'):
    """
    Estimate the step background function of an XAS spectrum using pre-edge and post-edge fits.

    Args:
        x (np.ndarray): The energy array.
        y (np.ndarray): The spectrum array, 2D (energy, time).
        edge (float): The edge energy.
        pre_edge_idx (list): The indices of the pre-edge region.
        post_edge_idx (list): The indices of the post-edge region.
        fitting_funcs (list, optional): A list of fitting functions for the pre-edge and post-edge regions. Defaults to ['V','V'].
        downsample (int, optional): The downsampling factor for fitting. Defaults to 0.
        beta (float, optional): Controls the sharpness of the transition between pre-edge and post-edge regions. Defaults to 10.
        robust_metric (str, optional): Robust error metric. Options: 'mad', 'percentile', 'mse'. Defaults to 'mad'.

    Returns:
        np.ndarray: Estimated background for the spectrum.
    """
    def tanh_fun(x, beta):
        """Hyperbolic tangent transition function"""
        return 0.5 * (1 + np.tanh(beta * (2 * x - 1)))
    
    def robust_error_metric(residuals, metric='mad'):
        """
        Compute robust error metrics that are less sensitive to outliers.
        """
        if metric == 'mse':
            return np.nanmean(residuals**2)
       
        elif metric == 'mad':
            # Median Absolute Deviation - very robust to outliers
            return np.nanmedian(np.abs(residuals - np.nanmedian(residuals)))
        
        elif metric == 'percentile':
            # Use 75th percentile of squared errors to ignore worst outliers
            return np.nanpercentile(residuals**2, 75)
        
        else:
            raise ValueError(f"Unknown robust metric: {metric}")
    
    # reduce noise
    # y = gaussian_filter1d(y, 10)
    win_len_eV = 10
    win = np.argmin(np.cumsum(abs(np.diff(x))) <= win_len_eV)
    win = win // 2 * 2 + 1
    y = uniform_filter1d(y, win, axis=0)
    
    # Initialize normalization object
    normalise = normalization.NormFit()
    normalise.downsample = downsample
    normalise.e0 = edge
    
    # Fall back to default regions (relative to the edge) if no region indices are given
    if pre_edge_idx is None or len(pre_edge_idx) == 0:
        pre_edge_idx = np.where(x < edge - 30)[0]
        if len(pre_edge_idx) == 0:
            pre_edge_idx = np.arange(max(1, len(x) // 10))
    if post_edge_idx is None or len(post_edge_idx) == 0:
        post_edge_idx = np.where(x > edge + 30)[0]
        if len(post_edge_idx) == 0:
            post_edge_idx = np.arange(len(x) - max(1, len(x) // 10), len(x))
    
    # Use a rough guess for the pre/post edge fitting parameters
    pre_edge_fit_params = ([x[pre_edge_idx[0]] - edge, 
                            x[pre_edge_idx[-1]] - edge, 
                            fitting_funcs[0]])
    post_edge_fit_params = ([x[post_edge_idx[0]] - edge, 
                            x[post_edge_idx[-1]] - edge, 
                            fitting_funcs[-1]])
    
    # Fit pre-edge and post-edge baselines
    pre_edge_baseline = normalise._fit_edge(x, y, pre_edge_fit_params, 'pre-edge')[0]
    post_edge_baseline = normalise._fit_edge(x, y, post_edge_fit_params, 'post-edge')[0]

    # Determine blending region
    width = 50
    min_error = np.inf
    edge_shift = 0
    best_background = None
    
    for width_shift in range(-50,50):
        for edge_shift in range(-20,20):
            idx_pre = x < (edge + edge_shift) - (width + width_shift)
            idx_post = x > (edge + edge_shift) + (width + width_shift)
            idx_blend = (x >= (edge + edge_shift) - (width + width_shift)) & (x <= (edge + edge_shift) + (width + width_shift))

            # Assign pre-edge and post-edge values
            background = np.zeros_like(x)
            background[idx_pre] = pre_edge_baseline[idx_pre]
            background[idx_post] = post_edge_baseline[idx_post]

            # Blend using the selected transition function
            coefs = tanh_fun((x[idx_blend] - (edge + edge_shift) + (width + width_shift)) / (2 * (width + width_shift) + 1e-4), beta)
            blended_baseline = (1 - coefs) * pre_edge_baseline[idx_blend] + coefs * post_edge_baseline[idx_blend]
            background[idx_blend] = blended_baseline

            # Calculate robust error metric
            residuals = background - y
            
            error = robust_error_metric(residuals, robust_metric)
            
            if error < min_error:
                min_error = error
                best_background = background                

    if best_background is None:
        raise ValueError("fit_edge_step_not_normalized: could not fit the edge step background "
                         "(all residuals are NaN, check the input spectrum and pre/post-edge regions).")
    background = best_background
    return background

def fit_edge_step(x, y, edge_guess=None, step_function='tanh', 
                  robust_fit=False, max_iter=100, normalized=True):
    """
    Fit a smooth step-like baseline function directly to a normalized XAS spectrum.
    
    This is a simpler alternative to the complex pre/post-edge fitting approach.
    For normalized spectra the step goes from 0 to 1 (amplitude and offset fixed).
    For non-normalized spectra (normalized=False) the step amplitude and offset are fitted as well.
    
    Args:
        x (np.ndarray): Energy array
        y (np.ndarray): Spectrum array (normalized unless normalized=False)
        edge_guess (float, optional): Initial guess for edge position. If None, uses midpoint.
        step_function (str): Type of step function to use:
            - 'asymmetric_tanh': Asymmetric tanh transitions
            - 'tanh': Symmetric tanh transition
        robust_fit (bool): Use robust fitting to handle outliers
        max_iter (int): Maximum iterations for fitting
        normalized (bool): If True (default), the spectrum is assumed to be normalized and the
            step amplitude and offset are fixed to 1 and 0. If False, they are fitted.
        
    Returns:
        tuple: (baseline, fit_params) where baseline is the fitted step function
               and fit_params contains the fitted parameters
    """
    def tanh_step(x, x0, width, tmp, amplitude=1.0, offset=0.0):
        return offset + amplitude * 0.5 * (1 + np.tanh((x - x0) / width))
    
    def asymmetric_step(x, x0, width_left, width_right, amplitude=1.0, offset=0.0):
        """
        Asymmetric step function that allows different transition rates 
        on the left (pre-edge) and right (post-edge) sides of the edge.
        
        Args:
            x: Energy array
            x0: Edge position
            width_left: Transition width for pre-edge (left side)
            width_right: Transition width for post-edge (right side)
        
        Returns:
            Step function with asymmetric transitions
        """
        # Create smooth transitions on both sides
        left_mask = x <= x0
        right_mask = x > x0
        
        result = np.zeros_like(x)
        
        # Left side (pre-edge): transition from 0 to 0.5
        if np.any(left_mask):
            left_tanh = 0.5 * (1 + np.tanh((x[left_mask] - x0) / width_left))
            result[left_mask] = left_tanh
        
        # Right side (post-edge): transition from 0.5 to 1
        if np.any(right_mask):
            right_tanh = 0.5 + 0.5 * np.tanh((x[right_mask] - x0) / width_right)
            result[right_mask] = right_tanh
            
        return offset + amplitude * result
    
    def huber_loss(residuals, delta=1.0):
        """Huber loss function"""
        abs_res = np.abs(residuals)
        return np.where(abs_res <= delta, 
                        0.5 * residuals**2,
                        delta * (abs_res - 0.5 * delta))
            
    # Select step function based on user choice
    if step_function == 'asymmetric_tanh':
        step_func = asymmetric_step
    elif step_function == 'tanh':
        step_func = tanh_step
    else:
        raise ValueError(f"Unknown step function: {step_function}. Use 'asymmetric_tanh'")
    
    if normalized:
        # fixed 0 -> 1 step: only the edge position and widths are fitted
        fit_func = lambda x, x0, w1, w2: step_func(x, x0, w1, w2, 1.0, 0.0)
    else:
        fit_func = step_func

    def loss_function(params):
        """Loss function for robust fitting"""
        res = fit_func(x, *params) - y
        return huber_loss(res, delta=np.std(res))
    
    # Initial parameter guess
    if edge_guess is None:
        # Find approximate edge position from derivative
        dx = np.diff(x)
        dy = np.diff(y)
        edge_guess = x[np.argmax(dy/dx)]
    
    width_guess = (x.max() - x.min()) * 0.05  # 5% of energy range
    
    # Initial parameters: [edge_position, width_left, width_right]
    initial_params = [edge_guess, width_guess, width_guess]
    # Parameter bounds
    lower, upper = [x.min(), 0, 0], [x.max(), np.inf, np.inf]
    
    if not normalized:
        # Step amplitude and offset guesses from the ends of the spectrum
        n_end = max(1, len(y) // 10)
        offset_guess = np.nanmean(y[:n_end])
        amplitude_guess = np.nanmean(y[-n_end:]) - offset_guess
        initial_params += [amplitude_guess, offset_guess]
        lower += [-np.inf, -np.inf]
        upper += [np.inf, np.inf]
    
    bounds = (lower, upper)
    
    if robust_fit:        
        try:
            result = least_squares(loss_function, initial_params, 
                                 bounds=bounds, max_nfev=max_iter*len(initial_params))
            fit_params = result.x
            success = result.success
        except:
            success = False
    else:
        # Standard least squares fitting
        try:
            fit_params, _ = curve_fit(fit_func, x, y, p0=initial_params, 
                                    bounds=bounds, maxfev=max_iter)
            success = True
        except:
            success = False
    
    if not success:
        # Fallback to initial guess
        print("Warning: Fitting failed, using initial parameter guess")
        fit_params = initial_params
    
    # Generate baseline
    baseline = fit_func(x, *fit_params)
    return baseline