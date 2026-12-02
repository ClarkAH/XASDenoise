"""
Functions used to process the Spectrum object.
"""

import numpy as np
from xasdenoise.utils import artefacts
from xasdenoise.utils import baseline_estimation
from xasdenoise.utils import normalization
from xasdenoise.utils import baseline_estimation
from matplotlib import pyplot as plt


def time_average_spectrum(data, size=None):
    """
    Compute the time-averaged spectrum and update the spectrum data.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        size (int, optional): The size of the time-averaged spectrum. If None, the full spectrum is used for averaging.
    
    Returns:
        None
    """
    if size is None:
        data.average_time_instances()
    elif size is not None:
        data.bin_time_instances(size)
    else:
        raise ValueError("Invalid size parameter. Must be None or an integer.")        

def compute_mu(data):
    """
    Compute the absorption spectrum for the provided Spectrum object.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.

    Returns:
        None
    """
    data.compute_mu()

def remove_bad_time_instances(data, outlier_factor=3.0):
    """
    Identify and remove time instances with bad data using robust outlier detection.
    
    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        outlier_factor (float): Factor for outlier threshold. Higher = less sensitive. Default: 3.0.

    Returns:
        None
    """
    spectrum = data.spectrum
    if spectrum.shape[1] <= 1:
        print('remove_bad_time_instances() requires a time series spectrum with more than 1 time instance. Skipping.')
        return

    n_times = spectrum.shape[1]
    time_avg = np.mean(spectrum, axis=1, keepdims=True)
    residuals = spectrum - time_avg
    
    # Use sum of absolute values instead of squared (more robust to outliers)
    deviation_scores = np.sum(np.abs(residuals), axis=0)
    
    # Use IQR-based threshold instead of simple median multiplier
    q75, q25 = np.percentile(deviation_scores, [75, 25])
    iqr = q75 - q25
    
    if iqr > 0:
        threshold = q75 + outlier_factor * iqr  # Tukey's method
        bad_mask = deviation_scores > threshold
    else:
        print("No variation in time instances detected.")
        return
    
    bad_indices = np.where(bad_mask)[0]
    
    # Safety check: don't remove more than 50% of data
    if len(bad_indices) > n_times // 2:
        print(f"Warning: Would remove {len(bad_indices)} out of {n_times} instances. Limiting to worst {n_times//2}.")
        # Keep only the worst outliers
        worst_scores = deviation_scores[bad_indices]
        worst_order = np.argsort(worst_scores)[::-1]
        bad_indices = bad_indices[worst_order[:n_times//2]]
    
    if len(bad_indices) > 0:
        print(f"Removing {len(bad_indices)} bad time instances: {bad_indices} out of {n_times} for {data.metadata.get('compound', 'unknown')}")
        data.delete_time_indices(bad_indices)
    else:
        print("No bad time instances detected.")

def remove_nans(data):
    """
    Remove NaN values from the spectrum data.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.

    Returns:
        None
    """
    indices = np.isnan(np.sum(data.spectrum, axis=1))
    if np.sum(indices) > 0:
        data.delete_energy_indices(indices)

def remove_indices(data, indices):
    """
    Remove specific indices from the spectrum data.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        indices (np.ndarray): Indices to remove from the spectrum data.

    Returns:
        None
    """
    data.delete_energy_indices(indices)

def show_nans(data):
    """
    Check if NaNs are present in the spectrum data.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.

    Returns:
        bool: True if NaNs are present, False otherwise.
    """
    return np.isnan(np.sum(data.spectrum))

def center_edge(data, normalized=None):
    """
    Center the edge of the spectrum on the middle of the absorption edge.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        normalized (bool, optional): Whether the spectrum is normalized (see estimate_background).

    Returns:
        None
    """

    # Find the rising edge midpoint from the XAS background
    background = estimate_background(data, save_background=False, normalized=normalized)
    if background.ndim == 1:
        background = background[:, np.newaxis]
        
    # Find the midpoint of the background
    background_avg = np.mean(background, axis=1)
    midpoint_value = (background_avg.max() + background_avg.min()) / 2
    edge_idx = np.argmin(np.abs(background_avg - midpoint_value))
    new_edge = data.energy[edge_idx]
    data.metadata["edge"] = new_edge
    

def find_glitches(data, threshold=95, glitch_matching=True, split_data=False, glitch_refinement_fit=False, 
                  glitch_fit_window=None, glitch_width_scaling=1, group_glitches=False, plot=False, 
                  glitch_fit_max_error=np.inf, glitch_fit_max_width=1000,
                  glitch_fit_models=None):
    """
    Identify glitches in the spectrum using various detection techniques.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        threshold (int, optional): Percentile threshold for glitch detection. Defaults to 95.
        glitch_matching (bool, optional): Use glitch matching algorithm. Defaults to True.
        split_data (bool, optional): Split spectrum into regions for glitch detection. Defaults to False.
        glitch_refinement_fit (bool, optional): Refine glitches using fitting models. Defaults to False.
        glitch_fit_window (int, optional): Window size for fitting glitches. Defaults to None.
        glitch_width_scaling (int, optional): Scale factor for glitch width. Defaults to 1.
        group_glitches (bool, optional): Group similar glitches. Defaults to False.
        plot (bool, optional): Generate plots for visualization. Defaults to False.
        glitch_fit_max_error (float, optional): Maximum error for glitch fitting. Defaults to np.inf.
        glitch_fit_max_width (int, optional): Maximum width for fitting glitches. Defaults to 1000.
        glitch_fit_models (list, optional): List of fitting models. Defaults to None.

    Returns:
        np.ndarray: Boolean mask indicating glitch positions.
    """
    if glitch_fit_models is None:
        glitch_fit_models = ['asymmetric_gaussians', 'asymmetric_lorentzians', 'asymmetric_skewed_gaussians', 'asymmetric_skewed_lorentzians',
                             'asymmetric_gaussians_flip', 'asymmetric_skewed_gaussians_flip', 'asymmetric_skewed_lorentzians_flip',
                             'gaussian', 'skewed_gaussian', 'shifted_gaussian_tails', 'lorentzian', 'skewed_lorentzian','voigt']

    # initialize the data
    x = data.energy
    y = data.time_averaged_spectrum
    I0 = data.time_averaged_I0

    glitch_mask_best = np.zeros(x.shape[0], dtype=bool)
    glitch_mask_fit_all = np.zeros(x.shape[0], dtype=bool)
    
    # remove baseline form the absorption spectrum for easier processing
    step_baseline = baseline_estimation.fit_edge_step_not_normalized(x, y, data.edge, data.pre_edge_region_indices, data.post_edge_region_indices)
    y_ref = y-step_baseline
    
    # split data into XANES and EXAFS regions and find glitches for each region
    if split_data:
        # crop = data.pre_edge_region_indices
        crop_xanes = np.where(x < data.first_minima_before_edge)[0]
        
        # crop = data.post_edge_region_indices
        crop_exafs = np.where(x > (data.first_maxima_after_edge+20))[0]
        crop_arr = [crop_xanes, crop_exafs]
    else:
        # no crop, take all data
        crop_arr = [np.ones_like(x, dtype=bool)]
  
    # find glitches for each region    
    for crop in crop_arr:
        mask = np.ones_like(x, dtype=bool)
        mask[crop] = False

        # detect glitches within the data using the I0 signal, the glitches are returned as boolean mask 
        # this method uses the scipy peak finder to estimate the glitch positions and widths
        if glitch_matching:
            glitch_positions, glitch_widths, glitch_mask = artefacts.detect_matching_glitches(x, y_ref, I0, mask, threshold, glitch_width_scaling, group_glitches=group_glitches, tol=20, plot=plot>=2)
        else:
            glitch_positions, glitch_widths, glitch_mask = artefacts.detect_glitches(x, I0, mask, threshold, glitch_width_scaling, group_glitches, plot=plot>=2)
        glitch_mask_best[glitch_mask] = True
        
        # refine the glitch mask by fitting glitch models to the absorption spectrum (not I0)   
        # this will replace the mask generated by scipy peak finder 
        if glitch_refinement_fit:   
            glitch_mask_fit = artefacts.estimate_glitch_mask_fit(x, y_ref, glitch_positions, glitch_widths, glitch_width_scaling,
                                                                glitch_fit_window, glitch_fit_max_width, glitch_fit_max_error, glitch_fit_models)

            # combine both glitch masks into one
            # glitch_mask_best[glitch_mask_fit] = True
            # overwrite (but keep the edges, fitting does not deal well at the edge regions)
            glitch_mask_fit = glitch_mask_fit.copy()
            glitch_mask_fit[:100] = glitch_mask[:100] | glitch_mask_fit[:100]
            glitch_mask_fit[-100:] = glitch_mask[-100:] | glitch_mask_fit[-100:]
            # accumulate the refined masks over all regions
            glitch_mask_fit_all |= glitch_mask_fit
    
    if glitch_refinement_fit:
        glitch_mask_best = glitch_mask_fit_all
    
    # exclude region close to the edge
    exclude = (x > data.first_minima_before_edge) * (x < (data.first_maxima_after_edge+20))
    glitch_mask_best[exclude] = False
    
    # deglitching progress
    n_idx = (glitch_mask_best==True).sum()
    ratio = round(n_idx / x.shape[0] * 100)
    print("Number of artefact indiced found: {} ({}% of data)".format(n_idx,ratio))
    
    if plot and n_idx > 0:
        plt.figure()
        plt.subplot(2,1,1)
        plt.title('Detected glitch locations')
        plt.plot(x[glitch_mask_best], y[glitch_mask_best], 'r.', alpha=0.3, label='glitches')    
        plt.plot(x, y, label='spectrum')
        plt.xlabel('Energy (eV)')
        plt.legend()
        plt.subplot(2,1,2)
        x_removed, y_removed= artefacts.remove_glitches(x, y, glitch_mask_best, plot=False, mode='interp')
        plt.plot(x_removed, y_removed, label='deglitched spectrum')
        plt.xlabel('Energy (eV)')
        plt.legend()
        plt.show()
    return glitch_mask_best

def remove_glitches(data, glitch_mask0, glitch_fill='interp', exclude_edge=False, crop_edges=False):
    """
    Remove glitches from the spectrum data based on a mask.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        glitch_mask (np.ndarray): Boolean mask indicating glitch positions.
        glitch_fill (str, optional): Method for filling glitches ('interp', 'delete', etc.). Defaults to 'interp'.
        exclude_edge (bool, optional): Exclude the edge region from glitch removal. Defaults to False.
        crop_edges (bool, optional): If there are glitches at the ends of the spectrum, crop them. Defaults to False.

    Returns:
        None
    """
    x = data.energy
    glitch_mask = glitch_mask0.copy()
    if exclude_edge:
        exclude = (x > data.first_minima_before_edge) & (x < data.first_maxima_after_edge + 20)
        glitch_mask[exclude] = False

    # if glitches are at the start/end of the spectrum, interpolation is not well defined,
    # better to just keep them or crop the data
    glitch_mask_tmp = np.zeros_like(glitch_mask, dtype=bool)
    
    # check if there are glitches at the start of the spectrum for around 10eV
    idx = np.where((x - x[0]) < 10)[0]
    if np.sum(glitch_mask[idx]) > 0:
        glitch_mask_tmp[idx] = glitch_mask[idx]
        glitch_mask[idx] = False
        
    # check if there are glitches at the end of the spectrum for around 10eV
    idx = np.where((x[-1] - x) < 10)[0]
    if np.sum(glitch_mask[idx]) > 0:
        glitch_mask_tmp[idx] = glitch_mask[idx]
        glitch_mask[idx] = False
        
    if crop_edges:
        # crop data by deleting energy indices
        if np.sum(glitch_mask_tmp) > 0:
            data.delete_energy_indices(glitch_mask_tmp)            
            # keep the caller's (edge-excluded) glitch mask, trimmed consistently with the deletion
            glitch_mask = glitch_mask[~glitch_mask_tmp]
                    
    # perform glitch removal/interpolation        
    if glitch_mask is not None and np.sum(glitch_mask) > 0:     
        x0 = data.energy
        for attr in data.y_arrays:
            y = getattr(data, attr)
            if y is not None:
                # for glitch mask only peform deletion, otherwise do not touch
                if attr == 'glitch_mask':
                    if glitch_fill == 'delete':
                        x, y = artefacts.remove_glitches(x0, y, glitch_mask, plot=False, mode='delete')
                        setattr(data, attr, y)
                    else:
                        # Skip glitch removal for other modes when attr is 'glitch_mask'
                        pass
                else:
                    x, y = artefacts.remove_glitches(x0, y, glitch_mask, plot=False, mode=glitch_fill)
                    setattr(data, attr, y)
        setattr(data, 'energy', x)
        
def normalize_spectrum(data, reference=None, fitting_funcs=['1','V'], fit_individual=True, downsample=0):
    """
    Normalize the spectrum by fitting a model to pre-edge and post-edge regions.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        reference (Spectrum): A reference Spectrum object for normalization. If given, the pre/post-edge
            fits are made on the reference and the resulting normalization is applied to the data.
        fitting_funcs (list, optional): A list of fitting functions for the pre-edge and post-edge regions.
        fit_individual (bool, optional): If True, each spectrum (time instance) is normalized with its own
            pre/post-edge fits (e.g. for large datasets of individual spectra). If False, the pre/post-edge
            fits are made once on the average spectrum (of the reference, if given) and the same
            normalization polynomials are applied to all spectra.
        downsample (int, optional): The downsampling factor for normalization.

    Returns:
        None
    """
    # Initialize data
    x_fit = data.energy
    y_fit = data.time_averaged_spectrum
    y = data.spectrum
    edge = data.edge
    normalise = normalization.NormFit()
    normalise.downsample = downsample
    normalise.e0 = edge

    if reference is not None:
        y_ref = reference.spectrum
        if y_ref.ndim == 1:
            y_ref = y_ref[:, np.newaxis]
        if y_ref.shape[1] != y.shape[1]:
            # reference does not have matching time instances, use its time-averaged spectrum for every instance
            print(f"Reference has {y_ref.shape[1]} time instances but data has {y.shape[1]}, using the time-averaged reference.")
            y_ref = np.repeat(np.mean(y_ref, axis=1, keepdims=True), y.shape[1], axis=1)
        # the average spectrum used for the fits comes from the reference
        y_fit = np.mean(y_ref, axis=1)
    else:
        y_ref = y

    # Use a rough guess for the pre/post edge fitting parameters
    pre_edge_fit_params = ([x_fit[data.pre_edge_region_indices[0]] - edge, 
                            x_fit[data.pre_edge_region_indices[-1]] - edge, 
                            data.metadata.get('pre_edge_fit_func', fitting_funcs[0])])
    post_edge_fit_params = ([x_fit[data.post_edge_region_indices[0]] - edge, 
                            x_fit[data.post_edge_region_indices[-1]] - edge, 
                            data.metadata.get('post_edge_fit_func', fitting_funcs[-1])])
        
    # Store original spectrum for potential undo operation
    data.original_spectrum = y.copy()
    
    # Normalize spectrum using the best pre/post fits
    if fit_individual:
        # run one normalization on the averaged data to get the initial fit parameters
        _, _ = normalise.norm(x_fit, y_fit, y, pre_edge_fit_params, post_edge_fit_params, edge)

        edge_step = np.zeros(y.shape[1])
        normalization_params = []
        # write into a copy so the caller's input array is not modified in place
        data.spectrum = np.array(y, dtype=np.result_type(y.dtype, float))
        
        for time in range(y.shape[1]):
            data.spectrum[:, time], edge_step[time] = normalise.norm(
                x_fit, y_ref[:, time], y[:, time], pre_edge_fit_params, post_edge_fit_params, edge
            )
            # Store normalization parameters for each time instance
            normalization_params.append({
                'pre_edge_fit_params': normalise.fit_p0_pre_edge.copy(),
                'post_edge_fit_params': normalise.fit_p0_post_edge.copy(),
                'edge_step': edge_step[time]
            })
        
        # Store parameters for undo operation
        data.metadata['normalization_params'] = {
            'individual_params': normalization_params,
            'pre_edge_region_params': pre_edge_fit_params,
            'post_edge_region_params': post_edge_fit_params,
            'edge': edge,
            'fit_individual': True
        }
    else:
        data.spectrum, edge_step = normalise.norm(x_fit, y_fit, y, pre_edge_fit_params, post_edge_fit_params, edge)
        
        # Store parameters for undo operation
        data.metadata['normalization_params'] = {
            'pre_edge_fit_params': normalise.fit_p0_pre_edge.copy(),
            'post_edge_fit_params': normalise.fit_p0_post_edge.copy(),
            'pre_edge_region_params': pre_edge_fit_params,
            'post_edge_region_params': post_edge_fit_params,
            'edge': edge,
            'edge_step': edge_step,
            'fit_individual': False
        }
    data.metadata['normalized'] = True
    
    # data.edge_step = edge_step
    
def undo_spectrum_normalization(data):
    """
    Reconstruct the unnormalized spectrum from normalized data using stored parameters.
    
    This function mathematically reverses the normalization by reconstructing the 
    pre-edge and post-edge fits and applying the inverse transformation.

    Args:
        data (Spectrum): A Spectrum object containing normalized spectrum data and 
                        stored normalization parameters.

    Returns:
        np.ndarray: The reconstructed unnormalized spectrum.
        
    Raises:
        ValueError: If normalization parameters are not found in the spectrum object.
    """
    # Check if normalization parameters are available
    if 'normalization_params' not in data.metadata:
        raise ValueError("No normalization parameters found. Cannot reconstruct unnormalized spectrum.")
    
    # Use the NormFit class to perform the reconstruction
    normalizer = normalization.NormFit()
    spectrum = normalizer.undo_normalization(data.energy, data.spectrum, data.metadata['normalization_params'])
    data.spectrum = spectrum
    data.metadata['normalized'] = False
    
def estimate_background(data, save_background=True, normalized=None):
    """
    Estimate the background of an XAS spectrum using pre-edge and post-edge fits.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        normalized (bool, optional): Whether the spectrum is normalized. If True, the edge step
            is fixed to go from 0 to 1; if False, the step amplitude and offset are fitted.
            If None, uses data.metadata['normalized'] (set by normalize_spectrum), defaulting to True.
        
    Returns:
        np.ndarray: Estimated background for the spectrum.
    """
    from xasdenoise.utils import baseline_estimation

    x_fit = data.energy + 1e-3
    y_fit = data.time_averaged_spectrum
    edge = data.edge
    edge_step_func = data.metadata.get('edge_step_func', 'tanh')
    
    # pre_edge_idx = data.pre_edge_region_indices
    # post_edge_idx = data.post_edge_region_indices
    # pre_edge_fit_func = data.metadata.get('pre_edge_fit_func', 'CS')
    # post_edge_fit_func = data.metadata.get('post_edge_fit_func', 'CS')
    # fitting_funcs = [pre_edge_fit_func, post_edge_fit_func]

    # background = baseline_estimation.fit_edge_step_not_normalized(x_fit, y_fit, edge, 
    #                                                               pre_edge_idx, post_edge_idx, 
    #                                                               fitting_funcs)
    
    if normalized is None:
        normalized = bool(data.metadata.get('normalized', True))
    background = baseline_estimation.fit_edge_step(x_fit, y_fit, edge, robust_fit=False,
                                                   step_function=edge_step_func, normalized=normalized)
    
    if save_background:
        data.background = background
    
    return background

def downsample_spectrum(data, size=None, factor=None):
    """
    Downsample the spectrum by averaging neighbouring points.
    
    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        size (int, optional): The size of the downsampled spectrum.
        factor (int, optional): The downsampling factor for the spectrum.
    """
    data.downsample_spectrum(size, factor)

def crop_spectrum(data, pre_edge=50, post_edge=50):
    """
    Crop the spectrum to within a specified pre-edge and post-edge region.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        pre_edge (int): The energy range before the edge to crop. Defaults to 50.
        post_edge (int): The energy range after the edge to crop. Defaults to 50.

    Returns:
        None
    """
    x = data.energy
    edge = data.edge

    pre_edge_idx = np.where(x < edge - np.abs(pre_edge))[0]
    pre_edge_idx = pre_edge_idx[-1] if len(pre_edge_idx) > 0 else 0

    post_edge_idx = np.where(x > edge + post_edge)[0]
    post_edge_idx = post_edge_idx[0] if len(post_edge_idx) > 0 else len(x)

    crop = slice(pre_edge_idx, post_edge_idx)
    data.crop_energy_indices(crop)


def crop_spectrum_energy(data, energy_idx):
    """
    Crop the spectrum based on specified energy indices.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        energy_idx (np.ndarray): The energy indices to crop the spectrum to.

    Returns:
        None
    """
    data.crop_energy_indices(energy_idx)


def crop_spectrum_time(data, time_idx):
    """
    Crop the spectrum based on specified time indices.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.
        time_idx (np.ndarray): The time indices to crop the spectrum to.

    Returns:
        None
    """
    data.crop_time_indices(time_idx)

def crop_other_edges(data):
    """
    Crop the spectrum to remove additional edges (e.g., L-edges) other than the main edge.

    Args:
        data (Spectrum): A Spectrum object containing the spectrum data.

    Returns:
        None
    """
    x = data.energy
    edge = data.edge
    all_edges = data.metadata['all_edges']

    edges_in_spectrum = [
        value for value in all_edges if data.energy.min() < value < data.energy.max()
    ]
    edges_in_spectrum = np.array(edges_in_spectrum)

    if len(edges_in_spectrum) > 1:
        idx = np.argmin(np.abs(edges_in_spectrum - edge))
        edges_in_spectrum = np.delete(edges_in_spectrum, idx)

        min_idx = np.where(edges_in_spectrum < edge)[0]
        max_idx = np.where(edges_in_spectrum > edge)[0]

        min_crop = 0 if len(min_idx) == 0 else np.argmin(x < (np.max(edges_in_spectrum[min_idx]) + 50))
        max_crop = len(x) if len(max_idx) == 0 else np.argmax(x > (np.min(edges_in_spectrum[max_idx]) - 50))

        crop = slice(min_crop, max_crop)
        data.crop_energy_indices(crop)
