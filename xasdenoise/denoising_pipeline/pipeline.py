"""
Main Denoising Pipeline

This module provides the main DenoisingPipeline class that calls
all the modular processing steps for XAS data denoising.
"""

import numpy as np
import matplotlib.pyplot as plt
import copy
from typing import Optional, Tuple, Dict, Any, Union

from .config import PipelineConfig
from .preprocessing import DataPreprocessor
from .stationarity_warping import DataWarper
from .denoising import DenoisingProcessor
from .postprocessing import DataPostprocessor
from xasdenoise.denoising_methods.denoisers import RegularDenoiser
from xasdenoise.utils import baseline_estimation
from xasdenoise.denoising_methods import denoising_utils


class DenoisingPipeline:
    """
    Main pipeline class for XAS data denoising.
    
    This class calls the complete denoising workflow:
    1. Data preprocessing (baseline removal, noise estimation)
    2. Data warping (smoothness estimation, input warping, interpolation onto uniform grids)
    3. Denoising (various methods with downsampling/masking)
    4. Post-processing (unwarping, baseline addition)
    
    Example:
        config = PipelineConfig(data_baseline_removal='step')
        pipeline = DenoisingPipeline(config)
        result = pipeline.process(spectrum, denoiser)
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None, denoiser=None):
        """
        Initialize the denoising pipeline.
        
        Args:
            config: Pipeline configuration object
            denoiser: Denoiser object to use (if None, defaults to GPDenoiser)
        """
        self.config = config or PipelineConfig()
        self.denoiser = denoiser
        
        # Initialize processing modules
        self.preprocessor = DataPreprocessor(self.config.get_preprocessing_config())
        self.warper = DataWarper(self.config.get_warping_config())
        self.denoising_processor = DenoisingProcessor(self.config.get_denoising_config())
        self.postprocessor = DataPostprocessor(self.config.get_postprocessing_config())

        # State variables for tracking data through pipeline
        self.spectrum_obj = None
        self.original_energy = None
        self.original_spectrum = None
        self.processing_metadata = {}
        
        # Results
        self.results = None
        
    def load_data(self, spectrum_obj, data_mask: Optional[np.ndarray] = None, 
                  noise: Optional[np.ndarray] = None, y_weights: Optional[np.ndarray] = None,
                  y_reference: Optional[np.ndarray] = None):
        """
        Load data from a Spectrum object.
        
        Args:
            spectrum_obj: Spectrum object containing energy and spectrum data
            data_mask: Optional data mask for selective processing
            noise: Optional pre-computed noise estimates
            y_weights: Optional data weights for scaling
            y_reference: Optional reference data for comparison
            
        Returns:
            Self for method chaining
        """
        self.spectrum_obj = spectrum_obj
        self.original_energy = spectrum_obj.energy.copy()
        self.original_spectrum = spectrum_obj.spectrum.copy()
        
        if data_mask is None and hasattr(spectrum_obj, 'data_mask'):
            data_mask = spectrum_obj.data_mask
            
        # Store additional data
        self.processing_metadata = {
            'data_mask': data_mask,
            'noise': noise,
            'y_weights': y_weights,
            'y_reference': y_reference
        }
        
        return self
    
    def check_inputs(self):
        """
        Check that inoput are in the correct format. 
        All arrays are assumed to be 2D, representing (n_energy_points, n_time_instances).
        Even if 1D arrays are passed (a single spectrum measurement), a dummy axis is added for time.
        The only arrays assumed to be 1D are "energy" and "data_mask" (if provided).
        """
        
        if self.original_energy is None or self.original_spectrum is None:
            raise ValueError("Data must be loaded before processing. Call load_data() first.")
        
        # Ensure energy is 1D
        if self.original_energy.ndim != 1:
            raise ValueError("Energy array must be 1D.")
        
        # Ensure spectrum is 2D
        if self.original_spectrum.ndim == 1:
            self.original_spectrum = self.original_spectrum[:, np.newaxis]
        elif self.original_spectrum.ndim != 2:
            raise ValueError("Spectrum array must be 1D or 2D.")
        
        # Ensure data mask is 2D if provided
        data_mask = self.processing_metadata.get('data_mask')
        if data_mask is not None:
            if data_mask.ndim == 2:
                data_mask = data_mask.mean(axis=1) # Convert to 1D
            elif data_mask.ndim != 1:
                raise ValueError("Data mask must be 1D or 2D.")
            self.processing_metadata['data_mask'] = data_mask.astype(bool)
            
            if data_mask.shape[0] != self.original_spectrum.shape[0]:
                raise ValueError("Data mask dimensions do not match y")

        # Ensure noise is 2D if provided
        noise = self.processing_metadata.get('noise')
        if noise is not None:
            if noise.ndim == 1:
                noise = noise[:, np.newaxis]
            elif noise.ndim != 2:
                raise ValueError("Noise array must be 1D or 2D.")
            self.processing_metadata['noise'] = noise
            
            if noise.shape[0] != self.original_spectrum.shape[0]:
                raise ValueError("Noise dimensions do not match y")
            
        # Ensure y_weights is 2D if provided
        y_weights = self.processing_metadata.get('y_weights')
        if y_weights is not None:
            if y_weights.ndim == 1:
                y_weights = y_weights[:, np.newaxis]
            elif y_weights.ndim != 2:
                raise ValueError("y_weights array must be 1D or 2D.")
            self.processing_metadata['y_weights'] = y_weights
            
            if y_weights.shape[0] != self.original_spectrum.shape[0]:
                raise ValueError("y_weights dimensions do not match y")
            
        # Ensure y_reference is 2D if provided
        y_reference = self.processing_metadata.get('y_reference')
        if y_reference is not None:
            if y_reference.ndim == 1:
                y_reference = y_reference[:, np.newaxis]
            elif y_reference.ndim != 2:
                raise ValueError("y_reference array must be 1D or 2D.")
            self.processing_metadata['y_reference'] = y_reference
        
            if y_reference.shape[0] != self.original_spectrum.shape[0]:
                raise ValueError("y_reference dimensions do not match y")
            
    def process(self, denoiser=None, return_denoised_data=False) -> 'DenoisingPipeline':
        """
        Run the complete denoising pipeline.
        
        Args:
            denoiser: Optional denoiser to use (overrides constructor)
            return_denoised_data: If True, returns denoised data before post-processing.
            
        Returns:
            Self for method chaining
        """
        # Set denoiser
        if denoiser is not None:
            self.denoiser = denoiser
        elif self.denoiser is None:
            self.denoiser = RegularDenoiser()
        
        # Validate loaded data
        self.check_inputs()
        
        if self.config.verbose > 0:
            print('============= Starting XAS Denoising Pipeline =============')
        
        try:
            # Step 1: Preprocessing
            preprocessed_data = self.run_preprocessing()
            
            # Step 2: Warping
            warped_data = self.run_warping(preprocessed_data)
            
            # Step 3: Denoising
            denoised_data = self.run_denoising(warped_data, preprocessed_data)
            
            # Step 4: Post-processing
            final_results = self.run_postprocessing(denoised_data)
            
            # Store results
            self.results = final_results
            
            if self.config.verbose > 0:
                print('============= Pipeline Complete =============')
            
        except Exception as e:
            if self.config.verbose > 0:
                print(f'Pipeline failed: {str(e)}')
            raise
        
        if return_denoised_data:
            warped_data['y_denoised'] = denoised_data[0]
            return warped_data
        else:
            return self
    
    def preprocess_data(self) -> Dict[str, Any]:
        """
        Return preprocessed data without denoising.
            
        Returns:
            Preprocessed data dictionary
        """
        # Validate that data has been loaded
        if self.spectrum_obj is None:
            raise ValueError("Data must be loaded before processing. Call load_data() first.")
        
        if self.config.verbose > 0:
            print('============= Starting XAS Denoising Pipeline =============')

        try:
            # Step 1: Preprocessing
            preprocessed_data = self.run_preprocessing()

            # Step 2: Warping
            warped_data = self.run_warping(preprocessed_data)

        except Exception as e:
            if self.config.verbose > 0:
                print(f'Data preprocessing failed: {str(e)}')
            raise
        
        return warped_data    
            
    def run_preprocessing(self) -> Dict[str, Any]:
        """Run the preprocessing step."""
        
        return self.preprocessor.process(
            x=self.original_energy,
            y=self.original_spectrum,
            spectrum_obj=self.spectrum_obj,
            data_mask=self.processing_metadata.get('data_mask'),
            noise=self.processing_metadata.get('noise'),
            y_weights=self.processing_metadata.get('y_weights'),
            y_reference=self.processing_metadata.get('y_reference')
        )
    
    def run_warping(self, preprocessed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run the warping step."""
        
        return self.warper.process(
            x=preprocessed_data['x'],
            y=preprocessed_data['y'],
            noise=preprocessed_data['noise'],
            edge_energy=preprocessed_data['edge_energy'],
            data_mask=preprocessed_data['data_mask'],
            y_reference=preprocessed_data['y_reference'],
            denoiser=self.denoiser
        )
    
    def run_denoising(self, warped_data: Dict[str, Any], 
                      preprocessed_data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the denoising step."""

        # Warped coordinates of the original energy points (used to map the
        # denoising grid back to energies, e.g. for XANES/EXAFS splitting)
        x_warped = None
        if self.warper.config.get('input_warping_method') is not None:
            x_warped = getattr(self.warper.input_warper, 'x_warped', None)

        return self.denoising_processor.process(
            x=warped_data['x'],
            y=warped_data['y'],
            noise=warped_data['noise'],
            denoiser=self.denoiser,
            smoothness=warped_data['smoothness'],
            data_mask=warped_data['data_mask'],
            y_reference=warped_data['y_reference'],
            edge_energy=preprocessed_data['edge_energy'],
            x_original=preprocessed_data['x'],
            x_warped=x_warped
        )
    
        
    def run_postprocessing(self, denoised_data: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run the post-processing step."""
        
        y_denoised, y_error, y_noise = denoised_data
        
        # Apply post-processing
        y_final, y_error_final, y_noise_final = self.postprocessor.process(
            y_denoised=y_denoised,
            y_error=y_error,
            y_noise=y_noise,
            preprocessor=self.preprocessor,
            warper=self.warper,
            y_weights=self.processing_metadata.get('y_weights')
        )
        
        # Package results
        return self.postprocessor.package_results(
            y_denoised=y_final,
            y_error=y_error_final,
            y_noise=y_noise_final,
            x_final=self.original_energy
        )
    
    def get_results(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the denoising results.
        
        Returns:
            Tuple of (denoised_spectrum, error_estimates, noise_estimates)
        """
        if self.results is None:
            raise ValueError("Processing must be completed before accessing results. Call process() first.")
        
        return self.results['denoised'], self.results['error'], self.results['noise']
    
    def plot_results(self, figsize = None, title: Optional[str] = None, 
                     full_range: bool = True, plot_kspace: bool = False, 
                     time_instance: Optional[int] = None, show_error: bool = True):
        """
        Plot denoising results comparing original and denoised data.
        
        Args:
            fig_size: Size of the figure
            title: Optional title for the plot
            full_range: Whether to use the full energy range for plotting
            plot_kspace: Whether to include k-space plot
            time_instance: Specific time instance to plot (None for all)
            show_error: Whether to show error bands
        """
        if self.results is None:
            raise ValueError("Processing must be completed before plotting. Call process() first.")
        
        # Extract data for plotting
        x_data = self.original_energy
        y_original = self.original_spectrum
        y_denoised = self.results['denoised']
        y_error = self.results['error'] if show_error else None
        
        # Get edge energy for k-space plotting
        edge_energy = None
        if plot_kspace and hasattr(self.spectrum_obj, 'edge'):
            edge_energy = self.spectrum_obj.edge
        elif plot_kspace:
            # Estimate edge energy from data
            dy = np.diff(np.mean(y_original, axis=1) if y_original.ndim > 1 else y_original)
            dx = np.diff(x_data)
            edge_idx = np.argmax(dy / dx)
            edge_energy = x_data[edge_idx]
        
        # Handle multi-dimensional data
        if y_original.ndim == 2 and y_original.shape[1] > 1:
            n_time_instances = y_original.shape[1]
            if time_instance is not None:
                if time_instance >= n_time_instances:
                    raise ValueError(f"time_instance {time_instance} exceeds available instances ({n_time_instances})")
                y_original = y_original[:, time_instance][:, None]
                y_denoised = y_denoised[:, time_instance][:, None]
                if y_error is not None:
                    y_error = y_error[:, time_instance][:, None]
                plot_single = True
            else:
                plot_single = False
        else:
            plot_single = True
            if y_original.ndim == 1:
                y_original = y_original[:, np.newaxis]
            if y_denoised.ndim == 1:
                y_denoised = y_denoised[:, np.newaxis]
            if y_error is not None and y_error.ndim == 1:
                y_error = y_error[:, np.newaxis]
            n_time_instances = 1
        
        # Create plots
        if figsize is None and plot_kspace:
            figsize = (8, 12)
        elif figsize is None:
            figsize = (8, 6)
        plt.figure(figsize=figsize)
        if title:
            plt.suptitle(title)
        
        # Determine subplot layout
        n_plots = 1 if not plot_kspace else 2
        
        # Plot 1: Energy domain
        plt.subplot(n_plots, 1, 1)
        
        if plot_single:
            # Single time instance
            plt.plot(x_data, y_original[:, 0], linestyle="None", marker="o", markersize=1,
                    color="tab:blue", alpha=0.3, label="Original")
            plt.plot(x_data, y_denoised[:, 0], label='Denoised', color="tab:orange", linewidth=1.5)
            
            # Add error bands if available
            if y_error is not None and np.sum(y_error) > 0:
                plt.fill_between(x_data, y_denoised[:, 0] - y_error[:, 0]*2, 
                                         y_denoised[:, 0] + y_error[:, 0]*2,
                                         color="tab:orange", alpha=0.3, label=r"95% confidence interval")
        else:
            # Multiple time instances
            alpha_val = max(0.2, 0.5 / n_time_instances)
            
            # Add single labels by plotting one line separately
            plt.plot(x_data, y_original[:, 0], linestyle="None", marker="o", markersize=1,
                    color="tab:blue", alpha=0.3, label="Original")
            plt.plot(x_data, y_denoised[:, 0], color="tab:orange", linewidth=1, label="Denoised")
            
            plt.plot(x_data, y_original, linestyle="None", marker="o", markersize=1,
                    color="tab:blue", alpha=alpha_val)
            plt.plot(x_data, y_denoised, color="tab:orange", linewidth=1,
                    alpha=alpha_val)
            
            # Add error bands for first time instance if available
            if y_error is not None and np.sum(y_error) > 0:
                plt.fill_between(x_data, y_denoised[:, 0] - y_error[:, 0]*2,
                               y_denoised[:, 0] + y_error[:, 0]*2,
                               color="tab:orange", alpha=alpha_val*0.5, label=r"95% confidence interval")
        
        plt.legend(loc='upper right')
        plt.xlabel("Energy (eV)")
        plt.ylabel("Absorption, μ(E)")
        # plt.title("Energy Domain Comparison")
        
        # Plot 2: K-space domain (if requested)
        if plot_kspace and edge_energy is not None:
            plt.subplot(n_plots, 1, 2)
            
            # Get k-space weights
            try:
                weights = self.spectrum_obj.ksquared_weights()[:, np.newaxis]
            except:
                # Fallback k-space calculation
                k_points = denoising_utils.energy_to_wavenumber(x_data, edge_energy)
                weights = k_points[:, np.newaxis]**2
            
            # Get baseline for k-space plotting
            try:
                # Estimate baseline
                baseline = baseline_estimation.fit_edge_step(
                    x_data, np.mean(y_denoised, axis=1), edge_energy,
                    step_function=self.config.baseline_step_func,
                    normalized=self.config.baseline_data_normalized,
                )[:, np.newaxis]
            except:
                baseline = np.zeros_like(y_denoised[:, 0:1])
            
            if full_range:
                k_data = denoising_utils.energy_to_wavenumber(x_data, edge_energy)
                ky_original = (y_original - baseline) * weights
                ky_denoised = (y_denoised - baseline) * weights
                ky_error = y_error * weights if y_error is not None else None
            else:
                # Crop to EXAFS region only
                exafs_mask = x_data > edge_energy
                x_exafs = x_data[exafs_mask]
                y_orig_exafs = y_original[exafs_mask, :]
                y_den_exafs = y_denoised[exafs_mask, :]
                baseline_exafs = baseline[exafs_mask, :]
                weights_exafs = weights[exafs_mask, :]
                
                k_data = denoising_utils.energy_to_wavenumber(x_exafs, edge_energy)
                ky_original = (y_orig_exafs - baseline_exafs) * weights_exafs
                ky_denoised = (y_den_exafs - baseline_exafs) * weights_exafs
                ky_error = y_error[exafs_mask, :] * weights_exafs if y_error is not None else None
            
            if plot_single:
                plt.plot(k_data, ky_original[:, 0], linestyle="None", marker="o", markersize=1,
                        color="tab:blue", alpha=0.3)#, label="Original")
                plt.plot(k_data, ky_denoised[:, 0], color="tab:orange", linewidth=1.5)#, label='Denoised')
                
                if ky_error is not None and np.sum(ky_error) > 0:
                    plt.fill_between(k_data, ky_denoised[:, 0] - ky_error[:, 0]*2,
                                   ky_denoised[:, 0] + ky_error[:, 0]*2,
                                   color="tab:orange", alpha=0.3)#, label=r"95% confidence interval")
            else:
                alpha_val = max(0.2, 0.5 / n_time_instances)
                plt.plot(k_data, ky_original, linestyle="None", marker="o", markersize=1,
                        color="tab:blue", alpha=alpha_val)#, label="Original")
                plt.plot(k_data, ky_denoised, color="tab:orange", linewidth=1,
                        alpha=alpha_val)#, label="Denoised")
                
                if ky_error is not None and np.sum(ky_error) > 0:
                    plt.fill_between(k_data, ky_denoised[:, 0] - ky_error[:, 0]*2,
                                   ky_denoised[:, 0] + ky_error[:, 0]*2,
                                   color="tab:orange", alpha=alpha_val*0.5)#, label=r"95% confidence interval")
            
            # plt.legend(loc='upper right')
            plt.xlabel(r"Wavenumber k (\AA$^{-1}$)")
            plt.ylabel(r"$k^{2}$-weighted absorption")
            # plt.title("K-space Comparison")
        
        plt.tight_layout()
        plt.show()
        
        return self