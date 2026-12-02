"""
XAS Denoising Pipeline

Modular components:
- DenoisingPipeline: Main denoising pipeline
- PipelineConfig: Configuration of the pipeline
- DataPreprocessor: Baseline removal and noise estimation

- DataWarper: Stationarity warping (input warping, interpolation, smoothness estimation)
    - SmoothnessEstimator: Signal smoothness estimation
    - InputWarper: Input coordinate warping (k-space, smoothness)
    - DataInterpolator: Data interpolation onto a uniform grid

- DenoisingProcessor: Perform denoising of the processed data
- DataPostprocessor: Undo preprocessing steps
- calibrate_feature_window: boost needed to preserve narrow features in a warping feature window
"""

from .config import PipelineConfig
from .preprocessing import DataPreprocessor
from .stationarity_warping import DataWarper
from .smoothness_estimation import SmoothnessEstimator
from .input_warping import InputWarper
from .interpolation import DataInterpolator
from .denoising import DenoisingProcessor
from .postprocessing import DataPostprocessor
from .pipeline import DenoisingPipeline
from .feature_windows import (calibrate_feature_window, residual_bias_map, find_feature_windows,
                              optimise_feature_windows)

__all__ = [
    'PipelineConfig',
    'DataPreprocessor', 
    'DataWarper',
    'SmoothnessEstimator',
    'InputWarper',
    'DataInterpolator',
    'DenoisingProcessor',
    'DataPostprocessor',
    'DenoisingPipeline',
    'calibrate_feature_window',
    'residual_bias_map',
    'find_feature_windows',
    'optimise_feature_windows',
]
