"""
Global Inflation Transmission via Cross-Border E-Commerce
=========================================================

A production-ready pipeline for nowcasting official CPI inflation using
high-frequency digital e-commerce price indices.

Modules
-------
data_pipeline : Fetch, synthesize, and clean CPI, FX, and digital price data.
analytics     : Stationarity tests, Granger causality, and DTW lag analysis.
models        : LightGBM, LSTM, and TFT/N-BEATS forecasting wrappers.
"""

__version__ = "0.1.0"
__author__ = "Global Inflation Transmission Project"

from src.data_pipeline import InflationDataPipeline
from src.analytics import InflationAnalytics
from src.models import ModelRegistry

__all__ = [
    "InflationDataPipeline",
    "InflationAnalytics",
    "ModelRegistry",
    "__version__",
]
