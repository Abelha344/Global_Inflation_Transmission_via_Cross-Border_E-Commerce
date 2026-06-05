"""
analytics.py
============

Causal testing and time-lag analytics for inflation nowcasting.

Responsibilities (Phase 3):
    1. Align high-frequency weekly digital price indices with monthly CPI.
    2. Augmented Dickey-Fuller (ADF) stationarity tests.
    3. Granger Causality tests (digital index → official CPI).
    4. Dynamic Time Warping (DTW) for optimal lag distance estimation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GrangerResult:
    """Container for Granger causality test output."""

    test_statistic: float
    p_value: float
    optimal_lag: int
    causes: bool  # True if digital index Granger-causes CPI at α=0.05
    summary: str = ""


@dataclass
class DTWResult:
    """Container for Dynamic Time Warping lag analysis output."""

    optimal_lag_days: int
    optimal_lag_weeks: float
    dtw_distance: float
    warping_path: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class StationarityResult:
    """Container for ADF test output."""

    adf_statistic: float
    p_value: float
    used_lag: int
    is_stationary: bool  # True if p < 0.05
    series_name: str = ""


class InflationAnalytics:
    """
    Statistical analytics layer bridging digital prices and official CPI.

    Parameters
    ----------
    cpi_monthly : pd.DataFrame
        Monthly official CPI (columns: ``date``, ``cpi_yoy_pct``).
    digital_weekly : pd.DataFrame
        Weekly digital price index (columns: ``date``, category columns).
    """

    def __init__(
        self,
        cpi_monthly: pd.DataFrame,
        digital_weekly: pd.DataFrame,
    ) -> None:
        self.cpi_monthly = cpi_monthly.copy()
        self.digital_weekly = digital_weekly.copy()
        self._aligned: Optional[pd.DataFrame] = None
        logger.info(
            "InflationAnalytics initialized: %d CPI obs, %d digital obs",
            len(self.cpi_monthly),
            len(self.digital_weekly),
        )

    # ------------------------------------------------------------------
    # Phase 3 stubs — implemented in the next phase
    # ------------------------------------------------------------------

    def align_frequencies(self) -> pd.DataFrame:
        """
        Align weekly digital indices to monthly CPI timestamps.

        Uses forward-fill / aggregation so each CPI month is paired with
        the corresponding weekly digital observations.

        Returns
        -------
        pd.DataFrame
            Merged panel with both frequency series on a common index.
        """
        raise NotImplementedError("Implemented in Phase 3.")

    def test_stationarity(
        self,
        series: pd.Series,
        series_name: str = "series",
        max_lag: int = 12,
    ) -> StationarityResult:
        """
        Run Augmented Dickey-Fuller test for unit-root / stationarity.

        Parameters
        ----------
        series : pd.Series
            Univariate time series to test.
        series_name : str
            Label for logging and result metadata.
        max_lag : int
            Maximum number of lags in the ADF regression.

        Returns
        -------
        StationarityResult
        """
        raise NotImplementedError("Implemented in Phase 3.")

    def granger_causality_test(
        self,
        max_lag: int = 8,
        significance: float = 0.05,
    ) -> GrangerResult:
        """
        Test whether the digital price index Granger-causes official CPI.

        Parameters
        ----------
        max_lag : int
            Maximum number of lags to include in the VAR framework.
        significance : float
            Alpha level for the causality decision.

        Returns
        -------
        GrangerResult
        """
        raise NotImplementedError("Implemented in Phase 3.")

    def compute_dtw_lag(
        self,
        digital_series: pd.Series,
        cpi_series: pd.Series,
        radius: int = 1,
    ) -> DTWResult:
        """
        Compute Dynamic Time Warping distance and optimal lag between
        a digital price shock and a CPI inflation change.

        Uses ``fastdtw`` for O(n) approximate DTW alignment.

        Parameters
        ----------
        digital_series : pd.Series
            High-frequency digital price index.
        cpi_series : pd.Series
            Low-frequency official CPI series.
        radius : int
            Sakoe-Chiba band radius passed to fastdtw.

        Returns
        -------
        DTWResult
        """
        raise NotImplementedError("Implemented in Phase 3.")

    def run_full_diagnostics(self) -> dict[str, Any]:
        """
        Execute all analytics steps and return a unified report dict.

        Returns
        -------
        dict
            Keys: ``aligned``, ``stationarity``, ``granger``, ``dtw``.
        """
        raise NotImplementedError("Implemented in Phase 3.")
