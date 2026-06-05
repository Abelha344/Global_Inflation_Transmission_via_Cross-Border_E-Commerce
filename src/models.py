"""
models.py
=========

Multi-model forecasting architecture for inflation nowcasting.

Provides clean training and inference wrappers for three model families:

    1. LightGBM / XGBoost  — tree-based gradient boosting baseline.
    2. LSTM                — recurrent deep learning for temporal memory.
    3. TFT / N-BEATS       — attention-based architectures via Darts.

All models share a common interface so the Streamlit UI can swap between
them with a single ``ModelRegistry`` call.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ModelType(str, Enum):
    """Supported forecasting model identifiers."""

    LIGHTGBM = "LightGBM"
    LSTM = "LSTM"
    TFT = "TFT"


@dataclass
class NowcastResult:
    """Standardized output from any nowcasting model."""

    predicted_inflation_pct: float
    direction_shift_pct: float  # week-over-week change in nowcast
    transmission_lag_days: int
    model_name: str
    forecast_dates: pd.DatetimeIndex = field(default_factory=pd.DatetimeIndex)
    forecast_values: pd.Series = field(default_factory=pd.Series)
    feature_importance: Optional[dict[str, float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseNowcastModel(ABC):
    """
    Abstract base class for all inflation nowcasting models.

    Subclasses must implement ``fit``, ``predict``, and ``save`` / ``load``.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._is_fitted: bool = False

    @abstractmethod
    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        **kwargs: Any,
    ) -> "BaseNowcastModel":
        """Train the model on aligned feature / target panels."""

    @abstractmethod
    def predict(
        self,
        features: pd.DataFrame,
        horizon: int = 1,
    ) -> NowcastResult:
        """Generate a nowcast for the current unreleased CPI month."""

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted


class LightGBMNowcaster(BaseNowcastModel):
    """Gradient-boosted tree baseline using LightGBM."""

    def __init__(self, **lgb_params: Any) -> None:
        super().__init__(ModelType.LIGHTGBM.value)
        self.lgb_params = lgb_params

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        **kwargs: Any,
    ) -> "LightGBMNowcaster":
        raise NotImplementedError("Implemented in Phase 4.")

    def predict(
        self,
        features: pd.DataFrame,
        horizon: int = 1,
    ) -> NowcastResult:
        raise NotImplementedError("Implemented in Phase 4.")


class LSTMNowcaster(BaseNowcastModel):
    """LSTM recurrent network for capturing long-range temporal dependencies."""

    def __init__(
        self,
        input_chunk_length: int = 12,
        output_chunk_length: int = 1,
        **lstm_params: Any,
    ) -> None:
        super().__init__(ModelType.LSTM.value)
        self.input_chunk_length = input_chunk_length
        self.output_chunk_length = output_chunk_length
        self.lstm_params = lstm_params

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        **kwargs: Any,
    ) -> "LSTMNowcaster":
        raise NotImplementedError("Implemented in Phase 4.")

    def predict(
        self,
        features: pd.DataFrame,
        horizon: int = 1,
    ) -> NowcastResult:
        raise NotImplementedError("Implemented in Phase 4.")


class TFTNowcaster(BaseNowcastModel):
    """
    Temporal Fusion Transformer (or N-BEATS fallback) via the Darts library.

    Applies self-attention over mixed-frequency covariates to produce
    probabilistic multi-horizon forecasts.
    """

    def __init__(
        self,
        input_chunk_length: int = 12,
        output_chunk_length: int = 1,
        use_nbeats_fallback: bool = True,
        **tft_params: Any,
    ) -> None:
        super().__init__(ModelType.TFT.value)
        self.input_chunk_length = input_chunk_length
        self.output_chunk_length = output_chunk_length
        self.use_nbeats_fallback = use_nbeats_fallback
        self.tft_params = tft_params

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        **kwargs: Any,
    ) -> "TFTNowcaster":
        raise NotImplementedError("Implemented in Phase 4.")

    def predict(
        self,
        features: pd.DataFrame,
        horizon: int = 1,
    ) -> NowcastResult:
        raise NotImplementedError("Implemented in Phase 4.")


class ModelRegistry:
    """
    Factory and registry for instantiating nowcasting models by name.

    Usage
    -----
    >>> registry = ModelRegistry()
    >>> model = registry.get("LightGBM")
    >>> model.fit(X_train, y_train)
    >>> result = model.predict(X_latest)
    """

    _MODEL_MAP: dict[str, type[BaseNowcastModel]] = {
        ModelType.LIGHTGBM.value: LightGBMNowcaster,
        ModelType.LSTM.value: LSTMNowcaster,
        ModelType.TFT.value: TFTNowcaster,
    }

    @classmethod
    def available_models(cls) -> list[str]:
        """Return list of registered model names."""
        return list(cls._MODEL_MAP.keys())

    @classmethod
    def get(cls, model_name: str, **kwargs: Any) -> BaseNowcastModel:
        """
        Instantiate a model by its registered name.

        Parameters
        ----------
        model_name : str
            One of ``"LightGBM"``, ``"LSTM"``, ``"TFT"``.
        **kwargs
            Forwarded to the model constructor.

        Returns
        -------
        BaseNowcastModel
        """
        if model_name not in cls._MODEL_MAP:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Available: {cls.available_models()}"
            )
        return cls._MODEL_MAP[model_name](**kwargs)
