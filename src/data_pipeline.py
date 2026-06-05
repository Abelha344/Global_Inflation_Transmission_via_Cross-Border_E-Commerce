"""
data_pipeline.py
================

Unified data acquisition and preprocessing pipeline for inflation nowcasting.

Responsibilities
----------------
1. Pull official monthly CPI from national sources (BLS, Eurostat, ONS, Statistics
   Japan) with IMF/DBnomics as fallback when feeds lag.
2. Pull historical exchange-rate data via yfinance for FX normalization.
3. Generate synthetic daily e-commerce price indices with an embedded lead-time
   lag (14–28 days) relative to official CPI so models can learn predictability.
4. Smooth daily prices into weekly vectors via a moving geometric average.

All external calls use free, open-source libraries only.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

# Default on-disk locations for cached raw / processed artefacts.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# DBnomics provider / dataset constants for IMF monthly CPI (all-items index).
_DBNOMICS_PROVIDER = "IMF"
_DBNOMICS_DATASET = "CPI"
_DBNOMICS_SERIES_TEMPLATE = "M.{country}.PCPI_IX"

# Supplemental official CPI sources (IMF DBnomics often lags 6–12 months).
# Each country tries sources in order; the frame with the latest month wins.
_CPI_SOURCE_ORDER: dict[str, list[str]] = {
    "US": ["bls", "imf"],
    "DE": ["eurostat", "imf"],
    "GB": ["ons", "imf"],
    "JP": ["statjp", "imf"],
    "IN": ["imf", "mospi"],
    "CN": ["imf"],
}

_BLS_SERIES_ID = "CUUR0000SA0"  # US CPI-U all items, not seasonally adjusted
_BLS_API_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"

_EUROSTAT_HICP_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_midx"
)
_EUROSTAT_GEO: dict[str, str] = {"DE": "DE"}

# DBnomics national statistical offices (provider, dataset, series_code).
_DBNOMICS_NATIONAL_CPI: dict[str, tuple[str, str, str]] = {
    "GB": ("ONS", "MM23", "D7BT.M"),       # CPI all items 2015=100, monthly
    "JP": ("STATJP", "CPIm", "001"),       # CPI all items, monthly
}

# yfinance tickers and conversion rules for *local currency per 1 USD*.
# ``invert=True`` means we take 1 / close because Yahoo quotes USD per unit
# of foreign currency (e.g. EURUSD = USD per EUR).
_FX_CONFIG: dict[str, dict[str, Any]] = {
    "US": {"ticker": None, "invert": False},           # USD is numéraire
    "DE": {"ticker": "EURUSD=X", "invert": True},      # EUR per USD
    "IN": {"ticker": "USDINR=X", "invert": False},   # INR per USD
    "GB": {"ticker": "GBPUSD=X", "invert": True},      # GBP per USD
    "JP": {"ticker": "USDJPY=X", "invert": False},     # JPY per USD
    "CN": {"ticker": "USDCNY=X", "invert": False},     # CNY per USD
}

# Category-level parameters for the synthetic digital price generator.
# ``beta`` controls sensitivity to the latent inflation driver;
# ``fx_elasticity`` controls pass-through of FX movements (cross-border trade).
_CATEGORY_PARAMS: dict[str, dict[str, float]] = {
    "Electronics": {"beta": 1.25, "fx_elasticity": 0.45, "volatility": 0.08},
    "Apparel": {"beta": 0.85, "fx_elasticity": 0.30, "volatility": 0.10},
    "Household Goods": {"beta": 1.00, "fx_elasticity": 0.25, "volatility": 0.07},
}

# DBnomics can be slow; generous timeout + retries for production resilience.
_DBNOMICS_TIMEOUT_SEC = 180
_DBNOMICS_MAX_RETRIES = 3


class InflationDataPipeline:
    """
    End-to-end data pipeline parameterized by ISO country code.

    Parameters
    ----------
    country_code : str
        Two-letter ISO 3166-1 alpha-2 code (e.g. ``"US"``, ``"DE"``, ``"IN"``).
    lookback_years : int, optional
        Number of years of historical data to retrieve (default 10).
    cache_dir : Path, optional
        Directory for persisting intermediate CSV / Parquet files.
    """

    SUPPORTED_COUNTRIES: dict[str, dict[str, str]] = {
        "US": {"name": "United States", "currency": "USD"},
        "DE": {"name": "Germany", "currency": "EUR"},
        "IN": {"name": "India", "currency": "INR"},
        "GB": {"name": "United Kingdom", "currency": "GBP"},
        "JP": {"name": "Japan", "currency": "JPY"},
        "CN": {"name": "China", "currency": "CNY"},
    }

    PRODUCT_CATEGORIES: list[str] = list(_CATEGORY_PARAMS.keys())

    def __init__(
        self,
        country_code: str,
        lookback_years: int = 10,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.country_code = country_code.upper()
        self.lookback_years = lookback_years
        self.cache_dir = cache_dir or PROCESSED_DATA_DIR
        self.raw_dir = RAW_DATA_DIR

        if self.country_code not in self.SUPPORTED_COUNTRIES:
            raise ValueError(
                f"Unsupported country code '{country_code}'. "
                f"Choose from: {list(self.SUPPORTED_COUNTRIES)}"
            )

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self._start_date = (
            pd.Timestamp.today().normalize()
            - pd.DateOffset(years=self.lookback_years)
        ).replace(day=1)

        logger.info(
            "Initialized InflationDataPipeline for %s (lookback=%d yrs, from %s)",
            self.country_code,
            self.lookback_years,
            self._start_date.date(),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_path(self, artefact: str, *, raw: bool = False) -> Path:
        """Return a deterministic cache file path for a pipeline artefact."""
        base = self.raw_dir if raw else self.cache_dir
        return base / f"{self.country_code.lower()}_{artefact}.parquet"

    @staticmethod
    def _read_cache(path: Path) -> pd.DataFrame:
        """Load a cached dataframe from Parquet or CSV."""
        csv_path = path.with_suffix(".csv")
        if path.exists():
            return pd.read_parquet(path)
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for col in ("date", "week_end"):
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
            return df
        raise FileNotFoundError(path)

    @staticmethod
    def _write_cache(df: pd.DataFrame, path: Path) -> None:
        """Persist a dataframe to Parquet, falling back to CSV."""
        try:
            df.to_parquet(path, index=False)
        except ImportError:
            df.to_csv(path.with_suffix(".csv"), index=False)

    @staticmethod
    def _month_end(series: pd.Series) -> pd.Series:
        """Convert a datetime series to calendar month-end timestamps."""
        return pd.to_datetime(series).dt.to_period("M").dt.to_timestamp("M")

    def _filter_lookback(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """Restrict a dataframe to the configured lookback window."""
        out = df[df[date_col] >= self._start_date].copy()
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Official CPI (DBnomics / IMF)
    # ------------------------------------------------------------------

    @staticmethod
    def _finalize_cpi_index(df: pd.DataFrame) -> pd.DataFrame:
        """Add MoM/YoY percent changes to a monthly CPI index frame."""
        out = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").copy()
        out["cpi_mom_pct"] = out["cpi_index"].pct_change() * 100.0
        out["cpi_yoy_pct"] = out["cpi_index"].pct_change(12) * 100.0
        return out.dropna(subset=["cpi_yoy_pct"]).reset_index(drop=True)

    @staticmethod
    def _parse_cpi_index(raw: pd.DataFrame) -> pd.DataFrame:
        """Normalize a period/value CPI response into a standard monthly frame."""
        df = (
            raw[["period", "value"]]
            .rename(columns={"period": "date", "value": "cpi_index"})
            .copy()
        )
        df["date"] = pd.to_datetime(df["date"])
        df["cpi_index"] = pd.to_numeric(df["cpi_index"], errors="coerce")
        df = df.dropna(subset=["cpi_index"]).sort_values("date")
        df["date"] = InflationDataPipeline._month_end(df["date"])
        return InflationDataPipeline._finalize_cpi_index(df)

    def _cpi_stale_threshold(self) -> pd.Timestamp:
        """Month-end before which cached CPI is considered outdated."""
        return (
            pd.Timestamp.today().normalize() - pd.DateOffset(months=2)
        ).to_period("M").to_timestamp("M")

    def _cache_is_stale(self, df: pd.DataFrame) -> bool:
        if df.empty:
            return True
        return pd.Timestamp(df["date"].max()) < self._cpi_stale_threshold()

    @staticmethod
    def _splice_cpi_history(
        history: pd.DataFrame,
        recent: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Prepend longer history and append a more recent tail, rebasing levels at
        the splice so the index is continuous.
        """
        hist = history.sort_values("date").copy()
        tail = recent.sort_values("date").copy()
        cutoff = tail["date"].min()
        hist_part = hist[hist["date"] < cutoff]
        if hist_part.empty:
            combined = tail
        else:
            scale = hist_part["cpi_index"].iloc[-1] / tail["cpi_index"].iloc[0]
            tail_scaled = tail.copy()
            tail_scaled["cpi_index"] = tail_scaled["cpi_index"] * scale
            combined = pd.concat([hist_part, tail_scaled], ignore_index=True)
        return InflationDataPipeline._finalize_cpi_index(combined)

    def _select_best_cpi(self, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Pick the freshest CPI series and optionally splice older history."""
        if not sources:
            raise RuntimeError(f"No CPI sources returned data for {self.country_code}.")

        priority = _CPI_SOURCE_ORDER.get(
            self.country_code, ["imf"]
        )

        def rank(name: str, frame: pd.DataFrame) -> tuple:
            try:
                prio = priority.index(name)
            except ValueError:
                prio = len(priority)
            return (frame["date"].max(), -prio, len(frame))

        ordered = sorted(sources.items(), key=lambda kv: rank(kv[0], kv[1]), reverse=True)
        best_name, best_df = ordered[0]
        logger.info(
            "Selected CPI source '%s' for %s (last=%s, n=%d)",
            best_name,
            self.country_code,
            best_df["date"].max().date(),
            len(best_df),
        )

        if len(ordered) < 2:
            return best_df

        for alt_name, alt_df in ordered[1:]:
            if alt_df["date"].min() < best_df["date"].min() and len(alt_df) > len(best_df):
                logger.info(
                    "Splicing CPI history from '%s' before '%s'",
                    alt_name,
                    best_name,
                )
                return self._splice_cpi_history(alt_df, best_df)

        return best_df

    def _fetch_cpi_dbnomics_rest(
        self,
        provider: str,
        dataset: str,
        series_code: str,
    ) -> pd.DataFrame:
        """
        Fallback fetch via the DBnomics REST API (direct HTTP).

        DBnomics v22 returns observations as parallel ``period`` / ``value`` arrays
        on each series document (not under ``observations.periods``).
        """
        url = (
            f"https://api.db.nomics.world/v22/series/"
            f"{provider}/{dataset}/{series_code}?observations=1"
        )
        response = requests.get(url, timeout=_DBNOMICS_TIMEOUT_SEC)
        response.raise_for_status()
        payload = response.json()

        series_block = payload.get("series", {})
        docs = series_block.get("docs", [series_block])
        if not docs:
            raise ValueError(f"No series document in REST response for {series_code}.")

        doc = docs[0]
        periods = doc.get("period") or doc.get("periods") or []
        values = doc.get("value") or doc.get("values") or []

        if not periods or not values:
            raise ValueError(f"No observations in REST response for {series_code}.")

        return pd.DataFrame({"period": periods, "value": values})

    def _fetch_cpi_dbnomics_series(
        self,
        provider: str,
        dataset: str,
        series_code: str,
    ) -> pd.DataFrame:
        """Fetch a CPI series from DBnomics (client, then REST)."""
        last_error: Optional[Exception] = None

        for attempt in range(1, _DBNOMICS_MAX_RETRIES + 1):
            try:
                from dbnomics import fetch_series

                raw = fetch_series(
                    provider,
                    dataset,
                    series_code,
                    timeout=_DBNOMICS_TIMEOUT_SEC,
                )
                if raw.empty:
                    raise ValueError("Empty CPI response.")
                return self._parse_cpi_index(raw)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "dbnomics client failed for %s/%s/%s: %s",
                    provider,
                    dataset,
                    series_code,
                    exc,
                )

            try:
                raw = self._fetch_cpi_dbnomics_rest(provider, dataset, series_code)
                return self._parse_cpi_index(raw)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "DBnomics REST failed for %s/%s/%s: %s",
                    provider,
                    dataset,
                    series_code,
                    exc,
                )

            if attempt < _DBNOMICS_MAX_RETRIES:
                time.sleep(2 ** attempt)

        raise RuntimeError(
            f"DBnomics fetch failed for {provider}/{dataset}/{series_code}: {last_error}"
        ) from last_error

    def _fetch_cpi_imf(self) -> pd.DataFrame:
        """IMF monthly all-items CPI via DBnomics (baseline for all countries)."""
        series_code = _DBNOMICS_SERIES_TEMPLATE.format(country=self.country_code)
        return self._fetch_cpi_dbnomics_series(
            _DBNOMICS_PROVIDER,
            _DBNOMICS_DATASET,
            series_code,
        )

    def _fetch_cpi_bls(self) -> pd.DataFrame:
        """US CPI-U from the BLS public API (through current release month)."""
        if self.country_code != "US":
            raise ValueError("BLS CPI is only available for US.")

        start_year = int(self._start_date.year)
        end_year = int(pd.Timestamp.today().year)
        payload = {
            "seriesid": [_BLS_SERIES_ID],
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
        response = requests.post(_BLS_API_URL, json=payload, timeout=60)
        response.raise_for_status()
        body = response.json()
        if body.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError(f"BLS API error: {body.get('message', body)}")

        rows = body["Results"]["series"][0]["data"]
        records = []
        for row in rows:
            raw_value = str(row.get("value", "")).strip()
            if not raw_value or raw_value in {"-", "null", "NaN"}:
                continue
            try:
                value = float(raw_value)
            except ValueError:
                logger.debug("Skipping BLS row with non-numeric value: %s", row)
                continue
            year = int(row["year"])
            month = int(row["period"].replace("M", ""))
            records.append(
                {
                    "period": f"{year}-{month:02d}",
                    "value": value,
                }
            )

        raw = pd.DataFrame(records)
        logger.info("BLS CPI: %d months (%s–%s)", len(raw), start_year, end_year)
        return self._parse_cpi_index(raw)

    def _fetch_cpi_eurostat(self) -> pd.DataFrame:
        """Eurostat HICP all-items index (Germany — monthly through latest release)."""
        geo = _EUROSTAT_GEO.get(self.country_code)
        if not geo:
            raise ValueError(f"No Eurostat geo mapping for {self.country_code}.")

        months_back = max(24, self.lookback_years * 12 + 12)
        params = {
            "format": "JSON",
            "geo": geo,
            "coicop": "CP00",
            "unit": "I15",
            "lastTimePeriod": months_back,
        }
        response = requests.get(_EUROSTAT_HICP_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()

        time_dim = payload["dimension"]["time"]["category"]
        labels = time_dim["label"]
        periods = [labels[key] for key in time_dim["index"]]
        values = [payload["value"][str(i)] for i in range(len(periods))]

        raw = pd.DataFrame({"period": periods, "value": values})
        logger.info(
            "Eurostat HICP (%s): %d months, last=%s",
            geo,
            len(raw),
            periods[-1] if periods else "n/a",
        )
        return self._parse_cpi_index(raw)

    def _fetch_cpi_ons(self) -> pd.DataFrame:
        """UK CPI all-items from ONS via DBnomics."""
        provider, dataset, series_code = _DBNOMICS_NATIONAL_CPI["GB"]
        return self._fetch_cpi_dbnomics_series(provider, dataset, series_code)

    def _fetch_cpi_statjp(self) -> pd.DataFrame:
        """Japan CPI all-items from Statistics Bureau via DBnomics."""
        provider, dataset, series_code = _DBNOMICS_NATIONAL_CPI["JP"]
        return self._fetch_cpi_dbnomics_series(provider, dataset, series_code)

    def _fetch_cpi_mospi(self) -> pd.DataFrame:
        """India CPI from MoSPI e-Sankhyiki (optional; network-dependent)."""
        if self.country_code != "IN":
            raise ValueError("MoSPI CPI is only available for IN.")

        try:
            import esankhyiki
        except ImportError as exc:
            raise RuntimeError("esankhyiki package not installed.") from exc

        end_year = int(pd.Timestamp.today().year)
        start_year = int(self._start_date.year)
        frames = []
        for year in range(start_year, end_year + 1):
            chunk = esankhyiki.get_data(
                "CPI",
                {"base_year": "2012", "year": str(year), "series": "Current"},
                format="df",
            )
            if chunk is not None and not chunk.empty:
                frames.append(chunk)

        if not frames:
            raise ValueError("MoSPI returned no CPI rows.")

        raw = pd.concat(frames, ignore_index=True)
        date_col = next(
            (c for c in raw.columns if c.lower() in ("date", "month", "period")),
            raw.columns[0],
        )
        value_col = next(
            (c for c in raw.columns if "index" in c.lower() or c.lower() == "value"),
            raw.columns[-1],
        )
        parsed = raw.rename(columns={date_col: "period", value_col: "value"})
        logger.info("MoSPI CPI: %d rows", len(parsed))
        return self._parse_cpi_index(parsed[["period", "value"]])

    def _fetch_all_cpi_sources(self) -> dict[str, pd.DataFrame]:
        """Fetch CPI from every configured source for this country."""
        fetchers: dict[str, Any] = {
            "imf": self._fetch_cpi_imf,
            "bls": self._fetch_cpi_bls,
            "eurostat": self._fetch_cpi_eurostat,
            "ons": self._fetch_cpi_ons,
            "statjp": self._fetch_cpi_statjp,
            "mospi": self._fetch_cpi_mospi,
        }
        sources: dict[str, pd.DataFrame] = {}

        for name in _CPI_SOURCE_ORDER.get(self.country_code, ["imf"]):
            fetcher = fetchers.get(name)
            if fetcher is None:
                continue
            try:
                logger.info("Fetching CPI for %s via %s", self.country_code, name)
                sources[name] = fetcher()
            except Exception as exc:
                logger.warning(
                    "CPI source '%s' unavailable for %s: %s",
                    name,
                    self.country_code,
                    exc,
                )

        return sources

    def fetch_official_cpi(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Fetch historical monthly CPI using the freshest official source per country.

        IMF DBnomics (``M.{CC}.PCPI_IX``) is the baseline but often stops around
        mid-2025.  Supplemental national feeds extend through the latest release:

        - **US** — BLS public API (through current month)
        - **DE** — Eurostat HICP
        - **GB** — ONS via DBnomics (``D7BT.M``)
        - **JP** — Statistics Japan via DBnomics (``CPIm/001``)
        - **IN** — IMF; MoSPI e-Sankhyiki when reachable
        - **CN** — IMF (NBS blocked on many networks)

        Parameters
        ----------
        force_refresh : bool
            When ``True``, bypass the on-disk cache and re-query all sources.

        Returns
        -------
        pd.DataFrame
            Columns: ``date`` (month-end), ``cpi_index``, ``cpi_mom_pct``,
            ``cpi_yoy_pct``.
        """
        cache_file = self._cache_path("cpi_monthly", raw=True)
        csv_cache = cache_file.with_suffix(".csv")

        if not force_refresh and (cache_file.exists() or csv_cache.exists()):
            logger.info("Loading cached CPI from %s", cache_file)
            df = self._read_cache(cache_file)
            if not self._cache_is_stale(df):
                return self._filter_lookback(df)
            logger.info(
                "Cached CPI for %s is stale (last=%s); refreshing from APIs",
                self.country_code,
                df["date"].max().date(),
            )
            force_refresh = True

        sources = self._fetch_all_cpi_sources()
        df = self._select_best_cpi(sources)
        self._write_cache(df, cache_file)
        logger.info(
            "Cached %d CPI observations for %s to %s (last=%s)",
            len(df),
            self.country_code,
            cache_file,
            df["date"].max().date(),
        )

        return self._filter_lookback(df)

    # ------------------------------------------------------------------
    # 2. Exchange rates (yfinance)
    # ------------------------------------------------------------------

    def fetch_exchange_rates(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Fetch daily FX rates via yfinance for currency normalization.

        Rates are expressed as **local currency per 1 USD** (e.g. INR/USD ≈ 83).

        Parameters
        ----------
        force_refresh : bool
            When ``True``, bypass the on-disk cache and re-download from Yahoo.

        Returns
        -------
        pd.DataFrame
            Columns: ``date``, ``fx_rate``, ``fx_return_pct``.
        """
        cache_file = self._cache_path("fx_daily", raw=True)

        csv_cache = cache_file.with_suffix(".csv")
        if not force_refresh and (cache_file.exists() or csv_cache.exists()):
            logger.info("Loading cached FX from %s", cache_file)
            df = self._read_cache(cache_file)
            return self._filter_lookback(df)

        fx_cfg = _FX_CONFIG[self.country_code]
        end_date = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)

        if fx_cfg["ticker"] is None:
            # USD numéraire — flat unit rate across the lookback window.
            dates = pd.date_range(self._start_date, end_date, freq="D")
            df = pd.DataFrame({"date": dates, "fx_rate": 1.0})
        else:
            ticker = fx_cfg["ticker"]
            logger.info("Downloading FX %s via yfinance", ticker)

            downloaded = yf.download(
                ticker,
                start=self._start_date.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                progress=False,
                auto_adjust=True,
            )

            if downloaded.empty:
                raise RuntimeError(f"yfinance returned no FX data for {ticker}.")

            # yfinance >= 0.2 may return MultiIndex columns for single tickers.
            if isinstance(downloaded.columns, pd.MultiIndex):
                close = downloaded["Close"].iloc[:, 0]
            else:
                close = downloaded["Close"]

            fx_rate = close.copy()
            if fx_cfg["invert"]:
                fx_rate = 1.0 / fx_rate

            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(fx_rate.index).normalize(),
                    "fx_rate": fx_rate.values.astype(float),
                }
            )

        df = df.sort_values("date").dropna(subset=["fx_rate"])
        df["fx_return_pct"] = df["fx_rate"].pct_change() * 100.0
        df = df.reset_index(drop=True)

        self._write_cache(df, cache_file)
        logger.info("Cached %d FX observations to %s", len(df), cache_file)

        return self._filter_lookback(df)

    def normalize_cpi_to_usd(
        self,
        cpi: pd.DataFrame,
        fx: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Express the monthly CPI index in USD-normalized terms using daily FX.

        This removes international currency movement from the official index so
        that cross-border e-commerce price comparisons are on a common scale.

        Returns
        -------
        pd.DataFrame
            Copy of ``cpi`` with an added ``cpi_index_usd_norm`` column.
        """
        out = cpi.copy()
        fx_monthly = (
            fx.set_index("date")["fx_rate"]
            .resample("ME")
            .mean()
            .reset_index()
        )
        fx_monthly.columns = ["date", "fx_rate_monthly_avg"]

        out = out.merge(fx_monthly, on="date", how="left")
        out["fx_rate_monthly_avg"] = out["fx_rate_monthly_avg"].ffill().bfill()

        # Scale CPI so that FX movements are netted out relative to the first obs.
        base_fx = out["fx_rate_monthly_avg"].iloc[0]
        out["cpi_index_usd_norm"] = (
            out["cpi_index"] * (base_fx / out["fx_rate_monthly_avg"])
        )
        return out

    # ------------------------------------------------------------------
    # 3. Synthetic digital e-commerce price index
    # ------------------------------------------------------------------

    def generate_digital_price_index(
        self,
        cpi: pd.DataFrame,
        fx: pd.DataFrame,
        lead_lag_days: tuple[int, int] = (14, 28),
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generate synthetic daily e-commerce price indices by product category.

        The generator embeds a structural **lead-time lag**: digital prices
        react to latent inflation shocks ``lead_lag_days`` *before* those
        shocks appear in the official monthly CPI.  This creates a realistic
        predictive relationship for nowcasting models.

        Mechanism
        ---------
        1. Expand monthly CPI MoM inflation to a daily step function.
        2. Shift the driver forward by ``lead_lag`` days so digital prices
           "see" inflation before it hits official statistics.
        3. Add category-specific betas, AR(1) noise, and FX pass-through.
        4. Integrate daily returns into price indices (base = 100).

        Parameters
        ----------
        cpi : pd.DataFrame
            Output of ``fetch_official_cpi``.
        fx : pd.DataFrame
            Output of ``fetch_exchange_rates``.
        lead_lag_days : tuple[int, int]
            Min / max lead lag (days) between digital prices and CPI.
        seed : int
            Random seed for reproducible synthetic series.

        Returns
        -------
        pd.DataFrame
            Wide format: ``date`` plus one column per product category
            containing the daily ``price_index`` level.
        """
        min_lag, max_lag = lead_lag_days
        if min_lag > max_lag:
            raise ValueError(f"min_lag ({min_lag}) must be <= max_lag ({max_lag}).")

        # Use the midpoint lag as the structural lead; jitter per category below.
        base_lag = int(round((min_lag + max_lag) / 2))

        rng = np.random.default_rng(seed + hash(self.country_code) % 10_000)

        daily_start = pd.Timestamp(cpi["date"].min()).replace(day=1)
        daily_end = pd.Timestamp.today().normalize()
        daily_dates = pd.date_range(daily_start, daily_end, freq="D")

        # --- Build daily CPI inflation driver (step function from monthly MoM) ---
        cpi_driver = cpi[["date", "cpi_mom_pct", "cpi_yoy_pct"]].copy()
        cpi_driver = cpi_driver.set_index("date").reindex(daily_dates, method="ffill")
        cpi_driver.index.name = "date"
        cpi_driver = cpi_driver.reset_index()

        # Align FX to the daily grid.
        fx_daily = (
            fx.set_index("date")[["fx_rate", "fx_return_pct"]]
            .reindex(daily_dates, method="ffill")
            .reset_index()
            .rename(columns={"index": "date"})
        )
        if "date" not in fx_daily.columns:
            fx_daily = fx_daily.rename(columns={fx_daily.columns[0]: "date"})

        # --- Lead-lagged inflation driver ---
        # Digital prices at day t respond to CPI inflation that will be
        # *published* ~``base_lag`` days later (digital leads official CPI).
        driver = cpi_driver["cpi_mom_pct"].shift(-base_lag)

        # Fill the tail (current unreleased month) with the latest YoY-implied MoM.
        last_mom = cpi_driver["cpi_mom_pct"].dropna().iloc[-1]
        driver = driver.fillna(last_mom)

        # Convert MoM percent to approximate daily log-return contribution.
        daily_driver = driver / 30.0

        records: dict[str, np.ndarray] = {"date": daily_dates}

        for i, category in enumerate(self.PRODUCT_CATEGORIES):
            params = _CATEGORY_PARAMS[category]

            # Per-category lag jitter inside [min_lag, max_lag].
            cat_lag = int(rng.integers(min_lag, max_lag + 1))
            cat_driver = cpi_driver["cpi_mom_pct"].shift(-cat_lag).fillna(last_mom) / 30.0

            # AR(1) idiosyncratic noise (category-specific high-frequency variation).
            noise = np.zeros(len(daily_dates))
            sigma = params["volatility"] / np.sqrt(252)  # daily fraction
            innovations = rng.normal(0, sigma, size=len(daily_dates))
            ar_phi = 0.55
            for t in range(1, len(noise)):
                noise[t] = ar_phi * noise[t - 1] + innovations[t]

            # Cross-border FX pass-through (import-heavy categories react more).
            fx_component = (
                fx_daily["fx_return_pct"].fillna(0).values
                * params["fx_elasticity"]
            )

            # Daily percent change in the digital price index (arithmetic).
            daily_pct = (
                params["beta"] * cat_driver.values
                + noise * 100.0
                + fx_component
            )
            daily_pct = np.clip(daily_pct, -0.75, 0.75)

            # Integrate into a price index rebased to 100 at start.
            price_index = 100.0 * np.cumprod(1.0 + daily_pct / 100.0)

            records[category] = price_index

        daily_prices = pd.DataFrame(records)
        daily_prices["composite"] = daily_prices[self.PRODUCT_CATEGORIES].mean(axis=1)

        logger.info(
            "Generated synthetic digital prices: %d days × %d categories "
            "(lead lag %d–%d days, base=%d)",
            len(daily_prices),
            len(self.PRODUCT_CATEGORIES),
            min_lag,
            max_lag,
            base_lag,
        )
        return daily_prices

    # ------------------------------------------------------------------
    # 4. Weekly geometric smoothing
    # ------------------------------------------------------------------

    @staticmethod
    def compute_weekly_geometric_average(
        daily_prices: pd.DataFrame,
        window_days: int = 7,
    ) -> pd.DataFrame:
        """
        Smooth daily price indices into weekly vectors using a moving
        geometric average (robust to outlier daily spikes).

        A geometric mean is preferred over an arithmetic mean for price
        indices because it preserves multiplicative compounding structure.

        Parameters
        ----------
        daily_prices : pd.DataFrame
            Wide-format daily prices (``date`` + category columns).
        window_days : int
            Rolling window width in calendar days (default 7).

        Returns
        -------
        pd.DataFrame
            Weekly series (Fridays) with geometrically smoothed price indices
            and derived ``*_yoy_pct`` / ``*_wow_pct`` change columns.
        """
        price_cols = [
            c for c in daily_prices.columns if c not in ("date", "composite")
        ]
        if "composite" in daily_prices.columns:
            price_cols = price_cols + ["composite"]

        df = daily_prices.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")

        # Moving geometric average: exp(mean(log(price))).
        log_prices = np.log(df[price_cols].clip(lower=1e-6))
        smoothed_log = log_prices.rolling(window=window_days, min_periods=1).mean()
        smoothed = np.exp(smoothed_log)

        # Resample to week-ending Friday.
        weekly = smoothed.resample("W-FRI").last().dropna(how="all")

        weekly = weekly.reset_index().rename(columns={"date": "week_end"})
        weekly["week_end"] = pd.to_datetime(weekly["week_end"])

        # Week-over-week and year-over-year percent changes per category.
        for col in price_cols:
            weekly[f"{col}_wow_pct"] = weekly[col].pct_change() * 100.0
            weekly[f"{col}_yoy_pct"] = weekly[col].pct_change(52) * 100.0

        logger.info(
            "Computed weekly geometric averages: %d weeks, window=%d days",
            len(weekly),
            window_days,
        )
        return weekly

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    def run(
        self,
        force_refresh: bool = False,
        lead_lag_days: tuple[int, int] = (14, 28),
        seed: int = 42,
    ) -> dict[str, pd.DataFrame]:
        """
        Execute the full pipeline and return all artefacts.

        Parameters
        ----------
        force_refresh : bool
            Re-download CPI and FX even if cached files exist.
        lead_lag_days : tuple[int, int]
            Forwarded to ``generate_digital_price_index``.
        seed : int
            Random seed for the synthetic digital price generator.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys: ``cpi``, ``fx``, ``daily_digital``, ``weekly_digital``.
        """
        logger.info("Running full pipeline for %s", self.country_code)

        cpi = self.fetch_official_cpi(force_refresh=force_refresh)
        fx = self.fetch_exchange_rates(force_refresh=force_refresh)
        cpi = self.normalize_cpi_to_usd(cpi, fx)

        daily_digital = self.generate_digital_price_index(
            cpi=cpi,
            fx=fx,
            lead_lag_days=lead_lag_days,
            seed=seed,
        )
        weekly_digital = self.compute_weekly_geometric_average(daily_digital)

        # Persist processed outputs for downstream analytics / modeling.
        self._write_cache(cpi, self._cache_path("cpi_processed"))
        self._write_cache(fx, self._cache_path("fx_processed"))
        self._write_cache(daily_digital, self._cache_path("digital_daily"))
        self._write_cache(weekly_digital, self._cache_path("digital_weekly"))

        artefacts = {
            "cpi": cpi,
            "fx": fx,
            "daily_digital": daily_digital,
            "weekly_digital": weekly_digital,
        }

        logger.info(
            "Pipeline complete — CPI: %d months, FX: %d days, "
            "Digital: %d days / %d weeks",
            len(cpi),
            len(fx),
            len(daily_digital),
            len(weekly_digital),
        )
        return artefacts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    pipeline = InflationDataPipeline("US", lookback_years=5)
    results = pipeline.run(force_refresh=False)

    print("\n=== CPI (last 5 rows) ===")
    print(results["cpi"].tail())

    print("\n=== FX (last 5 rows) ===")
    print(results["fx"].tail())

    print("\n=== Daily Digital (last 5 rows) ===")
    print(results["daily_digital"].tail())

    print("\n=== Weekly Digital (last 5 rows) ===")
    print(results["weekly_digital"].tail())
