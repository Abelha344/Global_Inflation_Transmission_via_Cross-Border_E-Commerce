"""
app.py
======

Streamlit dashboard for Global Inflation Transmission via Cross-Border
E-Commerce.

Launched with::

    streamlit run app.py
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import InflationDataPipeline

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Global Inflation Nowcast",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
COUNTRY_OPTIONS: dict[str, str] = {
    "US": "United States",
    "DE": "Germany",
    "IN": "India",
    "GB": "United Kingdom",
    "JP": "Japan",
    "CN": "China",
}

MODEL_OPTIONS: list[str] = ["LightGBM", "LSTM", "TFT"]

PRODUCT_CATEGORIES: list[str] = [
    "Electronics",
    "Apparel",
    "Household Goods",
]

LEAD_LAG_DAYS: tuple[int, int] = (14, 28)
LOOKBACK_YEARS: int = 5


# ---------------------------------------------------------------------------
# Data loading & metric helpers
# ---------------------------------------------------------------------------
def _cpi_cache_revision(country_code: str) -> str:
    """Cache-bust key fragment from on-disk CPI artefact freshness."""
    from src.data_pipeline import RAW_DATA_DIR

    stem = f"{country_code.lower()}_cpi_monthly"
    for path in (RAW_DATA_DIR / f"{stem}.parquet", RAW_DATA_DIR / f"{stem}.csv"):
        if path.exists():
            try:
                df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
                if "date" in df.columns and not df.empty:
                    return str(pd.to_datetime(df["date"]).max().date())
            except Exception:
                return str(path.stat().st_mtime)
    return "none"


@st.cache_data(show_spinner=False, ttl=3600)
def load_pipeline_data(
    country_code: str,
    lookback_years: int,
    seed: int,
    force_refresh: bool,
    cpi_revision: str,
) -> dict[str, pd.DataFrame]:
    """Run the inflation data pipeline and cache results for one hour."""
    del cpi_revision  # used only to invalidate Streamlit cache when CPI file updates
    pipeline = InflationDataPipeline(country_code, lookback_years=lookback_years)
    return pipeline.run(
        force_refresh=force_refresh,
        lead_lag_days=LEAD_LAG_DAYS,
        seed=seed,
    )


def _model_seed(model_name: str) -> int:
    """Deterministic seed per model (placeholder until Phase 4 models ship)."""
    return 42 + sum(ord(c) for c in model_name) % 10_000


def estimate_transmission_lag_days(
    cpi: pd.DataFrame,
    weekly_digital: pd.DataFrame,
    max_lag_weeks: int = 8,
) -> int:
    """
    Estimate digital→CPI transmission lag via cross-correlation.

    Uses weekly digital ``composite_wow_pct`` against monthly CPI MoM inflation
    forward-filled to weekly frequency.  Full DTW analysis arrives in Phase 3.
    """
    if cpi.empty or weekly_digital.empty:
        return int(round(sum(LEAD_LAG_DAYS) / 2))

    cpi_m = cpi[["date", "cpi_mom_pct"]].copy()
    cpi_m["date"] = pd.to_datetime(cpi_m["date"])

    weekly = weekly_digital[["week_end", "composite_wow_pct"]].copy()
    weekly["week_end"] = pd.to_datetime(weekly["week_end"])

    merged = weekly.merge(
        cpi_m,
        left_on="week_end",
        right_on="date",
        how="left",
    )
    merged["cpi_mom_pct"] = merged["cpi_mom_pct"].ffill().bfill()

    digital = merged["composite_wow_pct"].dropna().values
    official = merged["cpi_mom_pct"].dropna().values
    n = min(len(digital), len(official))

    if n < 12:
        return int(round(sum(LEAD_LAG_DAYS) / 2))

    digital = digital[-n:]
    official = official[-n:]
    digital = digital - np.mean(digital)
    official = official - np.mean(official)

    best_lag_weeks = 0
    best_corr = -np.inf
    for lag in range(0, min(max_lag_weeks + 1, n // 2)):
        d = digital[: n - lag]
        o = official[lag:]
        if len(d) < 6:
            continue
        corr = np.corrcoef(d, o)[0, 1]
        if np.isfinite(corr) and corr > best_corr:
            best_corr = corr
            best_lag_weeks = lag

    return int(best_lag_weeks * 7)


def build_nowcast_series(
    cpi: pd.DataFrame,
    weekly_digital: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a combined frame for charting official CPI YoY vs digital nowcast YoY.

    The digital nowcast anchors to the latest available official CPI at each
    week, then applies a damped high-frequency momentum adjustment.  The line
    extends through the current unreleased month.
    """
    cpi_sorted = cpi.sort_values("date").copy()
    cpi_chart = cpi_sorted[["date", "cpi_yoy_pct"]].rename(
        columns={"cpi_yoy_pct": "official_yoy_pct"}
    )
    cpi_chart["date"] = pd.to_datetime(cpi_chart["date"])

    weekly = weekly_digital[["week_end", "composite_wow_pct"]].copy()
    weekly["week_end"] = pd.to_datetime(weekly["week_end"])

    base_yoy: list[float] = []
    for week_end in weekly["week_end"]:
        mask = cpi_sorted["date"] <= week_end
        if mask.any():
            base_yoy.append(float(cpi_sorted.loc[mask, "cpi_yoy_pct"].iloc[-1]))
        else:
            base_yoy.append(float(cpi_sorted["cpi_yoy_pct"].iloc[0]))

    weekly["base_yoy"] = base_yoy
    weekly["momentum"] = (
        weekly["composite_wow_pct"].rolling(4, min_periods=1).mean().fillna(0.0)
    )
    weekly["nowcast_yoy_pct"] = weekly["base_yoy"] + weekly["momentum"] * 1.25

    digital_chart = weekly[["week_end", "nowcast_yoy_pct"]].rename(
        columns={"week_end": "date"}
    )

    return cpi_chart, digital_chart


def compute_category_contributions(weekly_digital: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose the latest weekly inflation shift by product category.

    Each category's contribution is its WoW change weighted by its share of
    the total absolute movement (a simple Shapley-style attribution).
    """
    if weekly_digital.empty:
        return pd.DataFrame(columns=["category", "contribution_pct"])

    latest = weekly_digital.iloc[-1]
    contributions: list[dict[str, Any]] = []

    wow_values = {
        cat: float(latest.get(f"{cat}_wow_pct", 0.0) or 0.0)
        for cat in PRODUCT_CATEGORIES
    }
    total_abs = sum(abs(v) for v in wow_values.values()) or 1.0

    for cat, wow in wow_values.items():
        contributions.append(
            {
                "category": cat,
                "wow_pct": wow,
                "contribution_pct": (abs(wow) / total_abs) * 100.0 * np.sign(wow),
            }
        )

    return pd.DataFrame(contributions)


def compute_dashboard_metrics(
    cpi: pd.DataFrame,
    weekly_digital: pd.DataFrame,
) -> dict[str, Any]:
    """Derive KPI values from pipeline outputs (proxy until Phase 4 models)."""
    latest_cpi = cpi.iloc[-1]
    latest_week = weekly_digital.iloc[-1]
    prev_week = weekly_digital.iloc[-2] if len(weekly_digital) > 1 else latest_week

    # Anchor to last official CPI YoY; adjust by recent digital weekly momentum.
    # Full model inference replaces this in Phase 4.
    last_official_yoy = float(latest_cpi["cpi_yoy_pct"])
    weekly_shift = float(latest_week.get("composite_wow_pct", np.nan))
    recent_momentum = float(weekly_digital["composite_wow_pct"].tail(4).mean())
    predicted_inflation = last_official_yoy + recent_momentum * 1.25

    # Revision vs prior week nowcast level.
    nowcast_revision = float(
        latest_week.get("composite_yoy_pct", 0) - prev_week.get("composite_yoy_pct", 0)
    )

    transmission_lag = estimate_transmission_lag_days(cpi, weekly_digital)

    return {
        "predicted_inflation_pct": predicted_inflation,
        "weekly_shift_pct": weekly_shift,
        "nowcast_revision_pct": nowcast_revision,
        "transmission_lag_days": transmission_lag,
        "last_official_cpi_date": pd.to_datetime(latest_cpi["date"]),
        "last_official_cpi_yoy": float(latest_cpi["cpi_yoy_pct"]),
        "latest_week_end": pd.to_datetime(latest_week["week_end"]),
    }


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def _on_country_change() -> None:
    """Streamlit callback: queue a pipeline run when the country selectbox changes."""
    if st.session_state.get("auto_load", True):
        st.session_state["run_pipeline"] = True


def _on_model_change() -> None:
    """Re-run pipeline when the model changes (metrics depend on model seed)."""
    if st.session_state.get("auto_load", True):
        st.session_state["run_pipeline"] = True


def render_sidebar() -> tuple[str, str, bool, bool]:
    """Render sidebar controls."""
    st.sidebar.title("⚙️ Configuration")

    auto_load = st.sidebar.checkbox(
        "Auto-load on country change",
        value=True,
        key="auto_load",
        help="Automatically refresh data when you switch countries.",
    )

    country_code = st.sidebar.selectbox(
        "Country",
        options=list(COUNTRY_OPTIONS.keys()),
        format_func=lambda code: f"{COUNTRY_OPTIONS[code]} ({code})",
        key="country_selector",
        on_change=_on_country_change,
    )

    model_name = st.sidebar.selectbox(
        "Forecasting Model",
        options=MODEL_OPTIONS,
        key="model_selector",
        on_change=_on_model_change,
        help="Full ML inference arrives in Phase 4. Currently uses digital-index proxy.",
    )

    st.sidebar.markdown("---")
    force_run = st.sidebar.button(
        "🚀 Run Live Nowcast",
        type="primary",
        use_container_width=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Lookback: **{LOOKBACK_YEARS} years** · "
        f"Lead lag: **{LEAD_LAG_DAYS[0]}–{LEAD_LAG_DAYS[1]} days**"
    )

    return country_code, model_name, force_run, auto_load


def render_metric_cards(metrics: dict[str, Any], model_name: str) -> None:
    """Top-row KPI callout cards."""
    col1, col2, col3 = st.columns(3)

    pred = metrics["predicted_inflation_pct"]
    shift = metrics["weekly_shift_pct"]
    lag = metrics["transmission_lag_days"]

    with col1:
        st.metric(
            label="Predicted Inflation (Current Month)",
            value=f"{pred:.2f} %",
            help=(
                f"High-frequency nowcast proxy from the digital price index. "
                f"Full {model_name} inference in Phase 4."
            ),
        )
    with col2:
        st.metric(
            label="Weekly Shift",
            value=f"{shift:+.2f} %",
            delta=f"{metrics['nowcast_revision_pct']:+.2f} % vs prior week",
            delta_color="normal",
            help="Week-over-week change in the digital composite price index.",
        )
    with col3:
        st.metric(
            label="Transmission Lag",
            value=f"{lag} days",
            help="Estimated lag between digital price shocks and official CPI (cross-correlation).",
        )


def render_cpi_nowcast_chart(
    cpi_chart: pd.DataFrame,
    digital_chart: pd.DataFrame,
    metrics: dict[str, Any],
) -> None:
    """Interactive line chart: official CPI vs digital nowcast."""
    # Use ISO date strings — Plotly add_vline breaks with pandas Timestamp in
    # recent pandas versions when it tries to compute mean(x) internally.
    cpi_x = pd.to_datetime(cpi_chart["date"]).dt.strftime("%Y-%m-%d")
    digital_x = pd.to_datetime(digital_chart["date"]).dt.strftime("%Y-%m-%d")
    last_official = pd.Timestamp(metrics["last_official_cpi_date"]).strftime("%Y-%m-%d")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=cpi_x,
            y=cpi_chart["official_yoy_pct"],
            name="Official CPI (YoY %)",
            mode="lines",
            line=dict(color="#1f77b4", width=2.5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=digital_x,
            y=digital_chart["nowcast_yoy_pct"],
            name="Digital Nowcast (YoY %)",
            mode="lines",
            line=dict(color="#ff7f0e", width=2, dash="dot"),
        )
    )

    # Vertical marker at last official CPI release (add_shape avoids add_vline bug).
    fig.add_shape(
        type="line",
        x0=last_official,
        x1=last_official,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="gray", width=1, dash="dash"),
    )
    fig.add_annotation(
        x=last_official,
        y=1.02,
        yref="paper",
        text="Last official CPI",
        showarrow=False,
        font=dict(size=11, color="gray"),
        xanchor="left",
    )

    fig.update_layout(
        height=420,
        margin=dict(l=40, r=20, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Date",
        yaxis_title="Inflation (YoY %)",
        hovermode="x unified",
        template="plotly_white",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_category_bar_chart(contributions: pd.DataFrame) -> None:
    """Bar chart of category contributions to the current inflation shift."""
    if contributions.empty:
        st.info("No category data available.")
        return

    colors = [
        "#636EFA" if v >= 0 else "#EF553B"
        for v in contributions["contribution_pct"]
    ]

    fig = go.Figure(
        go.Bar(
            x=contributions["category"],
            y=contributions["contribution_pct"],
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in contributions["contribution_pct"]],
            textposition="outside",
        )
    )

    fig.update_layout(
        height=420,
        margin=dict(l=40, r=20, t=30, b=40),
        yaxis_title="Contribution to Weekly Shift (%)",
        xaxis_title="",
        template="plotly_white",
        showlegend=False,
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "WoW by category: "
        + " · ".join(
            f"**{row.category}** {row.wow_pct:+.2f}%"
            for row in contributions.itertuples()
        )
    )


def render_data_summary(
    artefacts: dict[str, pd.DataFrame],
    country_code: str,
) -> None:
    """Collapsible raw-data summary tables."""
    with st.expander("View pipeline data summary"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CPI months", len(artefacts["cpi"]))
        c2.metric("FX days", len(artefacts["fx"]))
        c3.metric("Digital days", len(artefacts["daily_digital"]))
        c4.metric("Digital weeks", len(artefacts["weekly_digital"]))

        tab_cpi, tab_digital = st.tabs(["Official CPI", "Weekly Digital Index"])
        with tab_cpi:
            st.dataframe(artefacts["cpi"].tail(12), use_container_width=True)
        with tab_digital:
            cols = ["week_end", "composite", "composite_wow_pct", "composite_yoy_pct"]
            cols += [c for c in PRODUCT_CATEGORIES if c in artefacts["weekly_digital"].columns]
            st.dataframe(
                artefacts["weekly_digital"][cols].tail(12),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Application entry point."""
    st.title("🌍 Global Inflation Transmission")
    st.caption(
        "Nowcasting official CPI using cross-border e-commerce digital price "
        "indices · Powered by open-source ML"
    )

    country_code, model_name, force_run, auto_load = render_sidebar()

    loaded_country = st.session_state.get("metrics_country")
    loaded_model = st.session_state.get("loaded_model")
    queued_run = st.session_state.pop("run_pipeline", False)

    should_run = (
        force_run
        or queued_run
        or (
            auto_load
            and (
                "artefacts" not in st.session_state
                or loaded_country != country_code
                or loaded_model != model_name
            )
        )
    )

    if should_run:
        st.session_state["status"] = "running"
        st.session_state.pop("error", None)

    # ------------------------------------------------------------------
    # Idle state — prompt user to run
    # ------------------------------------------------------------------
    if not should_run and "artefacts" not in st.session_state:
        st.markdown("---")
        st.info(
            "Select a country and click **🚀 Run Live Nowcast** to load data "
            "and generate the inflation nowcast."
        )
        st.caption(
            f"Selected: **{COUNTRY_OPTIONS[country_code]}** · "
            f"Model: **{model_name}** · Status: **Idle**"
        )
        return

    # ------------------------------------------------------------------
    # Execute pipeline
    # ------------------------------------------------------------------
    if should_run:
        with st.spinner(
            f"Fetching CPI & FX data for {COUNTRY_OPTIONS[country_code]}… "
            "First load may take 2–3 minutes."
        ):
            try:
                seed = _model_seed(model_name)
                artefacts = load_pipeline_data(
                    country_code,
                    LOOKBACK_YEARS,
                    seed,
                    force_refresh=force_run,
                    cpi_revision=_cpi_cache_revision(country_code),
                )
                st.session_state["artefacts"] = artefacts
                st.session_state["metrics_country"] = country_code
                st.session_state["loaded_model"] = model_name
                st.session_state["status"] = "complete"
            except Exception as exc:
                st.session_state["status"] = "error"
                st.session_state["error"] = str(exc)
                logger.exception("Pipeline failed for %s", country_code)

    # ------------------------------------------------------------------
    # Error state
    # ------------------------------------------------------------------
    if st.session_state.get("status") == "error":
        st.error(
            f"Pipeline failed for **{COUNTRY_OPTIONS[country_code]}**: "
            f"{st.session_state.get('error', 'Unknown error')}"
        )
        st.info(
            "Tip: DBnomics can be slow on first fetch. Wait a moment and click "
            "**Run Live Nowcast** again — successful downloads are cached locally."
        )
        return

    artefacts: Optional[dict[str, pd.DataFrame]] = st.session_state.get("artefacts")
    if artefacts is None:
        return

    if (
        st.session_state.get("metrics_country") != country_code
        and not should_run
        and not auto_load
    ):
        st.warning(
            f"Showing cached data for **"
            f"{COUNTRY_OPTIONS.get(st.session_state.get('metrics_country', ''), 'another country')}**. "
            f"Click **Run Live Nowcast** or enable **Auto-load on country change** "
            f"to load **{COUNTRY_OPTIONS[country_code]}**."
        )
        return

    cpi = artefacts["cpi"]
    weekly_digital = artefacts["weekly_digital"]

    metrics = compute_dashboard_metrics(cpi, weekly_digital)
    cpi_chart, digital_chart = build_nowcast_series(cpi, weekly_digital)
    contributions = compute_category_contributions(weekly_digital)

    # ------------------------------------------------------------------
    # Render dashboard
    # ------------------------------------------------------------------
    st.markdown("---")
    render_metric_cards(metrics, model_name)

    st.caption(
        f"Last official CPI: **{metrics['last_official_cpi_date']:%b %Y}** "
        f"({metrics['last_official_cpi_yoy']:.2f}% YoY) · "
        f"Digital nowcast through **{metrics['latest_week_end']:%d %b %Y}**"
    )

    st.markdown("---")
    chart_col, bar_col = st.columns([2, 1])

    with chart_col:
        st.subheader("Official CPI vs. Digital Nowcast")
        render_cpi_nowcast_chart(cpi_chart, digital_chart, metrics)

    with bar_col:
        st.subheader("Category Drivers")
        render_category_bar_chart(contributions)

    render_data_summary(artefacts, country_code)

    st.markdown("---")
    status_label = {
        "running": "Running…",
        "complete": "Complete ✓",
        "error": "Error",
    }.get(st.session_state.get("status", "idle"), "Idle")

    st.caption(
        f"Selected: **{COUNTRY_OPTIONS[country_code]}** · "
        f"Model: **{model_name}** (digital proxy) · "
        f"Status: **{status_label}**"
    )


if __name__ == "__main__":
    main()
