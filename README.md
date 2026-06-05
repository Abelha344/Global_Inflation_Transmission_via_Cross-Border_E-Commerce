# Global Inflation Transmission via Cross-Border E-Commerce

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: Research](https://img.shields.io/badge/license-research-lightgrey.svg)](#license)

A production-oriented data science system for **nowcasting official Consumer Price Index (CPI) inflation** using high-frequency digital e-commerce price signals — helping policymakers, researchers, and businesses see inflation trends **weeks before** official government releases.

**Author:** Abel  
**Version:** 0.1.0  
**Stack:** Python · Pandas · BLS · Eurostat · DBnomics · yfinance · Plotly · Streamlit

---

## Table of Contents

- [Overview](#overview)
- [Live Demo & Hosting](#live-demo--hosting)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Project Status](#project-status)
- [Supported Countries](#supported-countries)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dashboard Guide](#dashboard-guide)
- [Usage (Python API)](#usage-python-api)
- [Data Sources & External APIs](#data-sources--external-apis)
- [Methodology](#methodology)
- [Output Artefacts & Caching](#output-artefacts--caching)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Development Roadmap](#development-roadmap)
- [Limitations & Disclaimer](#limitations--disclaimer)
- [License](#license)
- [Contributing](#contributing)
- [Acknowledgments](#acknowledgments)

---

## Overview

### The problem: inflation data arrives too late

Inflation is one of the most closely watched macroeconomic indicators in the world. Central banks use it to set interest rates. Governments use it to adjust wages, pensions, and social benefits. Businesses use it to plan pricing, contracts, and inventory. Households use it to understand the real cost of living.

Yet the standard measure — the **Consumer Price Index (CPI)** — is published **monthly**, often with a **2–4 week delay** after the reference month ends. By the time official statistics confirm that inflation has risen or fallen, markets, firms, and policymakers have already been operating in the dark for weeks.

This **information lag** creates real costs:

| Stakeholder | Impact of delayed inflation data |
|---|---|
| **Central banks** | Monetary policy reacts after inflation shifts are already entrenched |
| **Businesses** | Pricing and procurement decisions lag actual cost pressures |
| **Investors** | Bond and equity markets price inflation surprises with a delay |
| **Households** | Real wage erosion becomes visible only after purchasing power has already fallen |
| **Researchers** | Macro models are calibrated on stale data during fast-moving episodes |

During volatile periods — supply-chain shocks, currency crises, or global commodity spikes — the gap between **what inflation actually is today** and **what the last CPI release says** can be large and economically meaningful.

---

### Why traditional CPI is slow by design

Official CPI is constructed through rigorous but time-consuming methods:

1. **Fixed baskets** — Statistical agencies survey a predefined set of goods and services.
2. **Manual collection** — Price collectors visit physical stores or call retailers on a set schedule.
3. **Quality adjustments** — Methodologists correct for product changes (e.g., a phone with more features).
4. **Publication pipelines** — Data must be validated, seasonally adjusted, and approved before release.

This process produces **accurate, auditable, and comparable** inflation statistics — but at the cost of **frequency and timeliness**. CPI tells you what inflation *was* last month, not what it *is* right now.

---

### The opportunity: digital prices move faster

Cross-border e-commerce has changed how prices are observed. Platforms like **Amazon**, **AliExpress**, and academic initiatives like the **[Billion Prices Project](https://www.billionpricesproject.com/)** collect **millions of online prices daily**, often across countries and categories, with minimal publication delay.

These digital price signals offer three advantages over traditional CPI:

| Property | Official CPI | Digital e-commerce prices |
|---|---|---|
| **Frequency** | Monthly | Daily or weekly |
| **Publication lag** | 2–4 weeks | Near real-time |
| **Cross-border coverage** | National baskets | Global supply chains visible |
| **Category granularity** | Aggregated indices | Electronics, apparel, household goods, etc. |

Research suggests that online prices can **lead** official inflation by **2–4 weeks**, because:

- E-commerce platforms adjust prices quickly to input costs, FX moves, and competitor pricing.
- Cross-border sellers pass through international cost shocks (shipping, tariffs, exchange rates) before they fully appear in domestic retail surveys.
- Digital goods categories (electronics, apparel) are highly traded and price-sensitive.

This project asks a practical question: **Can we use high-frequency digital price data to nowcast official CPI before it is published?**

---

### What "inflation transmission via cross-border e-commerce" means

Globalization links domestic inflation to international price movements. When the US dollar strengthens, imported electronics on AliExpress may become cheaper for European buyers — but domestic CPI may not reflect that for weeks. When shipping costs spike, online sellers often raise prices before brick-and-mortar retailers update shelf tags.

**Inflation transmission** refers to how price shocks in one market or channel (cross-border digital commerce) propagate into broader consumer inflation (official CPI). This project:

1. Tracks **category-level digital price indices** (Electronics, Apparel, Household Goods).
2. Normalizes for **exchange-rate movements** so international price shifts are not confused with domestic inflation.
3. Estimates the **transmission lag** — how many days or weeks digital prices lead official CPI.
4. Produces a **weekly nowcast** of the current month's inflation rate before the government release.

---

### What this project does

This repository implements an end-to-end **inflation nowcasting system** that:

1. **Ingests** official monthly CPI from **national statistical APIs** (BLS, Eurostat, ONS, Statistics Japan) with [DBnomics](https://db.nomics.world/) (IMF) as fallback, plus daily exchange rates from [yfinance](https://github.com/ranaroussi/yfinance) — free, no API keys.
2. **Builds** high-frequency digital price indices that structurally lead official CPI by 14–28 days (synthetic feed during development; live scraping planned).
3. **Tests** whether digital prices statistically predict official inflation *(Phase 3: ADF, Granger causality, Dynamic Time Warping)*.
4. **Forecasts** the current month's CPI using selectable ML models *(Phase 4: LightGBM, LSTM, Temporal Fusion Transformer)*.
5. **Visualizes** everything in an interactive **Streamlit dashboard** — predicted inflation, weekly shifts, transmission lag, and category-level drivers.

```
┌─────────────────────────────────────────────────────────────────┐
│  TODAY (unreleased month)                                       │
│                                                                 │
│  Digital prices (daily/weekly)  ──►  NOWCAST  ──►  Dashboard   │
│         ▲                              │                        │
│         │ 14–28 day lead               ▼                        │
│         │                         "Inflation is likely ~X%"     │
│         │                                                       │
│  Official CPI (monthly)  ──►  Published 2–4 weeks later         │
└─────────────────────────────────────────────────────────────────┘
```

---

### Project goal

> **Provide a timely, transparent, and reproducible estimate of current-month CPI inflation by combining official historical data with high-frequency digital price signals — before governments publish the official number.**

Success means:

- A user selects a country and sees a **nowcast for the current unreleased month**.
- The system shows **which product categories** are driving inflation up or down.
- The estimated **transmission lag** quantifies how far digital prices lead official statistics.
- All methods are **open-source**, **documented**, and **free to run** — suitable for research, teaching, and policy prototyping.

---

### Who this is for

| Audience | Use case |
|---|---|
| **Macroeconomists & researchers** | Study digital–official price linkages, Granger causality, and transmission lags |
| **Data scientists** | Benchmark nowcasting models (LightGBM, LSTM, TFT) on mixed-frequency data |
| **Policy analysts** | Prototype early-warning inflation dashboards without proprietary data feeds |
| **Students** | Learn econometric time-series methods with a real-world, interactive pipeline |
| **Business intelligence teams** | Monitor category-level price pressure ahead of official CPI releases |

---

### Design principles

- **No paid APIs** — BLS, Eurostat, DBnomics, yfinance, and open-source ML libraries only.
- **Reproducible** — Cached data, deterministic seeds, modular `src/` pipeline.
- **Honest about limitations** — Synthetic digital prices during development; not financial advice.
- **Production-oriented** — Parquet caching, retries, error handling, and a deployable Streamlit UI.

---

## Live Demo & Hosting

### Local development (default)

The dashboard runs on your machine via Streamlit. After installation:

```bash
cd "/home/abel/my_project/Global Inflation Transmission via Cross-Border E-Commerce\""
source .venv/bin/activate
python -m streamlit run app.py
```

| Access | URL |
|---|---|
| **Local browser** | http://localhost:8501 |
| **Same machine (alt port)** | http://localhost:8502 *(if 8501 is in use)* |
| **LAN / same Wi‑Fi** | http://\<your-local-ip\>:8501 *(shown in terminal as Network URL)* |

Example terminal output:

```
Local URL:    http://localhost:8502
Network URL:  http://192.168.x.x:8502
```

Use the **Network URL** to open the dashboard from another device on your local network.

### Recommended hosting options

| Platform | Best for | Entry command / config |
|---|---|---|
| **Local machine** | Development & demos | `python -m streamlit run app.py` |
| **[Streamlit Community Cloud](https://streamlit.io/cloud)** | Free public demo | Connect GitHub repo; set main file to `app.py` |
| **VPS / cloud VM** (AWS EC2, DigitalOcean, Hetzner) | Private or production deployment | Run behind `systemd` + optional Nginx reverse proxy |
| **Docker** | Reproducible deployments | Container with `streamlit run app.py --server.port=8501 --server.address=0.0.0.0` |

### Deploy to Streamlit Community Cloud

1. Push this repository to **GitHub** (public or private).
2. Sign in at [share.streamlit.io](https://share.streamlit.io).
3. Click **New app** → select repo, branch, and main file: `app.py`.
4. Add `requirements.txt` at the repo root (already included).
5. Deploy. Streamlit Cloud assigns a URL such as:
   `https://<app-name>-<username>.streamlit.app`

> **Note:** First DBnomics fetch per country can take 2–3 minutes on cold start. Cached data is not persisted between Cloud redeploys unless you attach external storage.

### Self-hosted (VPS) — production pattern

```bash
# On the server
git clone <your-repo-url>
cd "Global Inflation Transmission via Cross-Border E-Commerce\""
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

# Run bound to all interfaces (required for remote access)
python -m streamlit run app.py \
  --server.port 8501 \
  --server.address 0.0.0.0 \
  --server.headless true
```

For HTTPS and a custom domain, place **Nginx** or **Caddy** in front of port 8501 and enable SSL (Let's Encrypt).

### Where project data lives

| Location | Contents |
|---|---|
| `data/raw/` | Cached CPI (`{cc}_cpi_monthly.parquet`) and FX (`{cc}_fx_daily.parquet`) |
| `data/processed/` | Processed CPI, FX, daily/weekly digital indices |
| Streamlit `@st.cache_data` | In-memory session cache (1 hour TTL per country) |
| `.venv/` | Local Python virtual environment *(not committed to git)* |

---

## Key Features

| Capability | Status | Description |
|---|---|---|
| **Multi-country support** | ✅ Live | US, Germany, India, UK, Japan, China |
| **Official CPI ingestion** | ✅ Live | Multi-source monthly CPI (national agencies + IMF fallback); auto-refresh when cache is stale |
| **FX normalization** | ✅ Live | Daily exchange rates via [yfinance](https://github.com/ranaroussi/yfinance) |
| **Digital price index** | ✅ Live | Synthetic e-commerce tracker: Electronics, Apparel, Household Goods |
| **Lead-time structure** | ✅ Live | Digital prices embed 14–28 day lead over official CPI |
| **Interactive dashboard** | ✅ Live | Streamlit UI — metrics, Plotly charts, category breakdown |
| **Disk caching** | ✅ Live | Parquet/CSV cache for fast repeat runs |
| **Transmission lag estimate** | ✅ Live | Cross-correlation proxy in dashboard |
| **Causal analytics (ADF, Granger, DTW)** | 🚧 Planned | `src/analytics.py` — Phase 3 |
| **ML nowcasting (LightGBM, LSTM, TFT)** | 🚧 Planned | `src/models.py` — Phase 4 |

---

## Architecture

```mermaid
flowchart LR
    subgraph Data Layer
        A[National CPI APIs\nBLS · Eurostat · ONS · STATJP] --> P[InflationDataPipeline]
        A2[DBnomics IMF CPI fallback] --> P
        B[yfinance FX Rates] --> P
        C[Synthetic E-Commerce Prices] --> P
    end

    subgraph Analytics Layer
        P --> D[InflationAnalytics]
        D --> E[ADF / Granger / DTW]
    end

    subgraph Model Layer
        P --> F[ModelRegistry]
        F --> G[LightGBM]
        F --> H[LSTM]
        F --> I[TFT / N-BEATS]
    end

    subgraph Presentation
        P --> J[Streamlit Dashboard]
        E -.-> J
        G -.-> J
        H -.-> J
        I -.-> J
    end
```

**Current data flow (implemented):**

1. `InflationDataPipeline` fetches monthly CPI, daily FX, and builds weekly digital price vectors.
2. `app.py` runs the pipeline, computes nowcast metrics, and renders Plotly visualizations.
3. *(Planned)* `InflationAnalytics` runs ADF, Granger, and DTW diagnostics.
4. *(Planned)* `ModelRegistry` trains and serves LightGBM / LSTM / TFT forecasts.

---

## Project Status

| Phase | Module | Status | Deliverable |
|---|---|---|---|
| **Phase 1** | Project structure, `requirements.txt` | ✅ Complete | Repository scaffold |
| **Phase 2** | `src/data_pipeline.py` | ✅ Complete | CPI, FX, synthetic digital prices |
| **Phase 3** | `src/analytics.py` | 🚧 Planned | ADF, Granger causality, DTW |
| **Phase 4** | `src/models.py` | 🚧 Planned | LightGBM, LSTM, TFT wrappers |
| **Phase 5** | `app.py` dashboard | ✅ Partial | Live UI wired to pipeline; ML models pending |

---

## Supported Countries

| Code | Country | Currency | Primary official CPI source | IMF fallback (`DBnomics`) | Typical latest month* | FX (yfinance) |
|---|---|---|---|---|---|---|
| `US` | United States | USD | [BLS](https://www.bls.gov/) `CUUR0000SA0` | `M.US.PCPI_IX` | ~2 months before today | Flat (1.0) |
| `DE` | Germany | EUR | [Eurostat](https://ec.europa.eu/eurostat) HICP `prc_hicp_midx` | `M.DE.PCPI_IX` | ~1–6 months (Eurostat release lag) | `EURUSD=X` (inverted) |
| `GB` | United Kingdom | GBP | [ONS](https://www.ons.gov.uk/) via DBnomics `D7BT.M` | `M.GB.PCPI_IX` | ~2 months before today | `GBPUSD=X` (inverted) |
| `JP` | Japan | JPY | [Statistics Japan](https://www.stat.go.jp/english/) via DBnomics `CPIm/001` | `M.JP.PCPI_IX` | ~2 months before today | `USDJPY=X` |
| `IN` | India | INR | IMF only† (MoSPI API when reachable) | `M.IN.PCPI_IX` | Often lags (IMF ~mid-2025) | `USDINR=X` |
| `CN` | China | CNY | IMF only† | `M.CN.PCPI_IX` | Often lags (IMF ~mid-2025) | `USDCNY=X` |

\* *“Latest month” depends on each agency’s publication calendar (usually a 1–2 month release delay). The pipeline picks the freshest source automatically.*

† *India and China currently rely on IMF/DBnomics unless [MoSPI e-Sankhyiki](https://api.mospi.gov.in) or China NBS APIs are reachable from your network.*

---

## Project Structure

```
Global Inflation Transmission via Cross-Border E-Commerce"/
├── app.py                      # Streamlit dashboard (entry point)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .venv/                      # Virtual environment (local only)
├── data/
│   ├── raw/                    # Cached CPI & FX downloads
│   │   ├── us_cpi_monthly.parquet
│   │   ├── us_fx_daily.parquet
│   │   └── ...
│   └── processed/              # Cleaned / feature-engineered datasets
│       ├── us_cpi_processed.parquet
│       ├── us_digital_weekly.parquet
│       └── ...
└── src/
    ├── __init__.py             # Package exports & version
    ├── data_pipeline.py        # Data acquisition & preprocessing ✅
    ├── analytics.py            # Causal testing & lag analytics 🚧
    └── models.py               # ML model wrappers & registry 🚧
```

---

## Requirements

| Requirement | Detail |
|---|---|
| **Python** | 3.10 or later (3.12 tested) |
| **OS** | Linux, macOS, or Windows |
| **Network** | Internet for first DBnomics / yfinance fetch per country |
| **Disk** | ~500 MB minimum; ~2 GB if installing full ML stack (PyTorch, Darts) |
| **API keys** | None required |

### Core dependencies

| Library | Purpose |
|---|---|
| `pandas`, `numpy`, `scipy` | Data manipulation and numerics |
| `dbnomics`, `requests` | Official CPI (national feeds + IMF/DBnomics fallback) |
| `yfinance` | Historical exchange rates |
| `streamlit`, `plotly` | Interactive dashboard & charts |
| `pyarrow` | Parquet cache I/O |
| `statsmodels` | ADF tests, Granger causality *(Phase 3)* |
| `fastdtw` | Dynamic Time Warping *(Phase 3)* |
| `lightgbm`, `xgboost`, `scikit-learn` | Tree-based ML *(Phase 4)* |
| `torch`, `darts` | Deep learning — LSTM, TFT *(Phase 4)* |

See [`requirements.txt`](requirements.txt) for version constraints.

---

## Installation

### 1. Navigate to the project directory

```bash
cd "/home/abel/my_project/Global Inflation Transmission via Cross-Border E-Commerce\""
```

> **Note:** Wrap the path in quotes if it contains spaces or special characters.

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows PowerShell
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Tip:** Always use `python -m pip` and `python -m streamlit` instead of bare `pip` / `streamlit` if your project path contains special characters (e.g. a trailing `"`).

### 4. Verify installation

```bash
python -c "from src.data_pipeline import InflationDataPipeline; print('Installation OK')"
```

---

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. (Optional) Pre-warm US data cache
python -m src.data_pipeline

# 3. Launch dashboard
python -m streamlit run app.py
```

Open **http://localhost:8501** → select a country → click **🚀 Run Live Nowcast**.

---

## Dashboard Guide

### Sidebar controls

| Control | Description |
|---|---|
| **Country** | ISO country for CPI and FX data |
| **Forecasting Model** | LightGBM / LSTM / TFT selector *(digital proxy until Phase 4)* |
| **Run Live Nowcast** | Fetches data and refreshes all charts |
| **Auto-load on country change** | Automatically re-runs pipeline when country changes |

### Main panels

| Panel | Content |
|---|---|
| **Predicted Inflation** | Nowcast for current unreleased month (official CPI YoY + digital momentum) |
| **Weekly Shift** | Week-over-week change in digital composite index |
| **Transmission Lag** | Estimated days between digital price shocks and CPI (cross-correlation) |
| **Official CPI vs. Digital Nowcast** | Plotly line chart — blue solid (official), orange dotted (nowcast) |
| **Category Drivers** | Bar chart — Electronics / Apparel / Household Goods contribution |
| **Pipeline data summary** | Expandable tables with raw CPI and weekly digital data |

### Expected load times

| Scenario | Time |
|---|---|
| US / DE with cached data | ~5 seconds |
| First fetch for a new country | 2–3 minutes (DBnomics API) |
| Subsequent runs (same country) | ~5 seconds (local Parquet cache) |

---

## Usage (Python API)

### Full pipeline

```python
from src.data_pipeline import InflationDataPipeline

pipeline = InflationDataPipeline(country_code="US", lookback_years=10)
artefacts = pipeline.run(force_refresh=False)

cpi            = artefacts["cpi"]
fx             = artefacts["fx"]
daily_digital  = artefacts["daily_digital"]
weekly_digital = artefacts["weekly_digital"]
```

### Individual methods

```python
pipeline = InflationDataPipeline("DE", lookback_years=5)

cpi  = pipeline.fetch_official_cpi()
fx   = pipeline.fetch_exchange_rates()
cpi  = pipeline.normalize_cpi_to_usd(cpi, fx)

daily  = pipeline.generate_digital_price_index(cpi, fx, lead_lag_days=(14, 28))
weekly = pipeline.compute_weekly_geometric_average(daily)
```

### CLI demo

```bash
python -m src.data_pipeline
```

Runs a 5-year US demo and prints summary tables to the terminal.

---

## Data Sources & External APIs

| Source | URL | Used for | Data | Frequency | Auth |
|---|---|---|---|---|---|
| **BLS Public API** | https://api.bls.gov/publicAPI/v2/ | US (`US`) | CPI-U all items | Monthly | None (free; optional registration key) |
| **Eurostat API** | https://ec.europa.eu/eurostat/api/ | Germany (`DE`) | HICP all-items index | Monthly | None (free) |
| **DBnomics → ONS** | https://db.nomics.world/ONS/MM23 | UK (`GB`) | CPI all items `D7BT.M` | Monthly | None (free) |
| **DBnomics → STATJP** | https://db.nomics.world/STATJP/CPIm | Japan (`JP`) | CPI all items `001` | Monthly | None (free) |
| **DBnomics → IMF** | https://db.nomics.world/IMF/CPI | All countries (fallback) | `M.{CC}.PCPI_IX` | Monthly | None (free) |
| **MoSPI e-Sankhyiki** | https://api.mospi.gov.in | India (`IN`, optional) | CPI index | Monthly | None (network-dependent) |
| **DBnomics REST API** | https://api.db.nomics.world/v22/ | DBnomics series fallback | Series observations | — | None (free) |
| **yfinance** | https://github.com/ranaroussi/yfinance | All countries | FX spot rates | Daily | None (free) |
| **Synthetic generator** | Internal (`data_pipeline.py`) | All countries | E-commerce price indices | Daily → Weekly | N/A |

### How CPI source selection works

`InflationDataPipeline.fetch_official_cpi()` queries every configured source for the country, keeps the series with the **latest month**, and splices longer IMF history when needed. Cached files in `data/raw/{cc}_cpi_monthly.parquet` are **auto-refreshed** when older than ~2 months.

| Country | Source priority (first wins if freshest) |
|---|---|
| `US` | BLS → IMF |
| `DE` | Eurostat → IMF |
| `GB` | ONS (DBnomics) → IMF |
| `JP` | Statistics Japan (DBnomics) → IMF |
| `IN` | IMF → MoSPI (optional) |
| `CN` | IMF |

### IMF / DBnomics fallback series format

```
IMF / CPI / M.{COUNTRY_CODE}.PCPI_IX
```

Example: `M.US.PCPI_IX` = monthly US all-items consumer price index. **Note:** IMF data on DBnomics often stops several months before national agencies publish; US/DE/GB/JP use national feeds to avoid that gap.

### Resilience features

- **180-second timeout** with 3 retries and exponential backoff (DBnomics)
- **REST API fallback** if the `dbnomics` Python client fails (v22 `period` / `value` arrays)
- **Stale-cache detection** — re-fetches when cached CPI is more than ~2 months old
- **Local Parquet/CSV cache** in `data/raw/` and `data/processed/`

### About the synthetic digital price index

Until live scraping of Amazon, AliExpress, or Billion Prices Project feeds is integrated, the pipeline uses a **mathematically structured synthetic generator** that:

- Anchors to the official CPI inflation driver
- Embeds a **14–28 day lead** so digital prices move before official CPI
- Applies category-specific betas (Electronics, Apparel, Household Goods)
- Models cross-border FX pass-through for import-heavy categories

---

## Methodology

### 1. Data preprocessing

- Monthly CPI from the freshest official feed per country (see [Data Sources](#data-sources--external-apis))
- IMF/DBnomics (`IMF/CPI/M.{CC}.PCPI_IX`) as fallback or history splice
- Derived fields: `cpi_mom_pct`, `cpi_yoy_pct`
- FX-adjusted index: `cpi_index_usd_norm`

### 2. Weekly digital price construction

- Daily category indices from lead-lagged CPI driver + AR(1) noise + FX pass-through
- **7-day rolling geometric average** → weekly vectors (week-ending Friday)

### 3. Dashboard nowcast (current proxy)

```
Predicted inflation ≈ last official CPI YoY + (4-week digital WoW average × 1.25)
Transmission lag    ≈ cross-correlation peak (weekly digital WoW vs CPI MoM)
```

Full ML models replace this proxy in Phase 4.

### 4. Planned analytics *(Phase 3)*

- **Augmented Dickey-Fuller (ADF)** — stationarity testing
- **Granger Causality** — digital index → official CPI
- **Dynamic Time Warping (DTW)** — optimal lag in days/weeks

### 5. Planned models *(Phase 4)*

| Model | Type | Strength |
|---|---|---|
| LightGBM | Gradient-boosted trees | Fast baseline, feature importance |
| LSTM | Recurrent neural network | Long-range temporal memory |
| TFT / N-BEATS | Attention-based (Darts) | Mixed-frequency covariates |

---

## Output Artefacts & Caching

After `pipeline.run()`, files are written to disk:

| File | Location | Description |
|---|---|---|
| `{cc}_cpi_monthly.parquet` | `data/raw/` | Cached official CPI |
| `{cc}_fx_daily.parquet` | `data/raw/` | Cached exchange rates |
| `{cc}_cpi_processed.parquet` | `data/processed/` | CPI with USD normalization |
| `{cc}_fx_processed.parquet` | `data/processed/` | Processed FX series |
| `{cc}_digital_daily.parquet` | `data/processed/` | Daily digital price indices |
| `{cc}_digital_weekly.parquet` | `data/processed/` | Weekly geometric averages |

`{cc}` = lowercase ISO country code (e.g. `us`, `de`).

### Dataframe schemas

**`cpi`**

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Month-end timestamp |
| `cpi_index` | float | Official CPI level |
| `cpi_mom_pct` | float | Month-over-month inflation (%) |
| `cpi_yoy_pct` | float | Year-over-year inflation (%) |
| `cpi_index_usd_norm` | float | FX-adjusted CPI index |

**`weekly_digital`**

| Column | Type | Description |
|---|---|---|
| `week_end` | datetime | Week-ending Friday |
| `Electronics`, `Apparel`, `Household Goods` | float | Smoothed price index levels |
| `composite` | float | Equal-weight category average |
| `{category}_wow_pct` | float | Week-over-week change (%) |
| `{category}_yoy_pct` | float | Year-over-year change (%) |

---

## Configuration

### Pipeline parameters (`InflationDataPipeline`)

| Parameter | Default | Description |
|---|---|---|
| `country_code` | — | ISO 3166-1 alpha-2 code |
| `lookback_years` | `10` | Years of historical data |
| `force_refresh` | `False` | Bypass disk cache, re-fetch APIs |
| `lead_lag_days` | `(14, 28)` | Digital-to-CPI lead window (days) |
| `seed` | `42` | Random seed for synthetic prices |

### Dashboard constants (`app.py`)

| Constant | Default | Description |
|---|---|---|
| `LOOKBACK_YEARS` | `5` | Dashboard lookback window |
| `LEAD_LAG_DAYS` | `(14, 28)` | Synthetic price lead lag |
| Cache TTL | `3600` s | Streamlit `@st.cache_data` expiry |

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `TypeError: Timestamp... no longer supported` | Plotly `add_vline` + pandas 2.x | Fixed in current `app.py` — restart Streamlit |
| Dashboard shows `— %` placeholders | Old app version or pipeline not run | Click **Run Live Nowcast**; restart Streamlit |
| DBnomics timeout (2–3 min) | Slow API on first country fetch | Wait and retry; data caches to `data/raw/` |
| `No module named streamlit` | Incomplete install | `python -m pip install streamlit plotly` |
| `pip: Syntax error` | Special chars in project path | Use `python -m pip` instead of bare `pip` |
| Port already in use | Another Streamlit instance running | Use alternate port: `--server.port 8502` |
| Stale country data after switch | Cache from previous country | Click **Run Live Nowcast** or enable auto-load |
| Official CPI stops at mid-2025 | Old cache or IMF-only path | Click **Run Live Nowcast** (forces refresh); delete `data/raw/{cc}_cpi_monthly.parquet` if needed |
| India / China CPI still old | MoSPI / NBS APIs often blocked; IMF lags | Use US/DE/GB/JP for up-to-date official data; see Supported Countries table |

### Restart Streamlit cleanly

```bash
# Stop with Ctrl+C, then:
python -m streamlit run app.py --server.port 8501
```

---

## Development Roadmap

- [x] Phase 1 — Repository structure and dependencies
- [x] Phase 2 — Data acquisition and preprocessing pipeline
- [x] Phase 5 (partial) — Streamlit dashboard wired to live pipeline
- [ ] Phase 3 — ADF, Granger causality, and DTW analytics
- [ ] Phase 4 — LightGBM, LSTM, and TFT model wrappers
- [ ] Phase 5 (complete) — Full ML inference in dashboard
- [ ] Live e-commerce scraping (Amazon / AliExpress / Billion Prices Project)
- [ ] Streamlit Community Cloud deployment config
- [ ] Probabilistic forecast intervals
- [ ] Automated backtesting and model selection

---

## Limitations & Disclaimer

- **Not financial advice.** Nowcasts are research outputs and must not be used as the sole basis for investment or policy decisions.
- **Synthetic digital prices.** The current e-commerce feed is a structured simulator, not live scraped data.
- **Digital proxy nowcast.** Dashboard metrics use a momentum-based proxy until Phase 4 ML models are implemented.
- **DBnomics latency.** First CPI fetch per country can take 2–3 minutes; subsequent runs use local cache.
- **CPI coverage by country.** US, UK, and Japan use national agencies through the latest published month; Germany uses Eurostat (may trail US/UK/JP); India and China depend on IMF unless MoSPI/NBS APIs are reachable.
- **IMF publication lag on DBnomics.** The IMF `M.{CC}.PCPI_IX` series often ends ~6–12 months before national releases; do not rely on it alone for US/DE/GB/JP.
- **Publication lag.** Official CPI release calendars vary by country (typically 1–2 months after the reference month).
- **Model risk.** Forecast accuracy depends on data quality, regime stability, and model selection.

---

## License

This project is provided for **research and educational purposes**. Specify a formal license (e.g. MIT, Apache 2.0) before public distribution.

---

## Contributing

Contributions are welcome. Priority areas:

1. Implement Phase 3 analytics (`src/analytics.py`)
2. Implement Phase 4 model wrappers (`src/models.py`)
3. Wire ML inference into the Streamlit dashboard
4. Add live price scraping with rate limiting and `robots.txt` compliance
5. Extend India/China CPI via MoSPI and China NBS when APIs are reachable
6. Add deployment configs (Docker, Streamlit Cloud, GitHub Actions CI)

Please include a clear description and test steps with any pull request.

---

## Acknowledgments

| Resource | Contribution |
|---|---|
| [DBnomics](https://db.nomics.world/) | Aggregated economic data platform |
| [IMF](https://www.imf.org/) | Consumer Price Index dataset (fallback) |
| [US BLS](https://www.bls.gov/) | US CPI-U |
| [Eurostat](https://ec.europa.eu/eurostat) | German HICP |
| [ONS](https://www.ons.gov.uk/) | UK CPI |
| [Statistics Japan](https://www.stat.go.jp/english/) | Japan CPI |
| [yfinance](https://github.com/ranaroussi/yfinance) | Free FX rate data |
| [Streamlit](https://streamlit.io/) | Interactive dashboard framework |
| [Plotly](https://plotly.com/python/) | Interactive charting |
| [Darts](https://unit8co.github.io/darts/) | Time-series forecasting library |
| [Billion Prices Project](https://www.billionpricesproject.com/) | Inspiration for digital price nowcasting |

---

<p align="center">
  <sub>Built with free, open-source tools · No paid APIs required</sub>
</p>
