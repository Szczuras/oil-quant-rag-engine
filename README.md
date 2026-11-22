# Oil Quant RAG Engine

Daily multi-horizon quantitative forecasting, zero-lookahead regime retrieval (RAG), and structured news catalyst scoring engine for **WTI (`CL=F`)** and **Brent (`BZ=F`)** crude oil. Publishes automated Polish briefings and quantile fan charts to Telegram and the [RopaBrief](https://ropabrief.onrender.com) web dashboard.

## Architecture

```text
yfinance (5y OHLCV: CL=F, BZ=F, DX-Y.NYB, ^TNX, XLE)
        │
        ▼
OilMarketDataProcessor ──▶ 26 strictly causal market/macro features
        │
RSS Feeds (EIA, OilPrice, CNBC, Yahoo) ──▶ OilNewsCatalystScorer (Gemini + keyword fallback + SQLite cache)
        │                                          │
        ▼                                          ▼
OilQuantForecaster (LightGBM / sklearn) ◀── 5 causal news sentiment features
  • P(Up) directional classifier + P10 / P50 / P90 quantile regressors (5D & 10D horizons)
  • Monotonicity & directional coherence guards
        │
        ├──▶ RegimeRetriever (strictly < cutoff_ts historical market & news analogs)
        ├──▶ WalkForwardBacktester (purged rolling validation, 504d train / 21d step / >=10d purge / 5 bps)
        ├──▶ chart_generator.py (dark-mode WTI P10–P50–P90 + P25–P75 fan chart PNG)
        └──▶ Delivery: Telegram Bot API + RopaBrief Webhook (multipart JSON + chart PNG)
```

## Key Engineering Highlights

- **Zero-Lookahead Feature Engineering (`market_data.py`):** 26 stationary cross-asset features (returns, SMA ratios, RSI-14, WTI–Brent spread & z-score, DXY, 10Y Treasury yields, XLE relative strength, realized volatility ratios, volume z-score, gap flags). Secondary tickers are forward-filled up to 3 trading days and never backfilled.
- **Probabilistic Quantile Forecasting (`forecaster.py`):** Predicts directional probability `P(Up)` and full return quantiles (`P10`, `P50`, `P90`) for 5-trading-day and 10-trading-day horizons using LightGBM (with `sklearn` GradientBoosting and NumPy regularized fallbacks). Enforces strict quantile monotonicity (`P10 <= P50 <= P90`) and coherence between `P(Up)` and `P50`.
- **Purged Walk-Forward Validation (`backtester.py`):** Evaluates out-of-sample directional accuracy, 80% interval empirical coverage (`coverage_80`), pinball loss across `P10`/`P50`/`P90`, Sharpe ratio, and max drawdown with explicit purge windows (`>= max(purge_days, max_horizon)`) and 5 bps transaction costs.
- **Zero-Lookahead Regime Memory (`regime_memory.py`):** Retrieves top historical market regime analogs using pre-cutoff feature standardization (`df.index < cutoff_ts`, `min_separation_days=10`) and realized forward returns strictly before the cutoff date.
- **Structured News Catalyst Pipeline (`news_ingestor.py`, `news_scorer.py`, `state_store.py`):** Ingests RSS/Atom feeds with HTML stripping, SHA-256 deduplication, and SQLite caching; prioritizes oil-relevant uncached headlines for Gemini structured JSON scoring with deterministic keyword fallbacks.

## Local Usage & Testing

```bash
pip install -r requirements.txt

# Run the unit test suite (zero-lookahead, quantile monotonicity, backtester purge, news/webhook)
pytest -v tests

# Dry-run forecast cycle locally without sending Telegram/webhook notifications
python main.py --dry-run

# Run with full purged walk-forward backtest
python main.py --dry-run --backtest
```

## Automation & Configuration

Scheduled daily via [`.github/workflows/oil_engine.yml`](.github/workflows/oil_engine.yml) (19:00 UTC) with SQLite/backtest caching (`actions/cache@v4`) and automated `pytest` execution before every run.

| Environment Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Optional Gemini API key for structured Polish catalyst classification |
| `GEMINI_MODEL` | Gemini model name (default: `gemini-2.5-flash`) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram delivery credentials |
| `ROPABRIEF_WEBHOOK_URL`, `ROPABRIEF_WEBHOOK_TOKEN` | RopaBrief dashboard webhook endpoint and bearer secret |
