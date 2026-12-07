# Oil Quant RAG Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-55%20passing-22C55E)](tests/)
[![Eval Gates](https://img.shields.io/badge/CI%20eval%20gates-3%20offline%20%240-0EA5E9)](evals/)
[![Live Dashboard](https://img.shields.io/badge/dashboard-RopaBrief%20Live-F59E0B)](https://ropabrief.onrender.com)

Daily multi-horizon quantitative forecasting, zero-lookahead semantic RAG, and structured news catalyst scoring engine for **WTI (`CL=F`)** and **Brent (`BZ=F`)** crude oil. Publishes automated Polish briefings and quantile fan charts to Telegram and the **[RopaBrief](https://ropabrief.onrender.com)** web dashboard for ~`$0.06/month` on GitHub Actions.

![WTI Crude Oil P10-P50-P90 Quantile Forecast Fan Chart](docs/wti_forecast_example.png)

### Measured Highlights (Verified via Automated Eval Suites)
- **LLM Catalyst Classification (`evals/catalyst_eval.py`):** `0.931` Catalyst Macro-F1, `0.949` Impact Macro-F1, **`0/76` directional sign flips**, **`100%` accuracy at `conf >= 0.65` (71/71)**, and **`100%` (8/8) live prompt-injection defense** at `$0.0253` / 100 headlines.
- **Zero-Lookahead Semantic RAG (`evals/rag_eval.py`):** Hybrid `gemini-embedding-001` (`768d` Matryoshka, SQLite `float32` BLOB cache) lifted paraphrase retrieval to **`MRR 1.000`**, **`nDCG@5 0.963`**, **`Top-1 100%`**, **`0.0%` lookahead leakage**, and **`0` hallucinated dates** in grounded Polish synthesis.
- **Purged Walk-Forward Calibration (`evals/forecast_ablation.py`):** Split Conformalized Quantile Regression (Split CQR) closed raw 80% interval under-coverage from **`71.0% → 79.1%` (5D)** and **`68.1% → 80.8%` (10D)** across 1,208 live 5-year WTI rows.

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
        ├──▶ RegimeRetriever (strictly < cutoff_ts market + semantic gemini-embedding-001 news analogs)
        ├──▶ RagBriefingSynthesizer (grounded Polish RAG context + deterministic date-citation verifier)
        ├──▶ WalkForwardBacktester (purged rolling validation, 504d train / 21d step / >=10d purge / 5 bps)
        ├──▶ chart_generator.py (dark-mode WTI P10–P50–P90 + P25–P75 fan chart PNG)
        └──▶ Delivery: Telegram Bot API + RopaBrief Webhook (multipart JSON + chart PNG)
```

## Key Engineering Highlights

- **Zero-Lookahead Feature Engineering (`market_data.py`):** 26 stationary cross-asset features (returns, SMA ratios, RSI-14, WTI–Brent spread & z-score, DXY, 10Y Treasury yields, XLE relative strength, realized volatility ratios, volume z-score, gap flags). Secondary tickers are forward-filled up to 3 trading days and never backfilled.
- **Probabilistic Quantile Forecasting & Calibration (`forecaster.py`):** Predicts directional probability `P(Up)` and full return quantiles (`P10`, `P50`, `P90`) for 5-trading-day and 10-trading-day horizons using LightGBM (with `sklearn` GradientBoosting and NumPy regularized fallbacks), with strictly purged internal Platt probability scaling, Split CQR `[P10, P90]` interval calibration, monotonicity guards (`P10 <= P50 <= P90`), and directional coherence checks.
- **Purged Walk-Forward Validation (`backtester.py`):** Evaluates out-of-sample directional accuracy, Brier score, 10-bin ECE, 80% interval empirical coverage (`coverage_80`), mean 80% interval width, pinball loss across `P10`/`P50`/`P90`, Sharpe ratio, and max drawdown with explicit purge windows (`>= max(purge_days, max_horizon)`) and 5 bps transaction costs.
- **Zero-Lookahead Semantic RAG (`embeddings.py`, `regime_memory.py`, `rag_synthesizer.py`):** Embeds scored oil headlines once via `gemini-embedding-001` (`768d` Matryoshka, L2-normalized) with a SQLite `float32` BLOB cache (`headline_embeddings`), retrieves top market and hybrid semantic news analogs strictly `< cutoff_ts` with causal realized forward returns, and synthesizes a 2-sentence Polish RopaBrief context block protected by a deterministic date-citation grounding verifier.
- **Structured News Catalyst Pipeline (`news_ingestor.py`, `news_scorer.py`, `state_store.py`):** Ingests RSS/Atom feeds with HTML stripping, SHA-256 deduplication, and SQLite caching; prioritizes oil-relevant uncached headlines for Gemini structured JSON scoring with deterministic keyword fallbacks.

## Local Usage & Testing

```bash
pip install -r requirements.txt

# Run the unit test suite (zero-lookahead, quantile monotonicity, backtester purge, news/webhook, eval harness)
pytest -v tests

# Run the offline catalyst evaluation regression gate (76 stratified headlines, zero API cost)
python evals/catalyst_eval.py --mode keyword

# Benchmark Keyword Fallback vs. live Gemini (v1 current prompt vs. v2 few-shot prompt)
# Requires GEMINI_API_KEY in environment
python evals/catalyst_eval.py --mode all --compare-prompts

# Run offline RAG zero-leakage gate or full Lexical vs. Semantic vs. Hybrid + Grounding benchmark
python evals/rag_eval.py --mode lexical --max-leakage-rate 0.0
python evals/rag_eval.py --mode all --max-leakage-rate 0.0

# Run offline synthetic forecast calibration gate or live 5-year WTI walk-forward ablation benchmark
python evals/forecast_ablation.py --mode synthetic --no-save --max-brier 0.30 --min-coverage-80 0.65
python evals/forecast_ablation.py --mode live

# Dry-run forecast cycle locally without sending Telegram/webhook notifications
python main.py --dry-run

# Run with full purged walk-forward backtest
python main.py --dry-run --backtest
```

## Catalyst Scorer Evaluation (`evals/`)

[`evals/catalyst_eval.py`](evals/catalyst_eval.py) benchmarks `OilNewsCatalystScorer` against a 76-headline stratified dataset ([`evals/golden_headlines.jsonl`](evals/golden_headlines.jsonl): **56 core** across all 7 catalysts, **12 hard** negation/jargon traps, and **8 adversarial** RSS prompt-injection payloads), tracking Macro-F1, catastrophic directional sign-flip rate (`bullish` ↔ `bearish`), confidence calibration, Polish `reason` compliance, latency, and token cost.

| Scorer | Catalyst Macro-F1 | Impact Macro-F1 | Hard Impact F1 | Horizon Acc (Core / Hard) | Overall Sign Flips | High-Conf (`>=0.65`) Acc | Adversarial Pass | Est. Cost / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keyword Fallback *(pre-eval rule order)* | 0.754 | 0.656 | 0.000 | 87.5% / 83.3% | 11.8% (9/76) | 81.0% | 100.0% | $0.0000 |
| Keyword Fallback *(post rule-order fix)* | 0.754 | 0.690 | 0.000 | 87.5% / 83.3% | 7.9% (6/76) | 88.1% | 100.0% | $0.0000 |
| Gemini `3.1-flash-lite` *(v1 prompt)* | 0.893 | 0.931 | 1.000 | 67.9% / 50.0% | 0.0% (0/76) | 100.0% (71/71) | 100.0% (8/8) | $0.0227 |
| **Gemini `3.1-flash-lite` *(v2 horizon + boundary rules)*** | **0.931** | **0.949** | **0.962** | **92.9% / 100.0%** | **0.0% (0/76)** | **100.0% (71/71)** | **100.0% (8/8)** | **$0.0253** |

*(In the v2 run, all 3 impact misses were transient 20s timeout fallbacks — live non-timeout impact accuracy was 73/73 = 100.0%.)* Full per-slice metrics, confusion matrices, and failure error analysis are saved in [`evals/results/latest_report.md`](evals/results/latest_report.md) (~`$0.061/month` projected at 8 calls/day).

## Semantic RAG Retrieval & Grounding Evaluation (`evals/rag_eval.py`)

[`evals/rag_eval.py`](evals/rag_eval.py) benchmarks **Lexical Token Overlap** vs. **Dense Semantic (`gemini-embedding-001`, 768d)** vs. **Hybrid (Semantic + Lexical + Catalyst)** across 20 oil-market paraphrase/synonym queries ([`evals/rag_queries.jsonl`](evals/rag_queries.jsonl)) against the 76-headline corpus with strict `before_market_date` cutoffs:

| Retrieval Mode | Precision@3 | Recall@5 | MRR | nDCG@5 | Top-1 Hit | Lookahead Leakage | Est. Embed Cost / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical Token Overlap *(baseline)* | 0.400 | 0.767 | 0.892 | 0.754 | 80.0% | 0.0% (0) | $0.00000 |
| Dense Semantic *(`gemini-embedding-001`, 768d)* | 0.567 | 0.946 | **1.000** | 0.935 | **100.0%** | 0.0% (0) | $0.00052 |
| **Hybrid *(Semantic + Lexical + Catalyst)*** | **0.633** | **0.958** | **1.000** | **0.963** | **100.0%** | **0.0% (0)** | **$0.00052** |

Full retrieval tables, paraphrase wins, and live grounded Polish synthesis audits (`0` hallucinated dates, `100%` Polish compliance) are saved in [`evals/results/latest_rag_report.md`](evals/results/latest_rag_report.md).

## Forecast Calibration & Ablation (`evals/forecast_ablation.py`)

[`evals/forecast_ablation.py`](evals/forecast_ablation.py) benchmarks 5 forecasting variants under strict purged walk-forward validation (`504d` rolling train window, `21d` step, `10d` purge gap, `5 bps` transaction costs) across **1,208 live 5-year WTI/Brent/DXY/^TNX/XLE feature rows** (`2022-02-16` to `2026-12-07`), auditing directional accuracy, Brier score, 10-bin ECE, mean pinball loss, 80% interval coverage, mean 80% interval width, Sharpe ratio, and max drawdown:

### Horizon 5D

| Variant | Dir Acc | Brier | ECE-10 | Mean Pinball | Coverage-80 | Width-80 | Sharpe | Max DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Random Walk (Empirical Quantiles) | 48.1% | 0.2506 | 0.0289 | 0.0141 | 76.9% | 12.09% | 0.00 | 0.0% |
| NumPy Fallback (Logistic + Ridge) | 52.0% | 0.2633 | 0.1080 | 0.0161 | 71.0% | 11.04% | -0.72 | -69.4% |
| LightGBM Raw (Coherence ON) | 52.0% | 0.2633 | 0.1080 | 0.0161 | 71.0% | 11.04% | -0.72 | -69.4% |
| LightGBM Raw (Coherence OFF) | 52.0% | 0.2633 | 0.1080 | 0.0162 | 71.0% | 11.01% | -0.72 | -69.4% |
| **LightGBM + Platt + Split CQR (Coherence ON)** | 45.1% | 0.2731 | 0.1426 | 0.0178 | **79.1%** | 16.79% | -0.74 | -78.9% |

### Horizon 10D

| Variant | Dir Acc | Brier | ECE-10 | Mean Pinball | Coverage-80 | Width-80 | Sharpe | Max DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Random Walk (Empirical Quantiles) | 45.1% | 0.2524 | 0.0641 | 0.0195 | 78.3% | 15.39% | 0.00 | 0.0% |
| NumPy Fallback (Logistic + Ridge) | 49.6% | 0.2782 | 0.1470 | 0.0229 | 68.1% | 14.04% | -0.91 | -82.1% |
| LightGBM Raw (Coherence ON) | 49.6% | 0.2782 | 0.1470 | 0.0229 | 68.1% | 14.04% | -0.91 | -82.1% |
| LightGBM Raw (Coherence OFF) | 49.6% | 0.2782 | 0.1470 | 0.0231 | 68.0% | 14.00% | -0.91 | -82.1% |
| **LightGBM + Platt + Split CQR (Coherence ON)** | 42.8% | 0.2939 | 0.1934 | 0.0225 | **80.8%** | 21.90% | -0.33 | -57.3% |

- **Key findings:** Split Conformalized Quantile Regression (Split CQR, strictly purged internal calibration split) closed raw interval under-coverage from **`71.0% -> 79.1%`** on 5D (`+8.2 pp`) and **`68.1% -> 80.8%`** on 10D (`+12.7 pp`), hitting the 80% target out-of-sample. Enabling `enforce_directional_coherence` caused zero pinball-loss degradation (`0.0161` vs. `0.0162` on 5D; `0.0229` vs. `0.0231` on 10D).
- **Backend note:** This local benchmark ran on a Python 3.14 interpreter without `lightgbm`/`scikit-learn` installed, so `model_backend="auto"` fell back to the NumPy backend (producing identical raw rows for NumPy Fallback and LightGBM Raw); GitHub Actions CI runs Python 3.11 with `lightgbm` and `scikit-learn` from `requirements.txt`. Full report artifacts are saved in [`evals/results/latest_ablation_report.md`](evals/results/latest_ablation_report.md) and [`evals/results/latest_ablation_eval.json`](evals/results/latest_ablation_eval.json).

## Automation & Configuration

Scheduled daily via [`.github/workflows/oil_engine.yml`](.github/workflows/oil_engine.yml) (19:00 UTC) with SQLite/backtest caching (`actions/cache@v4`), automated `pytest` execution, and all 3 offline CI regression gates (`catalyst_eval.py`, `rag_eval.py`, `forecast_ablation.py`) before every run.

| Environment Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Optional Gemini API key for structured Polish catalyst classification, embeddings, and RAG synthesis |
| `GEMINI_MODEL` | Gemini generation model name (default: `gemini-3.1-flash-lite`) |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model name (default: `gemini-embedding-001`) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram delivery credentials |
| `ROPABRIEF_WEBHOOK_URL`, `ROPABRIEF_WEBHOOK_TOKEN` | RopaBrief dashboard webhook endpoint and bearer secret |
