# Oil Quant Forecaster — Walk-Forward Calibration & Ablation Report

- **Mode:** `live`
- **Dataset:** 1208 feature rows (`2022-02-16` to `2026-12-07`)
- **Walk-Forward Setup:** train_window=`504d`, step_size=`21d`, purge_days=`10d`, tx_cost=`5.0 bps`
- **Generated:** 2026-12-07 18:49 UTC

## Horizon 5D

| Variant | Dir Acc | Brier | ECE-10 | Mean Pinball | Coverage-80 | Width-80 | Sharpe | Max DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Random Walk (Empirical Quantiles) | 48.1% | 0.2506 | 0.0289 | 0.0141 | 76.9% | 12.09% | 0.00 | 0.0% |
| NumPy Fallback (Logistic + Ridge) | 52.0% | 0.2633 | 0.1080 | 0.0161 | 71.0% | 11.04% | -0.72 | -69.4% |
| LightGBM Raw (Coherence ON) | 52.0% | 0.2633 | 0.1080 | 0.0161 | 71.0% | 11.04% | -0.72 | -69.4% |
| LightGBM Raw (Coherence OFF) | 52.0% | 0.2633 | 0.1080 | 0.0162 | 71.0% | 11.01% | -0.72 | -69.4% |
| **LightGBM + Platt + Split CQR (Coherence ON)** | 45.1% | 0.2731 | 0.1426 | 0.0178 | 79.1% | 16.79% | -0.74 | -78.9% |

## Horizon 10D

| Variant | Dir Acc | Brier | ECE-10 | Mean Pinball | Coverage-80 | Width-80 | Sharpe | Max DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Random Walk (Empirical Quantiles) | 45.1% | 0.2524 | 0.0641 | 0.0195 | 78.3% | 15.39% | 0.00 | 0.0% |
| NumPy Fallback (Logistic + Ridge) | 49.6% | 0.2782 | 0.1470 | 0.0229 | 68.1% | 14.04% | -0.91 | -82.1% |
| LightGBM Raw (Coherence ON) | 49.6% | 0.2782 | 0.1470 | 0.0229 | 68.1% | 14.04% | -0.91 | -82.1% |
| LightGBM Raw (Coherence OFF) | 49.6% | 0.2782 | 0.1470 | 0.0231 | 68.0% | 14.00% | -0.91 | -82.1% |
| **LightGBM + Platt + Split CQR (Coherence ON)** | 42.8% | 0.2939 | 0.1934 | 0.0225 | 80.8% | 21.90% | -0.33 | -57.3% |

## Calibration Impact (Platt + Split CQR vs. LightGBM Raw)

- **5D:** Brier `0.2633 -> 0.2731` (`+0.0097`), ECE-10 `0.1080 -> 0.1426` (`+0.0346`), Coverage-80 `71.0% -> 79.1%` (`+8.2 pp`), Width-80 `11.04% -> 16.79%` (`+5.75 pp`)
- **10D:** Brier `0.2782 -> 0.2939` (`+0.0157`), ECE-10 `0.1470 -> 0.1934` (`+0.0464`), Coverage-80 `68.1% -> 80.8%` (`+12.7 pp`), Width-80 `14.04% -> 21.90%` (`+7.85 pp`)
