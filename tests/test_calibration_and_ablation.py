"""Offline unit tests for Sprint 3 calibration, CQR intervals, metrics, and ablation CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester import (
    WalkForwardBacktester,
    brier_score,
    expected_calibration_error,
)
from config import EngineConfig
from evals import forecast_ablation
from forecaster import (
    NaiveEmpiricalForecaster,
    OilQuantForecaster,
    _PlattCalibrator,
    fit_split_cqr_adjustment,
)
from market_data import OilMarketDataProcessor


def _make_synthetic_frames(n_days: int = 240, seed: int = 101) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)

    def _ohlcv(base: float, vol: float) -> pd.DataFrame:
        rets = rng.normal(0.0002, vol, size=n_days)
        close = base * np.exp(np.cumsum(rets))
        open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        volume = rng.integers(100_000, 500_000, size=n_days).astype(float)
        return pd.DataFrame(
            {
                "Open": open_px,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": volume,
            },
            index=dates,
        )

    return {
        "CL=F": _ohlcv(75.0, 0.02),
        "BZ=F": _ohlcv(79.0, 0.019),
        "DX-Y.NYB": _ohlcv(103.0, 0.005),
        "^TNX": _ohlcv(4.1, 0.015),
        "XLE": _ohlcv(86.0, 0.014),
    }


def test_platt_calibrator_improves_brier_and_enforces_bounds() -> None:
    rng = np.random.default_rng(7)
    n_cal = 400
    n_test = 400

    # True latent signal -> well-calibrated true probabilities
    z_cal = rng.normal(0.0, 1.0, size=n_cal)
    true_p_cal = 1.0 / (1.0 + np.exp(-0.8 * z_cal))
    y_cal = (rng.uniform(0.0, 1.0, size=n_cal) < true_p_cal).astype(int)
    # Overconfident raw predictor (slope 4x too sharp + bias)
    raw_p_cal = 1.0 / (1.0 + np.exp(-(3.5 * z_cal + 0.9)))

    z_test = rng.normal(0.0, 1.0, size=n_test)
    true_p_test = 1.0 / (1.0 + np.exp(-0.8 * z_test))
    y_test = (rng.uniform(0.0, 1.0, size=n_test) < true_p_test).astype(int)
    raw_p_test = 1.0 / (1.0 + np.exp(-(3.5 * z_test + 0.9)))

    cal = _PlattCalibrator().fit(raw_p_cal, y_cal)
    cal_p_test = cal.predict_proba(raw_p_test)

    raw_brier = brier_score(y_test, raw_p_test)
    cal_brier = brier_score(y_test, cal_p_test)
    assert cal_brier < raw_brier

    # Strict [0.01, 0.99] bounds even at extreme probability inputs
    extremes = np.array([0.0, 1e-12, 0.001, 0.5, 0.999, 1.0 - 1e-12, 1.0])
    out_ext = cal.predict_proba(extremes)
    assert np.all(out_ext >= 0.01)
    assert np.all(out_ext <= 0.99)
    assert np.all(np.isfinite(out_ext))


def test_fit_split_cqr_adjustment_widens_undercovering_intervals_and_preserves_monotonicity() -> None:
    rng = np.random.default_rng(13)
    n_cal = 250
    n_test = 400

    # True returns ~ N(0, 0.04), raw intervals deliberately too narrow (+/- 0.015 -> ~29% coverage)
    y_cal = rng.normal(0.0, 0.04, size=n_cal)
    p10_cal = np.full(n_cal, -0.015)
    p90_cal = np.full(n_cal, 0.015)

    q_hat = fit_split_cqr_adjustment(y_cal, p10_cal, p90_cal, alpha=0.20)
    assert q_hat > 0.0

    y_test = rng.normal(0.0, 0.04, size=n_test)
    p10_test = np.full(n_test, -0.015)
    p90_test = np.full(n_test, 0.015)

    raw_cov = float(np.mean((y_test >= p10_test) & (y_test <= p90_test)))
    adj_p10 = p10_test - q_hat
    adj_p90 = p90_test + q_hat
    adj_cov = float(np.mean((y_test >= adj_p10) & (y_test <= adj_p90)))

    assert raw_cov < 0.50
    assert 0.74 <= adj_cov <= 0.88
    assert np.all(adj_p10 <= 0.0)
    assert np.all(0.0 <= adj_p90)

    # Verify monotonicity end-to-end inside OilQuantForecaster with CQR enabled
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_frames(n_days=220, seed=17))
    fc = OilQuantForecaster(
        config=EngineConfig(horizons=(5, 10)),
        model_backend="numpy",
        calibrate_probs=True,
        conformal_intervals=True,
    )
    preds = fc.fit_predict(df)
    for h, f in preds.items():
        assert 0.01 <= f.p_up <= 0.99
        assert f.p10_ret <= f.p50_ret <= f.p90_ret
        assert f.p10_price <= f.p50_price <= f.p90_price


def test_zero_lookahead_internal_calibration_split_perturbation_invariance() -> None:
    """Base models must never see calibration-slice or purge-gap rows during fit()."""
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_frames(n_days=220, seed=29))
    cfg = EngineConfig(horizons=(5,), calibration_fraction=0.20, random_seed=42)

    fc_orig = OilQuantForecaster(
        config=cfg,
        model_backend="numpy",
        calibrate_probs=True,
        conformal_intervals=True,
    )
    fc_orig.fit(df)

    # Compute exact internal split index for horizon h=5:
    # valid rows = len(df) - 5; n_cal = max(20, round(n_valid * 0.20)); n_fit = n_valid - n_cal - h
    h = 5
    n_valid = len(df) - h
    n_cal = max(20, int(round(n_valid * cfg.calibration_fraction)))
    n_fit = n_valid - n_cal - h
    assert n_fit >= 30

    # Perturb features strictly inside the calibration slice (indices >= n_fit + h).
    # Because base models are fit ONLY on X_h[:n_fit] and NEVER refit on cal,
    # the base classifier and quantile regressors must produce bitwise-identical raw outputs.
    df_pert = df.copy()
    cal_slice_idx = df_pert.index[n_fit + h :]
    for col in OilMarketDataProcessor.FEATURE_COLUMNS:
        df_pert.loc[cal_slice_idx, col] = df_pert.loc[cal_slice_idx, col] * 3.5 + 1.25

    fc_pert = OilQuantForecaster(
        config=cfg,
        model_backend="numpy",
        calibrate_probs=True,
        conformal_intervals=True,
    )
    fc_pert.fit(df_pert)

    X_probe = fc_orig._prepare_design_matrix(df.iloc[:10], fc_orig._feature_columns)
    np.testing.assert_allclose(
        fc_orig._classifiers[h].predict_proba(X_probe),
        fc_pert._classifiers[h].predict_proba(X_probe),
        rtol=0.0,
        atol=1e-12,
    )
    for q in OilQuantForecaster.QUANTILES:
        np.testing.assert_allclose(
            fc_orig._quantile_models[h][q].predict(X_probe),
            fc_pert._quantile_models[h][q].predict(X_probe),
            rtol=0.0,
            atol=1e-12,
        )


def test_enforce_coherence_false_allows_skewed_median_but_preserves_monotonicity() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_frames(n_days=140, seed=41))
    cfg = EngineConfig(horizons=(5,))

    class _MockClf:
        def __init__(self, prob: float) -> None:
            self.prob = prob

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.column_stack([np.full(len(X), 1.0 - self.prob), np.full(len(X), self.prob)])

    class _MockReg:
        def __init__(self, val: float) -> None:
            self.val = val

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X), self.val, dtype=float)

    spot = 80.0

    # Coherence OFF: bearish p_up=0.35 with positive raw median p50=+0.012 stays positive
    fc_off = OilQuantForecaster(
        config=cfg,
        model_backend="numpy",
        calibrate_probs=False,
        conformal_intervals=False,
        enforce_coherence=False,
    )
    fc_off.fit(df)
    fc_off._classifiers[5] = _MockClf(0.35)
    fc_off._quantile_models[5] = {
        0.10: _MockReg(-0.04),
        0.50: _MockReg(0.012),
        0.90: _MockReg(0.06),
    }
    out_off = fc_off.predict_horizon(df, horizon_days=5, current_price=spot)
    assert out_off.p_up == pytest.approx(0.35)
    assert out_off.p50_ret == pytest.approx(0.012)
    assert out_off.p50_price > spot
    assert out_off.p10_ret <= out_off.p50_ret <= out_off.p90_ret
    assert out_off.p10_price <= out_off.p50_price <= out_off.p90_price

    # Coherence OFF with inverted raw quantiles still enforces P10 <= P50 <= P90
    fc_off._quantile_models[5] = {
        0.10: _MockReg(0.05),
        0.50: _MockReg(0.012),
        0.90: _MockReg(-0.03),
    }
    out_inv = fc_off.predict_horizon(df, horizon_days=5, current_price=spot)
    assert out_inv.p10_ret == pytest.approx(-0.03)
    assert out_inv.p50_ret == pytest.approx(0.012)
    assert out_inv.p90_ret == pytest.approx(0.05)
    assert out_inv.p10_price <= out_inv.p50_price <= out_inv.p90_price

    # Coherence ON forces median <= 0.0 for bearish p_up=0.35
    fc_on = OilQuantForecaster(
        config=cfg,
        model_backend="numpy",
        calibrate_probs=False,
        conformal_intervals=False,
        enforce_coherence=True,
    )
    fc_on.fit(df)
    fc_on._classifiers[5] = _MockClf(0.35)
    fc_on._quantile_models[5] = {
        0.10: _MockReg(-0.04),
        0.50: _MockReg(0.012),
        0.90: _MockReg(0.06),
    }
    out_on = fc_on.predict_horizon(df, horizon_days=5, current_price=spot)
    assert out_on.p50_ret <= 0.0
    assert out_on.p50_price <= spot


def test_brier_ece_and_mean_interval_width_exact_math() -> None:
    # Empty arrays -> 0.0
    assert brier_score(np.array([]), np.array([])) == 0.0
    assert expected_calibration_error(np.array([]), np.array([])) == 0.0

    # Exact Brier score: mean((p - y)^2)
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.8, 0.2, 0.6, 0.4])
    # Errors: (-0.2)^2=0.04, 0.2^2=0.04, (-0.4)^2=0.16, 0.4^2=0.16 -> mean = 0.10
    assert brier_score(y, p) == pytest.approx(0.10)

    # Perfect calibration in 2 bins:
    # Bin [0.2, 0.3): two points at p=0.25 with y=[0, 0] -> conf=0.25, acc=0.0, |diff|=0.25, weight=2/4
    # Bin [0.8, 0.9): two points at p=0.85 with y=[1, 1] -> conf=0.85, acc=1.0, |diff|=0.15, weight=2/4
    # ECE = 0.5 * 0.25 + 0.5 * 0.15 = 0.20
    y_ece = np.array([0.0, 0.0, 1.0, 1.0])
    p_ece = np.array([0.25, 0.25, 0.85, 0.85])
    assert expected_calibration_error(y_ece, p_ece, n_bins=10) == pytest.approx(0.20)

    # Exact mean_interval_width_80 via WalkForwardBacktester with NaiveEmpiricalForecaster
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_frames(n_days=200, seed=61))
    cfg = EngineConfig(
        horizons=(5, 10),
        backtest_train_window=60,
        backtest_step_size=21,
        backtest_purge_days=10,
    )
    bt = WalkForwardBacktester(
        config=cfg,
        forecaster_factory=lambda c: NaiveEmpiricalForecaster(config=c),
    )
    res = bt.run(df)
    for h in (5, 10):
        sub = res.predictions_df[res.predictions_df["horizon_days"] == h]
        expected_width = float(np.mean(sub["p90_ret"].to_numpy() - sub["p10_ret"].to_numpy()))
        expected_brier = brier_score(
            (sub["realized_ret"].to_numpy() > 0.0).astype(float),
            sub["p_up"].to_numpy(),
        )
        expected_ece = expected_calibration_error(
            (sub["realized_ret"].to_numpy() > 0.0).astype(float),
            sub["p_up"].to_numpy(),
            n_bins=10,
        )
        m = res.per_horizon[h]
        assert m.mean_interval_width_80 == pytest.approx(expected_width)
        assert m.brier_score == pytest.approx(expected_brier)
        assert m.ece_10 == pytest.approx(expected_ece)


def test_forecast_ablation_synthetic_cli_and_gate_exit_codes(tmp_path: Path) -> None:
    # Passing gate + artifact saving to tmp_path
    rc_pass = forecast_ablation.main(
        [
            "--mode",
            "synthetic",
            "--output-dir",
            str(tmp_path),
            "--max-brier",
            "0.30",
            "--min-coverage-80",
            "0.65",
        ]
    )
    assert rc_pass == 0

    md_path = tmp_path / "latest_ablation_report.md"
    json_path = tmp_path / "latest_ablation_eval.json"
    assert md_path.exists()
    assert json_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Horizon 5D" in md_text
    assert "## Horizon 10D" in md_text
    assert "LightGBM + Platt + Split CQR (Coherence ON)" in md_text

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "synthetic"
    assert len(payload["variants"]) == 5

    # Failing gates must exit with code 1
    rc_fail_brier = forecast_ablation.main(
        ["--mode", "synthetic", "--no-save", "--max-brier", "0.01"]
    )
    assert rc_fail_brier == 1

    rc_fail_cov_min = forecast_ablation.main(
        ["--mode", "synthetic", "--no-save", "--min-coverage-80", "0.999"]
    )
    assert rc_fail_cov_min == 1

    rc_fail_cov_max = forecast_ablation.main(
        ["--mode", "synthetic", "--no-save", "--max-coverage-80", "0.10"]
    )
    assert rc_fail_cov_max == 1
