"""Tests for market_data, forecaster, and purged walk-forward backtester."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester import WalkForwardBacktester, pinball_loss
from config import EngineConfig, HeadlineCatalyst
from forecaster import OilForecast, OilQuantForecaster
from market_data import OilMarketDataProcessor


def _make_synthetic_asset_frames(n_days: int = 180, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)

    def _ohlcv(base: float, vol: float) -> pd.DataFrame:
        rets = rng.normal(0.0003, vol, size=n_days)
        close = base * np.exp(np.cumsum(rets))
        open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        volume = rng.integers(100_000, 500_000, size=n_days).astype(float)
        return pd.DataFrame(
            {"Open": open_px, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": volume},
            index=dates,
        )

    return {
        "CL=F": _ohlcv(75.0, 0.02),
        "BZ=F": _ohlcv(79.0, 0.019),
        "DX-Y.NYB": _ohlcv(103.0, 0.005),
        "^TNX": _ohlcv(4.2, 0.015),
        "XLE": _ohlcv(88.0, 0.014),
    }


def _make_news_catalysts(dates: pd.DatetimeIndex, n_days: int = 10) -> list[HeadlineCatalyst]:
    catalysts: list[HeadlineCatalyst] = []
    for i in range(n_days):
        dt = dates[-(n_days - i)]
        catalysts.append(
            HeadlineCatalyst(
                source="OilPrice",
                text=f"OPEC supply update day {i}",
                published_ts=dt.strftime("%Y-%m-%dT12:00:00Z"),
                headline_hash=f"hash_{i}",
                catalyst="supply_cut" if i % 2 == 0 else "demand_macro",
                oil_impact="bullish" if i % 2 == 0 else "bearish",
                confidence=0.8,
                horizon=5,
                reason="Synthetic catalyst",
            )
        )
    return catalysts


def test_market_data_features_and_zero_lookahead() -> None:
    proc = OilMarketDataProcessor()
    frames = _make_synthetic_asset_frames(n_days=160, seed=7)
    df = proc.prepare_features(frames)

    assert "close" in df.columns
    for col in OilMarketDataProcessor.FEATURE_COLUMNS:
        assert col in df.columns
    assert not df.isna().any().any()
    assert df.index.tz is None

    # Strict lookahead audit: perturb all future rows after cutoff T and verify
    # all feature rows <= T remain bitwise identical.
    cutoff_idx = len(frames["CL=F"]) - 25
    cutoff_date = frames["CL=F"].index[cutoff_idx]

    perturbed_frames = {k: v.copy() for k, v in frames.items()}
    for k, f in perturbed_frames.items():
        mask = f.index > cutoff_date
        f.loc[mask, "Close"] = f.loc[mask, "Close"] * 2.5 + 10.0
        f.loc[mask, "Open"] = f.loc[mask, "Open"] * 2.5 + 10.0
        f.loc[mask, "Volume"] = f.loc[mask, "Volume"] * 10.0

    df_perturbed = proc.prepare_features(perturbed_frames)
    pre_orig = df.loc[df.index <= cutoff_date]
    pre_pert = df_perturbed.loc[df_perturbed.index <= cutoff_date]
    pd.testing.assert_frame_equal(pre_orig, pre_pert)


def test_market_data_never_backfills_secondary_assets() -> None:
    proc = OilMarketDataProcessor()
    frames = _make_synthetic_asset_frames(n_days=100, seed=11)
    # Remove early Brent rows; prepare_features must NOT backfill them.
    frames["BZ=F"] = frames["BZ=F"].iloc[30:].copy()
    df = proc.prepare_features(frames)
    assert df.index.min() >= frames["BZ=F"].index[0]


def test_market_data_drops_sunday_futures_open_rows() -> None:
    proc = OilMarketDataProcessor()
    frames = _make_synthetic_asset_frames(n_days=80, seed=13)
    # Inject a Sunday futures-open row into CL=F
    sunday = pd.Timestamp("2024-05-05")  # Sunday
    assert sunday.dayofweek == 6
    frames["CL=F"].loc[sunday] = frames["CL=F"].iloc[-1]
    df = proc.prepare_features(frames)
    assert (df.index.dayofweek < 5).all()
    assert sunday not in df.index


def test_oil_forecast_enforces_monotonicity() -> None:
    with pytest.raises(ValueError):
        OilForecast(
            horizon_days=5,
            p_up=0.55,
            p10_ret=0.02,
            p50_ret=0.01,  # invalid: p10 > p50
            p90_ret=0.05,
            p10_price=76.5,
            p50_price=75.75,
            p90_price=78.75,
        )


@pytest.mark.parametrize("backend", ["numpy", "gb", "auto"])
def test_forecaster_quantile_monotonicity_and_cold_start(backend: str) -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=180, seed=19))
    cfg = EngineConfig(horizons=(5, 10))

    # Cold-start: no news history -> _use_news_in_model stays False
    fc_cold = OilQuantForecaster(config=cfg, model_backend=backend, min_news_days=5)
    preds_cold = fc_cold.fit_predict(df, news_catalysts=None)
    assert fc_cold._use_news_in_model is False
    assert set(preds_cold.keys()) == {5, 10}
    for h, f in preds_cold.items():
        assert 0.0 <= f.p_up <= 1.0
        assert f.p10_ret <= f.p50_ret <= f.p90_ret
        assert f.p10_price <= f.p50_price <= f.p90_price

    # Warm news history: >= min_news_days -> _use_news_in_model becomes True
    catalysts = _make_news_catalysts(df.index, n_days=8)
    fc_warm = OilQuantForecaster(config=cfg, model_backend=backend, min_news_days=5)
    preds_warm = fc_warm.fit_predict(df, news_catalysts=catalysts)
    assert fc_warm._use_news_in_model is True
    for f in preds_warm.values():
        assert f.p10_ret <= f.p50_ret <= f.p90_ret
        assert f.p10_price <= f.p50_price <= f.p90_price


def test_forecaster_sorts_inverted_raw_quantiles() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=120, seed=23))
    cfg = EngineConfig(horizons=(5,))
    fc = OilQuantForecaster(config=cfg, model_backend="numpy")
    fc.fit(df)

    class _InvertedReg:
        def __init__(self, val: float) -> None:
            self.val = val

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X), self.val, dtype=float)

    # Deliberately invert P10 > P50 > P90
    fc._quantile_models[5] = {
        0.10: _InvertedReg(0.08),
        0.50: _InvertedReg(0.01),
        0.90: _InvertedReg(-0.04),
    }
    out = fc.predict_horizon(df, horizon_days=5, current_price=80.0)
    assert out.p10_ret == pytest.approx(-0.04)
    assert out.p50_ret == pytest.approx(0.01)
    assert out.p90_ret == pytest.approx(0.08)
    assert out.p10_price <= out.p50_price <= out.p90_price


def test_forecaster_tiny_sample_prior_fallback() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=80, seed=31)).iloc[:12]
    fc = OilQuantForecaster(config=EngineConfig(horizons=(5,)), model_backend="numpy")
    preds = fc.fit_predict(df)
    assert 5 in preds
    assert 5 in fc._empirical_priors
    assert preds[5].p10_ret <= preds[5].p50_ret <= preds[5].p90_ret


def test_backtester_purged_splits_and_transaction_costs() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=220, seed=55))
    cfg = EngineConfig(
        horizons=(5, 10),
        backtest_train_window=60,
        backtest_step_size=15,
        backtest_purge_days=10,
    )

    fold_audit: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    class _AuditingForecaster(OilQuantForecaster):
        def fit(self, fit_df, news_catalysts=None, news_features=None):
            self._last_train_end = fit_df.index.max()
            return super().fit(fit_df, news_catalysts=news_catalysts, news_features=news_features)

        def predict(self, pred_df, news_catalysts=None, news_features=None, current_price=None):
            fold_audit.append((self._last_train_end, pred_df.index.min()))
            return super().predict(pred_df, news_catalysts=news_catalysts, news_features=news_features, current_price=current_price)

    bt = WalkForwardBacktester(
        config=cfg,
        forecaster_factory=lambda c: _AuditingForecaster(config=c, model_backend="numpy"),
    )
    res_zero_cost = bt.run(df, tx_cost_bps=0.0)
    res_with_cost = bt.run(df, tx_cost_bps=25.0)

    assert len(fold_audit) > 0
    idx_pos = {dt: i for i, dt in enumerate(df.index)}
    for train_max_dt, test_dt in fold_audit:
        # Strict purge: at least max(purge_days, max_horizon) = 10 trading rows between train_end and test_dt
        assert idx_pos[test_dt] - idx_pos[train_max_dt] >= 11

    for h in (5, 10):
        m0 = res_zero_cost.per_horizon[h]
        m1 = res_with_cost.per_horizon[h]
        assert m0.num_predictions > 0
        assert 0.0 <= m0.directional_accuracy <= 1.0
        assert 0.0 <= m0.coverage_80 <= 1.0
        if m0.num_trades > 0:
            assert m1.total_return <= m0.total_return

    assert pinball_loss(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5) == 0.0
    assert "per_horizon" in res_with_cost.to_dict()


def test_prepare_features_survives_missing_secondary_ticker() -> None:
    proc = OilMarketDataProcessor()
    frames = _make_synthetic_asset_frames(n_days=120, seed=19)
    frames.pop("DX-Y.NYB")
    df = proc.prepare_features(frames)
    assert not df.empty
    assert (df["dxy_ret_1d"] == 0.0).all()
    assert (df["dxy_ret_5d"] == 0.0).all()
    assert (df["dxy_ret_20d"] == 0.0).all()


def test_latest_market_snapshot() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=120, seed=41))
    snap = proc.latest_market_snapshot(df)

    expected_keys = {
        "spot_price",
        "ret_1d_pct",
        "ret_5d_pct",
        "brent_price",
        "wti_brent_spread",
        "dxy_ret_5d_pct",
        "realized_vol_20d",
        "vol_ratio_5_20",
    }
    assert set(snap.keys()) == expected_keys
    last = df.iloc[-1]
    assert snap["spot_price"] == pytest.approx(float(last["close"]))
    assert snap["wti_brent_spread"] == pytest.approx(float(last["wti_brent_spread"]))
    assert snap["brent_price"] == pytest.approx(float(last["close"] - last["wti_brent_spread"]))
    assert snap["ret_1d_pct"] == pytest.approx(float(last["ret_1d"] * 100.0))
    assert snap["ret_5d_pct"] == pytest.approx(float(last["ret_5d"] * 100.0))
    assert snap["dxy_ret_5d_pct"] == pytest.approx(float(last["dxy_ret_5d"] * 100.0))

    empty_snap = OilMarketDataProcessor.latest_market_snapshot(pd.DataFrame())
    assert set(empty_snap.keys()) == expected_keys
    assert empty_snap["spot_price"] == 0.0


def test_forecaster_directional_coherence_between_p_up_and_p50_price() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=140, seed=52))
    cfg = EngineConfig(horizons=(5,))
    fc = OilQuantForecaster(config=cfg, model_backend="numpy")
    fc.fit(df)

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

    spot = 75.0

    # Case 1: Bearish probability (p_up = 0.35 < 0.48), but raw P50 is positive (+0.008)
    fc._classifiers[5] = _MockClf(0.35)
    fc._quantile_models[5] = {
        0.10: _MockReg(-0.04),
        0.50: _MockReg(0.008),
        0.90: _MockReg(0.05),
    }
    bear_out = fc.predict_horizon(df, horizon_days=5, current_price=spot)
    assert bear_out.p_up == pytest.approx(0.35)
    assert bear_out.p50_ret <= 0.0
    assert bear_out.p50_price <= spot
    assert bear_out.p10_ret <= bear_out.p50_ret <= bear_out.p90_ret
    assert bear_out.p10_price <= bear_out.p50_price <= bear_out.p90_price

    # Case 2: Bullish probability (p_up = 0.68 > 0.52), but raw P50 is negative (-0.009)
    fc._classifiers[5] = _MockClf(0.68)
    fc._quantile_models[5] = {
        0.10: _MockReg(-0.04),
        0.50: _MockReg(-0.009),
        0.90: _MockReg(0.05),
    }
    bull_out = fc.predict_horizon(df, horizon_days=5, current_price=spot)
    assert bull_out.p_up == pytest.approx(0.68)
    assert bull_out.p50_ret >= 0.0
    assert bull_out.p50_price >= spot
    assert bull_out.p10_ret <= bull_out.p50_ret <= bull_out.p90_ret
    assert bull_out.p10_price <= bull_out.p50_price <= bull_out.p90_price


def test_forecaster_cold_start_live_news_catalyst_tilt() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=140, seed=63))
    cfg = EngineConfig(horizons=(5, 10))
    fc = OilQuantForecaster(config=cfg, model_backend="numpy", min_news_days=5)

    # Fit in cold-start mode (only 1 day of news < min_news_days=5 -> _use_news_in_model is False)
    latest_ts = df.index[-1].strftime("%Y-%m-%dT14:00:00Z")
    bull_cat = [
        HeadlineCatalyst(
            source="OPEC",
            text="OPEC+ announces surprise 1.5M bpd supply cut",
            published_ts=latest_ts,
            headline_hash="h_bull",
            catalyst="supply_cut",
            oil_impact="bullish",
            confidence=0.92,
            horizon=5,
            reason="Cięcie wydobycia OPEC+ — zmniejsza globalną podaż ropy.",
        )
    ]
    bear_cat = [
        HeadlineCatalyst(
            source="EIA",
            text="Massive US crude inventory build of 9M barrels",
            published_ts=latest_ts,
            headline_hash="h_bear",
            catalyst="eia_inventory",
            oil_impact="bearish",
            confidence=0.92,
            horizon=5,
            reason="Wzrost zapasów EIA — sygnalizuje nadpodaż ropy w USA.",
        )
    ]

    fc.fit(df, news_catalysts=bull_cat)
    assert fc._use_news_in_model is False

    base_preds = fc.predict(df, news_catalysts=None)
    bull_preds = fc.predict(df, news_catalysts=bull_cat)
    bear_preds = fc.predict(df, news_catalysts=bear_cat)

    for h in (5, 10):
        assert bull_preds[h].p_up > base_preds[h].p_up > bear_preds[h].p_up
        assert bull_preds[h].p50_price >= base_preds[h].p50_price >= bear_preds[h].p50_price
        assert bull_preds[h].p90_ret > base_preds[h].p90_ret > bear_preds[h].p90_ret


def test_build_webhook_market_details_and_quotes_meta() -> None:
    proc = OilMarketDataProcessor()
    df = proc.prepare_features(_make_synthetic_asset_frames(n_days=120, seed=77))
    assert "wti_high" in proc.latest_quotes_meta
    assert "brent_high" in proc.latest_quotes_meta

    details = OilMarketDataProcessor.build_webhook_market_details(
        df, quotes_meta=proc.latest_quotes_meta, history_days=30
    )
    assert len(details["series"]) == 30
    assert "date" in details["series"][-1]
    assert "label" in details["series"][-1]
    assert details["brent"]["price"] > 0
    assert details["brent"]["high"] >= details["brent"]["low"]
    assert details["wti"]["high"] >= details["wti"]["low"]
    assert "rsi_14" in details["macro"]
    assert "realized_vol_20d_pct" in details["macro"]

