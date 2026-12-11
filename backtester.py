"""Purged walk-forward backtester with pinball, Brier, ECE, and coverage metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from config import EngineConfig
from forecaster import OilQuantForecaster


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute mean quantile pinball loss for quantile ``q`` in (0, 1)."""
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    loss = np.maximum(q * err, (q - 1.0) * err)
    return float(np.mean(loss)) if len(loss) else 0.0


def brier_score(y_up: np.ndarray, p_up: np.ndarray) -> float:
    """Compute Brier score (MSE) between binary ``y_up`` in {0, 1} and ``p_up`` in [0, 1]."""
    y = np.asarray(y_up, dtype=float)
    p = np.asarray(p_up, dtype=float)
    if len(y) == 0:
        return 0.0
    p = np.clip(p, 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_up: np.ndarray,
    p_up: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute uniform-bin weighted Expected Calibration Error (ECE)."""
    y = np.asarray(y_up, dtype=float)
    p = np.asarray(p_up, dtype=float)
    n = len(y)
    if n == 0:
        return 0.0

    bins = max(1, int(n_bins))
    p = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        low = edges[i]
        high = edges[i + 1]
        if i < bins - 1:
            mask = (p >= low) & (p < high)
        else:
            mask = (p >= low) & (p <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc_bin = float(np.mean(y[mask]))
        conf_bin = float(np.mean(p[mask]))
        ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


@dataclass(frozen=True)
class HorizonBacktestMetrics:
    """Out-of-sample evaluation metrics for a single forecast horizon."""

    horizon_days: int
    num_predictions: int
    directional_accuracy: float
    pinball_loss_p10: float
    pinball_loss_p50: float
    pinball_loss_p90: float
    mean_pinball_loss: float
    coverage_80: float
    below_p10_rate: float
    above_p90_rate: float
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    tx_cost_bps: float
    brier_score: float = 0.0
    ece_10: float = 0.0
    mean_interval_width_80: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class BacktestResult:
    """Complete walk-forward backtest output across all configured horizons."""

    per_horizon: dict[int, HorizonBacktestMetrics]
    predictions_df: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics per horizon."""
        return {
            "per_horizon": {str(h): m.to_dict() for h, m in self.per_horizon.items()},
            "num_rows": int(len(self.predictions_df)),
        }


class WalkForwardBacktester:
    """Purged walk-forward backtester with transaction-cost-adjusted strategy simulation."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        forecaster_factory: Callable[[EngineConfig], OilQuantForecaster] | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.forecaster_factory = forecaster_factory or (
            lambda cfg: OilQuantForecaster(config=cfg)
        )

    def run(
        self,
        df: pd.DataFrame,
        train_window: int | None = None,
        step_size: int | None = None,
        purge_days: int | None = None,
        tx_cost_bps: float | None = None,
        long_threshold: float | None = None,
        short_threshold: float | None = None,
    ) -> BacktestResult:
        """Execute a purged walk-forward backtest on a prepared feature DataFrame."""
        if "close" not in df.columns:
            raise ValueError("Input DataFrame must contain a 'close' column.")

        train_win = int(train_window or self.config.backtest_train_window)
        step = int(step_size or self.config.backtest_step_size)
        purge = int(purge_days if purge_days is not None else self.config.backtest_purge_days)
        cost_bps = float(tx_cost_bps if tx_cost_bps is not None else self.config.backtest_tx_cost_bps)
        long_th = float(long_threshold if long_threshold is not None else self.config.backtest_long_threshold)
        short_th = float(short_threshold if short_threshold is not None else self.config.backtest_short_threshold)

        n = len(df)
        max_h = max(int(h) for h in self.config.horizons)
        eff_purge = max(purge, max_h)

        # Ensure enough history for at least one walk-forward fold
        min_start = min(train_win + eff_purge, max(30, n // 3))
        if n <= min_start + max_h:
            raise ValueError(
                f"Insufficient rows ({n}) for walk-forward backtest with "
                f"min_start={min_start} and max_horizon={max_h}."
            )

        records: list[dict[str, Any]] = []
        close = df["close"].astype(float)

        for t_start in range(min_start, n - max_h, step):
            # Strict purge: no training row's forward target may overlap t_start.
            train_end = t_start - eff_purge
            train_start = max(0, train_end - train_win)
            if train_end - train_start < 20:
                continue

            train_df = df.iloc[train_start:train_end]
            model = self.forecaster_factory(self.config)
            model.fit(train_df)

            block_end = min(t_start + step, n - max_h)
            for t in range(t_start, block_end):
                # Predict using strictly causal slice ending at t (inclusive)
                # Only last row is used for features, so no future rows are accessed.
                window_df = df.iloc[t : t + 1]
                forecasts = model.predict(window_df)
                dt = df.index[t]
                px = float(close.iloc[t])

                for h, fc in forecasts.items():
                    realized_ret = float(close.iloc[t + h] / px - 1.0)
                    records.append(
                        {
                            "date": dt,
                            "horizon_days": int(h),
                            "close": px,
                            "p_up": fc.p_up,
                            "p10_ret": fc.p10_ret,
                            "p50_ret": fc.p50_ret,
                            "p90_ret": fc.p90_ret,
                            "realized_ret": realized_ret,
                        }
                    )

        pred_df = pd.DataFrame(records)
        per_horizon: dict[int, HorizonBacktestMetrics] = {}

        for h in self.config.horizons:
            h_int = int(h)
            sub = pred_df[pred_df["horizon_days"] == h_int].sort_values("date")
            per_horizon[h_int] = self._compute_horizon_metrics(
                sub=sub,
                horizon_days=h_int,
                tx_cost_bps=cost_bps,
                long_threshold=long_th,
                short_threshold=short_th,
            )

        return BacktestResult(per_horizon=per_horizon, predictions_df=pred_df)

    @staticmethod
    def _compute_horizon_metrics(
        sub: pd.DataFrame,
        horizon_days: int,
        tx_cost_bps: float,
        long_threshold: float,
        short_threshold: float,
    ) -> HorizonBacktestMetrics:
        if sub.empty:
            return HorizonBacktestMetrics(
                horizon_days=horizon_days,
                num_predictions=0,
                directional_accuracy=0.0,
                pinball_loss_p10=0.0,
                pinball_loss_p50=0.0,
                pinball_loss_p90=0.0,
                mean_pinball_loss=0.0,
                coverage_80=0.0,
                below_p10_rate=0.0,
                above_p90_rate=0.0,
                total_return=0.0,
                annualized_return=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                win_rate=0.0,
                num_trades=0,
                tx_cost_bps=tx_cost_bps,
                brier_score=0.0,
                ece_10=0.0,
                mean_interval_width_80=0.0,
            )

        y = sub["realized_ret"].to_numpy(dtype=float)
        p_up = sub["p_up"].to_numpy(dtype=float)
        p10 = sub["p10_ret"].to_numpy(dtype=float)
        p50 = sub["p50_ret"].to_numpy(dtype=float)
        p90 = sub["p90_ret"].to_numpy(dtype=float)

        y_up = (y > 0.0).astype(float)
        dir_acc = float(np.mean((p_up >= 0.5) == (y > 0.0)))
        brier = brier_score(y_up, p_up)
        ece = expected_calibration_error(y_up, p_up, n_bins=10)
        pb10 = pinball_loss(y, p10, 0.10)
        pb50 = pinball_loss(y, p50, 0.50)
        pb90 = pinball_loss(y, p90, 0.90)
        mean_pb = float((pb10 + pb50 + pb90) / 3.0)

        cov80 = float(np.mean((y >= p10) & (y <= p90)))
        below10 = float(np.mean(y < p10))
        above90 = float(np.mean(y > p90))
        width80 = float(np.mean(p90 - p10))

        # Non-overlapping horizon-stepped strategy simulation
        sampled = sub.iloc[:: max(1, horizon_days)].reset_index(drop=True)
        positions = np.where(
            sampled["p_up"].to_numpy(dtype=float) >= long_threshold,
            1.0,
            np.where(sampled["p_up"].to_numpy(dtype=float) <= short_threshold, -1.0, 0.0),
        )
        sampled_rets = sampled["realized_ret"].to_numpy(dtype=float)

        prev_pos = np.concatenate(([0.0], positions[:-1]))
        turnover = np.abs(positions - prev_pos)
        cost_rate = tx_cost_bps / 10000.0
        net_rets = positions * sampled_rets - turnover * cost_rate

        equity = np.cumprod(1.0 + net_rets)
        total_ret = float(equity[-1] - 1.0) if len(equity) else 0.0

        periods_per_year = 252.0 / max(1, horizon_days)
        n_periods = max(1, len(net_rets))
        if len(equity) and equity[-1] > 0:
            ann_ret = float(equity[-1] ** (periods_per_year / n_periods) - 1.0)
        else:
            ann_ret = -1.0

        std = float(np.std(net_rets, ddof=1)) if len(net_rets) > 1 else 0.0
        sharpe = (
            float((np.mean(net_rets) / std) * np.sqrt(periods_per_year))
            if std > 1e-12
            else 0.0
        )

        running_max = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        drawdowns = equity / running_max - 1.0
        max_dd = float(np.min(drawdowns)) if len(drawdowns) else 0.0

        active_mask = positions != 0.0
        num_trades = int(np.sum(turnover > 0.0))
        win_rate = (
            float(np.mean(net_rets[active_mask] > 0.0))
            if np.any(active_mask)
            else 0.0
        )

        return HorizonBacktestMetrics(
            horizon_days=horizon_days,
            num_predictions=int(len(sub)),
            directional_accuracy=dir_acc,
            pinball_loss_p10=pb10,
            pinball_loss_p50=pb50,
            pinball_loss_p90=pb90,
            mean_pinball_loss=mean_pb,
            coverage_80=cov80,
            below_p10_rate=below10,
            above_p90_rate=above90,
            total_return=total_ret,
            annualized_return=ann_ret,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
            num_trades=num_trades,
            tx_cost_bps=tx_cost_bps,
            brier_score=brier,
            ece_10=ece,
            mean_interval_width_80=width80,
        )
