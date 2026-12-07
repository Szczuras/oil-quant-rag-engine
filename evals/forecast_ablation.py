"""Walk-Forward Forecast Calibration & Ablation Benchmark for Oil Quant RAG Engine.

Benchmarks 5 forecasting configurations under strict purged walk-forward validation:
  1. Naive Random Walk (Empirical Quantiles)
  2. NumPy Fallback (Logistic + Ridge)
  3. LightGBM Raw (Coherence ON)
  4. LightGBM Raw (Coherence OFF)
  5. LightGBM + Platt + Split CQR (Coherence ON)

Audits directional accuracy, Brier score, 10-bin ECE, mean pinball loss, 80% interval
coverage, mean 80% interval width, Sharpe ratio, and max drawdown across 5D and 10D
horizons.

Usage:
    # Fast offline synthetic regime-shift CI gate ($0 API cost)
    python evals/forecast_ablation.py --mode synthetic --no-save --max-brier 0.30 --min-coverage-80 0.65

    # Full live 5-year WTI/Brent/DXY/^TNX/XLE walk-forward ablation benchmark
    python evals/forecast_ablation.py --mode live
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backtester import HorizonBacktestMetrics, WalkForwardBacktester  # noqa: E402
from config import EngineConfig  # noqa: E402
from forecaster import NaiveEmpiricalForecaster, OilQuantForecaster  # noqa: E402
from market_data import OilMarketDataProcessor  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"
PRIMARY_VARIANT_KEY = "lgbm_platt_cqr_coherence_on"


@dataclass(frozen=True)
class AblationVariantSpec:
    """Definition of one model configuration in the ablation study."""

    key: str
    label: str
    factory: Callable[[EngineConfig], Any]


@dataclass
class VariantAblationResult:
    """Aggregated walk-forward metrics for one ablation variant."""

    key: str
    label: str
    backend: str
    elapsed_sec: float
    per_horizon: dict[int, HorizonBacktestMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "backend": self.backend,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "per_horizon": {str(h): m.to_dict() for h, m in self.per_horizon.items()},
        }


def build_synthetic_oil_dataset(
    n_days: int = 600,
    seed: int = 42,
    config: EngineConfig | None = None,
) -> pd.DataFrame:
    """Build a deterministic multi-asset synthetic oil dataset with volatility regime shifts.

    Simulates 600 business days of correlated WTI (CL=F), Brent (BZ=F), DXY (DX-Y.NYB),
    10Y Treasury yield (^TNX), and Energy ETF (XLE) across alternating calm, trending,
    and high-volatility shock regimes, then processes them through the production
    strictly causal OilMarketDataProcessor.prepare_features pipeline.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Volatility & drift regimes across the 600-day horizon
    vol_schedule = np.full(n_days, 0.016, dtype=float)
    drift_schedule = np.full(n_days, 0.0002, dtype=float)

    # Regime 1 (days 0..149): calm upward drift
    vol_schedule[:150] = 0.014
    drift_schedule[:150] = 0.0005
    # Regime 2 (days 150..279): supply shock / high-vol selloff & whipsaw
    vol_schedule[150:280] = 0.032
    drift_schedule[150:280] = -0.0006
    # Regime 3 (days 280..419): range-bound normalization
    vol_schedule[280:420] = 0.015
    drift_schedule[280:420] = 0.0003
    # Regime 4 (days 420..519): geopolitical spike (elevated vol + positive drift)
    vol_schedule[420:520] = 0.028
    drift_schedule[420:520] = 0.0007
    # Regime 5 (days 520..end): moderate mean-reverting regime
    vol_schedule[520:] = 0.018
    drift_schedule[520:] = -0.0002

    # Correlated macro innovations
    dxy_rets = rng.normal(0.00005, 0.0045, size=n_days)
    rates_chg = rng.normal(0.0, 0.045, size=n_days)
    oil_idio = rng.normal(0.0, 1.0, size=n_days)

    wti_rets = np.zeros(n_days, dtype=float)
    for t in range(n_days):
        # Mild short-horizon momentum + inverse DXY sensitivity + regime vol
        prev_mom = 0.10 * wti_rets[t - 1] if t > 0 else 0.0
        wti_rets[t] = (
            drift_schedule[t]
            + prev_mom
            - 0.65 * dxy_rets[t]
            + vol_schedule[t] * oil_idio[t]
        )

    wti_close = 74.0 * np.exp(np.cumsum(wti_rets))
    # Brent tracks WTI with a stationary mean-reverting spread around +$4.0
    spread_noise = rng.normal(0.0, 0.30, size=n_days)
    spread = np.zeros(n_days, dtype=float)
    spread[0] = -4.0
    for t in range(1, n_days):
        spread[t] = 0.90 * spread[t - 1] + 0.10 * (-4.0) + spread_noise[t]
    brent_close = np.maximum(wti_close - spread, 20.0)

    dxy_close = 102.0 * np.exp(np.cumsum(dxy_rets))
    rates_close = np.clip(3.8 + np.cumsum(rates_chg), 1.5, 6.5)
    xle_rets = 0.55 * wti_rets + rng.normal(0.0002, 0.009, size=n_days)
    xle_close = 84.0 * np.exp(np.cumsum(xle_rets))

    def _to_ohlcv(close_arr: np.ndarray, base_vol: float) -> pd.DataFrame:
        open_px = close_arr * (1.0 + rng.normal(0.0, 0.0025, size=n_days))
        intraday = np.abs(rng.normal(0.0, 0.008, size=n_days)) + 0.002
        high_px = np.maximum(open_px, close_arr) * (1.0 + intraday)
        low_px = np.minimum(open_px, close_arr) * (1.0 - intraday)
        vol = (
            base_vol
            * (1.0 + 18.0 * np.abs(np.diff(close_arr, prepend=close_arr[0]) / close_arr))
            * rng.uniform(0.75, 1.35, size=n_days)
        )
        return pd.DataFrame(
            {
                "Open": open_px,
                "High": high_px,
                "Low": low_px,
                "Close": close_arr,
                "Volume": vol,
            },
            index=dates,
        )

    asset_frames = {
        "CL=F": _to_ohlcv(wti_close, 300_000.0),
        "BZ=F": _to_ohlcv(brent_close, 220_000.0),
        "DX-Y.NYB": _to_ohlcv(dxy_close, 120_000.0),
        "^TNX": _to_ohlcv(rates_close, 100_000.0),
        "XLE": _to_ohlcv(xle_close, 15_000_000.0),
    }

    proc = OilMarketDataProcessor(config=config or EngineConfig())
    return proc.prepare_features(asset_frames)


def default_ablation_variants() -> list[AblationVariantSpec]:
    """Return the 5 canonical Sprint 3 ablation variants."""
    return [
        AblationVariantSpec(
            key="naive_empirical",
            label="Naive Random Walk (Empirical Quantiles)",
            factory=lambda cfg: NaiveEmpiricalForecaster(config=cfg),
        ),
        AblationVariantSpec(
            key="numpy_fallback",
            label="NumPy Fallback (Logistic + Ridge)",
            factory=lambda cfg: OilQuantForecaster(
                config=cfg,
                model_backend="numpy",
                calibrate_probs=False,
                conformal_intervals=False,
            ),
        ),
        AblationVariantSpec(
            key="lgbm_raw_coherence_on",
            label="LightGBM Raw (Coherence ON)",
            factory=lambda cfg: OilQuantForecaster(
                config=cfg,
                model_backend="auto",
                calibrate_probs=False,
                conformal_intervals=False,
                enforce_coherence=True,
            ),
        ),
        AblationVariantSpec(
            key="lgbm_raw_coherence_off",
            label="LightGBM Raw (Coherence OFF)",
            factory=lambda cfg: OilQuantForecaster(
                config=cfg,
                model_backend="auto",
                calibrate_probs=False,
                conformal_intervals=False,
                enforce_coherence=False,
            ),
        ),
        AblationVariantSpec(
            key=PRIMARY_VARIANT_KEY,
            label="LightGBM + Platt + Split CQR (Coherence ON)",
            factory=lambda cfg: OilQuantForecaster(
                config=cfg,
                model_backend="auto",
                calibrate_probs=True,
                conformal_intervals=True,
                enforce_coherence=True,
            ),
        ),
    ]


def run_ablation(
    df: pd.DataFrame,
    config: EngineConfig | None = None,
    *,
    train_window: int | None = None,
    step_size: int | None = None,
    purge_days: int | None = None,
    tx_cost_bps: float | None = None,
    variants: Sequence[AblationVariantSpec] | None = None,
) -> list[VariantAblationResult]:
    """Execute purged walk-forward backtests across all ablation variants."""
    cfg = config or EngineConfig()
    specs = list(variants) if variants is not None else default_ablation_variants()
    results: list[VariantAblationResult] = []

    for spec in specs:
        t0 = time.perf_counter()
        probe = spec.factory(cfg)
        backend_name = str(getattr(probe, "backend", type(probe).__name__))

        bt = WalkForwardBacktester(config=cfg, forecaster_factory=spec.factory)
        res = bt.run(
            df,
            train_window=train_window,
            step_size=step_size,
            purge_days=purge_days,
            tx_cost_bps=tx_cost_bps,
        )
        elapsed = time.perf_counter() - t0
        results.append(
            VariantAblationResult(
                key=spec.key,
                label=spec.label,
                backend=backend_name,
                elapsed_sec=elapsed,
                per_horizon=res.per_horizon,
            )
        )
    return results


def evaluate_gates(
    results: Sequence[VariantAblationResult],
    *,
    max_brier: float | None = None,
    min_coverage_80: float | None = None,
    max_coverage_80: float | None = None,
    primary_key: str = PRIMARY_VARIANT_KEY,
) -> list[str]:
    """Check regression gates on the primary calibrated variant across horizons."""
    primary = next((r for r in results if r.key == primary_key), None)
    if primary is None and results:
        primary = results[-1]
    if primary is None:
        return ["No ablation results available to check gates."]

    failures: list[str] = []
    for h, m in sorted(primary.per_horizon.items()):
        if max_brier is not None and m.brier_score > max_brier:
            failures.append(
                f"{primary.label} ({h}D): brier_score={m.brier_score:.4f} > max_brier={max_brier:.4f}"
            )
        if min_coverage_80 is not None and m.coverage_80 < min_coverage_80:
            failures.append(
                f"{primary.label} ({h}D): coverage_80={m.coverage_80:.4f} < min_coverage_80={min_coverage_80:.4f}"
            )
        if max_coverage_80 is not None and m.coverage_80 > max_coverage_80:
            failures.append(
                f"{primary.label} ({h}D): coverage_80={m.coverage_80:.4f} > max_coverage_80={max_coverage_80:.4f}"
            )
    return failures


def render_ablation_markdown(
    results: Sequence[VariantAblationResult],
    *,
    mode: str,
    df: pd.DataFrame,
    train_window: int,
    step_size: int,
    purge_days: int,
    tx_cost_bps: float,
    horizons: Sequence[int] = (5, 10),
) -> str:
    """Render portfolio-ready per-horizon Markdown tables for the ablation benchmark."""
    start_dt = df.index.min().strftime("%Y-%m-%d") if not df.empty else "n/a"
    end_dt = df.index.max().strftime("%Y-%m-%d") if not df.empty else "n/a"
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# Oil Quant Forecaster — Walk-Forward Calibration & Ablation Report",
        "",
        f"- **Mode:** `{mode}`",
        f"- **Dataset:** {len(df)} feature rows (`{start_dt}` to `{end_dt}`)",
        f"- **Walk-Forward Setup:** train_window=`{train_window}d`, step_size=`{step_size}d`, purge_days=`{purge_days}d`, tx_cost=`{tx_cost_bps:.1f} bps`",
        f"- **Generated:** {generated_at}",
        "",
    ]

    for h in horizons:
        h_int = int(h)
        lines.extend(
            [
                f"## Horizon {h_int}D",
                "",
                "| Variant | Dir Acc | Brier | ECE-10 | Mean Pinball | Coverage-80 | Width-80 | Sharpe | Max DD |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in results:
            m = r.per_horizon.get(h_int)
            if m is None:
                continue
            name_cell = f"**{r.label}**" if r.key == PRIMARY_VARIANT_KEY else r.label
            lines.append(
                f"| {name_cell} | {m.directional_accuracy * 100:.1f}% | "
                f"{m.brier_score:.4f} | {m.ece_10:.4f} | {m.mean_pinball_loss:.4f} | "
                f"{m.coverage_80 * 100:.1f}% | {m.mean_interval_width_80 * 100:.2f}% | "
                f"{m.sharpe_ratio:.2f} | {m.max_drawdown * 100:.1f}% |"
            )
        lines.append("")

    # Highlight calibration delta between LightGBM Raw (Coherence ON) and LightGBM + Platt + Split CQR
    raw_res = next((r for r in results if r.key == "lgbm_raw_coherence_on"), None)
    cal_res = next((r for r in results if r.key == PRIMARY_VARIANT_KEY), None)
    if raw_res is not None and cal_res is not None:
        lines.extend(["## Calibration Impact (Platt + Split CQR vs. LightGBM Raw)", ""])
        for h in horizons:
            h_int = int(h)
            mr = raw_res.per_horizon.get(h_int)
            mc = cal_res.per_horizon.get(h_int)
            if mr is None or mc is None:
                continue
            d_brier = mc.brier_score - mr.brier_score
            d_ece = mc.ece_10 - mr.ece_10
            d_cov = (mc.coverage_80 - mr.coverage_80) * 100.0
            d_wid = (mc.mean_interval_width_80 - mr.mean_interval_width_80) * 100.0
            lines.append(
                f"- **{h_int}D:** Brier `{mr.brier_score:.4f} -> {mc.brier_score:.4f}` (`{d_brier:+.4f}`), "
                f"ECE-10 `{mr.ece_10:.4f} -> {mc.ece_10:.4f}` (`{d_ece:+.4f}`), "
                f"Coverage-80 `{mr.coverage_80 * 100:.1f}% -> {mc.coverage_80 * 100:.1f}%` (`{d_cov:+.1f} pp`), "
                f"Width-80 `{mr.mean_interval_width_80 * 100:.2f}% -> {mc.mean_interval_width_80 * 100:.2f}%` (`{d_wid:+.2f} pp`)"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward forecast calibration & ablation benchmark for Oil Quant RAG Engine."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "live"),
        default="synthetic",
        help="Dataset mode: 'synthetic' (600d offline regime-shift data) or 'live' (5y yfinance).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--max-brier", type=float, default=None)
    parser.add_argument("--min-coverage-80", type=float, default=None)
    parser.add_argument("--max-coverage-80", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = EngineConfig()

    if args.mode == "synthetic":
        df = build_synthetic_oil_dataset(n_days=600, seed=cfg.random_seed, config=cfg)
        train_window = 180
        step_size = 21
        purge_days = 10
        tx_cost_bps = float(cfg.backtest_tx_cost_bps)
    else:
        proc = OilMarketDataProcessor(config=cfg)
        df = proc.fetch_and_prepare_data()
        train_window = int(cfg.backtest_train_window)
        step_size = int(cfg.backtest_step_size)
        purge_days = int(cfg.backtest_purge_days)
        tx_cost_bps = float(cfg.backtest_tx_cost_bps)

    results = run_ablation(
        df=df,
        config=cfg,
        train_window=train_window,
        step_size=step_size,
        purge_days=purge_days,
        tx_cost_bps=tx_cost_bps,
    )

    md_report = render_ablation_markdown(
        results,
        mode=args.mode,
        df=df,
        train_window=train_window,
        step_size=step_size,
        purge_days=purge_days,
        tx_cost_bps=tx_cost_bps,
        horizons=cfg.horizons,
    )

    if not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        md_path = args.output_dir / "latest_ablation_report.md"
        json_path = args.output_dir / "latest_ablation_eval.json"
        md_path.write_text(md_report, encoding="utf-8")
        payload = {
            "mode": args.mode,
            "num_rows": int(len(df)),
            "start_date": df.index.min().strftime("%Y-%m-%d") if not df.empty else None,
            "end_date": df.index.max().strftime("%Y-%m-%d") if not df.empty else None,
            "walk_forward": {
                "train_window": train_window,
                "step_size": step_size,
                "purge_days": purge_days,
                "tx_cost_bps": tx_cost_bps,
            },
            "variants": [r.to_dict() for r in results],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved ablation report -> {md_path}")
        print(f"Saved ablation JSON   -> {json_path}")

    print(f"\n=== Forecast Ablation Summary ({args.mode}) ===")
    for h in cfg.horizons:
        h_int = int(h)
        print(f"\n[Horizon {h_int}D]")
        for r in results:
            m = r.per_horizon[h_int]
            print(
                f"- {r.label}: DirAcc={m.directional_accuracy*100:.1f}%, "
                f"Brier={m.brier_score:.4f}, ECE10={m.ece_10:.4f}, "
                f"Pinball={m.mean_pinball_loss:.4f}, Cov80={m.coverage_80*100:.1f}%, "
                f"Width80={m.mean_interval_width_80*100:.2f}%, "
                f"Sharpe={m.sharpe_ratio:.2f}, MaxDD={m.max_drawdown*100:.1f}%"
            )

    failures = evaluate_gates(
        results,
        max_brier=args.max_brier,
        min_coverage_80=args.min_coverage_80,
        max_coverage_80=args.max_coverage_80,
    )
    if failures:
        for msg in failures:
            print(f"GATE FAILED: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
