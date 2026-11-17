"""Dark-mode mobile-optimized WTI forecast fan chart generator for Telegram alerts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

logger = logging.getLogger("oil_quant.chart_generator")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    _HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - optional runtime dependency
    matplotlib = None  # type: ignore
    mdates = None  # type: ignore
    plt = None  # type: ignore
    FuncFormatter = None  # type: ignore
    _HAS_MATPLOTLIB = False


def _get_fc_field(fc: Any, key: str) -> float:
    if isinstance(fc, dict):
        return float(fc[key])
    return float(getattr(fc, key))


def generate_forecast_chart(
    df: pd.DataFrame,
    forecasts: Sequence[Any],
    out_path: Union[str, Path],
    title_date: Optional[str] = None,
    lookback_days: int = 45,
) -> Optional[Path]:
    """Render a 1000x580 dark-mode WTI price & P10-P50-P90 fan chart with Polish labels.

    Returns the saved ``Path`` on success, or ``None`` if matplotlib is unavailable
    or input data is insufficient.
    """
    if not _HAS_MATPLOTLIB or plt is None:
        logger.warning("matplotlib is unavailable; skipping forecast chart generation.")
        return None

    if df is None or df.empty or "close" not in df.columns:
        logger.warning("DataFrame is empty or missing 'close'; skipping chart generation.")
        return None

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    hist = df.tail(max(5, int(lookback_days))).copy()
    close_series = hist["close"].astype(float)
    spot_price = float(close_series.iloc[-1])

    hist_dates = pd.to_datetime(hist.index)
    last_date = hist_dates[-1]
    date_label = title_date or (
        last_date.strftime("%Y-%m-%d") if hasattr(last_date, "strftime") else str(last_date)
    )

    sorted_fcs = sorted(forecasts, key=lambda x: int(_get_fc_field(x, "horizon_days")))

    # Build future business-day coordinates for forecast horizons
    cone_dates = [last_date]
    p10_vals = [spot_price]
    p50_vals = [spot_price]
    p90_vals = [spot_price]
    horizon_points: list[tuple[pd.Timestamp, int, float, float, float, float]] = []

    if sorted_fcs:
        max_h = max(int(_get_fc_field(fc, "horizon_days")) for fc in sorted_fcs)
        future_bdates = pd.bdate_range(start=last_date, periods=max_h + 1)
        for fc in sorted_fcs:
            h = int(_get_fc_field(fc, "horizon_days"))
            p_up = _get_fc_field(fc, "p_up")
            p10 = _get_fc_field(fc, "p10_price")
            p50 = _get_fc_field(fc, "p50_price")
            p90 = _get_fc_field(fc, "p90_price")
            f_date = future_bdates[min(h, len(future_bdates) - 1)]
            cone_dates.append(f_date)
            p10_vals.append(p10)
            p50_vals.append(p50)
            p90_vals.append(p90)
            horizon_points.append((f_date, h, p_up, p10, p50, p90))

    bg_color = "#0f172a"
    panel_color = "#1e293b"
    grid_color = "#334155"
    text_color = "#f8fafc"
    muted_text = "#94a3b8"
    hist_color = "#38bdf8"

    # Choose forecast accent color based on primary horizon direction
    primary_p_up = _get_fc_field(sorted_fcs[0], "p_up") if sorted_fcs else 0.5
    if primary_p_up >= 0.53:
        fc_color = "#22c55e"  # emerald bullish
        cone_color = "#22c55e"
    elif primary_p_up <= 0.47:
        fc_color = "#f43f5e"  # rose bearish
        cone_color = "#f43f5e"
    else:
        fc_color = "#eab308"  # amber neutral
        cone_color = "#eab308"

    fig, ax = plt.subplots(figsize=(10.0, 5.8), dpi=100)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # 1. Historical WTI close line
    ax.plot(
        hist_dates,
        close_series.to_numpy(dtype=float),
        color=hist_color,
        linewidth=2.4,
        label="Historyczna cena WTI",
        zorder=3,
    )

    # 2. Vertical "Dziś ($XX.XX)" marker
    ax.axvline(
        last_date,
        color="#cbd5e1",
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        label=f"Dziś (${spot_price:.2f})",
        zorder=2,
    )
    ax.scatter([last_date], [spot_price], color="#f8fafc", s=42, zorder=5)

    # 3. Forecast P50 path and P10-P90 fan cone
    if len(cone_dates) > 1:
        ax.fill_between(
            cone_dates,
            p10_vals,
            p90_vals,
            color=cone_color,
            alpha=0.20,
            label="Przedział prawdopodobny (P10–P90)",
            zorder=2,
        )
        ax.plot(
            cone_dates,
            p50_vals,
            color=fc_color,
            linestyle="--",
            marker="o",
            markersize=6.5,
            linewidth=2.2,
            label="Prognoza mediana (P50)",
            zorder=4,
        )

        # Annotate forecast endpoints cleanly
        for f_date, h, _p_up, p10, p50, p90 in horizon_points:
            lbl = "5d" if h == 5 else ("2 tyg." if h in (10, 14) else f"{h}d")
            ax.annotate(
                f"{lbl}: ${p50:.2f}",
                xy=(f_date, p50),
                xytext=(6, 8),
                textcoords="offset points",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=panel_color, edgecolor=fc_color, alpha=0.9),
                zorder=6,
            )
            ax.vlines(f_date, p10, p90, color=cone_color, linestyle=":", linewidth=1.1, alpha=0.65, zorder=3)

    # Styling & axes
    all_prices = np.concatenate([close_series.to_numpy(dtype=float), np.array(p10_vals), np.array(p90_vals)])
    y_min, y_max = float(np.min(all_prices)), float(np.max(all_prices))
    pad = max(1.5, (y_max - y_min) * 0.16)
    ax.set_ylim(y_min - pad, y_max + pad)

    ax.set_title(
        f"Ropa WTI (CL=F) — Historia i Prognoza ({date_label})",
        color=text_color,
        fontsize=13.5,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax.set_ylabel("Cena (USD / baryłka)", color=muted_text, fontsize=10.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _pos: f"${val:.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

    ax.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.tick_params(colors=muted_text, labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(grid_color)

    legend = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=panel_color,
        edgecolor=grid_color,
        fontsize=9.0,
        labelcolor=text_color,
    )
    legend.get_frame().set_alpha(0.92)

    fig.tight_layout()
    fig.savefig(target_path, dpi=100, facecolor=bg_color)
    plt.close(fig)
    return target_path
