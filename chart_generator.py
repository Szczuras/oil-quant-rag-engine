"""Dark-mode mobile-optimized WTI forecast fan chart generator for Telegram & RopaBrief."""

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
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    _HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - optional runtime dependency
    matplotlib = None  # type: ignore
    plt = None  # type: ignore
    FuncFormatter = None  # type: ignore
    _HAS_MATPLOTLIB = False


def _get_fc_field(fc: Any, key: str) -> float:
    if isinstance(fc, dict):
        return float(fc[key])
    return float(getattr(fc, key))


def _horizon_short_label(h: int) -> str:
    if h == 5:
        return "5d"
    if h in (10, 14):
        return "2 tyg."
    return f"{h}d"


def generate_forecast_chart(
    df: pd.DataFrame,
    forecasts: Sequence[Any],
    out_path: Union[str, Path],
    title_date: Optional[str] = None,
    lookback_days: int = 45,
) -> Optional[Path]:
    """Render a high-DPI dark-mode WTI price & layered P10-P50-P90 fan chart with Polish labels.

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

    full_close = df["close"].astype(float)
    sma20_full = full_close.rolling(20, min_periods=5).mean()

    hist = df.tail(max(5, int(lookback_days))).copy()
    close_series = hist["close"].astype(float)
    close_vals = close_series.to_numpy(dtype=float)
    sma20_vals = sma20_full.tail(len(hist)).to_numpy(dtype=float)
    spot_price = float(close_vals[-1])

    hist_dates = pd.to_datetime(hist.index)
    last_date = hist_dates[-1]
    date_label = title_date or (
        last_date.strftime("%Y-%m-%d") if hasattr(last_date, "strftime") else str(last_date)
    )

    n_hist = len(hist)
    x_hist = np.arange(n_hist, dtype=float)
    spot_x = float(n_hist - 1)

    sorted_fcs = sorted(forecasts, key=lambda x: int(_get_fc_field(x, "horizon_days")))

    cone_x: list[float] = [spot_x]
    p10_vals: list[float] = [spot_price]
    p25_vals: list[float] = [spot_price]
    p50_vals: list[float] = [spot_price]
    p75_vals: list[float] = [spot_price]
    p90_vals: list[float] = [spot_price]
    horizon_points: list[tuple[float, int, float, float, float, float]] = []

    for fc in sorted_fcs:
        h = int(_get_fc_field(fc, "horizon_days"))
        p_up = _get_fc_field(fc, "p_up")
        p10 = _get_fc_field(fc, "p10_price")
        p50 = _get_fc_field(fc, "p50_price")
        p90 = _get_fc_field(fc, "p90_price")
        x_fc = spot_x + float(max(1, h))
        cone_x.append(x_fc)
        p10_vals.append(p10)
        p25_vals.append(0.5 * (p10 + p50))
        p50_vals.append(p50)
        p75_vals.append(0.5 * (p50 + p90))
        p90_vals.append(p90)
        horizon_points.append((x_fc, h, p_up, p10, p50, p90))

    bg_color = "#0B0F17"
    panel_color = "#151C28"
    grid_color = "#263244"
    text_color = "#F8FAFC"
    muted_text = "#94A3B8"
    hist_color = "#38BDF8"
    sma_color = "#818CF8"

    primary_p_up = _get_fc_field(sorted_fcs[0], "p_up") if sorted_fcs else 0.5
    if primary_p_up >= 0.55:
        fc_color = "#22C55E"
    elif primary_p_up <= 0.45:
        fc_color = "#F43F5E"
    else:
        fc_color = "#F59E0B"

    finite_sma = sma20_vals[np.isfinite(sma20_vals)]
    all_prices = np.concatenate(
        [close_vals, finite_sma, np.array(p10_vals), np.array(p90_vals)]
    )
    y_min, y_max = float(np.min(all_prices)), float(np.max(all_prices))
    span = max(1.0, y_max - y_min)
    y_floor = y_min - span * 0.16
    y_ceil = y_max + span * 0.28

    fig, ax = plt.subplots(figsize=(10.5, 5.9), dpi=135)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # 1. Historical WTI price ribbon + line + 20-session SMA
    ribbon_low = np.maximum(y_floor, close_vals - span * 0.22)
    ax.fill_between(x_hist, close_vals, y_floor, color=hist_color, alpha=0.05, zorder=1)
    ax.fill_between(x_hist, close_vals, ribbon_low, color=hist_color, alpha=0.09, zorder=1)

    if len(finite_sma) >= 2:
        ax.plot(
            x_hist,
            sma20_vals,
            color=sma_color,
            linestyle="-.",
            linewidth=1.35,
            alpha=0.80,
            label="Średnia 20 sesji (SMA 20)",
            zorder=2,
        )

    ax.plot(
        x_hist,
        close_vals,
        color=hist_color,
        linewidth=2.6,
        solid_capstyle="round",
        label="Kurs WTI (CL=F)",
        zorder=3,
    )

    # 2. Today separator + spot marker
    ax.axvline(
        spot_x,
        color="#CBD5E1",
        linestyle="--",
        linewidth=1.15,
        alpha=0.60,
        zorder=2,
    )
    ax.scatter(
        [spot_x],
        [spot_price],
        color="#F8FAFC",
        edgecolor=hist_color,
        linewidth=1.8,
        s=68,
        zorder=6,
    )

    spot_y_offset = -24 if (y_ceil - spot_price) < span * 0.14 else 14
    ax.annotate(
        f"Dziś ${spot_price:.2f}",
        xy=(spot_x, spot_price),
        xytext=(-10, spot_y_offset),
        textcoords="offset points",
        ha="right",
        va="center",
        color=text_color,
        fontsize=9.0,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=panel_color,
            edgecolor=hist_color,
            linewidth=1.0,
            alpha=0.94,
        ),
        zorder=7,
    )

    # 3. Layered forecast fan cone (P10-P90 + P25-P75 + P50 path)
    if len(cone_x) > 1:
        ax.fill_between(
            cone_x,
            p10_vals,
            p90_vals,
            color=fc_color,
            alpha=0.14,
            label="Przedział P10–P90 (80%)",
            zorder=2,
        )
        ax.fill_between(
            cone_x,
            p25_vals,
            p75_vals,
            color=fc_color,
            alpha=0.24,
            label="Strefa centralna (P25–P75)",
            zorder=2,
        )
        ax.plot(
            cone_x,
            p90_vals,
            color=fc_color,
            linestyle=":",
            linewidth=1.15,
            alpha=0.72,
            zorder=3,
        )
        ax.plot(
            cone_x,
            p10_vals,
            color=fc_color,
            linestyle=":",
            linewidth=1.15,
            alpha=0.72,
            zorder=3,
        )
        ax.plot(
            cone_x,
            p50_vals,
            color=fc_color,
            linestyle="--",
            marker="o",
            markersize=7.0,
            markeredgecolor=bg_color,
            markeredgewidth=1.4,
            linewidth=2.4,
            label="Prognoza mediana (P50)",
            zorder=5,
        )

        last_idx = len(horizon_points) - 1
        for idx, (x_fc, h, p_up, p10, p50, p90) in enumerate(horizon_points):
            ax.vlines(
                x_fc,
                p10,
                p90,
                color=fc_color,
                linestyle=":",
                linewidth=1.2,
                alpha=0.65,
                zorder=3,
            )
            ax.scatter(
                [x_fc, x_fc],
                [p10, p90],
                color=fc_color,
                s=18,
                alpha=0.80,
                zorder=4,
            )

            lbl = _horizon_short_label(h)
            prob = round(p_up * 100) if p_up >= 0.5 else round((1.0 - p_up) * 100)
            arrow = "↑" if p_up >= 0.5 else "↓"
            badge_text = f"{lbl}: ${p50:.2f} ({arrow}{prob}%)"

            if idx == last_idx:
                ax.annotate(
                    badge_text,
                    xy=(x_fc, p50),
                    xytext=(10, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    color=text_color,
                    fontsize=9.2,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.30",
                        facecolor=panel_color,
                        edgecolor=fc_color,
                        linewidth=1.1,
                        alpha=0.95,
                    ),
                    zorder=7,
                )
                if (p90 - p50) > span * 0.06 and (p50 - p10) > span * 0.06:
                    ax.annotate(
                        f"P90 ${p90:.2f}",
                        xy=(x_fc, p90),
                        xytext=(10, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=muted_text,
                        fontsize=8.2,
                        zorder=6,
                    )
                    ax.annotate(
                        f"P10 ${p10:.2f}",
                        xy=(x_fc, p10),
                        xytext=(10, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=muted_text,
                        fontsize=8.2,
                        zorder=6,
                    )
            else:
                y_off = 18 if p50 >= spot_price else -22
                ax.annotate(
                    badge_text,
                    xy=(x_fc, p50),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9.0,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.28",
                        facecolor=panel_color,
                        edgecolor=fc_color,
                        linewidth=1.0,
                        alpha=0.95,
                    ),
                    zorder=7,
                )

    max_x = cone_x[-1]
    right_pad = max(11.5, n_hist * 0.27) if horizon_points else 1.8
    ax.set_xlim(-0.8, max_x + right_pad)
    ax.set_ylim(y_floor, y_ceil)

    # X-axis ticks aligned with trading sessions + forecast horizons
    step = max(1, n_hist // 6)
    tick_pos: list[float] = [float(i) for i in range(0, n_hist, step)]
    if tick_pos and (spot_x - tick_pos[-1]) >= 3:
        tick_pos.append(spot_x)
    tick_labels: list[str] = []
    for pos in tick_pos:
        idx_i = int(round(pos))
        dt = hist_dates[idx_i]
        tick_labels.append(dt.strftime("%d.%m") if hasattr(dt, "strftime") else str(dt))

    for x_fc, h, *_ in horizon_points:
        tick_pos.append(x_fc)
        tick_labels.append(f"+{_horizon_short_label(h)}")

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _pos: f"${val:.0f}"))
    ax.set_ylabel("Cena (USD / baryłka)", color=muted_text, fontsize=10.0)

    ax.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.tick_params(colors=muted_text, labelsize=9.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(grid_color)

    # Header title + concise summary subtitle
    subtitle_parts = [f"Spot WTI: ${spot_price:.2f}"]
    if "wti_brent_spread" in hist.columns:
        spread_val = float(hist["wti_brent_spread"].iloc[-1])
        if np.isfinite(spread_val):
            subtitle_parts.append(f"Brent: ${spot_price - spread_val:.2f}")
    if len(finite_sma) >= 1:
        subtitle_parts.append(f"SMA20: ${float(finite_sma[-1]):.2f}")
    if horizon_points:
        _, h0, _p_up0, p10_0, p50_0, p90_0 = horizon_points[0]
        subtitle_parts.append(
            f"Cel {_horizon_short_label(h0)}: ${p50_0:.2f} (P10–P90: ${p10_0:.2f}–${p90_0:.2f})"
        )

    ax.text(
        0.0,
        1.085,
        f"Ropa WTI (CL=F) — Przebieg i Prognoza ({date_label})",
        transform=ax.transAxes,
        color=text_color,
        fontsize=13.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        parse_math=False,
    )
    ax.text(
        0.0,
        1.02,
        "  ·  ".join(subtitle_parts),
        transform=ax.transAxes,
        color=muted_text,
        fontsize=9.2,
        ha="left",
        va="bottom",
        parse_math=False,
    )

    legend = ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor=panel_color,
        edgecolor=grid_color,
        fontsize=8.3,
        labelcolor=text_color,
    )
    legend.get_frame().set_alpha(0.90)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(target_path, dpi=135, facecolor=bg_color)
    plt.close(fig)
    return target_path
