"""Market data ingestion and strictly causal feature engineering for WTI crude oil."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import yfinance as yf

from config import EngineConfig

logger = logging.getLogger(__name__)


class OilMarketDataProcessor:
    """Fetches multi-asset oil/macro data and builds stationary, zero-lookahead features."""

    FEATURE_COLUMNS: list[str] = [
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "sma_ratio_10",
        "sma_ratio_20",
        "sma_ratio_50",
        "rsi_14",
        "wti_brent_spread",
        "wti_brent_spread_chg_5d",
        "wti_brent_spread_zscore_20d",
        "dxy_ret_1d",
        "dxy_ret_5d",
        "dxy_ret_20d",
        "xle_ret_1d",
        "xle_ret_5d",
        "xle_rel_wti_5d",
        "rates_chg_1d",
        "rates_chg_5d",
        "realized_vol_5d",
        "realized_vol_20d",
        "vol_ratio_5_20",
        "volume_zscore_20d",
        "gap_pct",
        "gap_flag",
        "calendar_gap_flag",
    ]

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def fetch_and_prepare_data(
        self,
        period: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Download OHLCV series via yfinance and return a clean feature DataFrame.

        The returned DataFrame is indexed by timezone-naive UTC-normalized DatetimeIndex
        and contains ``close`` plus all columns in ``FEATURE_COLUMNS``.
        """
        tickers = [
            self.config.risk_asset,
            self.config.brent_asset,
            self.config.dxy_asset,
            self.config.rates_asset,
            self.config.energy_etf,
        ]
        dl_kwargs: dict[str, object] = {
            "tickers": tickers,
            "period": period or self.config.lookback_period,
            "interval": "1d",
            "auto_adjust": True,
            "progress": False,
            "group_by": "ticker",
            "threads": False,
        }
        if end_date is not None:
            dl_kwargs.pop("period", None)
            dl_kwargs["end"] = end_date
            dl_kwargs["start"] = (
                pd.Timestamp(end_date) - pd.DateOffset(years=5)
            ).strftime("%Y-%m-%d")

        asset_frames: dict[str, pd.DataFrame] = {}
        try:
            raw = yf.download(**dl_kwargs)
            if raw is not None and not raw.empty:
                asset_frames = self._split_downloaded_frames(raw, tickers)
        except Exception as exc:
            logger.warning("Batch yfinance download failed (%s); falling back to per-ticker fetch.", exc)

        # Retry any missing tickers sequentially (avoids yfinance SQLite tz-cache lock).
        missing = [t for t in tickers if t not in asset_frames or asset_frames[t].empty]
        for ticker in missing:
            single_kwargs = dict(dl_kwargs)
            single_kwargs["tickers"] = ticker
            single_kwargs.pop("group_by", None)
            for attempt in range(2):
                try:
                    sub = yf.download(**single_kwargs)
                    if sub is not None and not sub.empty:
                        if isinstance(sub.columns, pd.MultiIndex):
                            sub = sub.droplevel(-1, axis=1)
                        sub = sub.dropna(how="all")
                        if not sub.empty:
                            asset_frames[ticker] = sub
                            break
                except Exception as exc:
                    logger.warning("Retry %d failed for %s: %s", attempt + 1, ticker, exc)
                time.sleep(0.5 * (attempt + 1))

        if not asset_frames:
            raise RuntimeError("yfinance returned empty data for oil market tickers.")

        return self.prepare_features(asset_frames)

    def prepare_features(self, asset_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Compute strictly backward-looking stationary features from per-ticker OHLCV DataFrames."""
        wti_raw = asset_frames.get(self.config.risk_asset)
        if wti_raw is None or wti_raw.empty:
            raise ValueError(f"Missing primary asset data for {self.config.risk_asset}")

        wti = self._normalize_ohlcv(wti_raw)
        idx = wti.index

        # Align secondary assets strictly causally (forward-fill up to 3 trading days, never backfill).
        brent_close = self._aligned_close(asset_frames.get(self.config.brent_asset), idx)
        dxy_close = self._aligned_close(asset_frames.get(self.config.dxy_asset), idx)
        rates_close = self._aligned_close(asset_frames.get(self.config.rates_asset), idx)
        xle_close = self._aligned_close(asset_frames.get(self.config.energy_etf), idx)

        close = wti["Close"].astype(float)
        open_px = wti["Open"].astype(float) if "Open" in wti.columns else close
        volume = (
            wti["Volume"].astype(float).replace(0.0, np.nan)
            if "Volume" in wti.columns
            else pd.Series(np.nan, index=idx)
        )

        df = pd.DataFrame(index=idx)
        df["close"] = close

        # 1. Stationary WTI returns & trend ratios
        log_close = np.log(close.where(close > 0))
        df["ret_1d"] = log_close.diff(1)
        df["ret_5d"] = log_close.diff(5)
        df["ret_10d"] = log_close.diff(10)
        df["ret_20d"] = log_close.diff(20)

        df["sma_ratio_10"] = close / close.rolling(10, min_periods=10).mean() - 1.0
        df["sma_ratio_20"] = close / close.rolling(20, min_periods=20).mean() - 1.0
        df["sma_ratio_50"] = close / close.rolling(50, min_periods=50).mean() - 1.0
        df["rsi_14"] = self._compute_rsi(close, window=14)

        # 2. WTI - Brent spread (fallback to 0.0 if Brent unavailable)
        if brent_close.notna().any():
            spread = close - brent_close
            df["wti_brent_spread"] = spread
            df["wti_brent_spread_chg_5d"] = spread.diff(5)
            spread_mean_20 = spread.rolling(20, min_periods=20).mean()
            spread_std_20 = spread.rolling(20, min_periods=20).std().replace(0.0, np.nan)
            df["wti_brent_spread_zscore_20d"] = (spread - spread_mean_20) / spread_std_20
        else:
            logger.warning("Brent (%s) unavailable; zero-filling spread features.", self.config.brent_asset)
            df["wti_brent_spread"] = 0.0
            df["wti_brent_spread_chg_5d"] = 0.0
            df["wti_brent_spread_zscore_20d"] = 0.0

        # 3. Macro & cross-asset features (DXY, XLE, 10Y yield — degrade gracefully if missing)
        if dxy_close.notna().any():
            dxy_log = np.log(dxy_close.where(dxy_close > 0))
            df["dxy_ret_1d"] = dxy_log.diff(1)
            df["dxy_ret_5d"] = dxy_log.diff(5)
            df["dxy_ret_20d"] = dxy_log.diff(20)
        else:
            logger.warning("DXY (%s) unavailable; zero-filling DXY features.", self.config.dxy_asset)
            df["dxy_ret_1d"] = 0.0
            df["dxy_ret_5d"] = 0.0
            df["dxy_ret_20d"] = 0.0

        if xle_close.notna().any():
            xle_log = np.log(xle_close.where(xle_close > 0))
            df["xle_ret_1d"] = xle_log.diff(1)
            df["xle_ret_5d"] = xle_log.diff(5)
            df["xle_rel_wti_5d"] = df["xle_ret_5d"] - df["ret_5d"]
        else:
            logger.warning("XLE (%s) unavailable; zero-filling XLE features.", self.config.energy_etf)
            df["xle_ret_1d"] = 0.0
            df["xle_ret_5d"] = 0.0
            df["xle_rel_wti_5d"] = 0.0

        if rates_close.notna().any():
            df["rates_chg_1d"] = rates_close.diff(1)
            df["rates_chg_5d"] = rates_close.diff(5)
        else:
            logger.warning("Rates (%s) unavailable; zero-filling rate features.", self.config.rates_asset)
            df["rates_chg_1d"] = 0.0
            df["rates_chg_5d"] = 0.0

        # 4. Realized volatility (annualized)
        df["realized_vol_5d"] = df["ret_1d"].rolling(5, min_periods=5).std() * np.sqrt(252.0)
        df["realized_vol_20d"] = df["ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252.0)
        df["vol_ratio_5_20"] = df["realized_vol_5d"] / df["realized_vol_20d"].replace(0.0, np.nan)

        # 5. Volume z-score (log1p volume over trailing 20d)
        log_vol = np.log1p(volume.clip(lower=0.0))
        vol_mean_20 = log_vol.rolling(20, min_periods=10).mean()
        vol_std_20 = log_vol.rolling(20, min_periods=10).std().replace(0.0, np.nan)
        df["volume_zscore_20d"] = ((log_vol - vol_mean_20) / vol_std_20).fillna(0.0)

        # 6. Overnight & calendar gap flags
        prev_close = close.shift(1)
        gap_pct = (open_px - prev_close) / prev_close.replace(0.0, np.nan)
        df["gap_pct"] = gap_pct.fillna(0.0)
        df["gap_flag"] = (df["gap_pct"].abs() >= 0.02).astype(float)
        day_deltas = idx.to_series().diff().dt.days.fillna(1)
        df["calendar_gap_flag"] = (day_deltas > 1).astype(float).values

        df = df.replace([np.inf, -np.inf], np.nan)
        required = ["close"] + self.FEATURE_COLUMNS
        df = df.dropna(subset=required).copy()
        df.index.name = "date"
        return df

    @staticmethod
    def _split_downloaded_frames(
        raw: pd.DataFrame, tickers: list[str]
    ) -> dict[str, pd.DataFrame]:
        frames: dict[str, pd.DataFrame] = {}
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = set(raw.columns.get_level_values(0))
            for ticker in tickers:
                if ticker in level0:
                    sub = raw[ticker].dropna(how="all")
                    if not sub.empty:
                        frames[ticker] = sub
        elif len(tickers) == 1:
            frames[tickers[0]] = raw.dropna(how="all")
        return frames

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        idx = pd.to_datetime(out.index)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        out.index = idx.normalize()
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def _aligned_close(
        self, frame: pd.DataFrame | None, target_index: pd.DatetimeIndex
    ) -> pd.Series:
        if frame is None or frame.empty:
            return pd.Series(np.nan, index=target_index, dtype=float)
        norm = self._normalize_ohlcv(frame)
        if "Close" not in norm.columns:
            return pd.Series(np.nan, index=target_index, dtype=float)
        return norm["Close"].astype(float).reindex(target_index).ffill(limit=3)

    @staticmethod
    def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0)

    @staticmethod
    def latest_market_snapshot(df: pd.DataFrame) -> dict[str, float]:
        """Return clean summary statistics from the latest row of a prepared market DataFrame."""
        default_keys = (
            "spot_price",
            "ret_1d_pct",
            "ret_5d_pct",
            "brent_price",
            "wti_brent_spread",
            "dxy_ret_5d_pct",
            "realized_vol_20d",
            "vol_ratio_5_20",
        )
        if df is None or df.empty:
            return {k: 0.0 for k in default_keys}

        last = df.iloc[-1]

        def _val(col: str, default: float = 0.0) -> float:
            if col not in df.columns:
                return default
            v = float(last[col])
            return v if np.isfinite(v) else default

        spot_price = _val("close", 0.0)
        wti_brent_spread = _val("wti_brent_spread", 0.0)
        brent_price = float(spot_price - wti_brent_spread)

        if "ret_1d" in df.columns:
            ret_1d_pct = _val("ret_1d", 0.0) * 100.0
        elif "close" in df.columns and len(df) >= 2 and float(df["close"].iloc[-2]) > 0:
            ret_1d_pct = (spot_price / float(df["close"].iloc[-2]) - 1.0) * 100.0
        else:
            ret_1d_pct = 0.0

        if "ret_5d" in df.columns:
            ret_5d_pct = _val("ret_5d", 0.0) * 100.0
        elif "close" in df.columns and len(df) >= 6 and float(df["close"].iloc[-6]) > 0:
            ret_5d_pct = (spot_price / float(df["close"].iloc[-6]) - 1.0) * 100.0
        else:
            ret_5d_pct = 0.0

        dxy_ret_5d_pct = _val("dxy_ret_5d", 0.0) * 100.0
        realized_vol_20d = _val("realized_vol_20d", 0.0)
        vol_ratio_5_20 = _val("vol_ratio_5_20", 1.0)

        return {
            "spot_price": float(spot_price),
            "ret_1d_pct": float(ret_1d_pct),
            "ret_5d_pct": float(ret_5d_pct),
            "brent_price": float(brent_price),
            "wti_brent_spread": float(wti_brent_spread),
            "dxy_ret_5d_pct": float(dxy_ret_5d_pct),
            "realized_vol_20d": float(realized_vol_20d),
            "vol_ratio_5_20": float(vol_ratio_5_20),
        }
