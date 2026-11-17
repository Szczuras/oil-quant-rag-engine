"""Historical regime and news-catalyst analog retrieval with strict lookahead guards."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config import HeadlineCatalyst


DEFAULT_REGIME_FEATURES: tuple[str, ...] = (
    "ret_5d",
    "ret_20d",
    "realized_vol_20d",
    "vol_ratio_5_20",
    "wti_brent_spread_zscore_20d",
    "dxy_ret_5d",
    "rsi_14",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "over",
        "amid",
        "after",
        "before",
        "about",
        "says",
        "said",
        "oil",
        "crude",
        "wti",
        "brent",
        "prices",
        "price",
    }
)


@dataclass(frozen=True)
class MarketAnalog:
    """A historical market regime analog and its subsequent realized returns."""

    date: str
    similarity: float
    distance: float
    close: float
    forward_returns: dict[int, float] = field(default_factory=dict)
    feature_snapshot: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class NewsAnalog:
    """A historical news-catalyst analog retrieved strictly before ``before_market_date``."""

    published_ts: str
    source: str
    text: str
    catalyst: str
    oil_impact: str
    confidence: float
    similarity: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RegimeContext:
    """Combined market-regime and news-catalyst analogs for a query date."""

    query_date: str
    before_market_date: str
    market_analogs: list[MarketAnalog] = field(default_factory=list)
    news_analogs: list[NewsAnalog] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "query_date": self.query_date,
            "before_market_date": self.before_market_date,
            "market_analogs": [a.to_dict() for a in self.market_analogs],
            "news_analogs": [a.to_dict() for a in self.news_analogs],
        }


class RegimeRetriever:
    """Retrieves historical market and news-catalyst analogs without lookahead."""

    def __init__(
        self,
        regime_features: Sequence[str] = DEFAULT_REGIME_FEATURES,
        min_separation_days: int = 10,
    ) -> None:
        self.regime_features = tuple(regime_features)
        self.min_separation_days = int(min_separation_days)

    @staticmethod
    def _to_naive_ts(value: str | pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts

    @staticmethod
    def _to_utc_ts(value: str | pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}

    def find_market_analogs(
        self,
        market_df: pd.DataFrame,
        query_date: str | pd.Timestamp | None = None,
        before_market_date: str | pd.Timestamp | None = None,
        top_k: int = 5,
        horizons: Sequence[int] = (5, 10),
    ) -> list[MarketAnalog]:
        """Find top-K historical market analogs strictly before ``before_market_date``."""
        if market_df.empty:
            return []

        df = market_df.sort_index()
        if df.index.tz is not None:
            df = df.copy()
            df.index = df.index.tz_convert("UTC").tz_localize(None)

        q_ts = (
            self._to_naive_ts(query_date)
            if query_date is not None
            else pd.Timestamp(df.index[-1])
        )
        cutoff_ts = (
            self._to_naive_ts(before_market_date)
            if before_market_date is not None
            else q_ts
        )

        # Locate query row at or before q_ts
        query_candidates = df.loc[df.index <= q_ts]
        if query_candidates.empty:
            return []
        query_row = query_candidates.iloc[-1]

        # Candidate analogs must be strictly before cutoff_ts
        hist = df.loc[df.index < cutoff_ts]
        if hist.empty:
            return []

        cols = [c for c in self.regime_features if c in df.columns]
        if not cols:
            cols = [c for c in df.columns if c != "close" and pd.api.types.is_numeric_dtype(df[c])]
        if not cols:
            return []

        X_hist = hist[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        x_query = (
            query_row[cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )

        # Standardize strictly using pre-cutoff statistics
        mean = np.mean(X_hist, axis=0)
        std = np.std(X_hist, axis=0)
        std = np.where(std < 1e-8, 1.0, std)

        Z_hist = (X_hist - mean) / std
        z_query = (x_query - mean) / std

        dists = np.linalg.norm(Z_hist - z_query, axis=1)
        order = np.argsort(dists)

        selected: list[MarketAnalog] = []
        selected_dates: list[pd.Timestamp] = []
        has_close = "close" in df.columns

        for idx_pos in order:
            dt = pd.Timestamp(hist.index[idx_pos])
            if abs((dt - q_ts).days) < self.min_separation_days:
                continue
            if any(abs((dt - prev).days) < self.min_separation_days for prev in selected_dates):
                continue

            dist = float(dists[idx_pos])
            sim = float(1.0 / (1.0 + dist))

            fwd_rets: dict[int, float] = {}
            if has_close:
                # Look up position in hist (strictly < cutoff_ts) so forward outcomes
                # never cross cutoff_ts.
                px_now = float(hist["close"].iloc[idx_pos])
                if px_now > 0.0:
                    for h in horizons:
                        h_int = int(h)
                        if idx_pos + h_int < len(hist):
                            px_fwd = float(hist["close"].iloc[idx_pos + h_int])
                            fwd_rets[h_int] = float(px_fwd / px_now - 1.0)

            snap = {c: float(hist[c].iloc[idx_pos]) for c in cols}
            px_val = float(hist["close"].iloc[idx_pos]) if has_close else 0.0

            selected.append(
                MarketAnalog(
                    date=dt.strftime("%Y-%m-%d"),
                    similarity=sim,
                    distance=dist,
                    close=px_val,
                    forward_returns=fwd_rets,
                    feature_snapshot=snap,
                )
            )
            selected_dates.append(dt)
            if len(selected) >= int(top_k):
                break

        return selected

    def find_news_analogs(
        self,
        catalysts: Sequence[HeadlineCatalyst],
        query_text: str = "",
        query_catalyst: str | None = None,
        query_impact: str | None = None,
        before_market_date: str | pd.Timestamp | None = None,
        top_k: int = 5,
    ) -> list[NewsAnalog]:
        """Find top-K historical news-catalyst analogs strictly before ``before_market_date``."""
        if not catalysts:
            return []

        cutoff_utc = (
            self._to_utc_ts(before_market_date)
            if before_market_date is not None
            else None
        )
        q_tokens = self._tokenize(query_text)

        scored: list[NewsAnalog] = []
        for c in catalysts:
            ts = pd.to_datetime(c.published_ts, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            if cutoff_utc is not None and ts >= cutoff_utc:
                continue

            c_tokens = self._tokenize(f"{c.text} {c.reason}")
            if q_tokens and c_tokens:
                overlap = len(q_tokens & c_tokens)
                denom = float(np.sqrt(len(q_tokens) * len(c_tokens)))
                text_sim = overlap / denom if denom > 0.0 else 0.0
            else:
                text_sim = 0.0

            bonus = 0.0
            if query_catalyst is not None and c.catalyst == query_catalyst:
                bonus += 0.25
            if query_impact is not None and c.oil_impact == query_impact:
                bonus += 0.15

            # When no query_text/catalyst is given, rank by confidence
            sim = float(np.clip(text_sim + bonus + 0.1 * float(c.confidence), 0.0, 1.0))
            scored.append(
                NewsAnalog(
                    published_ts=c.published_ts,
                    source=c.source,
                    text=c.text,
                    catalyst=c.catalyst,
                    oil_impact=c.oil_impact,
                    confidence=float(c.confidence),
                    similarity=sim,
                    reason=c.reason,
                )
            )

        scored.sort(key=lambda x: (x.similarity, x.confidence, x.published_ts), reverse=True)
        return scored[: int(top_k)]

    def retrieve(
        self,
        market_df: pd.DataFrame,
        query_date: str | pd.Timestamp | None = None,
        before_market_date: str | pd.Timestamp | None = None,
        catalysts: Sequence[HeadlineCatalyst] | None = None,
        query_text: str = "",
        query_catalyst: str | None = None,
        query_impact: str | None = None,
        top_k: int = 5,
        horizons: Sequence[int] = (5, 10),
    ) -> RegimeContext:
        """Retrieve both market and news-catalyst analogs for a given market date."""
        q_str = (
            self._to_naive_ts(query_date).strftime("%Y-%m-%d")
            if query_date is not None
            else (
                pd.Timestamp(market_df.index[-1]).strftime("%Y-%m-%d")
                if not market_df.empty
                else ""
            )
        )
        cutoff_str = (
            self._to_naive_ts(before_market_date).strftime("%Y-%m-%d")
            if before_market_date is not None
            else q_str
        )

        market_analogs = self.find_market_analogs(
            market_df=market_df,
            query_date=query_date,
            before_market_date=cutoff_str,
            top_k=top_k,
            horizons=horizons,
        )
        news_analogs = self.find_news_analogs(
            catalysts=catalysts or [],
            query_text=query_text,
            query_catalyst=query_catalyst,
            query_impact=query_impact,
            before_market_date=cutoff_str,
            top_k=top_k,
        )
        return RegimeContext(
            query_date=q_str,
            before_market_date=cutoff_str,
            market_analogs=market_analogs,
            news_analogs=news_analogs,
        )
