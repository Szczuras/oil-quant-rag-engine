"""Configuration and core data models for the Oil Quant + RAG Engine."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field


VALID_CATALYSTS: tuple[str, ...] = (
    "supply_cut",
    "supply_glut",
    "geopolitical",
    "demand_macro",
    "eia_inventory",
    "usd_rates",
    "noise",
)

VALID_IMPACTS: tuple[str, ...] = ("bullish", "bearish", "neutral")


def default_rss_feeds() -> dict[str, str]:
    """Return default oil and macro-energy RSS feeds."""
    return {
        "EIA Today in Energy": "https://www.eia.gov/rss/todayinenergy.xml",
        "OilPrice": "https://oilprice.com/rss/main",
        "CNBC Energy": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19836768",
        "Yahoo Finance CL=F": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=CL=F&region=US&lang=en-US",
    }


def compute_headline_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for a normalized headline."""
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class EngineConfig:
    """Central configuration for market data, news ingestion, scoring, forecasting, and alerts."""

    risk_asset: str = "CL=F"
    brent_asset: str = "BZ=F"
    dxy_asset: str = "DX-Y.NYB"
    rates_asset: str = "^TNX"
    energy_etf: str = "XLE"
    lookback_period: str = "5y"
    horizons: tuple[int, ...] = (5, 10)
    rss_feeds: dict[str, str] = field(default_factory=default_rss_feeds)
    db_path: str = "data/oil_engine.db"
    gemini_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    )
    embedding_dim: int = 768
    rag_synthesis_enabled: bool = True
    gemini_api_key: str | None = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY")
    )
    gemini_timeout_sec: float = 20.0
    news_max_items_per_feed: int = 20
    news_lookback_hours: int = 72
    # Alerting parameters
    alert_p_up_bullish: float = 0.62
    alert_p_up_bearish: float = 0.38
    alert_min_confidence: float = 0.65
    alert_webhook_url: str | None = field(
        default_factory=lambda: os.environ.get("ALERT_WEBHOOK_URL")
    )
    # Walk-forward backtest parameters
    backtest_train_window: int = 504
    backtest_step_size: int = 21
    backtest_purge_days: int = 10
    backtest_tx_cost_bps: float = 5.0
    backtest_long_threshold: float = 0.55
    backtest_short_threshold: float = 0.45
    # Calibration & conformal interval parameters
    calibrate_probs: bool = True
    conformal_intervals: bool = True
    calibration_fraction: float = 0.20
    conformal_alpha: float = 0.20
    enforce_coherence: bool = True
    random_seed: int = 42


@dataclass(frozen=True)
class HeadlineCatalyst:
    """Structured oil-market catalyst classification for a single news headline."""

    source: str
    text: str
    published_ts: str
    headline_hash: str
    catalyst: str
    oil_impact: str
    confidence: float
    horizon: int
    reason: str
    url: str = ""

    def __post_init__(self) -> None:
        if self.catalyst not in VALID_CATALYSTS:
            raise ValueError(f"Invalid catalyst: {self.catalyst!r}")
        if self.oil_impact not in VALID_IMPACTS:
            raise ValueError(f"Invalid oil_impact: {self.oil_impact!r}")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence!r}")
