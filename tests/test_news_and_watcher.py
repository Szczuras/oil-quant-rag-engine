"""Tests for news_ingestor, news_scorer, and watcher/news_watcher."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EngineConfig, HeadlineCatalyst, compute_headline_hash
from news_ingestor import OilNewsIngestor, RawHeadline, parse_utc_timestamp, strip_html
from news_scorer import OilNewsCatalystScorer


RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Energy Feed</title>
    <item>
      <title>OPEC+ agrees to &lt;b&gt;extend output cuts&lt;/b&gt; into Q3 &amp;amp; tighten supply</title>
      <description>&lt;p&gt;Producers keep voluntary curbs in place.&lt;/p&gt;</description>
      <pubDate>Wed, 15 May 2025 14:30:00 +0000</pubDate>
      <link>https://example.com/opec-cuts</link>
    </item>
    <item>
      <title>OPEC+ agrees to &lt;b&gt;extend output cuts&lt;/b&gt; into Q3 &amp;amp; tighten supply</title>
      <description>&lt;p&gt;Producers keep voluntary curbs in place.&lt;/p&gt;</description>
      <pubDate>Wed, 15 May 2025 14:30:00 +0000</pubDate>
      <link>https://example.com/opec-cuts</link>
    </item>
  </channel>
</rss>
"""

ATOM_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>EIA Feed</title>
  <entry>
    <title>EIA reports larger-than-expected crude draw of 4.2M barrels</title>
    <summary>US commercial crude inventories fell sharply.</summary>
    <published>2025-05-15T14:35:00-04:00</published>
    <link href="https://example.com/eia-draw"/>
  </entry>
</feed>
"""


def _mock_response(text: str = "", json_data: dict | None = None, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.text = text
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    if json_data is not None:
        resp.json.return_value = json_data
    return resp


def test_strip_html_and_utc_timestamp() -> None:
    assert strip_html("<p>WTI &amp; Brent <b>rally</b></p>") == "WTI & Brent rally"
    assert parse_utc_timestamp("Wed, 15 May 2025 14:30:00 +0000") == "2025-05-15T14:30:00Z"
    assert parse_utc_timestamp("2025-05-15T10:30:00-04:00") == "2025-05-15T14:30:00Z"


def test_news_ingestor_rss_atom_dedup_and_retry() -> None:
    cfg = EngineConfig(
        rss_feeds={
            "FeedA": "https://example.com/rss",
            "FeedB": "https://example.com/atom",
            "FeedDup": "https://example.com/rss_dup",
        }
    )
    session = MagicMock(spec=requests.Session)
    session.headers = {}
    session.get.side_effect = [
        requests.ConnectionError("transient"),
        _mock_response(text=RSS_SAMPLE),
        _mock_response(text=ATOM_SAMPLE),
        _mock_response(text=RSS_SAMPLE),
    ]

    ingestor = OilNewsIngestor(config=cfg, session=session)
    # Test retry directly on FeedA
    items_a = ingestor.fetch_feed("FeedA", "https://example.com/rss", max_retries=2, backoff_sec=0.0)
    assert len(items_a) == 1  # duplicate within RSS_SAMPLE was deduped
    assert "<b>" not in items_a[0].text
    assert items_a[0].published_ts == "2025-05-15T14:30:00Z"

    # Reset side_effect for fetch_all across RSS + Atom + duplicate RSS
    session.get.side_effect = [
        _mock_response(text=RSS_SAMPLE),
        _mock_response(text=ATOM_SAMPLE),
        _mock_response(text=RSS_SAMPLE),
    ]
    all_items = ingestor.fetch_all()
    assert len(all_items) == 2
    assert all_items[0].published_ts >= all_items[1].published_ts


def test_news_scorer_gemini_json_parsing_and_cache() -> None:
    cached_item = HeadlineCatalyst(
        source="Cache",
        text="Cached headline",
        published_ts="2025-05-15T12:00:00Z",
        headline_hash=compute_headline_hash("Cached headline"),
        catalyst="eia_inventory",
        oil_impact="bullish",
        confidence=0.9,
        horizon=5,
        reason="From cache",
    )
    session = MagicMock(spec=requests.Session)
    cfg = EngineConfig(gemini_api_key="fake-key")
    scorer = OilNewsCatalystScorer(
        config=cfg,
        cache_lookup=lambda h: cached_item if h == cached_item.headline_hash else None,
        session=session,
    )

    # 1. Cache hit must not call Gemini API
    hit = scorer.score_headline("Cache", "Cached headline", "2025-05-15T12:00:00Z")
    assert hit is cached_item
    session.post.assert_not_called()

    # 2. Gemini fenced JSON response with clamping
    gemini_json = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '```json\n{"catalyst": "supply_cut", "oil_impact": "bullish", "confidence": 1.4, "horizon": 10, "reason": "OPEC+ cut."}\n```'
                        }
                    ]
                }
            }
        ]
    }
    session.post.return_value = _mock_response(json_data=gemini_json)
    res = scorer.score_headline("OilPrice", "OPEC+ extends cuts", "2025-05-15T13:00:00Z")
    assert res.catalyst == "supply_cut"
    assert res.oil_impact == "bullish"
    assert res.confidence == 1.0  # clamped
    assert res.horizon == 10


def test_news_scorer_fallback_on_error_and_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Fallback when Gemini raises an error
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = requests.Timeout("API timeout")
    scorer_err = OilNewsCatalystScorer(config=EngineConfig(gemini_api_key="fake-key"), session=session)
    res_err = scorer_err.score_headline("OilPrice", "Strait of Hormuz tanker attack", "2025-05-15T13:00:00Z")
    assert res_err.catalyst == "geopolitical"
    assert res_err.oil_impact == "bullish"
    assert "[keyword-fallback]" in res_err.reason
    assert " — " in res_err.reason

    # Deterministic keyword fallback when no API key is configured returns full Polish title + explanation
    scorer_no_key = OilNewsCatalystScorer(config=EngineConfig(gemini_api_key=None))
    draw = scorer_no_key.score_headline("EIA", "Larger-than-expected crude draw", "2025-05-15T14:30:00Z")
    assert draw.catalyst == "eia_inventory"
    assert draw.oil_impact == "bullish"
    assert "Spadek zapasów ropy w USA — " in draw.reason

    glut = scorer_no_key.score_headline("OilPrice", "OPEC output hike fuels oversupply", "2025-05-15T14:30:00Z")
    assert glut.catalyst == "supply_glut"
    assert glut.oil_impact == "bearish"
    assert " — " in glut.reason

    noise = scorer_no_key.score_headline("News", "Local weather forecast sunny", "2025-05-15T14:30:00Z")
    assert noise.catalyst == "noise"
    assert noise.oil_impact == "neutral"
    assert " — " in noise.reason


def test_news_scorer_batch_prioritizes_oil_headlines_and_preserves_url() -> None:
    gemini_json = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '{"catalyst": "supply_cut", "oil_impact": "bullish", "confidence": 0.85, "horizon": 5, "reason": "Cięcia OPEC+ — Ograniczenie wydobycia wspiera ceny ropy."}'
                        }
                    ]
                }
            }
        ]
    }
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(json_data=gemini_json)

    cached_no_url = HeadlineCatalyst(
        source="EIA",
        text="Cached EIA report",
        published_ts="2025-05-15T10:00:00Z",
        headline_hash=compute_headline_hash("Cached EIA report"),
        catalyst="eia_inventory",
        oil_impact="neutral",
        confidence=0.6,
        horizon=5,
        reason="Zapasy ropy w USA — Stabilne stany magazynowe.",
    )

    scorer = OilNewsCatalystScorer(
        config=EngineConfig(gemini_api_key="fake-key"),
        cache_lookup=lambda h: cached_no_url if h == cached_no_url.headline_hash else None,
        session=session,
    )

    headlines = [
        RawHeadline("Feed", "Tech conference opens in Berlin", "2025-05-15T14:00:00Z", compute_headline_hash("Tech conference opens in Berlin"), "https://example.com/tech"),
        RawHeadline("EIA", "Cached EIA report", "2025-05-15T13:00:00Z", cached_no_url.headline_hash, "https://example.com/cached"),
        RawHeadline("OilPrice", "OPEC+ considers steeper crude oil output cuts", "2025-05-15T12:00:00Z", compute_headline_hash("OPEC+ considers steeper crude oil output cuts"), "https://example.com/opec"),
    ]

    scored = scorer.score_batch(headlines, max_gemini_calls=1)
    assert len(scored) == 3
    # Gemini budget (1 call) went to the oil-relevant uncached item at index 2, not index 0
    assert session.post.call_count == 1
    assert scored[0].catalyst == "noise"
    assert scored[0].url == "https://example.com/tech"
    assert scored[1].url == "https://example.com/cached"
    assert scored[2].catalyst == "supply_cut"
    assert scored[2].url == "https://example.com/opec"


def test_news_scorer_eia_fallback_requires_oil_inventory_context() -> None:
    scorer = OilNewsCatalystScorer(config=EngineConfig(gemini_api_key=None))

    grid_story = scorer.score_headline(
        "EIA Today in Energy",
        "PJM, ERCOT, and SWPP all set peak load records this summer — EIA reported record electricity demand.",
        "2026-11-20T12:00:00Z",
    )
    assert grid_story.catalyst == "noise"

    oil_inv_story = scorer.score_headline(
        "EIA Today in Energy",
        "EIA reports US crude oil inventories steady at Cushing hub",
        "2026-11-20T12:00:00Z",
    )
    assert oil_inv_story.catalyst == "eia_inventory"
