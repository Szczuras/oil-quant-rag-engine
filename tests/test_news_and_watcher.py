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
from news_ingestor import OilNewsIngestor, parse_utc_timestamp, strip_html
from news_scorer import OilNewsCatalystScorer
from watcher import news_watcher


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


def test_watcher_dedup_spike_detection_and_github_dispatch(tmp_path: Path) -> None:
    state_file = tmp_path / "watcher_state.json"

    # Case 1: Single non-keyword headline -> no spike
    rss_quiet = """<rss version="2.0"><channel>
      <item><title>Energy stocks trade sideways</title><link>https://x.com/1</link></item>
    </channel></rss>"""
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(text=rss_quiet)

    r1 = news_watcher.poll_once(
        feeds=["https://x.com/rss"],
        state_path=state_file,
        github_repo="owner/repo",
        github_token="ghp_test",
        dry_run=False,
        session=session,
    )
    assert r1["new_count"] == 1
    assert r1["is_spike"] is False
    assert r1["dispatched"] is False
    session.post.assert_not_called()

    # Case 2: Re-polling same headline -> deduped (new_count == 0)
    r2 = news_watcher.poll_once(
        feeds=["https://x.com/rss"],
        state_path=state_file,
        github_repo="owner/repo",
        github_token="ghp_test",
        dry_run=False,
        session=session,
    )
    assert r2["new_count"] == 0
    assert r2["is_spike"] is False

    # Case 3: Dry-run with keyword spike -> detects spike, does NOT dispatch or overwrite state
    rss_spike = """<rss version="2.0"><channel>
      <item><title>OPEC announces emergency production cut</title><link>https://x.com/2</link></item>
    </channel></rss>"""
    session.get.return_value = _mock_response(text=rss_spike)
    r3_dry = news_watcher.poll_once(
        feeds=["https://x.com/rss"],
        state_path=state_file,
        github_repo="owner/repo",
        github_token="ghp_test",
        dry_run=True,
        session=session,
    )
    assert r3_dry["is_spike"] is True
    assert r3_dry["dispatched"] is False
    session.post.assert_not_called()

    # Case 4: Live spike dispatch -> POSTs to GitHub repository_dispatch
    session.post.return_value = _mock_response(status_code=204)
    r4_live = news_watcher.poll_once(
        feeds=["https://x.com/rss"],
        state_path=state_file,
        github_repo="owner/repo",
        github_token="ghp_test",
        dry_run=False,
        session=session,
    )
    assert r4_live["is_spike"] is True
    assert r4_live["dispatched"] is True
    session.post.assert_called_once()
    call_args = session.post.call_args
    assert call_args.args[0] == "https://api.github.com/repos/owner/repo/dispatches"
    assert call_args.kwargs["json"]["event_type"] == "oil-news-spike"
    assert "opec" in call_args.kwargs["json"]["client_payload"]["matched_keywords"]

    saved_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(saved_state["seen_hashes"]) == 2

    # Case 5: >= 3 non-keyword headlines also trigger spike
    is_burst, details = news_watcher.detect_spike(
        [{"title": "Headline 1"}, {"title": "Headline 2"}, {"title": "Headline 3"}]
    )
    assert is_burst is True
    assert any(r.startswith("headline_burst:") for r in details["reasons"])
