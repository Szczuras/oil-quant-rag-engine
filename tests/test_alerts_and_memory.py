"""Tests for TelegramNotifier, AlertPolicy, EngineStateStore, RegimeRetriever, and Orchestrator."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EngineConfig, HeadlineCatalyst, compute_headline_hash
from chart_generator import generate_forecast_chart
import chart_generator
from forecaster import OilForecast, OilQuantForecaster
from main import OilQuantOrchestrator, build_ropabrief_webhook_payload
from market_data import OilMarketDataProcessor
from notifier import AlertPolicy, TelegramNotifier, escape_markdown, format_alert_message
from regime_memory import RegimeRetriever
from state_store import EngineStateStore


def _make_market_df(n_days: int = 140, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    close = 72.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.018, size=n_days)))
    data: dict[str, np.ndarray] = {"close": close}
    for col in OilMarketDataProcessor.FEATURE_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=n_days)
    data["vol_ratio_5_20"] = np.full(n_days, 1.1)
    return pd.DataFrame(data, index=dates)


def test_telegram_notifier_dm_group_and_supergroup_topic_payloads() -> None:
    # Private DM
    dm = TelegramNotifier(bot_token="tok", chat_id="123456789", dry_run=True)
    p_dm = dm.build_payload("hello")
    assert p_dm["chat_id"] == 123456789
    assert "message_thread_id" not in p_dm
    assert p_dm["parse_mode"] == "MarkdownV2"
    assert p_dm["disable_notification"] is False

    # disable_notification=True support in build_payload and send_message
    p_silent = dm.build_payload("heartbeat", disable_notification=True)
    assert p_silent["disable_notification"] is True
    res_silent = dm.send_message("heartbeat", disable_notification=True)
    assert res_silent["payload"]["disable_notification"] is True

    # Group (negative chat_id)
    grp = TelegramNotifier(bot_token="tok", chat_id="-1009876543210", dry_run=True)
    p_grp = grp.build_payload("group msg")
    assert p_grp["chat_id"] == -1009876543210
    assert "message_thread_id" not in p_grp

    # Supergroup Topic (negative chat_id + message_thread_id)
    session = MagicMock(spec=requests.Session)
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"ok": True, "result": {"message_id": 77}}
    session.post.return_value = mock_resp

    topic = TelegramNotifier(
        bot_token="bot123:ABC",
        chat_id="-1009876543210",
        message_thread_id="42",
        dry_run=False,
        session=session,
    )
    res = topic.send_message("topic alert", disable_notification=True)
    assert res["ok"] is True
    session.post.assert_called_once()
    call = session.post.call_args
    assert call.args[0] == "https://api.telegram.org/botbot123:ABC/sendMessage"
    assert call.kwargs["json"]["chat_id"] == -1009876543210
    assert call.kwargs["json"]["message_thread_id"] == 42
    assert call.kwargs["json"]["disable_notification"] is True


def test_telegram_notifier_send_photo(tmp_path: Path) -> None:
    photo_file = tmp_path / "latest_forecast.png"
    photo_file.write_bytes(b"\x89PNG\r\n\x1a\nfakepngdata")

    # 1. Dry-run mode
    dry_notifier = TelegramNotifier(
        bot_token="tok",
        chat_id="-1009876543210",
        message_thread_id="19",
        dry_run=True,
    )
    dry_res = dry_notifier.send_photo(photo_file, caption="Wykres WTI", disable_notification=True)
    assert dry_res["ok"] is True
    assert dry_res["dry_run"] is True
    assert dry_res["payload"]["chat_id"] == -1009876543210
    assert dry_res["payload"]["message_thread_id"] == 19
    assert dry_res["payload"]["disable_notification"] is True
    assert dry_res["payload"]["caption"] == "Wykres WTI"

    # 2. Live sendPhoto with supergroup topic & fallback on 400 entity parse error
    session = MagicMock(spec=requests.Session)
    bad_resp = MagicMock()
    bad_resp.ok = False
    bad_resp.status_code = 400
    bad_resp.text = '{"ok":false,"error_code":400,"description":"Bad Request: can\'t parse entities"}'

    ok_resp = MagicMock()
    ok_resp.ok = True
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"ok": True, "result": {"message_id": 88}}
    session.post.side_effect = [bad_resp, ok_resp]

    live_notifier = TelegramNotifier(
        bot_token="bot123:ABC",
        chat_id="-1009876543210",
        message_thread_id=19,
        dry_run=False,
        session=session,
    )
    live_res = live_notifier.send_photo(photo_file, caption="Wykres *WTI*", disable_notification=False)
    assert live_res["ok"] is True
    assert session.post.call_count == 2
    first_call = session.post.call_args_list[0]
    assert first_call.args[0] == "https://api.telegram.org/botbot123:ABC/sendPhoto"
    assert first_call.kwargs["data"]["chat_id"] == -1009876543210
    assert first_call.kwargs["data"]["message_thread_id"] == 19
    assert first_call.kwargs["data"]["disable_notification"] is False
    assert "parse_mode" in first_call.kwargs["data"]
    second_call = session.post.call_args_list[1]
    assert "parse_mode" not in second_call.kwargs["data"]


def test_generate_forecast_chart_and_graceful_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_market_df(n_days=60, seed=42)
    fcs = [
        OilForecast(5, 0.66, -0.02, 0.015, 0.05, 70.5, 73.1, 75.6),
        OilForecast(10, 0.62, -0.03, 0.025, 0.07, 69.8, 73.8, 77.0),
    ]
    out_path = tmp_path / "charts" / "forecast.png"

    # Empty df returns None gracefully
    assert generate_forecast_chart(pd.DataFrame(), fcs, out_path) is None

    if chart_generator._HAS_MATPLOTLIB:
        res_path = generate_forecast_chart(df, fcs, out_path, title_date="2025-05-15")
        assert res_path == out_path
        assert out_path.exists()
        assert out_path.stat().st_size > 1000
    else:
        assert generate_forecast_chart(df, fcs, out_path, title_date="2025-05-15") is None

    # Verify graceful fallback when matplotlib is unavailable
    monkeypatch.setattr(chart_generator, "_HAS_MATPLOTLIB", False)
    assert generate_forecast_chart(df, fcs, tmp_path / "none.png") is None


def test_markdown_escaping_and_alert_formatting() -> None:
    escaped = escape_markdown("CL=F +2.5% (OPEC) [test]!")
    for ch in ("=", "+", ".", "(", ")", "[", "]", "!"):
        assert f"\\{ch}" in escaped

    fc_5d = OilForecast(5, 0.68, -0.03, 0.015, 0.06, 72.75, 76.12, 79.50)
    fc_10d = OilForecast(10, 0.64, -0.04, 0.024, 0.08, 72.00, 76.80, 81.00)
    cat = HeadlineCatalyst(
        source="EIA",
        text="Crude draw of 4.1M barrels — The Energy Information Administration reported a steep decline across Gulf Coast terminals that exceeded analyst consensus.",
        published_ts="2025-05-15T14:35:00Z",
        headline_hash="h1",
        catalyst="eia_inventory",
        oil_impact="bullish",
        confidence=0.82,
        horizon=5,
        reason="[keyword-fallback] Spadek zapasów ropy w USA — Mniejsze zapasy surowca oznaczają wyższy popyt lub niższą podaż w krótkim terminie, co pcha ceny ropy w górę.",
    )
    snapshot = {
        "spot_price": 75.0,
        "ret_1d_pct": 1.4,
        "ret_5d_pct": -2.1,
        "brent_price": 79.0,
        "wti_brent_spread": -4.0,
    }
    msg = format_alert_message(
        spot_price=75.0,
        forecasts=[fc_5d, fc_10d],
        catalysts=[cat],
        analogs=[{"date": "2024-01-01", "forward_returns": {5: 0.02}}],
        reasons=["high_conf_catalyst(eia_inventory:0.82)"],
        as_of="2025-05-15",
        market_snapshot=snapshot,
    )
    # Header & Executive Snapshot with market_snapshot + conviction badge
    assert "Raport Rynku Ropy" in msg
    assert "Cena Brent" in msg
    assert "1d: \\+1\\.4%, 5d: \\-2\\.1%" in msg
    assert "Wzrostowy" in msg
    assert "Pewność: *Wysoka*" in msg
    # Forecast section
    assert "Prognoza Cenowa" in msg
    assert "Za 5 dni" in msg
    assert "Za 2 tygodnie" in msg
    # News section: full Polish title + explanation, no [keyword-fallback], no mid-sentence cutoff
    assert "Główne Czynniki i Newsy" in msg
    assert "Zapasy ropy w USA" in msg
    assert "Spadek zapasów ropy w USA" in msg
    assert "co pcha ceny ropy w górę\\." in msg
    assert "keyword-fallback" not in msg
    assert "Gulf Coast terminals" not in msg
    # Market calendar & no Similar Past Weeks
    assert "Kalendarz Rynkowy" in msg
    assert "Raport zapasów EIA \\(USA\\): środa 16:30 czasu polskiego" in msg
    assert "Similar Past Weeks" not in msg
    assert "Ważne newsy o ropie" in msg

    # Verify duplicate geopolitical fallback explanations are deduplicated (not repeated 3x)
    geo_reason = (
        "[keyword-fallback] Napięcia geopolityczne i ryzyko dla dostaw — "
        "Zaostrzenie sytuacji w kluczowych regionach wydobycia zwiększa ryzyko zakłóceń w transporcie i podbija ceny ropy."
    )
    dup_geos = [
        HeadlineCatalyst("OilPrice", f"Geo headline {i}", "2025-05-15T14:35:00Z", f"g{i}", "geopolitical", "bullish", 0.75, 5, geo_reason)
        for i in range(3)
    ]
    msg_dedup = format_alert_message(spot_price=75.0, forecasts=[fc_5d], catalysts=dup_geos)
    assert msg_dedup.count("Napięcia geopolityczne i ryzyko dla dostaw") == 1


def test_alert_policy_triggers_and_edge_suppression() -> None:
    policy = AlertPolicy(
        forecast_shift_threshold=0.10,
        catalyst_confidence_threshold=0.75,
        vol_spike_threshold=2.0,
        heartbeat_days=7,
    )
    now = datetime(2025, 5, 15, 15, 0, tzinfo=timezone.utc)
    prev_run = {
        "created_at": (now - timedelta(days=1)).isoformat(),
        "p_up": 0.55,
        "vol_ratio_5_20": 1.2,
    }

    # Quiet run -> no alert
    quiet = policy.evaluate({"p_up": 0.57, "vol_ratio_5_20": 1.3}, last_delivered_run=prev_run, now=now)
    assert quiet.should_alert is False

    # Forecast shift >= 0.10 -> alert
    shifted = policy.evaluate({"p_up": 0.67, "vol_ratio_5_20": 1.3}, last_delivered_run=prev_run, now=now)
    assert shifted.should_alert is True
    assert any("forecast_shift" in r for r in shifted.reasons)

    # Vol spike edge-trigger: fires on crossing >= 2.0, suppressed if already >= 2.0
    spike = policy.evaluate({"p_up": 0.56, "vol_ratio_5_20": 2.2}, last_delivered_run=prev_run, now=now)
    assert spike.should_alert is True
    assert any("vol_spike_edge" in r for r in spike.reasons)

    already_high = policy.evaluate(
        {"p_up": 0.56, "vol_ratio_5_20": 2.3},
        last_delivered_run={**prev_run, "vol_ratio_5_20": 2.1},
        now=now,
    )
    assert already_high.should_alert is False

    # Weekly heartbeat
    old_prev = {**prev_run, "created_at": (now - timedelta(days=8)).isoformat()}
    hb = policy.evaluate({"p_up": 0.56, "vol_ratio_5_20": 1.2}, last_delivered_run=old_prev, now=now)
    assert hb.should_alert is True
    assert any("weekly_heartbeat" in r for r in hb.reasons)


def test_state_store_persistence_and_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "test_engine.db"
    c1 = HeadlineCatalyst(
        source="EIA",
        text="Crude inventory draw",
        published_ts="2025-05-14T14:30:00Z",
        headline_hash=compute_headline_hash("Crude inventory draw"),
        catalyst="eia_inventory",
        oil_impact="bullish",
        confidence=0.78,
        horizon=5,
        reason="Draw",
    )
    with EngineStateStore(db_path) as store:
        store.upsert_catalysts([c1, c1])
        assert store.get_cached_catalyst(c1.headline_hash) == c1
        assert len(store.get_recent_catalysts()) == 1
        assert store.get_recent_catalysts(before_ts="2025-05-14T14:00:00Z") == []

        fc = {5: OilForecast(5, 0.61, -0.02, 0.01, 0.05, 73.5, 75.75, 78.75)}
        r1 = store.save_run("2025-05-14", 75.0, fc, delivered=False)
        r2 = store.save_run("2025-05-15", 76.0, fc, delivered=True, alert_reasons=["test"])
        assert store.last_run()["run_id"] == r2
        assert store.last_delivered_run()["run_id"] == r2
        store.mark_run_delivered(r1)
        assert store.last_delivered_run()["run_id"] == r2


def test_regime_memory_strict_before_market_date_no_lookahead() -> None:
    df = _make_market_df(n_days=120, seed=123)
    cutoff = df.index[-20]
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    retriever = RegimeRetriever(min_separation_days=5)
    analogs_orig = retriever.find_market_analogs(
        df, query_date=cutoff_str, before_market_date=cutoff_str, top_k=5, horizons=(5, 10)
    )
    assert len(analogs_orig) > 0
    for a in analogs_orig:
        assert a.date < cutoff_str

    # Perturb everything at or after cutoff -> analog dates, distances, and forward returns must be unchanged
    df_pert = df.copy()
    df_pert.loc[df_pert.index >= cutoff, "close"] = 999.0
    for col in OilMarketDataProcessor.FEATURE_COLUMNS:
        df_pert.loc[df_pert.index > cutoff, col] = 50.0

    analogs_pert = retriever.find_market_analogs(
        df_pert, query_date=cutoff_str, before_market_date=cutoff_str, top_k=5, horizons=(5, 10)
    )
    assert [a.date for a in analogs_orig] == [a.date for a in analogs_pert]
    for a1, a2 in zip(analogs_orig, analogs_pert):
        assert a1.distance == pytest.approx(a2.distance)
        assert a1.forward_returns == a2.forward_returns

    # News analog cutoff audit: catalysts at or after cutoff must be excluded
    cats = [
        HeadlineCatalyst("S", "OPEC production cut", "2024-03-01T10:00:00Z", "h_old", "supply_cut", "bullish", 0.8, 10, "Old"),
        HeadlineCatalyst("S", "OPEC production cut future", f"{cutoff_str}T00:00:00Z", "h_cut", "supply_cut", "bullish", 0.9, 10, "At cutoff"),
        HeadlineCatalyst("S", "OPEC production cut later", "2099-01-01T00:00:00Z", "h_fut", "supply_cut", "bullish", 0.9, 10, "Future"),
    ]
    news_analogs = retriever.find_news_analogs(
        cats, query_text="OPEC production cut", before_market_date=cutoff_str, top_k=5
    )
    assert [n.published_ts for n in news_analogs] == ["2024-03-01T10:00:00Z"]


def test_orchestrator_end_to_end_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    df = _make_market_df(n_days=140, seed=77)
    mock_proc = MagicMock(spec=OilMarketDataProcessor)
    mock_proc.fetch_and_prepare_data.return_value = df

    mock_ingestor = MagicMock()
    mock_ingestor.fetch_all.return_value = []

    cfg = EngineConfig(db_path=str(tmp_path / "orch.db"), horizons=(5, 10))
    orch = OilQuantOrchestrator(
        config=cfg,
        use_state=True,
        dry_run_notifications=True,
        market_processor=mock_proc,
        news_ingestor=mock_ingestor,
        forecaster=OilQuantForecaster(config=cfg, model_backend="numpy"),
    )
    try:
        summary = orch.run(force_alert=True, run_backtest=False)
        assert summary["run_id"] is not None
        assert set(summary["forecasts"].keys()) == {"5", "10"}
        assert summary["alert_decision"]["should_alert"] is True
        assert summary["delivery_result"]["dry_run"] is True
    finally:
        orch.close()


def test_telegram_notifier_plain_text_fallback_on_400_parse_error() -> None:
    session = MagicMock()
    bad_resp = MagicMock()
    bad_resp.ok = False
    bad_resp.status_code = 400
    bad_resp.text = '{"ok":false,"error_code":400,"description":"Bad Request: can\'t parse entities"}'

    ok_resp = MagicMock()
    ok_resp.ok = True
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"ok": True, "result": {"message_id": 123}}

    session.post.side_effect = [bad_resp, ok_resp]
    notifier = TelegramNotifier(bot_token="tok", chat_id="-100123", session=session)
    res = notifier.send_message("hello *world*")
    assert res["ok"] is True
    assert session.post.call_count == 2
    second_payload = session.post.call_args_list[1].kwargs["json"]
    assert "parse_mode" not in second_payload


def test_state_store_migrates_legacy_headlines_and_persists_url(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE headlines (
            headline_hash TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            text TEXT NOT NULL,
            published_ts TEXT NOT NULL,
            catalyst TEXT NOT NULL,
            oil_impact TEXT NOT NULL,
            confidence REAL NOT NULL,
            horizon INTEGER NOT NULL,
            reason TEXT NOT NULL,
            cached_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO headlines VALUES (
            'h_legacy', 'EIA', 'Legacy headline', '2025-05-01T00:00:00Z',
            'eia_inventory', 'bullish', 0.8, 5, 'Legacy reason', '2025-05-01T00:00:00Z'
        )
        """
    )
    conn.commit()
    conn.close()

    with EngineStateStore(db_path) as store:
        legacy = store.get_cached_catalyst("h_legacy")
        assert legacy is not None
        assert legacy.url == ""

        updated = HeadlineCatalyst(
            source="OilPrice",
            text="New headline",
            published_ts="2025-05-15T12:00:00Z",
            headline_hash="h_new",
            catalyst="supply_cut",
            oil_impact="bullish",
            confidence=0.88,
            horizon=5,
            reason="Cięcie OPEC+ — Wspiera notowania.",
            url="https://example.com/new-headline",
        )
        store.upsert_catalyst(updated)
        loaded = store.get_cached_catalyst("h_new")
        assert loaded is not None
        assert loaded.url == "https://example.com/new-headline"


def test_build_ropabrief_webhook_payload() -> None:
    df = _make_market_df(n_days=40, seed=12)
    details = OilMarketDataProcessor.build_webhook_market_details(
        df,
        quotes_meta={"wti_high": 80.5, "wti_low": 78.2, "brent_high": 84.5, "brent_low": 82.0},
        history_days=30,
    )
    forecasts = [
        OilForecast(5, 0.65, -0.02, 0.02, 0.06, 77.5, 80.8, 84.0),
        OilForecast(10, 0.70, -0.03, 0.035, 0.08, 76.9, 82.0, 85.5),
    ]
    catalysts = [
        HeadlineCatalyst(
            source="OilPrice",
            text="OPEC+ output hike weighs on market — Producers signal higher quotas.",
            published_ts="2026-11-20T14:00:00Z",
            headline_hash="c1",
            catalyst="supply_glut",
            oil_impact="bearish",
            confidence=0.76,
            horizon=10,
            reason="[keyword-fallback] Wzrost produkcji i ryzyko nadpodaży ropy — Zwiększenie wydobycia pcha ceny w dół.",
            url="https://oilprice.com/article-1",
        )
    ]
    analogs = [{"date": "2024-06-10", "similarity": 0.84, "close": 78.5, "forward_returns": {5: 0.024}}]

    payload = build_ropabrief_webhook_payload(
        market_date="2026-11-20",
        spot_price=details["wti"]["price"],
        market_snapshot=OilMarketDataProcessor.latest_market_snapshot(df),
        market_details=details,
        ordered_forecasts=forecasts,
        scored_catalysts=catalysts,
        market_analogs=analogs,
    )
    assert payload["market_date"] == "2026-11-20"
    assert len(payload["chart"]["series"]) == 30
    assert payload["brent"]["high"] == 84.5
    assert payload["wti"]["low"] == 78.2
    assert len(payload["scored_catalysts"]) == 1
    assert payload["scored_catalysts"][0]["url"] == "https://oilprice.com/article-1"
    assert payload["scored_catalysts"][0]["is_fallback"] is True
    assert payload["scored_catalysts"][0]["raw_title"] == "OPEC+ output hike weighs on market"
    assert "Przebieg sesji:" in payload["aiCommentary"]
    assert "Prognoza ilościowa Oil Quant:" in payload["aiCommentary"]
    assert "Reżim makro i zmienność:" in payload["aiCommentary"]
    assert "Analogi historyczne (RAG):" in payload["aiCommentary"]


def test_build_ropabrief_webhook_payload_ranks_and_dedups_fallbacks_and_backtest() -> None:
    df = _make_market_df(n_days=40, seed=14)
    details = OilMarketDataProcessor.build_webhook_market_details(df, history_days=30)
    forecasts = [OilForecast(5, 0.58, -0.02, 0.015, 0.05, 72.0, 74.0, 76.5)]

    dup_neutral_summary = "[keyword-fallback] Dane o zapasach ropy w USA — Wzmianka o stanach magazynowych ropy bez jednoznacznego impulsu."
    catalysts = [
        HeadlineCatalyst("EIA", "Generic EIA story A", "2026-11-20T12:00:00Z", "n1", "eia_inventory", "neutral", 0.45, 5, dup_neutral_summary),
        HeadlineCatalyst("EIA", "Generic EIA story B", "2026-11-20T11:00:00Z", "n2", "eia_inventory", "neutral", 0.45, 5, dup_neutral_summary),
        HeadlineCatalyst("OilPrice", "Gemini scored OPEC signal", "2026-11-20T10:00:00Z", "g1", "supply_cut", "bullish", 0.72, 5, "Cięcia OPEC+ — Ograniczenie podaży wspiera WTI."),
    ]
    bt = {
        "as_of": "2026-11-20",
        "train_window_days": 504,
        "purge_days": 10,
        "tx_cost_bps": 5.0,
        "per_horizon": {
            "5": {"horizon_days": 5, "num_predictions": 620, "directional_accuracy": 0.56, "coverage_80": 0.79, "mean_pinball_loss": 0.014, "sharpe_ratio": 0.85, "max_drawdown": -0.11, "tx_cost_bps": 5.0}
        },
    }

    payload = build_ropabrief_webhook_payload(
        market_date="2026-11-20",
        spot_price=details["wti"]["price"],
        market_snapshot=OilMarketDataProcessor.latest_market_snapshot(df),
        market_details=details,
        ordered_forecasts=forecasts,
        scored_catalysts=catalysts,
        market_analogs=[],
        backtest_summary=bt,
    )
    # Gemini directional catalyst must rank first, and duplicate neutral fallback summary must appear only once
    assert len(payload["scored_catalysts"]) == 2
    assert payload["scored_catalysts"][0]["pl_title"] == "Cięcia OPEC+"
    assert payload["backtest"]["as_of"] == "2026-11-20"
    assert payload["backtest"]["per_horizon"]["5"]["coverage_80"] == 0.79
