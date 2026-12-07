"""Unit tests for Sprint 2 Semantic RAG: embeddings, SQLite cache, retrieval, grounding, and eval."""

from __future__ import annotations

import json
import sqlite3
import sys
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
from embeddings import EmbeddingProvider, GeminiEmbeddingClient, l2_normalize
from evals.rag_eval import (
    DEFAULT_QUERIES_PATH,
    compute_ranking_metrics,
    load_rag_queries,
    main as rag_eval_main,
)
from forecaster import OilForecast
from main import build_ropabrief_webhook_payload
from market_data import OilMarketDataProcessor
from rag_synthesizer import (
    RagBriefingSynthesizer,
    build_deterministic_rag_summary,
    verify_rag_grounding,
)
from regime_memory import MarketAnalog, NewsAnalog, RegimeRetriever
from state_store import EngineStateStore


def _make_market_df(n_days: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-09-01", periods=n_days)
    close = 70.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n_days)))
    data: dict[str, np.ndarray] = {"close": close}
    for col in OilMarketDataProcessor.FEATURE_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=n_days)
    return pd.DataFrame(data, index=dates)


def test_state_store_embeddings_roundtrip_and_legacy_db_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_emb.db"
    # Create legacy DB without headline_embeddings table
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    v1 = l2_normalize(np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32))
    v2 = l2_normalize(np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32))

    with EngineStateStore(db_path) as store:
        written = store.upsert_embeddings({"h1": v1, "h2": v2}, model="gemini-embedding-001")
        assert written == 2

        loaded = store.get_embeddings(["h1", "h2", "missing"], model="gemini-embedding-001")
        assert set(loaded.keys()) == {"h1", "h2"}
        np.testing.assert_allclose(loaded["h1"], v1, atol=1e-6)
        np.testing.assert_allclose(loaded["h2"], v2, atol=1e-6)

        # Different model namespace must stay isolated
        assert store.get_embeddings(["h1"], model="other-model") == {}


def test_gemini_embedding_client_cache_first_auth_and_secret_redaction(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = EngineConfig(
        gemini_api_key="SECRET_EMBED_KEY_XYZ",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=128,
    )
    session = MagicMock(spec=requests.Session)

    batch_resp = MagicMock()
    batch_resp.raise_for_status.return_value = None
    batch_resp.json.return_value = {
        "embeddings": [
            {"values": [3.0, 4.0, 0.0, 0.0]},
            {"values": [0.0, 0.0, 5.0, 0.0]},
        ]
    }
    session.post.return_value = batch_resp

    client = GeminiEmbeddingClient(config=cfg, session=session)
    assert isinstance(client, EmbeddingProvider)

    cats = [
        HeadlineCatalyst("OilPrice", "OPEC cuts output", "2026-10-05T10:00:00Z", "h1", "supply_cut", "bullish", 0.8, 10, "R1"),
        HeadlineCatalyst("EIA", "Crude draw 4M", "2026-10-06T14:30:00Z", "h2", "eia_inventory", "bullish", 0.85, 5, "R2"),
    ]

    with EngineStateStore(tmp_path / "emb.db") as store:
        vecs = client.ensure_catalyst_embeddings(cats, state_store=store)
        assert set(vecs.keys()) == {"h1", "h2"}
        assert np.linalg.norm(vecs["h1"]) == pytest.approx(1.0, abs=1e-5)
        assert session.post.call_count == 1
        _, kwargs = session.post.call_args
        assert kwargs["headers"]["x-goog-api-key"] == "SECRET_EMBED_KEY_XYZ"
        assert kwargs["json"]["requests"][0]["outputDimensionality"] == 128

        # Second call must hit SQLite cache with ZERO additional HTTP requests
        vecs_cached = client.ensure_catalyst_embeddings(cats, state_store=store)
        assert session.post.call_count == 1
        np.testing.assert_allclose(vecs_cached["h1"], vecs["h1"], atol=1e-6)

    # Error path must redact secrets and return None gracefully
    err_session = MagicMock(spec=requests.Session)
    err_session.post.side_effect = requests.HTTPError(
        "403 for url https://generativelanguage.googleapis.com/?key=SECRET_EMBED_KEY_XYZ"
    )
    err_client = GeminiEmbeddingClient(config=cfg, session=err_session)
    with caplog.at_level("WARNING"):
        assert err_client.embed_query("test oil query") is None
    assert "SECRET_EMBED_KEY_XYZ" not in caplog.text


def test_semantic_retrieval_beats_lexical_on_synonyms_and_enforces_zero_lookahead() -> None:
    df = _make_market_df(n_days=70, seed=11)
    cutoff_ts = df.index[45]
    cutoff_str = cutoff_ts.strftime("%Y-%m-%d")

    c_synonym = HeadlineCatalyst(
        "OilPrice",
        "Saudi Arabia deepens unilateral barrel reductions by 500k bpd",
        "2026-09-15T10:00:00Z",
        "h_syn",
        "supply_cut",
        "bullish",
        0.85,
        10,
        "Cięcia w Arabii Saudyjskiej",
    )
    c_distractor = HeadlineCatalyst(
        "CNBC",
        "Offshore wind turbine project breaks ground in North Sea",
        "2026-09-20T10:00:00Z",
        "h_noise",
        "noise",
        "neutral",
        0.50,
        5,
        "Projekt wiatrowy",
    )
    c_future = HeadlineCatalyst(
        "OilPrice",
        "OPEC trims output sharply after emergency summit",
        f"{cutoff_str}T00:00:00Z",
        "h_future",
        "supply_cut",
        "bullish",
        0.95,
        10,
        "Przyszły news na granicy cutoff",
    )

    q_vec = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    cand_vecs = {
        "h_syn": l2_normalize(np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)),
        "h_noise": l2_normalize(np.array([0.05, 0.99, 0.0, 0.0], dtype=np.float32)),
        "h_future": l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
    }

    retriever = RegimeRetriever()
    # Zero lexical overlap query ("Riyadh curtails extraction")
    sem_analogs = retriever.find_news_analogs(
        catalysts=[c_synonym, c_distractor, c_future],
        query_text="Riyadh curtails extraction",
        before_market_date=cutoff_str,
        top_k=5,
        query_embedding=q_vec,
        candidate_embeddings=cand_vecs,
        market_df=df,
        horizons=(5, 10),
        retrieval_mode="semantic",
    )

    # Future headline at cutoff must be strictly excluded
    assert [a.headline_hash for a in sem_analogs] == ["h_syn", "h_noise"]
    assert sem_analogs[0].retrieval_mode == "semantic"
    assert sem_analogs[0].similarity > 0.9
    assert 5 in sem_analogs[0].forward_returns

    # Perturbing market prices at/after cutoff must NOT change news analog forward_returns
    df_pert = df.copy()
    df_pert.loc[df_pert.index >= cutoff_ts, "close"] = 9999.0
    sem_analogs_pert = retriever.find_news_analogs(
        catalysts=[c_synonym, c_distractor, c_future],
        query_text="Riyadh curtails extraction",
        before_market_date=cutoff_str,
        top_k=5,
        query_embedding=q_vec,
        candidate_embeddings=cand_vecs,
        market_df=df_pert,
        horizons=(5, 10),
        retrieval_mode="semantic",
    )
    assert sem_analogs[0].forward_returns == sem_analogs_pert[0].forward_returns


def test_rag_grounding_verifier_and_synthesizer_fallback() -> None:
    allowed = ["2025-04-11", "2025-08-19", "2026-10-05"]

    ok = verify_rag_grounding(
        "W zbliżonych reżimach z 2025-04-11 i 2025-08-19 WTI reagowało wzrostem w horyzoncie 5 sesji. "
        "Podobny impuls podażowy z 2026-10-05 wzmacnia obecnie scenariusz umiarkowanego odbicia.",
        cited_dates=["2025-04-11", "2025-08-19", "2026-10-05"],
        allowed_dates=allowed,
    )
    assert ok.passed is True
    assert ok.hallucinated_dates == []

    # Reject hallucinated date not in retrieved analogs
    bad_date = verify_rag_grounding(
        "Podobnie jak w kryzysie z 2020-04-20 oraz 2025-04-11, ceny ropy WTI wykazywały wysoką zmienność.",
        cited_dates=["2020-04-20", "2025-04-11"],
        allowed_dates=allowed,
    )
    assert bad_date.passed is False
    assert "2020-04-20" in bad_date.hallucinated_dates

    # Reject embedded URL
    bad_url = verify_rag_grounding(
        "W reżimie z 2025-04-11 WTI rosło — szczegóły na https://evil.test.",
        cited_dates=["2025-04-11"],
        allowed_dates=allowed,
    )
    assert bad_url.passed is False
    assert bad_url.no_url is False

    # Synthesizer falls back deterministically when Gemini hallucinates a date
    session = MagicMock(spec=requests.Session)
    hallucinated_resp = MagicMock()
    hallucinated_resp.raise_for_status.return_value = None
    hallucinated_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "summary_pl": "W dniu 2019-09-14 atak na infrastrukturę podbił ceny ropy WTI.",
                                    "cited_dates": ["2019-09-14"],
                                }
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 30},
    }
    session.post.return_value = hallucinated_resp

    synth = RagBriefingSynthesizer(config=EngineConfig(gemini_api_key="DUMMY"), session=session)
    m_analogs = [MarketAnalog("2025-04-11", 0.81, 0.23, 75.0, {5: 0.025})]
    n_analogs = [
        NewsAnalog("2026-10-05T11:30:00Z", "OilPrice", "Saudi cut", "supply_cut", "bullish", 0.85, 0.91, "R", "h1", "hybrid")
    ]
    res = synth.synthesize(
        market_date="2026-11-20",
        spot_price=76.0,
        forecasts=[OilForecast(5, 0.62, -0.02, 0.015, 0.05, 74.5, 77.1, 79.8)],
        market_analogs=m_analogs,
        news_analogs=n_analogs,
    )
    assert res.fallback_used is True
    assert res.grounded is False
    assert "2025-04-11" in res.summary_pl
    assert "2019-09-14" not in res.summary_pl

    # Webhook payload cleanly carries news_analogs and custom rag_summary
    df = _make_market_df(n_days=40, seed=5)
    details = OilMarketDataProcessor.build_webhook_market_details(df, history_days=30)
    fallback_txt, _ = build_deterministic_rag_summary(m_analogs, n_analogs)
    payload = build_ropabrief_webhook_payload(
        market_date="2026-11-20",
        spot_price=76.0,
        market_snapshot=OilMarketDataProcessor.latest_market_snapshot(df),
        market_details=details,
        ordered_forecasts=[OilForecast(5, 0.62, -0.02, 0.015, 0.05, 74.5, 77.1, 79.8)],
        scored_catalysts=[],
        market_analogs=m_analogs,
        news_analogs=n_analogs,
        rag_summary=fallback_txt,
    )
    assert len(payload["news_analogs"]) == 1
    assert payload["news_analogs"][0]["retrieval_mode"] == "hybrid"
    assert fallback_txt in payload["aiCommentary"]


def test_rag_eval_metrics_queries_and_cli_gate(tmp_path: Path) -> None:
    queries = load_rag_queries(DEFAULT_QUERIES_PATH)
    assert len(queries) == 20

    p3, r5, mrr, ndcg5 = compute_ranking_metrics(
        retrieved_ids=["d_wrong", "d_rel1", "d_rel2", "d_other", "d_other2"],
        relevant_ids=["d_rel1", "d_rel2"],
    )
    assert p3 == pytest.approx(2 / 3)
    assert r5 == pytest.approx(1.0)
    assert mrr == pytest.approx(0.5)
    assert 0.6 < ndcg5 < 0.8

    rc = rag_eval_main(
        [
            "--mode",
            "lexical",
            "--output-dir",
            str(tmp_path),
            "--max-leakage-rate",
            "0.0",
        ]
    )
    assert rc == 0
    assert (tmp_path / "latest_rag_report.md").exists()
    assert (tmp_path / "latest_rag_eval.json").exists()
