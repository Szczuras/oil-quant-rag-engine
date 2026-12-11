"""End-to-end pipeline orchestrator, CLI entrypoint, and RopaBrief webhook."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

from backtester import WalkForwardBacktester
from chart_generator import generate_forecast_chart
from config import EngineConfig, HeadlineCatalyst
from embeddings import GeminiEmbeddingClient
from forecaster import OilForecast, OilQuantForecaster
from market_data import OilMarketDataProcessor
from news_ingestor import OilNewsIngestor
from news_scorer import OilNewsCatalystScorer
from notifier import (
    _CATALYST_LABELS,
    AlertDecision,
    AlertPolicy,
    TelegramNotifier,
    escape_markdown,
    format_alert_message,
)
from rag_synthesizer import RagBriefingSynthesizer, RagSynthesisResult
from regime_memory import RegimeContext, RegimeRetriever
from state_store import EngineStateStore

logger = logging.getLogger("oil_quant.main")
_SECRET_LOG_RE = re.compile(r"(key=[^&\s]+|/bot[^/\s]+|Bearer\s+\S+)", re.IGNORECASE)


def _redact_log_secrets(value: Any) -> str:
    return _SECRET_LOG_RE.sub("<REDACTED>", str(value or ""))


def _is_allowed_webhook_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and bool(host):
        return True
    if scheme == "http" and host in ("localhost", "127.0.0.1"):
        return True
    return False


def _clean_diagnostic_prefix(value: Any) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", str(value or "")).strip()


def _get_item_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def build_ropabrief_webhook_payload(
    *,
    market_date: str,
    spot_price: float,
    market_snapshot: Dict[str, Any],
    market_details: Dict[str, Any],
    ordered_forecasts: Sequence[OilForecast],
    scored_catalysts: Sequence[Any],
    market_analogs: Sequence[Any],
    backtest_summary: Optional[Dict[str, Any]] = None,
    news_analogs: Sequence[Any] = (),
    rag_summary: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the enriched JSON payload expected by the RopaBrief dashboard webhook."""
    non_noise = [
        c
        for c in scored_catalysts
        if str(_get_item_attr(c, "catalyst", "")).lower() != "noise"
    ]

    def _catalyst_rank(c: Any) -> tuple[int, int, float]:
        raw_reason = str(_get_item_attr(c, "reason", "") or "").strip()
        is_fb = raw_reason.startswith("[keyword-fallback]")
        impact = str(_get_item_attr(c, "oil_impact", "neutral") or "neutral").lower()
        conf = float(_get_item_attr(c, "confidence", 0.0) or 0.0)
        not_neutral_fallback = 0 if (is_fb and impact == "neutral") else 1
        is_directional = 1 if impact in ("bullish", "bearish") else 0
        return (not_neutral_fallback, is_directional, conf)

    ordered_catalysts = sorted(non_noise, key=_catalyst_rank, reverse=True)

    catalyst_dicts: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_neutral_fallback_summaries: set[str] = set()
    for c in ordered_catalysts:
        cat_name = str(_get_item_attr(c, "catalyst", "") or "")
        oil_impact = str(_get_item_attr(c, "oil_impact", "neutral") or "neutral")
        source = str(_get_item_attr(c, "source", "") or "")
        url = str(_get_item_attr(c, "url", "") or "").strip()
        confidence = float(_get_item_attr(c, "confidence", 0.0) or 0.0)
        horizon = int(_get_item_attr(c, "horizon", 5) or 5)

        raw_text = str(_get_item_attr(c, "text", "") or "")
        raw_reason = str(_get_item_attr(c, "reason", "") or "")
        is_fallback = raw_reason.strip().startswith("[keyword-fallback]")

        clean_text = _clean_diagnostic_prefix(raw_text)
        clean_reason = _clean_diagnostic_prefix(raw_reason)
        raw_title = clean_text.split(" — ", 1)[0].strip() if clean_text else ""

        if " — " in clean_reason:
            pl_title, pl_summary = [p.strip() for p in clean_reason.split(" — ", 1)]
        else:
            pl_title, pl_summary = raw_title, clean_reason

        if is_fallback and oil_impact.lower() == "neutral" and pl_summary:
            summary_norm = pl_summary.lower()
            if summary_norm in seen_neutral_fallback_summaries:
                continue
            seen_neutral_fallback_summaries.add(summary_norm)

        dedup_key = (
            (raw_title or pl_title or clean_reason).lower()
            if is_fallback
            else (pl_title or clean_reason or raw_title).lower()
        )
        if not dedup_key or dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        catalyst_dicts.append(
            {
                "catalyst": cat_name,
                "category": _CATALYST_LABELS.get(cat_name.lower(), cat_name),
                "oil_impact": oil_impact,
                "source": source,
                "url": url,
                "confidence": round(confidence, 2),
                "horizon": horizon,
                "is_fallback": is_fallback,
                "raw_title": raw_title,
                "pl_title": pl_title,
                "pl_summary": pl_summary,
                "text": clean_text,
                "reason": clean_reason,
            }
        )
        if len(catalyst_dicts) >= 5:
            break

    brent_info = dict(market_details.get("brent") or {})
    wti_info = dict(market_details.get("wti") or {})
    macro = dict(market_details.get("macro") or {})
    series = list(market_details.get("series") or [])

    brent_px = float(brent_info.get("price") or market_snapshot.get("brent_price") or spot_price)
    wti_px = float(wti_info.get("price") or spot_price)
    brent_pct = float(brent_info.get("changePct") or 0.0)
    wti_pct = float(wti_info.get("changePct") or market_snapshot.get("ret_1d_pct") or 0.0)
    spread = brent_px - wti_px
    ret_5d_pct = float(macro.get("ret_5d_pct") or market_snapshot.get("ret_5d_pct") or 0.0)

    analog_dicts: List[Dict[str, Any]] = []
    analog_5d_rets: List[float] = []
    for a in list(market_analogs)[:3]:
        a_dict = a.to_dict() if hasattr(a, "to_dict") else dict(a)
        raw_fwd = a_dict.get("forward_returns") or {}
        fwd_clean: Dict[str, float] = {}
        for k, v in raw_fwd.items():
            fwd_clean[str(k)] = round(float(v), 5)
        if "5" in fwd_clean:
            analog_5d_rets.append(fwd_clean["5"] * 100.0)
        elif 5 in raw_fwd:
            analog_5d_rets.append(float(raw_fwd[5]) * 100.0)
        analog_dicts.append(
            {
                "date": str(a_dict.get("date", "")),
                "similarity": round(float(a_dict.get("similarity", 0.0) or 0.0), 3),
                "close": round(float(a_dict.get("close", 0.0) or 0.0), 2),
                "forward_returns": fwd_clean,
            }
        )

    commentary_parts: List[str] = [
        f"• Przebieg sesji: Ropa Brent zamknęła dzień po ${brent_px:.2f} ({brent_pct:+.2f}%), "
        f"a WTI po ${wti_px:.2f} ({wti_pct:+.2f}%). W skali 5 sesji WTI zmieniło się o {ret_5d_pct:+.2f}%, "
        f"a spread Brent–WTI wynosi ${spread:.2f}."
    ]

    if ordered_forecasts:
        fc_texts: List[str] = []
        for fc in ordered_forecasts[:2]:
            h_label = "2 tyg." if fc.horizon_days in (10, 14) else f"{fc.horizon_days} dni"
            if fc.p_up >= 0.5:
                prob_txt = f"{round(fc.p_up * 100)}% szans na wzrost"
            else:
                prob_txt = f"{round((1.0 - fc.p_up) * 100)}% szans na spadek"
            fc_texts.append(
                f"{h_label}: {prob_txt}, cel ${fc.p50_price:.2f} "
                f"(przedział P10–P90: ${fc.p10_price:.2f}–${fc.p90_price:.2f})"
            )
        commentary_parts.append(f"• Prognoza ilościowa Oil Quant: {'; '.join(fc_texts)}.")

    vol_20d = float(macro.get("realized_vol_20d_pct") or 0.0)
    vol_ratio = float(macro.get("vol_ratio_5_20") or 1.0)
    rsi_14 = float(macro.get("rsi_14") or 50.0)
    dxy_5d = float(macro.get("dxy_ret_5d_pct") or market_snapshot.get("dxy_ret_5d_pct") or 0.0)
    vol_regime = (
        "podwyższona" if vol_ratio >= 1.25 else "spokojna" if vol_ratio <= 0.85 else "stabilna"
    )
    commentary_parts.append(
        f"• Reżim makro i zmienność: Zmienność 20D wynosi {vol_20d:.1f}% "
        f"(relacja 5D/20D: {vol_ratio:.2f} — {vol_regime}), RSI(14) = {rsi_14:.1f}, "
        f"zmiana dolara (DXY) za 5 sesji: {dxy_5d:+.2f}%."
    )

    news_analog_dicts: List[Dict[str, Any]] = []
    for na in list(news_analogs)[:3]:
        na_dict = na.to_dict() if hasattr(na, "to_dict") else dict(na)
        raw_nfwd = na_dict.get("forward_returns") or {}
        nfwd_clean = {str(k): round(float(v), 5) for k, v in raw_nfwd.items()}
        news_analog_dicts.append(
            {
                "published_ts": str(na_dict.get("published_ts", "")),
                "source": str(na_dict.get("source", "")),
                "catalyst": str(na_dict.get("catalyst", "")),
                "oil_impact": str(na_dict.get("oil_impact", "neutral")),
                "similarity": round(float(na_dict.get("similarity", 0.0) or 0.0), 3),
                "retrieval_mode": str(na_dict.get("retrieval_mode", "lexical")),
                "text": _clean_diagnostic_prefix(na_dict.get("text", "")),
                "reason": _clean_diagnostic_prefix(na_dict.get("reason", "")),
                "forward_returns": nfwd_clean,
            }
        )

    clean_rag_summary = str(rag_summary or "").strip()
    if clean_rag_summary:
        commentary_parts.append(f"• Analogi historyczne (RAG): {clean_rag_summary}")
    elif analog_dicts and analog_5d_rets:
        dates_str = ", ".join(a["date"] for a in analog_dicts if a.get("date"))
        avg_5d = sum(analog_5d_rets) / len(analog_5d_rets)
        commentary_parts.append(
            f"• Analogi historyczne (RAG): Najbliższe podobne reżimy rynkowe ({dates_str}) "
            f"przynosiły średnio {avg_5d:+.2f}% zmiany WTI w ciągu kolejnych 5 sesji."
        )
    elif catalyst_dicts:
        top_cat = catalyst_dicts[0]
        top_label = top_cat.get("raw_title") if top_cat.get("is_fallback") else top_cat.get("pl_title")
        if top_label:
            commentary_parts.append(f"• Główny impuls wiadomości: {top_label}.")

    primary_fc = ordered_forecasts[0] if ordered_forecasts else None
    if primary_fc is not None:
        if primary_fc.p_up >= 0.55:
            prefix = "Sygnał wzrostowy"
        elif primary_fc.p_up <= 0.45:
            prefix = "Sygnał spadkowy"
        else:
            prefix = "Sygnał neutralny"
    else:
        prefix = "Raport rynku ropy"

    enriched_snapshot = {**market_snapshot, "brent_ret_1d_pct": brent_pct}

    payload: Dict[str, Any] = {
        "market_date": market_date,
        "spot_price": spot_price,
        "headline": f"{prefix} na ropie — Brent ${brent_px:.2f} / WTI ${wti_px:.2f}",
        "brent": brent_info,
        "wti": wti_info,
        "macro": macro,
        "market_snapshot": enriched_snapshot,
        "forecasts": {str(fc.horizon_days): fc.to_dict() for fc in ordered_forecasts},
        "market_analogs": analog_dicts,
        "news_analogs": news_analog_dicts,
        "scored_catalysts": catalyst_dicts,
        "aiCommentary": "\n".join(commentary_parts),
        "chart": {
            "caption": f"Wykres prognozy WTI ({market_date})",
            "series": series,
        },
    }
    if backtest_summary:
        payload["backtest"] = backtest_summary
    return payload


class OilQuantOrchestrator:
    """Coordinates market data, news scoring, forecasting, regime memory, charts, and Telegram alerts."""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        use_state: bool = True,
        dry_run_notifications: Optional[bool] = None,
        market_processor: Optional[OilMarketDataProcessor] = None,
        news_ingestor: Optional[OilNewsIngestor] = None,
        news_scorer: Optional[OilNewsCatalystScorer] = None,
        forecaster: Optional[OilQuantForecaster] = None,
        regime_retriever: Optional[RegimeRetriever] = None,
        backtester: Optional[WalkForwardBacktester] = None,
        state_store: Optional[EngineStateStore] = None,
        alert_policy: Optional[AlertPolicy] = None,
        notifier: Optional[TelegramNotifier] = None,
        embedding_client: Optional[GeminiEmbeddingClient] = None,
        rag_synthesizer: Optional[RagBriefingSynthesizer] = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.use_state = use_state

        self.state_store = state_store
        if self.use_state and self.state_store is None:
            self.state_store = EngineStateStore(self.config.db_path)

        self.market_processor = market_processor or OilMarketDataProcessor(self.config)
        self.news_ingestor = news_ingestor or OilNewsIngestor(self.config)
        cache_lookup = self.state_store.get_cached_catalyst if self.state_store is not None else None
        self.news_scorer = news_scorer or OilNewsCatalystScorer(self.config, cache_lookup=cache_lookup)
        self.forecaster = forecaster or OilQuantForecaster(self.config)
        self.regime_retriever = regime_retriever or RegimeRetriever()
        self.embedding_client = embedding_client or GeminiEmbeddingClient(self.config)
        self.rag_synthesizer = rag_synthesizer or RagBriefingSynthesizer(self.config)
        self.backtester = backtester or WalkForwardBacktester(self.config)
        self.alert_policy = alert_policy or AlertPolicy(
            catalyst_confidence_threshold=getattr(self.config, "alert_min_confidence", 0.75),
        )

        if notifier is not None:
            self.notifier = notifier
        else:
            bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
            chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
            thread_id = os.environ.get("TELEGRAM_THREAD_ID", "").strip() or None
            if dry_run_notifications is None:
                dry_run = not (bot_token and chat_id)
            else:
                dry_run = dry_run_notifications
            self.notifier = TelegramNotifier(
                bot_token=bot_token,
                chat_id=chat_id or None,
                message_thread_id=thread_id,
                dry_run=dry_run,
            )

    def close(self) -> None:
        """Close underlying state store connection if open."""
        if self.state_store is not None:
            self.state_store.close()

    def run(
        self,
        force_alert: bool = False,
        run_backtest: bool = False,
    ) -> Dict[str, Any]:
        """Execute one end-to-end market + news + forecast + chart + alert cycle."""
        # Pre-wake RopaBrief Render container in the background while market/news/chart run
        pre_wake_url = os.environ.get("ROPABRIEF_WEBHOOK_URL", "").strip()
        if (
            pre_wake_url
            and _is_allowed_webhook_url(pre_wake_url)
            and "/api/" in pre_wake_url
            and not self.notifier.dry_run
        ):
            import threading as _threading
            import requests as _requests

            _health_target = pre_wake_url.split("/api/")[0].rstrip("/") + "/api/health"

            def _bg_wake() -> None:
                try:
                    _requests.get(_health_target, timeout=60, allow_redirects=False)
                except Exception:
                    pass

            _threading.Thread(target=_bg_wake, daemon=True).start()

        market_df = self.market_processor.fetch_and_prepare_data()
        if market_df.empty:
            raise RuntimeError("Market data frame is empty; cannot generate forecast.")

        latest_row = market_df.iloc[-1]
        market_date = (
            str(market_df.index[-1].date())
            if hasattr(market_df.index[-1], "date")
            else str(market_df.index[-1])
        )
        spot_price = float(latest_row["close"])

        market_snapshot = self.market_processor.latest_market_snapshot(market_df)
        if not isinstance(market_snapshot, dict):
            market_snapshot = OilMarketDataProcessor.latest_market_snapshot(market_df)

        vol_metric: Optional[float] = None
        for col in ("vol_ratio_5_20", "vol_zscore", "realized_vol_20d"):
            if col in market_df.columns and latest_row[col] == latest_row[col]:
                vol_metric = float(latest_row[col])
                break

        # Fetch and score oil news
        raw_headlines = self.news_ingestor.fetch_all()
        scored_catalysts: List[HeadlineCatalyst] = self.news_scorer.score_batch(raw_headlines)
        if self.state_store is not None and scored_catalysts:
            self.state_store.upsert_catalysts(scored_catalysts)

        all_catalysts: List[HeadlineCatalyst]
        if self.state_store is not None:
            all_catalysts = self.state_store.get_recent_catalysts(limit=200)
        else:
            all_catalysts = scored_catalysts

        # Fit & predict multi-horizon oil forecasts
        forecasts: Dict[int, OilForecast] = self.forecaster.fit_predict(
            market_df,
            news_catalysts=all_catalysts,
        )

        # Build semantic query from today's strongest non-noise catalyst (if any)
        primary_news_candidates = [
            c for c in scored_catalysts if str(c.catalyst).lower() != "noise"
        ]
        primary_news_candidates.sort(
            key=lambda c: (
                1 if str(c.oil_impact).lower() in ("bullish", "bearish") else 0,
                float(c.confidence),
            ),
            reverse=True,
        )
        lead_catalyst = primary_news_candidates[0] if primary_news_candidates else None
        query_text = lead_catalyst.text if lead_catalyst is not None else ""
        query_catalyst = lead_catalyst.catalyst if lead_catalyst is not None else None
        query_impact = lead_catalyst.oil_impact if lead_catalyst is not None else None

        candidate_embeddings = (
            self.embedding_client.ensure_catalyst_embeddings(all_catalysts, self.state_store)
            if all_catalysts
            else {}
        )
        query_embedding = (
            self.embedding_client.embed_query(query_text)
            if (query_text and candidate_embeddings)
            else None
        )

        # Retrieve historical market + semantic news analogs strictly before market_date
        regime_context: RegimeContext = self.regime_retriever.retrieve(
            market_df,
            catalysts=all_catalysts,
            query_text=query_text,
            query_catalyst=query_catalyst,
            query_impact=query_impact,
            horizons=self.config.horizons,
            query_embedding=query_embedding,
            candidate_embeddings=candidate_embeddings,
        )

        ordered_forecasts_early = [forecasts[h] for h in sorted(forecasts.keys())]
        rag_result: RagSynthesisResult = self.rag_synthesizer.synthesize(
            market_date=market_date,
            spot_price=spot_price,
            forecasts=ordered_forecasts_early,
            market_analogs=regime_context.market_analogs,
            news_analogs=regime_context.news_analogs,
            top_catalysts=primary_news_candidates[:3],
        )

        # Optional or weekly-cached purged walk-forward backtest
        chart_out_dir = Path(self.config.db_path).parent if self.config.db_path else Path("data")
        backtest_cache_path = chart_out_dir / "latest_backtest.json"
        webhook_url = os.environ.get("ROPABRIEF_WEBHOOK_URL", "").strip()
        webhook_token = os.environ.get("ROPABRIEF_WEBHOOK_TOKEN", "").strip()

        backtest_summary: Optional[Dict[str, Any]] = None
        if not run_backtest and webhook_url and not self.notifier.dry_run and backtest_cache_path.exists():
            try:
                from datetime import date as _date

                cached_bt = json.loads(backtest_cache_path.read_text(encoding="utf-8"))
                cached_as_of = str(cached_bt.get("as_of", ""))
                if cached_as_of and cached_bt.get("per_horizon"):
                    age_days = (_date.fromisoformat(market_date) - _date.fromisoformat(cached_as_of)).days
                    if abs(age_days) <= 7:
                        backtest_summary = cached_bt
            except Exception as exc:
                logger.warning("Failed to read cached backtest (%s); will recompute.", exc)

        should_compute_bt = run_backtest or (
            backtest_summary is None and bool(webhook_url) and not self.notifier.dry_run
        )
        if should_compute_bt:
            try:
                bt_res = self.backtester.run(market_df)
                backtest_summary = {
                    **bt_res.to_dict(),
                    "as_of": market_date,
                    "train_window_days": int(self.config.backtest_train_window),
                    "purge_days": int(self.config.backtest_purge_days),
                    "tx_cost_bps": float(self.config.backtest_tx_cost_bps),
                }
                if self.use_state:
                    backtest_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    backtest_cache_path.write_text(
                        json.dumps(backtest_summary, indent=2), encoding="utf-8"
                    )
            except Exception as exc:
                if run_backtest:
                    raise
                logger.warning("Auto walk-forward backtest failed (%s); continuing without it.", exc)

        # Generate dark-mode WTI forecast chart
        ordered_forecasts = [forecasts[h] for h in sorted(forecasts.keys())]
        chart_target = chart_out_dir / "latest_forecast.png"
        chart_path: Optional[Path] = None
        try:
            chart_path = generate_forecast_chart(
                market_df,
                ordered_forecasts,
                out_path=chart_target,
                title_date=market_date,
            )
        except Exception as exc:
            logger.warning("Forecast chart generation failed (%s); continuing without chart.", exc)

        # Evaluate alert policy
        last_delivered = self.state_store.last_delivered_run() if self.state_store is not None else None
        primary_horizon = self.config.horizons[0] if self.config.horizons else 5
        primary_fc = forecasts.get(primary_horizon) or next(iter(forecasts.values()))

        current_run_payload = {
            "market_date": market_date,
            "current_price": spot_price,
            "p_up": primary_fc.p_up,
            "vol_ratio_5_20": vol_metric,
            "forecasts": {str(h): fc.to_dict() for h, fc in forecasts.items()},
        }
        decision: AlertDecision = self.alert_policy.evaluate(
            current_run=current_run_payload,
            last_delivered_run=last_delivered,
            catalysts=scored_catalysts,
            force_alert=force_alert,
        )

        delivery_result: Optional[Dict[str, Any]] = None
        photo_delivery_result: Optional[Dict[str, Any]] = None
        webhook_delivery_result: Optional[Dict[str, Any]] = None
        delivered = False
        if decision.should_alert:
            is_silent_heartbeat = bool(decision.reasons) and all(
                r.startswith("weekly_heartbeat") for r in decision.reasons
            )
            message_text = format_alert_message(
                spot_price=spot_price,
                forecasts=ordered_forecasts,
                catalysts=scored_catalysts,
                analogs=regime_context.market_analogs,
                reasons=decision.reasons,
                as_of=market_date,
                market_snapshot=market_snapshot,
            )
            delivery_result = self.notifier.send_message(
                message_text,
                disable_notification=is_silent_heartbeat,
            )
            delivered = bool(delivery_result.get("ok", False)) and not bool(
                delivery_result.get("dry_run", False)
            )

            if chart_path is not None and chart_path.exists():
                try:
                    caption = f"📈 *Wykres prognozy WTI \\({escape_markdown(market_date)}\\)*"
                    photo_delivery_result = self.notifier.send_photo(
                        chart_path,
                        caption=caption,
                        disable_notification=is_silent_heartbeat,
                    )
                except Exception as exc:
                    logger.warning(
                        "Telegram send_photo failed (%s: %s); text report was still sent.",
                        type(exc).__name__,
                        _redact_log_secrets(exc),
                    )

        # Optional RopaBrief webhook delivery (non-blocking)
        if webhook_url and not self.notifier.dry_run:
            if not _is_allowed_webhook_url(webhook_url):
                logger.warning("Refusing RopaBrief webhook delivery: URL must use https://.")
                webhook_delivery_result = {"ok": False, "error": "invalid_webhook_scheme"}
            elif not webhook_token:
                logger.warning("Skipping RopaBrief webhook delivery: ROPABRIEF_WEBHOOK_TOKEN is empty.")
                webhook_delivery_result = {"ok": False, "error": "missing_webhook_token"}
            else:
                try:
                    import time as _time
                    import requests as _requests

                    quotes_meta = getattr(self.market_processor, "latest_quotes_meta", None)
                    market_details = OilMarketDataProcessor.build_webhook_market_details(
                        market_df,
                        quotes_meta=quotes_meta if isinstance(quotes_meta, dict) else None,
                        history_days=30,
                    )
                    webhook_payload = build_ropabrief_webhook_payload(
                        market_date=market_date,
                        spot_price=spot_price,
                        market_snapshot=market_snapshot,
                        market_details=market_details,
                        ordered_forecasts=ordered_forecasts,
                        scored_catalysts=scored_catalysts,
                        market_analogs=regime_context.market_analogs,
                        backtest_summary=backtest_summary,
                        news_analogs=regime_context.news_analogs,
                        rag_summary=rag_result.summary_pl or None,
                    )
                    headers = {"Authorization": f"Bearer {webhook_token}"}

                    # Wake up Render free-tier container via /api/health before streaming multipart POST
                    health_url = (
                        webhook_url.split("/api/")[0].rstrip("/") + "/api/health"
                        if "/api/" in webhook_url
                        else ""
                    )
                    if health_url:
                        for _wake_attempt in range(12):
                            try:
                                wake_resp = _requests.get(
                                    health_url, timeout=15, allow_redirects=False
                                )
                                if wake_resp.ok:
                                    break
                            except _requests.RequestException:
                                pass
                            _time.sleep(6)

                    resp = None
                    for attempt in range(5):
                        try:
                            if chart_path is not None and chart_path.exists():
                                with open(chart_path, "rb") as chart_fp:
                                    resp = _requests.post(
                                        webhook_url,
                                        headers=headers,
                                        data={"payload": json.dumps(webhook_payload)},
                                        files={"chart": ("latest_forecast.png", chart_fp, "image/png")},
                                        timeout=65,
                                        allow_redirects=False,
                                    )
                            else:
                                resp = _requests.post(
                                    webhook_url,
                                    headers={**headers, "Content-Type": "application/json"},
                                    json=webhook_payload,
                                    timeout=65,
                                    allow_redirects=False,
                                )
                            if resp.status_code < 500 or attempt == 4:
                                break
                            logger.info(
                                "RopaBrief webhook returned %s during wake-up (attempt %d/5); retrying in 10s...",
                                resp.status_code,
                                attempt + 1,
                            )
                            _time.sleep(10)
                        except _requests.RequestException as req_exc:
                            if attempt == 4:
                                raise
                            logger.info(
                                "RopaBrief webhook request failed (%s) on attempt %d/5; retrying in 10s...",
                                type(req_exc).__name__,
                                attempt + 1,
                            )
                            _time.sleep(10)

                    assert resp is not None
                    webhook_delivery_result = {"status_code": resp.status_code, "ok": resp.ok}
                    if not resp.ok:
                        logger.warning("RopaBrief webhook returned %s: %s", resp.status_code, resp.text[:300])
                except Exception as exc:
                    logger.warning(
                        "RopaBrief webhook delivery failed (%s); continuing.",
                        type(exc).__name__,
                    )
                    webhook_delivery_result = {"ok": False, "error": type(exc).__name__}

        run_id: Optional[int] = None
        if self.state_store is not None:
            run_id = self.state_store.save_run(
                market_date=market_date,
                current_price=spot_price,
                forecasts=forecasts,
                delivered=delivered,
                alert_reasons=decision.reasons,
                metadata={"vol_ratio_5_20": vol_metric},
            )

        return {
            "run_id": run_id,
            "market_date": market_date,
            "spot_price": spot_price,
            "market_snapshot": market_snapshot,
            "forecasts": {str(h): fc.to_dict() for h, fc in forecasts.items()},
            "scored_headlines_count": len(scored_catalysts),
            "market_analogs_count": len(regime_context.market_analogs),
            "news_analogs_count": len(regime_context.news_analogs),
            "rag_synthesis": rag_result.to_dict(),
            "chart_path": str(chart_path) if chart_path is not None else None,
            "alert_decision": {
                "should_alert": decision.should_alert,
                "reasons": decision.reasons,
                "delivered": delivered,
            },
            "delivery_result": delivery_result,
            "photo_delivery_result": photo_delivery_result,
            "webhook_delivery_result": webhook_delivery_result,
            "backtest": backtest_summary,
        }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Run the Oil Quant RAG Engine.")
    parser.add_argument("--backtest", action="store_true", help="Run purged walk-forward backtest.")
    parser.add_argument("--force-alert", action="store_true", help="Force Telegram alert delivery.")
    parser.add_argument("--no-state", action="store_true", help="Disable SQLite state persistence.")
    parser.add_argument("--db-path", type=str, default=None, help="Override SQLite DB path.")
    parser.add_argument(
        "--lookback",
        type=str,
        default=None,
        help="Override market data lookback period (e.g., 5y, 2y).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Do not send live Telegram messages.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    cfg_kwargs: Dict[str, Any] = {}
    if args.db_path:
        cfg_kwargs["db_path"] = args.db_path
    if args.lookback:
        cfg_kwargs["lookback_period"] = args.lookback
    config = EngineConfig(**cfg_kwargs)

    orchestrator = OilQuantOrchestrator(
        config=config,
        use_state=not args.no_state,
        dry_run_notifications=True if args.dry_run else None,
    )
    try:
        result = orchestrator.run(
            force_alert=args.force_alert,
            run_backtest=args.backtest,
        )
        print(json.dumps(result, indent=2))
        return 0
    finally:
        orchestrator.close()


if __name__ == "__main__":
    sys.exit(main())
