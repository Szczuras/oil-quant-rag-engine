"""Orchestrator and CLI entrypoint for the Oil Quant RAG Engine."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from backtester import WalkForwardBacktester
from chart_generator import generate_forecast_chart
from config import EngineConfig, HeadlineCatalyst
from forecaster import OilForecast, OilQuantForecaster
from market_data import OilMarketDataProcessor
from news_ingestor import OilNewsIngestor
from news_scorer import OilNewsCatalystScorer
from notifier import (
    AlertDecision,
    AlertPolicy,
    TelegramNotifier,
    escape_markdown,
    format_alert_message,
)
from regime_memory import RegimeContext, RegimeRetriever
from state_store import EngineStateStore

logger = logging.getLogger("oil_quant.main")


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
        if pre_wake_url and "/api/" in pre_wake_url and not self.notifier.dry_run:
            import threading as _threading
            import requests as _requests

            _health_target = pre_wake_url.split("/api/")[0].rstrip("/") + "/api/health"

            def _bg_wake() -> None:
                try:
                    _requests.get(_health_target, timeout=60)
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

        # Retrieve historical regime analogs
        regime_context: RegimeContext = self.regime_retriever.retrieve(
            market_df,
            catalysts=all_catalysts,
            horizons=self.config.horizons,
        )

        # Optional purged walk-forward backtest
        backtest_summary: Optional[Dict[str, Any]] = None
        if run_backtest:
            bt_res = self.backtester.run(market_df)
            backtest_summary = bt_res.to_dict()

        # Generate dark-mode WTI forecast chart
        ordered_forecasts = [forecasts[h] for h in sorted(forecasts.keys())]
        chart_out_dir = Path(self.config.db_path).parent if self.config.db_path else Path("data")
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
                    logger.warning("Telegram send_photo failed (%s); text report was still sent.", exc)

        # Optional RopaBrief webhook delivery (non-blocking)
        webhook_url = os.environ.get("ROPABRIEF_WEBHOOK_URL", "").strip()
        webhook_token = os.environ.get("ROPABRIEF_WEBHOOK_TOKEN", "").strip()
        if webhook_url and not self.notifier.dry_run:
            try:
                import re as _re
                import time as _time
                import requests as _requests

                def _clean_text(val: Any) -> str:
                    return _re.sub(r"^\[[^\]]+\]\s*", "", str(val or "")).strip()

                non_noise_catalysts = [
                    c
                    for c in scored_catalysts
                    if str(
                        getattr(c, "catalyst", None)
                        or (c.get("catalyst") if isinstance(c, dict) else "")
                    ).lower()
                    != "noise"
                ]
                ordered_catalysts = sorted(
                    non_noise_catalysts,
                    key=lambda c: float(
                        getattr(c, "confidence", None)
                        or (c.get("confidence", 0.0) if isinstance(c, dict) else 0.0)
                        or 0.0
                    ),
                    reverse=True,
                )

                catalyst_dicts: List[Dict[str, Any]] = []
                seen_catalyst_keys: set[str] = set()
                for c in ordered_catalysts:
                    cat_name = str(
                        getattr(c, "catalyst", None)
                        or (c.get("catalyst") if isinstance(c, dict) else "")
                    )
                    oil_impact = str(
                        getattr(c, "oil_impact", None)
                        or (c.get("oil_impact") if isinstance(c, dict) else "neutral")
                    )
                    source = str(
                        getattr(c, "source", None)
                        or (c.get("source") if isinstance(c, dict) else "")
                    )
                    text = _clean_text(
                        getattr(c, "text", None)
                        or (c.get("text") if isinstance(c, dict) else "")
                    )
                    reason = _clean_text(
                        getattr(c, "reason", None)
                        or (c.get("reason") if isinstance(c, dict) else "")
                    )
                    dedup_key = (reason or text).lower()
                    if not dedup_key or dedup_key in seen_catalyst_keys:
                        continue
                    seen_catalyst_keys.add(dedup_key)
                    catalyst_dicts.append(
                        {
                            "catalyst": cat_name,
                            "oil_impact": oil_impact,
                            "source": source,
                            "text": text,
                            "reason": reason,
                        }
                    )
                    if len(catalyst_dicts) >= 5:
                        break

                commentary_lines = [
                    f"• {c['reason']}" for c in catalyst_dicts if c.get("reason")
                ]
                webhook_payload = {
                    "market_date": market_date,
                    "spot_price": spot_price,
                    "market_snapshot": market_snapshot,
                    "forecasts": {str(h): fc.to_dict() for h, fc in forecasts.items()},
                    "scored_catalysts": catalyst_dicts,
                    "aiCommentary": "\n".join(commentary_lines),
                }
                headers = {"Authorization": f"Bearer {webhook_token}"} if webhook_token else {}

                # Wake up Render free-tier container via /api/health before streaming multipart POST
                health_url = (
                    webhook_url.split("/api/")[0].rstrip("/") + "/api/health"
                    if "/api/" in webhook_url
                    else ""
                )
                if health_url:
                    for _wake_attempt in range(12):
                        try:
                            wake_resp = _requests.get(health_url, timeout=15)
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
                                )
                        else:
                            resp = _requests.post(
                                webhook_url,
                                headers={**headers, "Content-Type": "application/json"},
                                json=webhook_payload,
                                timeout=65,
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
                            req_exc,
                            attempt + 1,
                        )
                        _time.sleep(10)

                assert resp is not None
                webhook_delivery_result = {"status_code": resp.status_code, "ok": resp.ok}
                if not resp.ok:
                    logger.warning("RopaBrief webhook returned %s: %s", resp.status_code, resp.text[:300])
            except Exception as exc:
                logger.warning("RopaBrief webhook delivery failed (%s); continuing.", exc)
                webhook_delivery_result = {"ok": False, "error": str(exc)}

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
