"""Telegram notification client and alert policy for the Oil Quant RAG Engine."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Union

import requests

logger = logging.getLogger("oil_quant.notifier")

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_LENGTH = 4096

# Telegram MarkdownV2 reserved characters: _ * [ ] ( ) ~ ` > # + - = | { } . !
_MD_V2_ESCAPE_RE = re.compile(r"([_*\[\]()~`>#+\-=|{}.!\\])")
_MD_V1_ESCAPE_RE = re.compile(r"([_*`\[])")


def escape_markdown(text: Any, version: int = 2) -> str:
    """Escape text for Telegram MarkdownV2 (default) or legacy Markdown."""
    s = "" if text is None else str(text)
    if version == 1:
        return _MD_V1_ESCAPE_RE.sub(r"\\\1", s)
    return _MD_V2_ESCAPE_RE.sub(r"\\\1", s)


class TelegramNotifier:
    """Sends formatted alerts to Telegram private DMs, Groups, or Supergroup Topics."""

    def __init__(
        self,
        bot_token: Optional[str],
        chat_id: Optional[Union[int, str]],
        message_thread_id: Optional[Union[int, str]] = None,
        dry_run: bool = False,
        parse_mode: str = "MarkdownV2",
        timeout: int = 15,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.bot_token = (bot_token or "").strip()
        self.chat_id = self._normalize_chat_id(chat_id)
        self.message_thread_id = self._normalize_thread_id(message_thread_id)
        self.dry_run = dry_run
        self.parse_mode = parse_mode
        self.timeout = timeout
        self._session = session or requests.Session()

    @staticmethod
    def _normalize_chat_id(chat_id: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        if chat_id is None:
            return None
        if isinstance(chat_id, int):
            return chat_id
        s = str(chat_id).strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return s

    @staticmethod
    def _normalize_thread_id(thread_id: Optional[Union[int, str]]) -> Optional[int]:
        if thread_id is None:
            return None
        if isinstance(thread_id, int):
            return thread_id
        s = str(thread_id).strip()
        if not s:
            return None
        return int(s)

    def build_payload(self, text: str, disable_web_page_preview: bool = True) -> Dict[str, Any]:
        """Construct the Telegram sendMessage JSON payload."""
        if self.chat_id is None:
            raise ValueError("chat_id must be provided to build Telegram payload")

        payload: Dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text[:TELEGRAM_MAX_MESSAGE_LENGTH],
            "disable_web_page_preview": disable_web_page_preview,
        }
        if self.parse_mode:
            payload["parse_mode"] = self.parse_mode
        if self.message_thread_id is not None:
            payload["message_thread_id"] = self.message_thread_id
        return payload

    def send_message(self, text: str, disable_web_page_preview: bool = True) -> Dict[str, Any]:
        """Send a message via Telegram Bot API, or log and return payload in dry-run mode."""
        if self.dry_run:
            payload = (
                self.build_payload(text, disable_web_page_preview=disable_web_page_preview)
                if self.chat_id is not None
                else {
                    "chat_id": None,
                    "text": text[:TELEGRAM_MAX_MESSAGE_LENGTH],
                    "parse_mode": self.parse_mode,
                    **({"message_thread_id": self.message_thread_id} if self.message_thread_id is not None else {}),
                }
            )
            logger.info("[DRY-RUN] Telegram sendMessage payload: %s", payload)
            return {"ok": True, "dry_run": True, "payload": payload}

        if not self.bot_token:
            raise ValueError("bot_token is required when dry_run=False")
        if self.chat_id is None:
            raise ValueError("chat_id is required when dry_run=False")

        payload = self.build_payload(text, disable_web_page_preview=disable_web_page_preview)
        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/sendMessage"
        resp = self._session.post(url, json=payload, timeout=self.timeout)
        if not resp.ok:
            body_text = getattr(resp, "text", "")
            logger.error("Telegram API error %s: %s", resp.status_code, body_text)
            if resp.status_code == 400 and "parse_mode" in payload and "can't parse entities" in body_text.lower():
                logger.warning("Retrying Telegram sendMessage without parse_mode due to entity parse error.")
                fallback_payload = dict(payload)
                fallback_payload.pop("parse_mode", None)
                resp = self._session.post(url, json=fallback_payload, timeout=self.timeout)
                if not resp.ok:
                    logger.error("Telegram plain-text fallback error %s: %s", resp.status_code, getattr(resp, "text", ""))
        resp.raise_for_status()
        return resp.json()


@dataclass
class AlertDecision:
    """Result of evaluating AlertPolicy against the current engine run."""

    should_alert: bool
    reasons: List[str] = field(default_factory=list)
    summary: str = ""


class AlertPolicy:
    """Determines whether an engine run warrants sending a Telegram notification.

    Triggers on:
    1. Forecast shift: P(Up) changes by >= forecast_shift_threshold or flips across 0.50.
    2. High-confidence oil catalyst: non-noise catalyst with confidence >= catalyst_confidence_threshold.
    3. Volatility spike edge-trigger: vol crosses above vol_spike_threshold (not already elevated).
    4. Weekly heartbeat: >= heartbeat_days elapsed since last delivered alert.
    """

    def __init__(
        self,
        forecast_shift_threshold: float = 0.10,
        catalyst_confidence_threshold: float = 0.75,
        vol_spike_threshold: float = 2.0,
        heartbeat_days: int = 7,
    ) -> None:
        self.forecast_shift_threshold = forecast_shift_threshold
        self.catalyst_confidence_threshold = catalyst_confidence_threshold
        self.vol_spike_threshold = vol_spike_threshold
        self.heartbeat_days = heartbeat_days

    @staticmethod
    def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _parse_iso_dt(value: Optional[Union[str, datetime]]) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _extract_p_up(run: Any) -> Optional[float]:
        if run is None:
            return None
        val = AlertPolicy._get_attr(run, "p_up")
        if val is not None:
            return float(val)
        forecasts = AlertPolicy._get_attr(run, "forecasts")
        if isinstance(forecasts, dict) and forecasts:
            # Prefer 5d horizon if available, else first horizon
            fc = forecasts.get("5") or forecasts.get(5) or next(iter(forecasts.values()))
            p_up = AlertPolicy._get_attr(fc, "p_up")
            if p_up is not None:
                return float(p_up)
        return None

    @staticmethod
    def _extract_vol_metric(run: Any) -> Optional[float]:
        if run is None:
            return None
        for key in ("vol_zscore", "vol_ratio_5_20"):
            val = AlertPolicy._get_attr(run, key)
            if val is not None:
                return float(val)
        meta = AlertPolicy._get_attr(run, "metadata")
        if isinstance(meta, dict):
            for key in ("vol_zscore", "vol_ratio_5_20"):
                if meta.get(key) is not None:
                    return float(meta[key])
        return None

    @staticmethod
    def _extract_timestamp(run: Any) -> Optional[datetime]:
        if run is None:
            return None
        for key in ("timestamp", "created_at"):
            val = AlertPolicy._get_attr(run, key)
            if val is not None:
                dt = AlertPolicy._parse_iso_dt(val)
                if dt is not None:
                    return dt
        return None

    def evaluate(
        self,
        current_run: Dict[str, Any],
        last_delivered_run: Optional[Dict[str, Any]] = None,
        catalysts: Sequence[Any] = (),
        force_alert: bool = False,
        now: Optional[datetime] = None,
    ) -> AlertDecision:
        """Evaluate all alert rules and return an AlertDecision."""
        reasons: List[str] = []
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)

        if force_alert:
            reasons.append("forced_alert")

        if last_delivered_run is None:
            reasons.append("initial_run")
        else:
            # 1. Forecast shift check (primary 5d horizon or p_up)
            curr_p_up = self._extract_p_up(current_run)
            prev_p_up = self._extract_p_up(last_delivered_run)
            if curr_p_up is not None and prev_p_up is not None:
                diff = abs(curr_p_up - prev_p_up)
                flipped = (curr_p_up >= 0.5) != (prev_p_up >= 0.5)
                if diff >= self.forecast_shift_threshold or (flipped and diff >= 0.05):
                    reasons.append(f"forecast_shift({prev_p_up:.2f}->{curr_p_up:.2f})")

            # 3. Vol spike edge-trigger (only when crossing from below to >= threshold)
            curr_vol = self._extract_vol_metric(current_run)
            prev_vol = self._extract_vol_metric(last_delivered_run)
            if curr_vol is not None:
                prev_val = prev_vol if prev_vol is not None else 0.0
                if curr_vol >= self.vol_spike_threshold and prev_val < self.vol_spike_threshold:
                    reasons.append(f"vol_spike_edge({curr_vol:.2f}>={self.vol_spike_threshold:.2f})")

            # 4. Weekly heartbeat
            last_ts = self._extract_timestamp(last_delivered_run)
            if last_ts is not None:
                elapsed_days = (now_dt - last_ts).total_seconds() / 86400.0
                if elapsed_days >= self.heartbeat_days:
                    reasons.append(f"weekly_heartbeat({elapsed_days:.1f}d)")

        # 2. High-confidence oil catalyst check
        for cat in catalysts:
            cat_type = str(self._get_attr(cat, "catalyst", "noise")).lower()
            conf = float(self._get_attr(cat, "confidence", 0.0) or 0.0)
            if cat_type != "noise" and conf >= self.catalyst_confidence_threshold:
                reasons.append(f"high_conf_catalyst({cat_type}:{conf:.2f})")
                break

        should_alert = len(reasons) > 0
        summary = ", ".join(reasons) if reasons else "no_trigger"
        return AlertDecision(should_alert=should_alert, reasons=reasons, summary=summary)


def format_alert_message(
    spot_price: float,
    forecasts: Sequence[Any],
    catalysts: Sequence[Any] = (),
    analogs: Sequence[Any] = (),
    reasons: Sequence[str] = (),
    as_of: Optional[str] = None,
) -> str:
    """Format an oil quant briefing into a Telegram MarkdownV2 message."""
    esc = escape_markdown
    lines: List[str] = [
        f"*WTI Crude \\(CL\\=F\\) Quant Briefing*",
        f"Spot: `{esc(f'${spot_price:.2f}')}`" + (f" \\| As of: `{esc(as_of)}`" if as_of else ""),
    ]
    if reasons:
        lines.append(f"Triggers: _{esc(', '.join(reasons))}_")

    if forecasts:
        lines.append("")
        lines.append("*Forecasts:*")
        for fc in forecasts:
            h = fc["horizon_days"] if isinstance(fc, dict) else fc.horizon_days
            p_up = fc["p_up"] if isinstance(fc, dict) else fc.p_up
            p10 = fc["p10_price"] if isinstance(fc, dict) else fc.p10_price
            p50 = fc["p50_price"] if isinstance(fc, dict) else fc.p50_price
            p90 = fc["p90_price"] if isinstance(fc, dict) else fc.p90_price
            lines.append(
                f"• *{esc(f'{h}d')}*: P\\(Up\\) `{esc(f'{p_up:.1%}')}` \\| "
                f"P10 `{esc(f'${p10:.2f}')}` / P50 `{esc(f'${p50:.2f}')}` / P90 `{esc(f'${p90:.2f}')}`"
            )

    non_noise = [
        c for c in catalysts
        if str(c["catalyst"] if isinstance(c, dict) else c.catalyst).lower() != "noise"
    ]
    if non_noise:
        lines.append("")
        lines.append("*Top Oil Catalysts:*")
        for c in non_noise[:3]:
            cat = c["catalyst"] if isinstance(c, dict) else c.catalyst
            impact = c["oil_impact"] if isinstance(c, dict) else c.oil_impact
            conf = c["confidence"] if isinstance(c, dict) else c.confidence
            text = c["text"] if isinstance(c, dict) else c.text
            snippet = text[:110] + ("..." if len(text) > 110 else "")
            lines.append(
                f"• \\[{esc(cat)} \\| {esc(impact)} \\| {esc(f'{conf:.0%}')}\\] {esc(snippet)}"
            )

    if analogs:
        lines.append("")
        lines.append("*Historical Regime Analogs:*")
        for a in analogs[:3]:
            if isinstance(a, dict):
                dt = a.get("date", a.get("market_date", ""))
                sim = a.get("similarity", a.get("score", 0.0))
                fwd_map = a.get("forward_returns") or {}
                fwd = fwd_map.get(5, fwd_map.get("5", a.get("fwd_5d_ret", a.get("forward_return", None))))
                fwd_str = f" \\| 5d fwd `{esc(f'{float(fwd):+.2%}')}`" if fwd is not None else ""
                lines.append(f"• `{esc(dt)}` \\(sim `{esc(f'{float(sim):.2f}')}`\\){fwd_str}")
            elif hasattr(a, "date") and hasattr(a, "similarity"):
                fwd_map = getattr(a, "forward_returns", {}) or {}
                fwd = fwd_map.get(5)
                fwd_str = f" \\| 5d fwd `{esc(f'{float(fwd):+.2%}')}`" if fwd is not None else ""
                lines.append(f"• `{esc(a.date)}` \\(sim `{esc(f'{float(a.similarity):.2f}')}`\\){fwd_str}")
            else:
                lines.append(f"• {esc(str(a))}")

    return "\n".join(lines)
