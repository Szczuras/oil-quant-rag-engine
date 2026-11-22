"""Telegram notification client and alert policy for the Oil Quant RAG Engine."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import requests

logger = logging.getLogger("oil_quant.notifier")

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_LENGTH = 4096
TELEGRAM_MAX_CAPTION_LENGTH = 1024

# Telegram MarkdownV2 reserved characters: _ * [ ] ( ) ~ ` > # + - = | { } . !
_MD_V2_ESCAPE_RE = re.compile(r"([_*\[\]()~`>#+\-=|{}.!\\])")
_MD_V1_ESCAPE_RE = re.compile(r"([_*`\[])")
_TELEGRAM_TOKEN_REDACT_RE = re.compile(r"/bot[^/\s]+", re.IGNORECASE)


def _redact_telegram_secrets(text: str) -> str:
    return _TELEGRAM_TOKEN_REDACT_RE.sub("/bot<REDACTED>", str(text))


def escape_markdown(text: Any, version: int = 2) -> str:
    """Escape text for Telegram MarkdownV2 (default) or legacy Markdown."""
    s = "" if text is None else str(text)
    if version == 1:
        return _MD_V1_ESCAPE_RE.sub(r"\\\1", s)
    return _MD_V2_ESCAPE_RE.sub(r"\\\1", s)


class TelegramNotifier:
    """Sends formatted alerts and forecast charts to Telegram DMs, Groups, or Supergroup Topics."""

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

    def build_payload(
        self,
        text: str,
        disable_web_page_preview: bool = True,
        disable_notification: bool = False,
    ) -> Dict[str, Any]:
        """Construct the Telegram sendMessage JSON payload."""
        if self.chat_id is None:
            raise ValueError("chat_id must be provided to build Telegram payload")

        payload: Dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text[:TELEGRAM_MAX_MESSAGE_LENGTH],
            "disable_web_page_preview": disable_web_page_preview,
            "disable_notification": bool(disable_notification),
        }
        if self.parse_mode:
            payload["parse_mode"] = self.parse_mode
        if self.message_thread_id is not None:
            payload["message_thread_id"] = self.message_thread_id
        return payload

    def send_message(
        self,
        text: str,
        disable_web_page_preview: bool = True,
        disable_notification: bool = False,
    ) -> Dict[str, Any]:
        """Send a message via Telegram Bot API, or log and return payload in dry-run mode."""
        if self.dry_run:
            payload = (
                self.build_payload(
                    text,
                    disable_web_page_preview=disable_web_page_preview,
                    disable_notification=disable_notification,
                )
                if self.chat_id is not None
                else {
                    "chat_id": None,
                    "text": text[:TELEGRAM_MAX_MESSAGE_LENGTH],
                    "parse_mode": self.parse_mode,
                    "disable_notification": bool(disable_notification),
                    **({"message_thread_id": self.message_thread_id} if self.message_thread_id is not None else {}),
                }
            )
            logger.info("[DRY-RUN] Telegram sendMessage payload: %s", payload)
            return {"ok": True, "dry_run": True, "payload": payload}

        if not self.bot_token:
            raise ValueError("bot_token is required when dry_run=False")
        if self.chat_id is None:
            raise ValueError("chat_id is required when dry_run=False")

        payload = self.build_payload(
            text,
            disable_web_page_preview=disable_web_page_preview,
            disable_notification=disable_notification,
        )
        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/sendMessage"
        try:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            if not resp.ok:
                body_text = _redact_telegram_secrets(getattr(resp, "text", ""))
                logger.error("Telegram API error %s: %s", resp.status_code, body_text[:300])
                if resp.status_code == 400 and "parse_mode" in payload and "can't parse entities" in body_text.lower():
                    logger.warning("Retrying Telegram sendMessage without parse_mode due to entity parse error.")
                    fallback_payload = dict(payload)
                    fallback_payload.pop("parse_mode", None)
                    resp = self._session.post(url, json=fallback_payload, timeout=self.timeout)
                    if not resp.ok:
                        logger.error(
                            "Telegram plain-text fallback error %s: %s",
                            resp.status_code,
                            _redact_telegram_secrets(getattr(resp, "text", ""))[:300],
                        )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise RuntimeError(
                f"Telegram sendMessage failed (status={status}, error={type(exc).__name__})"
            ) from None

    def send_photo(
        self,
        photo_path: Union[str, Path],
        caption: Optional[str] = None,
        disable_notification: bool = False,
    ) -> Dict[str, Any]:
        """Send a chart/photo via Telegram sendPhoto API, or return payload in dry-run mode."""
        photo_file = Path(photo_path)
        data: Dict[str, Any] = {
            "chat_id": self.chat_id,
            "disable_notification": bool(disable_notification),
        }
        if caption:
            data["caption"] = caption[:TELEGRAM_MAX_CAPTION_LENGTH]
            if self.parse_mode:
                data["parse_mode"] = self.parse_mode
        if self.message_thread_id is not None:
            data["message_thread_id"] = self.message_thread_id

        if self.dry_run:
            dry_payload = {**data, "photo": str(photo_file)}
            logger.info("[DRY-RUN] Telegram sendPhoto payload: %s", dry_payload)
            return {"ok": True, "dry_run": True, "payload": dry_payload}

        if not self.bot_token:
            raise ValueError("bot_token is required when dry_run=False")
        if self.chat_id is None:
            raise ValueError("chat_id is required when dry_run=False")
        if not photo_file.exists():
            raise FileNotFoundError(f"Photo file does not exist: {photo_file}")

        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/sendPhoto"
        try:
            with photo_file.open("rb") as fh:
                resp = self._session.post(
                    url,
                    data=data,
                    files={"photo": (photo_file.name, fh, "image/png")},
                    timeout=self.timeout,
                )

            if not resp.ok:
                body_text = _redact_telegram_secrets(getattr(resp, "text", ""))
                logger.error("Telegram sendPhoto error %s: %s", resp.status_code, body_text[:300])
                if resp.status_code == 400 and "parse_mode" in data and "can't parse entities" in body_text.lower():
                    logger.warning("Retrying Telegram sendPhoto without parse_mode due to entity parse error.")
                    fallback_data = dict(data)
                    fallback_data.pop("parse_mode", None)
                    with photo_file.open("rb") as fh:
                        resp = self._session.post(
                            url,
                            data=fallback_data,
                            files={"photo": (photo_file.name, fh, "image/png")},
                            timeout=self.timeout,
                        )

            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise RuntimeError(
                f"Telegram sendPhoto failed (status={status}, error={type(exc).__name__})"
            ) from None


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


_CATALYST_LABELS: Dict[str, str] = {
    "supply_cut": "Ograniczenie podaży",
    "supply_glut": "Nadpodaż",
    "geopolitical": "Geopolityka",
    "demand_macro": "Globalny popyt",
    "eia_inventory": "Zapasy ropy w USA",
    "usd_rates": "Dolar i stopy proc.",
    "noise": "Wiadomości rynkowe",
}

_IMPACT_LABELS: Dict[str, str] = {
    "bullish": "📈 Presja wzrostowa",
    "bearish": "📉 Presja spadkowa",
    "neutral": "➖ Wpływ neutralny",
}


def _human_horizon(days: int) -> str:
    if days == 5:
        return "Za 5 dni"
    if days in (10, 14):
        return "Za 2 tygodnie"
    return f"Za {days} dni"


def _human_reason(reason: str) -> str:
    if reason == "initial_run":
        return "Pierwszy raport"
    if reason == "forced_alert":
        return "Ręczne odświeżenie"
    if reason.startswith("forecast_shift"):
        return "Zmiana prognozy"
    if reason.startswith("high_conf_catalyst"):
        return "Ważne newsy o ropie"
    if reason.startswith("vol_spike_edge"):
        return "Nietypowe wahania cen"
    if reason.startswith("weekly_heartbeat"):
        return "Cotygodniowe podsumowanie"
    return reason


def _extract_clean_headline(text: str) -> str:
    """Return the article title (before ' — ') cleanly without mid-sentence truncation."""
    return text.split(" — ", 1)[0].strip()


def _clean_reason_text(reason: str) -> str:
    """Strip internal diagnostic prefixes from user-facing explanation text."""
    return re.sub(r"^\[[^\]]+\]\s*", "", reason).strip()


def _conviction_badge(p_up: float) -> str:
    """Return a Polish conviction badge based on directional probability distance from 50%."""
    strength = max(p_up, 1.0 - p_up)
    if strength >= 0.65:
        return "Wysoka"
    if strength >= 0.56:
        return "Umiarkowana"
    return "Niska"


def _overall_outlook_label(p_up: float) -> str:
    """Return a Polish directional outlook string with emoji and probability."""
    if p_up >= 0.53:
        return f"🟢 Wzrostowy ({p_up:.0%} szans na wzrost)"
    if p_up <= 0.47:
        return f"🔴 Spadkowy ({(1.0 - p_up):.0%} szans na spadek)"
    return f"🟡 Neutralny ({p_up:.0%} szans na wzrost)"


def format_alert_message(
    spot_price: float,
    forecasts: Sequence[Any],
    catalysts: Sequence[Any] = (),
    analogs: Sequence[Any] = (),
    reasons: Sequence[str] = (),
    as_of: Optional[str] = None,
    market_snapshot: Optional[Dict[str, Any]] = None,
) -> str:
    """Format an institutional-style Polish oil briefing into Telegram MarkdownV2."""
    esc = escape_markdown

    date_part = f" \\({esc(as_of)}\\)" if as_of else ""
    lines: List[str] = [
        f"🛢️ *Raport Rynku Ropy \\(WTI\\)*{date_part}",
        "",
    ]

    # Executive Snapshot: WTI price + 1d/5d changes + Brent price
    if isinstance(market_snapshot, dict) and market_snapshot:
        ret_1d = float(market_snapshot.get("ret_1d_pct", 0.0) or 0.0)
        ret_5d = float(market_snapshot.get("ret_5d_pct", 0.0) or 0.0)
        chg_str = f"1d: {ret_1d:+.1f}%, 5d: {ret_5d:+.1f}%"
        lines.append(
            f"💵 Cena WTI: *{esc(f'${spot_price:.2f}')}* / bbl \\({esc(chg_str)}\\)"
        )
        brent_px = market_snapshot.get("brent_price")
        if brent_px is not None and float(brent_px) > 0:
            brent_val = float(brent_px)
            spread_val = float(market_snapshot.get("wti_brent_spread", spot_price - brent_val) or 0.0)
            lines.append(
                f"🌍 Cena Brent: *{esc(f'${brent_val:.2f}')}* / bbl "
                f"\\(spread WTI\\-Brent: {esc(f'${spread_val:+.2f}')}\\)"
            )
    else:
        lines.append(f"💵 Cena WTI: *{esc(f'${spot_price:.2f}')}* / baryłkę")

    if forecasts:
        first_fc = forecasts[0]
        primary_p_up = float(first_fc["p_up"] if isinstance(first_fc, dict) else first_fc.p_up)
        outlook_str = _overall_outlook_label(primary_p_up)
        conviction_str = _conviction_badge(primary_p_up)
        lines.append(
            f"🧭 Kierunek: *{esc(outlook_str)}* \\| Pewność: *{esc(conviction_str)}*"
        )
    else:
        lines.append(f"🧭 Kierunek: *{esc('🟡 Neutralny')}* \\| Pewność: *{esc('Niska')}*")

    # Price Forecast section
    if forecasts:
        lines.append("")
        lines.append("📊 *Prognoza Cenowa*")
        for fc in forecasts:
            h = int(fc["horizon_days"] if isinstance(fc, dict) else fc.horizon_days)
            p_up = float(fc["p_up"] if isinstance(fc, dict) else fc.p_up)
            p10 = float(fc["p10_price"] if isinstance(fc, dict) else fc.p10_price)
            p50 = float(fc["p50_price"] if isinstance(fc, dict) else fc.p50_price)
            p90 = float(fc["p90_price"] if isinstance(fc, dict) else fc.p90_price)
            if p_up >= 0.5:
                chance_str = f"{p_up:.0%} szans na wzrost"
            else:
                chance_str = f"{(1.0 - p_up):.0%} szans na spadek"

            pct_move = ((p50 - spot_price) / spot_price * 100.0) if spot_price > 0 else 0.0
            move_str = f"{pct_move:+.1f}%"

            lines.append(f"• *{_human_horizon(h)}* — {esc(chance_str)}")
            lines.append(
                f"  Oczekiwana cena: *{esc(f'${p50:.2f}')}* \\({esc(move_str)}\\)"
            )
            lines.append(f"  Prawdopodobny przedział: {esc(f'${p10:.2f} – ${p90:.2f}')}")

    # Key Catalysts & News section (deduplicated so identical explanations/topics never repeat)
    non_noise = [
        c for c in catalysts
        if str(c["catalyst"] if isinstance(c, dict) else c.catalyst).lower() != "noise"
    ]
    if non_noise:
        lines.append("")
        lines.append("📰 *Główne Czynniki i Newsy*")
        seen_titles: set[str] = set()
        seen_explanations: set[str] = set()
        rendered_count = 0

        for c in non_noise:
            if rendered_count >= 3:
                break
            raw_cat = str(c["catalyst"] if isinstance(c, dict) else c.catalyst).lower()
            raw_impact = str(c["oil_impact"] if isinstance(c, dict) else c.oil_impact).lower()
            source = str(c.get("source", "") if isinstance(c, dict) else getattr(c, "source", ""))
            text = str(c["text"] if isinstance(c, dict) else c.text)
            raw_reason = str(c.get("reason", "") if isinstance(c, dict) else getattr(c, "reason", ""))
            is_fallback = raw_reason.strip().startswith("[keyword-fallback]")
            clean_reason = _clean_reason_text(raw_reason)

            cat_label = _CATALYST_LABELS.get(raw_cat, raw_cat.replace("_", " ").title())
            impact_label = _IMPACT_LABELS.get(raw_impact, raw_impact.title())
            src_part = f" · {esc(source)}" if source else ""

            if " — " in clean_reason:
                pl_title, pl_explanation = clean_reason.split(" — ", 1)
                title_to_show = pl_title.strip()
                explanation_to_show = pl_explanation.strip()
            else:
                title_to_show = _extract_clean_headline(text)
                explanation_to_show = clean_reason

            norm_title = title_to_show.lower().strip()
            norm_expl = f"{raw_cat}:{raw_impact}:{explanation_to_show.lower().strip()}"
            if norm_title in seen_titles or norm_expl in seen_explanations:
                continue
            seen_titles.add(norm_title)
            seen_explanations.add(norm_expl)
            rendered_count += 1

            lines.append(f"• {esc(impact_label)} \\(*{esc(cat_label)}*{src_part}\\)")
            if title_to_show:
                lines.append(f"  *{esc(title_to_show)}*")
            if explanation_to_show:
                lines.append(f"  _{esc(explanation_to_show)}_")

    # Market Calendar section
    lines.append("")
    lines.append("📅 *Kalendarz Rynkowy*")
    lines.append(f"• {esc('Raport zapasów EIA (USA): środa 16:30 czasu polskiego')}")

    if reasons:
        human_reasons = [_human_reason(r) for r in reasons]
        lines.append("")
        lines.append(f"_Wysłano, ponieważ: {esc(', '.join(human_reasons))}_")

    return "\n".join(lines)
