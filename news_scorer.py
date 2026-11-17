"""Oil-market news catalyst classification via Gemini REST API with deterministic keyword fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Sequence

import requests

logger = logging.getLogger("oil_quant.news_scorer")

from config import (
    EngineConfig,
    HeadlineCatalyst,
    VALID_CATALYSTS,
    VALID_IMPACTS,
    compute_headline_hash,
)
from news_ingestor import RawHeadline


_GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_SYSTEM_PROMPT = (
    "You are an energy market analyst explaining oil news in plain Polish for non-technical readers. "
    "Classify the given headline for its impact on WTI crude oil (CL=F) over the next 5-10 trading days. "
    "Return ONLY valid JSON with keys: catalyst, oil_impact, confidence, horizon, reason. "
    "Allowed catalyst values: supply_cut, supply_glut, geopolitical, demand_macro, eia_inventory, usd_rates, noise. "
    "Allowed oil_impact values: bullish, bearish, neutral. "
    "confidence must be a float between 0.0 and 1.0. "
    "horizon must be an integer (5 or 10). "
    "reason MUST be written in Polish and strictly formatted as: "
    "\"<Krótki polski tytuł newsa> — <1 pełne zdanie po polsku wyjaśniające dlaczego to pcha ceny ropy w górę lub w dół>\". "
    "Never leave sentences unfinished or in English."
)

# Deterministic keyword rules: (catalyst, impact, confidence, horizon, keywords, reason)
_KEYWORD_RULES: list[tuple[str, str, float, int, tuple[str, ...], str]] = [
    (
        "eia_inventory",
        "bullish",
        0.74,
        5,
        (
            "crude draw",
            "inventory draw",
            "inventories fell",
            "stockpiles fell",
            "stockpile draw",
            "larger-than-expected draw",
            "cushing draw",
        ),
        "Spadek zapasów ropy w USA — Mniejsze zapasy surowca oznaczają wyższy popyt lub niższą podaż w krótkim terminie, co pcha ceny ropy w górę.",
    ),
    (
        "eia_inventory",
        "bearish",
        0.74,
        5,
        (
            "crude build",
            "inventory build",
            "inventories rose",
            "stockpiles rose",
            "stockpile build",
            "larger-than-expected build",
            "cushing build",
        ),
        "Wzrost zapasów ropy w USA — Rosnące stany magazynowe oznaczają większą dostępność surowca na rynku i wywierają presję na spadek cen ropy.",
    ),
    (
        "supply_cut",
        "bullish",
        0.78,
        10,
        (
            "opec cut",
            "opec+ cut",
            "production cut",
            "output cut",
            "supply cut",
            "extend cuts",
            "voluntary cut",
            "curb output",
        ),
        "Ograniczenie wydobycia ropy przez producentów — Cięcia produkcji zmniejszają globalną podaż surowca, co wspiera wzrost cen ropy.",
    ),
    (
        "supply_glut",
        "bearish",
        0.76,
        10,
        (
            "oversupply",
            "supply glut",
            "output hike",
            "production hike",
            "raise output",
            "boost production",
            "record production",
            "surplus",
            "unwind cuts",
        ),
        "Wzrost produkcji i ryzyko nadpodaży ropy — Zwiększenie wydobycia prowadzi do nadwyżki surowca na rynku, co pcha ceny ropy w dół.",
    ),
    (
        "geopolitical",
        "bullish",
        0.75,
        5,
        (
            "strait of hormuz",
            "red sea",
            "sanctions",
            "pipeline attack",
            "drone attack",
            "refinery strike",
            "middle east escalation",
            "supply disruption",
            "tanker attack",
            "blockade",
        ),
        "Napięcia geopolityczne i ryzyko dla dostaw — Zaostrzenie sytuacji w kluczowych regionach wydobycia zwiększa ryzyko zakłóceń w transporcie i podbija ceny ropy.",
    ),
    (
        "geopolitical",
        "bearish",
        0.66,
        5,
        (
            "ceasefire",
            "peace talks",
            "lift sanctions",
            "sanctions relief",
            "de-escalation",
        ),
        "Złagodzenie napięć geopolitycznych — Deeskalacja konfliktów zmniejsza obawy o ciągłość dostaw i obniża premię za ryzyko w cenach ropy.",
    ),
    (
        "usd_rates",
        "bearish",
        0.65,
        5,
        (
            "dollar surges",
            "stronger dollar",
            "hawkish fed",
            "rate hike",
            "hotter inflation",
            "treasury yields jump",
        ),
        "Umocnienie dolara i wyższe stopy procentowe — Silniejszy dolar powoduje, że ropa wyceniana w USD staje się droższa dla kupujących z innych stref walutowych, co obniża ceny ropy.",
    ),
    (
        "usd_rates",
        "bullish",
        0.64,
        5,
        (
            "rate cut",
            "dovish fed",
            "dollar falls",
            "weaker dollar",
            "yields fall",
        ),
        "Osłabienie dolara i perspektywa niższych stóp — Tańszy dolar oraz łagodniejsza polityka pieniężna ułatwiają finansowanie zakupów surowców i wspierają wzrost cen ropy.",
    ),
    (
        "demand_macro",
        "bullish",
        0.68,
        10,
        (
            "china stimulus",
            "demand growth",
            "refinery run",
            "stronger demand",
            "pmi beats",
            "travel demand",
            "jet fuel demand",
        ),
        "Ożywienie globalnego popytu na paliwa — Lepsze dane gospodarcze i większy przerób w rafineriach oznaczają wyższe zużycie energii, co pcha ceny ropy w górę.",
    ),
    (
        "demand_macro",
        "bearish",
        0.70,
        10,
        (
            "recession",
            "demand slowdown",
            "weak demand",
            "china slowdown",
            "pmi contraction",
            "economic contraction",
        ),
        "Obawy o spowolnienie gospodarcze i popyt — Sygnały hamowania gospodarki zapowiadają mniejsze zapotrzebowanie na paliwa w kolejnych tygodniach, co obniża ceny ropy.",
    ),
]


class OilNewsCatalystScorer:
    """Scores oil-market headlines using Gemini REST API with cache and keyword fallback."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        cache_lookup: Callable[[str], HeadlineCatalyst | None] | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.cache_lookup = cache_lookup
        self.session = session or requests.Session()

    def score_headline(
        self,
        source: str,
        text: str,
        published_ts: str,
        headline_hash: str | None = None,
    ) -> HeadlineCatalyst:
        """Score a single headline, checking cache first, then Gemini API or keyword fallback."""
        h_hash = headline_hash or compute_headline_hash(text)

        if self.cache_lookup is not None:
            cached = self.cache_lookup(h_hash)
            if cached is not None:
                return cached

        api_key = self.config.gemini_api_key or os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                return self._score_with_gemini(
                    source=source,
                    text=text,
                    published_ts=published_ts,
                    headline_hash=h_hash,
                    api_key=api_key,
                )
            except Exception as exc:
                logger.warning("Gemini scoring failed (%s); falling back to keyword rules.", exc)
        else:
            logger.info("GEMINI_API_KEY not set; using keyword fallback for headline scoring.")

        return self._score_with_keywords(
            source=source,
            text=text,
            published_ts=published_ts,
            headline_hash=h_hash,
        )

    def score_batch(
        self, headlines: Sequence[RawHeadline | dict[str, Any]], max_gemini_calls: int = 8
    ) -> list[HeadlineCatalyst]:
        """Score a sequence of RawHeadline objects or headline dicts, capping uncached Gemini calls to avoid 429s."""
        scored: list[HeadlineCatalyst] = []
        gemini_calls = 0
        api_key = self.config.gemini_api_key or os.environ.get("GEMINI_API_KEY")

        for item in headlines:
            if isinstance(item, RawHeadline):
                source, text, pub_ts, h_hash = (
                    item.source,
                    item.text,
                    item.published_ts,
                    item.headline_hash,
                )
            else:
                source = str(item.get("source", "unknown"))
                text = str(item["text"])
                pub_ts = str(item.get("published_ts", ""))
                h_hash = item.get("headline_hash") or compute_headline_hash(text)

            if self.cache_lookup is not None:
                cached = self.cache_lookup(h_hash)
                if cached is not None:
                    scored.append(cached)
                    continue

            if api_key and gemini_calls < max_gemini_calls:
                gemini_calls += 1
                scored.append(
                    self.score_headline(
                        source=source,
                        text=text,
                        published_ts=pub_ts,
                        headline_hash=h_hash,
                    )
                )
            else:
                scored.append(
                    self._score_with_keywords(
                        source=source,
                        text=text,
                        published_ts=pub_ts,
                        headline_hash=h_hash,
                    )
                )
        return scored

    def _score_with_gemini(
        self,
        source: str,
        text: str,
        published_ts: str,
        headline_hash: str,
        api_key: str,
    ) -> HeadlineCatalyst:
        url = _GEMINI_ENDPOINT.format(model=self.config.gemini_model)
        payload = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Source: {source}\n"
                                f"Published: {published_ts}\n"
                                f"Headline: {text}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "catalyst": {
                            "type": "STRING",
                            "enum": list(VALID_CATALYSTS),
                        },
                        "oil_impact": {
                            "type": "STRING",
                            "enum": list(VALID_IMPACTS),
                        },
                        "confidence": {"type": "NUMBER"},
                        "horizon": {"type": "INTEGER"},
                        "reason": {"type": "STRING"},
                    },
                    "required": [
                        "catalyst",
                        "oil_impact",
                        "confidence",
                        "horizon",
                        "reason",
                    ],
                },
            },
        }
        resp = self.session.post(
            url,
            params={"key": api_key},
            json=payload,
            timeout=self.config.gemini_timeout_sec,
        )
        resp.raise_for_status()
        body = resp.json()
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = self._parse_json_payload(raw_text)

        catalyst = str(parsed.get("catalyst", "noise")).strip().lower()
        if catalyst not in VALID_CATALYSTS:
            catalyst = "noise"

        oil_impact = str(parsed.get("oil_impact", "neutral")).strip().lower()
        if oil_impact not in VALID_IMPACTS:
            oil_impact = "neutral"

        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        default_horizon = self.config.horizons[0] if self.config.horizons else 5
        try:
            horizon = int(parsed.get("horizon", default_horizon))
        except (TypeError, ValueError):
            horizon = default_horizon
        if horizon <= 0:
            horizon = default_horizon

        reason = (
            str(parsed.get("reason", "")).strip()
            or "Wiadomość z rynku ropy — Analiza nie wykazała jednoznacznego wpływu na krótkoterminowy kierunek cen."
        )

        return HeadlineCatalyst(
            source=source,
            text=text,
            published_ts=published_ts,
            headline_hash=headline_hash,
            catalyst=catalyst,
            oil_impact=oil_impact,
            confidence=confidence,
            horizon=horizon,
            reason=reason,
        )

    def _score_with_keywords(
        self,
        source: str,
        text: str,
        published_ts: str,
        headline_hash: str,
    ) -> HeadlineCatalyst:
        lower = text.lower()
        for catalyst, impact, conf, horizon, keywords, reason in _KEYWORD_RULES:
            if any(self._matches_keyword(lower, kw) for kw in keywords):
                return HeadlineCatalyst(
                    source=source,
                    text=text,
                    published_ts=published_ts,
                    headline_hash=headline_hash,
                    catalyst=catalyst,
                    oil_impact=impact,
                    confidence=conf,
                    horizon=horizon,
                    reason=f"[keyword-fallback] {reason}",
                )

        # Secondary broad oil-topic check before defaulting to noise
        if any(tok in lower for tok in ("eia", "api inventory", "crude stocks")):
            return HeadlineCatalyst(
                source=source,
                text=text,
                published_ts=published_ts,
                headline_hash=headline_hash,
                catalyst="eia_inventory",
                oil_impact="neutral",
                confidence=0.45,
                horizon=5,
                reason="[keyword-fallback] Dane o zapasach ropy w USA — Wzmianka o stanach magazynowych ropy bez jednoznacznego impulsu dla kierunku cen.",
            )
        if any(tok in lower for tok in ("opec", "brent", "wti", "crude oil")):
            return HeadlineCatalyst(
                source=source,
                text=text,
                published_ts=published_ts,
                headline_hash=headline_hash,
                catalyst="demand_macro",
                oil_impact="neutral",
                confidence=0.35,
                horizon=5,
                reason="[keyword-fallback] Sytuacja na rynku ropy — Ogólna informacja z sektora energetycznego bez wyraźnego wpływu na ceny ropy.",
            )

        return HeadlineCatalyst(
            source=source,
            text=text,
            published_ts=published_ts,
            headline_hash=headline_hash,
            catalyst="noise",
            oil_impact="neutral",
            confidence=0.25,
            horizon=self.config.horizons[0] if self.config.horizons else 5,
            reason="[keyword-fallback] Wiadomość rynkowa bez wpływu na ropę — Brak czynników zmieniających krótkoterminowy bilans popytu i podaży ropy.",
        )

    @staticmethod
    def _matches_keyword(lower_text: str, keyword: str) -> bool:
        if " " in keyword:
            return keyword in lower_text
        return re.search(rf"\b{re.escape(keyword)}\b", lower_text) is not None

    @staticmethod
    def _parse_json_payload(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
        return json.loads(cleaned)
