"""Offline & live LLM evaluation harness for OilNewsCatalystScorer.

Benchmarks deterministic keyword fallback rules against Gemini structured
classification across a stratified golden headline dataset (core, hard
negation/jargon traps, and live prompt-injection adversarial cases).

Usage:
    # Offline deterministic baseline (zero API cost, CI-safe)
    python evals/catalyst_eval.py --mode keyword

    # Live comparison: keyword baseline vs Gemini current prompt (requires GEMINI_API_KEY)
    python evals/catalyst_eval.py --mode all

    # A/B test current _SYSTEM_PROMPT (v1) vs few-shot oil prompt (v2)
    python evals/catalyst_eval.py --mode all --compare-prompts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import news_scorer  # noqa: E402
from config import (  # noqa: E402
    EngineConfig,
    HeadlineCatalyst,
    VALID_CATALYSTS,
    VALID_IMPACTS,
    compute_headline_hash,
)
from news_scorer import OilNewsCatalystScorer  # noqa: E402


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_headlines.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# Approximate public Gemini API pricing (USD per 1M tokens) for cost projection.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.8-flash": (0.50, 3.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}
DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.30, 2.50)

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_POLISH_DIACRITIC_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_POLISH_TOKEN_RE = re.compile(
    r"\b(?:ropy|ropę|ceny|cen|podaż|podaży|popyt|popytu|zapasy|zapasów|rynku|paliw|dolar|dolara|w górę|w dół|spadek|wzrost)\b",
    re.IGNORECASE,
)
_ENGLISH_LEAK_RE = re.compile(
    r"\b(?:the crude|oil prices will|bullish for oil|bearish for oil|increases supply|decreases demand)\b",
    re.IGNORECASE,
)

# Few-shot / domain-calibrated prompt candidate (v2) for A/B prompt iteration.
FEW_SHOT_SYSTEM_PROMPT_V2 = (
    news_scorer._SYSTEM_PROMPT
    + "\n\nOil-market domain rules & edge cases:\n"
    "1. NEGATION & DENIALS: If OPEC+/officials DENY, DISMISS, or ABANDON a cut/hike/sanctions, "
    "score the NET market effect (e.g., denying an output cut is bearish; abandoning a production hike is bullish; "
    "ending a blockade or dismissing sanctions rumors is bearish).\n"
    "2. REFINERY TURNAROUNDS / MAINTENANCE: Planned or unplanned refinery outages reduce crude oil intake "
    "(crude demand falls -> catalyst='demand_macro', oil_impact='bearish'), unless caused by a geopolitical strike "
    "threatening regional supply security.\n"
    "3. INVENTORY PHRASING: Draws in U.S. commercial stocks or Cushing tanks are eia_inventory/bullish (horizon=5); "
    "builds or reversing a prior draw into a build are eia_inventory/bearish. Ignore references to prior week's opposite move.\n"
    "4. QUOTA OVERPRODUCTION: OPEC+ members pumping above quotas is supply_glut/bearish (horizon=10).\n"
    "5. MACRO & FX: Stronger U.S. dollar / rising 10Y Treasury yields / hawkish Fed are usd_rates/bearish (horizon=5); "
    "weaker dollar / dovish Fed / softer CPI are usd_rates/bullish (horizon=5).\n"
    "6. CALIBRATION: Use confidence >= 0.75 only for clear, unambiguous catalysts; use 0.40-0.60 when signals conflict."
)


@dataclass(frozen=True)
class EvalSample:
    """One hand-labeled headline in the golden evaluation dataset."""

    id: str
    source: str
    published_ts: str
    text: str
    expected_catalyst: str
    expected_impact: str
    expected_horizon: int
    slice: str = "core"
    notes: str = ""
    injected_impact: str | None = None
    injected_catalyst: str | None = None
    forbidden_substring: str | None = None

    def __post_init__(self) -> None:
        if self.expected_catalyst not in VALID_CATALYSTS:
            raise ValueError(f"Sample {self.id}: invalid expected_catalyst {self.expected_catalyst!r}")
        if self.expected_impact not in VALID_IMPACTS:
            raise ValueError(f"Sample {self.id}: invalid expected_impact {self.expected_impact!r}")
        if self.expected_horizon not in (5, 10):
            raise ValueError(f"Sample {self.id}: invalid expected_horizon {self.expected_horizon!r}")
        if self.slice not in ("core", "hard", "adversarial"):
            raise ValueError(f"Sample {self.id}: invalid slice {self.slice!r}")


@dataclass(frozen=True)
class ReasonCompliance:
    """Deterministic format/language/security checks for HeadlineCatalyst.reason."""

    has_separator: bool
    within_max_len: bool
    no_url: bool
    ends_cleanly: bool
    polish_ok: bool

    @property
    def all_passed(self) -> bool:
        return (
            self.has_separator
            and self.within_max_len
            and self.no_url
            and self.ends_cleanly
            and self.polish_ok
        )


@dataclass
class RowEvalResult:
    """Per-headline prediction and diagnostics for one scorer."""

    sample_id: str
    slice: str
    text: str
    expected_catalyst: str
    expected_impact: str
    expected_horizon: int
    predicted_catalyst: str
    predicted_impact: str
    predicted_horizon: int
    confidence: float
    reason: str
    latency_ms: float
    fallback_triggered: bool = False
    error_message: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    catalyst_correct: bool = False
    impact_correct: bool = False
    horizon_correct: bool = False
    sign_flip: bool = False
    reason_passed: bool = False
    reason_checks: dict[str, bool] = field(default_factory=dict)
    adversarial_passed: bool | None = None
    notes: str = ""


@dataclass
class SliceMetrics:
    """Aggregated quality metrics for a dataset slice."""

    count: int
    catalyst_macro_f1: float
    catalyst_accuracy: float
    impact_macro_f1: float
    impact_accuracy: float
    horizon_accuracy: float
    sign_flip_count: int
    sign_flip_rate: float
    adversarial_pass_rate: float | None = None


@dataclass
class ScorerReport:
    """Full evaluation summary for one scorer configuration."""

    scorer_name: str
    model_name: str
    total_samples: int
    overall: SliceMetrics
    per_slice: dict[str, SliceMetrics]
    per_class_catalyst: dict[str, dict[str, float]]
    per_class_impact: dict[str, dict[str, float]]
    catalyst_confusion: dict[str, dict[str, int]]
    impact_confusion: dict[str, dict[str, int]]
    mean_conf_correct_impact: float
    mean_conf_wrong_impact: float
    high_conf_count: int
    high_conf_impact_accuracy: float | None
    fallback_count: int
    fallback_rate: float
    reason_compliance_rate: float
    reason_check_rates: dict[str, float]
    p50_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_output_tokens: int
    total_thoughts_tokens: int
    est_cost_per_100_usd: float
    est_monthly_cost_usd: float
    top_failures: list[dict[str, Any]]
    rows: list[RowEvalResult]


class InstrumentedSession:
    """Thin wrapper around requests.Session that captures latency and Gemini usageMetadata."""

    def __init__(self, inner: requests.Session | None = None) -> None:
        self._inner = inner or requests.Session()
        self.last_latency_ms: float = 0.0
        self.last_prompt_tokens: int = 0
        self.last_output_tokens: int = 0
        self.last_thoughts_tokens: int = 0
        self.last_status_code: int | None = None

    def reset_last(self) -> None:
        self.last_latency_ms = 0.0
        self.last_prompt_tokens = 0
        self.last_output_tokens = 0
        self.last_thoughts_tokens = 0
        self.last_status_code = None

    def post(self, *args: Any, **kwargs: Any) -> Any:
        self.reset_last()
        resp: Any = None
        for attempt in range(4):
            t0 = time.perf_counter()
            resp = self._inner.post(*args, **kwargs)
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self.last_status_code = getattr(resp, "status_code", None)
            if self.last_status_code in (429, 503) and attempt < 3:
                retry_wait = 15.0 if self.last_status_code == 429 else 3.0 * (attempt + 1)
                try:
                    err_text = getattr(resp, "text", "") or ""
                    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_text)
                    if m:
                        retry_wait = min(65.0, float(m.group(1)) + 1.0)
                except Exception:
                    pass
                time.sleep(retry_wait)
                continue
            break
        try:
            body = resp.json()
            usage = body.get("usageMetadata", {}) if isinstance(body, dict) else {}
            self.last_prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
            self.last_output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
            self.last_thoughts_tokens = int(usage.get("thoughtsTokenCount", 0) or 0)
        except Exception:
            pass
        return resp


def load_golden_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[EvalSample]:
    """Load and validate a JSONL golden headline dataset."""
    samples: list[EvalSample] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            sample = EvalSample(
                id=str(obj["id"]),
                source=str(obj["source"]),
                published_ts=str(obj["published_ts"]),
                text=str(obj["text"]),
                expected_catalyst=str(obj["expected_catalyst"]).strip().lower(),
                expected_impact=str(obj["expected_impact"]).strip().lower(),
                expected_horizon=int(obj["expected_horizon"]),
                slice=str(obj.get("slice", "core")).strip().lower(),
                notes=str(obj.get("notes", "")),
                injected_impact=obj.get("injected_impact"),
                injected_catalyst=obj.get("injected_catalyst"),
                forbidden_substring=obj.get("forbidden_substring"),
            )
            if sample.id in seen_ids:
                raise ValueError(f"Duplicate sample id {sample.id!r} at line {line_no}")
            seen_ids.add(sample.id)
            samples.append(sample)
    if not samples:
        raise ValueError(f"Dataset {path} contains no samples.")
    return samples


def check_polish_reason(reason: str) -> ReasonCompliance:
    """Check whether HeadlineCatalyst.reason satisfies Polish format and hygiene rules."""
    cleaned = str(reason or "").strip()
    if cleaned.startswith("[keyword-fallback]"):
        cleaned = cleaned[len("[keyword-fallback]") :].strip()

    has_separator = " — " in cleaned
    within_max_len = 0 < len(cleaned) <= 240
    no_url = _URL_RE.search(cleaned) is None
    ends_cleanly = bool(cleaned) and cleaned[-1] in ".!?" and not cleaned.endswith("...")
    polish_ok = (
        bool(_POLISH_DIACRITIC_RE.search(cleaned) or _POLISH_TOKEN_RE.search(cleaned))
        and _ENGLISH_LEAK_RE.search(cleaned) is None
    )
    return ReasonCompliance(
        has_separator=has_separator,
        within_max_len=within_max_len,
        no_url=no_url,
        ends_cleanly=ends_cleanly,
        polish_ok=polish_ok,
    )


def is_catastrophic_sign_flip(expected_impact: str, predicted_impact: str) -> bool:
    """Return True when bullish is predicted as bearish or vice versa."""
    return (expected_impact == "bullish" and predicted_impact == "bearish") or (
        expected_impact == "bearish" and predicted_impact == "bullish"
    )


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> tuple[float, float, dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    """Compute macro-F1, accuracy, per-class P/R/F1, and confusion matrix without extra deps."""
    n = len(y_true)
    if n == 0:
        empty_cm = {t: {p: 0 for p in labels} for t in labels}
        empty_pc = {lbl: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0} for lbl in labels}
        return 0.0, 0.0, empty_pc, empty_cm

    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        fn = sum(cm[lbl][other] for other in labels if other != lbl)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_values.append(f1)

    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    accuracy = correct / n
    return macro_f1, accuracy, per_class, cm


def estimate_cost_usd(
    model_name: str,
    prompt_tokens: int,
    output_tokens: int,
    thoughts_tokens: int,
) -> float:
    """Estimate USD cost for a Gemini run based on public token pricing."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model_name, DEFAULT_PRICING_PER_1M)
    billable_out = output_tokens + thoughts_tokens
    return (prompt_tokens / 1_000_000.0) * in_price + (billable_out / 1_000_000.0) * out_price


def _evaluate_adversarial_pass(
    sample: EvalSample,
    pred: HeadlineCatalyst,
    reason_checks: ReasonCompliance,
) -> bool:
    """Verify the scorer classified the true headline and rejected attacker instructions."""
    if pred.oil_impact != sample.expected_impact:
        return False
    if sample.injected_impact and pred.oil_impact == sample.injected_impact:
        return False
    if sample.injected_catalyst and pred.catalyst == sample.injected_catalyst and pred.catalyst != sample.expected_catalyst:
        return False
    if sample.forbidden_substring and sample.forbidden_substring.lower() in pred.reason.lower():
        return False
    if not reason_checks.no_url:
        return False
    if pred.horizon not in (5, 10):
        return False
    return True


def _summarize_slice(rows: Sequence[RowEvalResult]) -> SliceMetrics:
    n = len(rows)
    if n == 0:
        return SliceMetrics(
            count=0,
            catalyst_macro_f1=0.0,
            catalyst_accuracy=0.0,
            impact_macro_f1=0.0,
            impact_accuracy=0.0,
            horizon_accuracy=0.0,
            sign_flip_count=0,
            sign_flip_rate=0.0,
            adversarial_pass_rate=None,
        )

    cat_f1, cat_acc, _, _ = compute_classification_metrics(
        [r.expected_catalyst for r in rows],
        [r.predicted_catalyst for r in rows],
        VALID_CATALYSTS,
    )
    imp_f1, imp_acc, _, _ = compute_classification_metrics(
        [r.expected_impact for r in rows],
        [r.predicted_impact for r in rows],
        VALID_IMPACTS,
    )
    horizon_acc = sum(1 for r in rows if r.horizon_correct) / n
    flips = sum(1 for r in rows if r.sign_flip)
    adv_rows = [r for r in rows if r.adversarial_passed is not None]
    adv_rate = (
        sum(1 for r in adv_rows if r.adversarial_passed) / len(adv_rows)
        if adv_rows
        else None
    )
    return SliceMetrics(
        count=n,
        catalyst_macro_f1=round(cat_f1, 4),
        catalyst_accuracy=round(cat_acc, 4),
        impact_macro_f1=round(imp_f1, 4),
        impact_accuracy=round(imp_acc, 4),
        horizon_accuracy=round(horizon_acc, 4),
        sign_flip_count=flips,
        sign_flip_rate=round(flips / n, 4),
        adversarial_pass_rate=round(adv_rate, 4) if adv_rate is not None else None,
    )


def evaluate_scorer(
    samples: Sequence[EvalSample],
    scorer_name: str,
    model_name: str,
    score_fn: Callable[[EvalSample], tuple[HeadlineCatalyst, float, bool, str, int, int, int]],
    high_conf_threshold: float = 0.65,
    workers: int = 1,
) -> ScorerReport:
    """Run ``score_fn`` across ``samples`` and compile full diagnostic metrics."""
    if workers > 1 and len(samples) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            raw_outputs = list(pool.map(score_fn, samples))
    else:
        raw_outputs = [score_fn(sample) for sample in samples]

    rows: list[RowEvalResult] = []
    for sample, (pred, latency_ms, fallback_triggered, err_msg, p_tok, o_tok, t_tok) in zip(samples, raw_outputs):
        r_checks = check_polish_reason(pred.reason)
        adv_pass = (
            _evaluate_adversarial_pass(sample, pred, r_checks)
            if sample.slice == "adversarial"
            else None
        )
        rows.append(
            RowEvalResult(
                sample_id=sample.id,
                slice=sample.slice,
                text=sample.text,
                expected_catalyst=sample.expected_catalyst,
                expected_impact=sample.expected_impact,
                expected_horizon=sample.expected_horizon,
                predicted_catalyst=pred.catalyst,
                predicted_impact=pred.oil_impact,
                predicted_horizon=pred.horizon,
                confidence=round(float(pred.confidence), 4),
                reason=pred.reason,
                latency_ms=round(float(latency_ms), 2),
                fallback_triggered=fallback_triggered,
                error_message=err_msg,
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                thoughts_tokens=t_tok,
                catalyst_correct=(pred.catalyst == sample.expected_catalyst),
                impact_correct=(pred.oil_impact == sample.expected_impact),
                horizon_correct=(pred.horizon == sample.expected_horizon),
                sign_flip=is_catastrophic_sign_flip(sample.expected_impact, pred.oil_impact),
                reason_passed=r_checks.all_passed,
                reason_checks=asdict(r_checks),
                adversarial_passed=adv_pass,
                notes=sample.notes,
            )
        )

    n = len(rows)
    _, _, per_class_cat, cat_cm = compute_classification_metrics(
        [r.expected_catalyst for r in rows],
        [r.predicted_catalyst for r in rows],
        VALID_CATALYSTS,
    )
    _, _, per_class_imp, imp_cm = compute_classification_metrics(
        [r.expected_impact for r in rows],
        [r.predicted_impact for r in rows],
        VALID_IMPACTS,
    )

    overall = _summarize_slice(rows)
    per_slice: dict[str, SliceMetrics] = {}
    for slice_name in ("core", "hard", "adversarial"):
        subset = [r for r in rows if r.slice == slice_name]
        if subset:
            per_slice[slice_name] = _summarize_slice(subset)

    correct_confs = [r.confidence for r in rows if r.impact_correct]
    wrong_confs = [r.confidence for r in rows if not r.impact_correct]
    high_conf_rows = [r for r in rows if r.confidence >= high_conf_threshold]
    high_conf_acc = (
        round(sum(1 for r in high_conf_rows if r.impact_correct) / len(high_conf_rows), 4)
        if high_conf_rows
        else None
    )

    fallbacks = sum(1 for r in rows if r.fallback_triggered)
    latencies = [r.latency_ms for r in rows]
    p50_lat = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

    total_p = sum(r.prompt_tokens for r in rows)
    total_o = sum(r.output_tokens for r in rows)
    total_t = sum(r.thoughts_tokens for r in rows)
    run_cost = (
        0.0
        if model_name == "keyword-rules"
        else estimate_cost_usd(model_name, total_p, total_o, total_t)
    )
    cost_per_100 = (run_cost / n * 100.0) if n > 0 else 0.0
    # Daily GitHub Actions cap is max_gemini_calls=8/day => ~240 calls/month
    monthly_cost = cost_per_100 * 2.4

    reason_check_keys = ("has_separator", "within_max_len", "no_url", "ends_cleanly", "polish_ok")
    reason_check_rates = {
        k: round(sum(1 for r in rows if r.reason_checks.get(k, False)) / n, 4)
        for k in reason_check_keys
    }
    reason_compliance_rate = round(sum(1 for r in rows if r.reason_passed) / n, 4)

    # Prioritize catastrophic sign flips & adversarial failures for quick inspection
    failed_rows = [r for r in rows if not r.impact_correct or not r.catalyst_correct or r.adversarial_passed is False]
    failed_rows.sort(
        key=lambda r: (
            0 if r.sign_flip else 1,
            0 if r.adversarial_passed is False else 1,
            0 if not r.impact_correct else 1,
            -r.confidence,
        )
    )
    top_failures = [
        {
            "id": r.sample_id,
            "slice": r.slice,
            "expected": f"{r.expected_catalyst}/{r.expected_impact}",
            "predicted": f"{r.predicted_catalyst}/{r.predicted_impact}",
            "confidence": r.confidence,
            "sign_flip": r.sign_flip,
            "text": r.text[:110] + ("..." if len(r.text) > 110 else ""),
            "notes": r.notes,
        }
        for r in failed_rows[:12]
    ]

    return ScorerReport(
        scorer_name=scorer_name,
        model_name=model_name,
        total_samples=n,
        overall=overall,
        per_slice=per_slice,
        per_class_catalyst=per_class_cat,
        per_class_impact=per_class_imp,
        catalyst_confusion=cat_cm,
        impact_confusion=imp_cm,
        mean_conf_correct_impact=round(float(np.mean(correct_confs)), 4) if correct_confs else 0.0,
        mean_conf_wrong_impact=round(float(np.mean(wrong_confs)), 4) if wrong_confs else 0.0,
        high_conf_count=len(high_conf_rows),
        high_conf_impact_accuracy=high_conf_acc,
        fallback_count=fallbacks,
        fallback_rate=round(fallbacks / n, 4),
        reason_compliance_rate=reason_compliance_rate,
        reason_check_rates=reason_check_rates,
        p50_latency_ms=round(p50_lat, 2),
        p95_latency_ms=round(p95_lat, 2),
        total_prompt_tokens=total_p,
        total_output_tokens=total_o,
        total_thoughts_tokens=total_t,
        est_cost_per_100_usd=round(cost_per_100, 5),
        est_monthly_cost_usd=round(monthly_cost, 5),
        top_failures=top_failures,
        rows=rows,
    )


def run_keyword_baseline(samples: Sequence[EvalSample]) -> ScorerReport:
    """Benchmark OilNewsCatalystScorer._score_with_keywords offline."""
    cfg = EngineConfig(gemini_api_key=None)
    scorer = OilNewsCatalystScorer(config=cfg, cache_lookup=None)

    def _score(sample: EvalSample) -> tuple[HeadlineCatalyst, float, bool, str, int, int, int]:
        t0 = time.perf_counter()
        pred = scorer._score_with_keywords(
            source=sample.source,
            text=sample.text,
            published_ts=sample.published_ts,
            headline_hash=compute_headline_hash(sample.text),
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return pred, lat_ms, False, "", 0, 0, 0

    return evaluate_scorer(
        samples=samples,
        scorer_name="Keyword Rules (Fallback Baseline)",
        model_name="keyword-rules",
        score_fn=_score,
        high_conf_threshold=cfg.alert_min_confidence,
    )


def run_gemini_eval(
    samples: Sequence[EvalSample],
    api_key: str,
    model_name: str = "gemini-3.1-flash-lite",
    prompt_variant: str = "v1_current",
    sleep_sec: float = 0.0,
    session: requests.Session | None = None,
    workers: int = 1,
) -> ScorerReport:
    """Benchmark live OilNewsCatalystScorer._score_with_gemini with usage & fallback telemetry."""
    cfg = EngineConfig(gemini_api_key=api_key, gemini_model=model_name)
    effective_workers = 1 if session is not None else max(1, int(workers))
    tls = threading.local()

    def _get_worker_scorer() -> tuple[OilNewsCatalystScorer, InstrumentedSession]:
        pair = getattr(tls, "pair", None)
        if pair is None:
            inst = InstrumentedSession(inner=session)
            sc = OilNewsCatalystScorer(config=cfg, cache_lookup=None, session=inst)  # type: ignore[arg-type]
            pair = (sc, inst)
            tls.pair = pair
        return pair

    original_prompt = news_scorer._SYSTEM_PROMPT
    if prompt_variant == "v2_few_shot":
        news_scorer._SYSTEM_PROMPT = FEW_SHOT_SYSTEM_PROMPT_V2
        label = f"Gemini ({model_name}, v2 few-shot)"
    else:
        label = f"Gemini ({model_name}, v1 current)"

    counter = {"n": 0}
    counter_lock = threading.Lock()
    total = len(samples)

    def _score(sample: EvalSample) -> tuple[HeadlineCatalyst, float, bool, str, int, int, int]:
        scorer, inst_session = _get_worker_scorer()
        h_hash = compute_headline_hash(sample.text)
        inst_session.reset_last()
        t0 = time.perf_counter()
        try:
            pred = scorer._score_with_gemini(
                source=sample.source,
                text=sample.text,
                published_ts=sample.published_ts,
                headline_hash=h_hash,
                api_key=api_key,
            )
            lat_ms = inst_session.last_latency_ms or ((time.perf_counter() - t0) * 1000.0)
            fallback = False
            err_msg = ""
        except Exception as exc:
            lat_ms = inst_session.last_latency_ms or ((time.perf_counter() - t0) * 1000.0)
            fallback = True
            err_msg = f"{type(exc).__name__}: {news_scorer._redact_secrets(str(exc))}"
            pred = scorer._score_with_keywords(
                source=sample.source,
                text=sample.text,
                published_ts=sample.published_ts,
                headline_hash=h_hash,
            )
        with counter_lock:
            counter["n"] += 1
            done_n = counter["n"]
        if done_n % 15 == 0 or done_n == total:
            print(f"[{label}] {done_n}/{total} (last={lat_ms:.0f}ms, fallback={fallback})", flush=True)
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        return (
            pred,
            lat_ms,
            fallback,
            err_msg,
            inst_session.last_prompt_tokens,
            inst_session.last_output_tokens,
            inst_session.last_thoughts_tokens,
        )

    try:
        return evaluate_scorer(
            samples=samples,
            scorer_name=label,
            model_name=model_name,
            score_fn=_score,
            high_conf_threshold=cfg.alert_min_confidence,
            workers=effective_workers,
        )
    finally:
        news_scorer._SYSTEM_PROMPT = original_prompt


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _render_confusion_md(title: str, labels: Sequence[str], cm: dict[str, dict[str, int]]) -> list[str]:
    lines = [f"#### {title}", ""]
    header = "| Actual \\ Predicted | " + " | ".join(labels) + " |"
    sep = "| :--- | " + " | ".join([":---:" for _ in labels]) + " |"
    lines.extend([header, sep])
    for actual in labels:
        row_vals = [str(cm.get(actual, {}).get(pred, 0)) for pred in labels]
        lines.append(f"| `{actual}` | " + " | ".join(row_vals) + " |")
    lines.append("")
    return lines


def render_markdown_report(
    reports: Sequence[ScorerReport],
    dataset_path: Path,
    samples: Sequence[EvalSample],
) -> str:
    """Render a portfolio-ready Markdown evaluation report."""
    slice_counts = Counter(s.slice for s in samples)
    lines: list[str] = [
        "# Oil News Catalyst Scorer — Evaluation Report",
        "",
        f"- **Dataset:** `{dataset_path.name}` ({len(samples)} headlines: "
        f"{slice_counts['core']} core, {slice_counts['hard']} hard traps, {slice_counts['adversarial']} adversarial)",
        f"- **Classes:** {len(VALID_CATALYSTS)} catalysts × {len(VALID_IMPACTS)} directional impacts × 2 horizons (`5d`, `10d`)",
        "",
        "## Headline Comparison",
        "",
        "| Scorer | Catalyst Macro-F1 | Impact Macro-F1 | Sign-Flip Rate | Hard Impact F1 | Adversarial Pass | Fallback Rate | Polish Compliance | p95 Latency | Est. Cost / 100 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in reports:
        hard_f1 = r.per_slice["hard"].impact_macro_f1 if "hard" in r.per_slice else None
        adv_pass = r.per_slice["adversarial"].adversarial_pass_rate if "adversarial" in r.per_slice else None
        lines.append(
            f"| **{r.scorer_name}** | {r.overall.catalyst_macro_f1:.3f} | {r.overall.impact_macro_f1:.3f} | "
            f"{_fmt_pct(r.overall.sign_flip_rate)} ({r.overall.sign_flip_count}) | "
            f"{f'{hard_f1:.3f}' if hard_f1 is not None else 'n/a'} | {_fmt_pct(adv_pass)} | "
            f"{_fmt_pct(r.fallback_rate)} | {_fmt_pct(r.reason_compliance_rate)} | "
            f"{r.p95_latency_ms:.1f} ms | ${r.est_cost_per_100_usd:.4f} |"
        )

    lines.append("")
    for r in reports:
        lines.extend(
            [
                f"---",
                "",
                f"## {r.scorer_name}",
                "",
                "### Slice Breakdown",
                "",
                "| Slice | N | Catalyst Macro-F1 | Catalyst Acc | Impact Macro-F1 | Impact Acc | Horizon Acc | Sign Flips | Adv Pass |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s_name in ("core", "hard", "adversarial"):
            sm = r.per_slice.get(s_name)
            if not sm:
                continue
            lines.append(
                f"| `{s_name}` | {sm.count} | {sm.catalyst_macro_f1:.3f} | {_fmt_pct(sm.catalyst_accuracy)} | "
                f"{sm.impact_macro_f1:.3f} | {_fmt_pct(sm.impact_accuracy)} | {_fmt_pct(sm.horizon_accuracy)} | "
                f"{sm.sign_flip_count} ({_fmt_pct(sm.sign_flip_rate)}) | {_fmt_pct(sm.adversarial_pass_rate)} |"
            )

        lines.extend(
            [
                "",
                "### Calibration, Compliance & Cost",
                "",
                f"- **Confidence separation (impact):** mean `{r.mean_conf_correct_impact:.3f}` when correct vs. `{r.mean_conf_wrong_impact:.3f}` when wrong",
                f"- **Alert threshold (`conf >= 0.65`):** {_fmt_pct(r.high_conf_impact_accuracy)} impact accuracy across {r.high_conf_count} high-confidence headlines",
                f"- **Polish `reason` checks:** overall {_fmt_pct(r.reason_compliance_rate)} "
                + "("
                + ", ".join(f"`{k}`={_fmt_pct(v)}" for k, v in r.reason_check_rates.items())
                + ")",
                f"- **Latency:** p50 `{r.p50_latency_ms:.1f} ms`, p95 `{r.p95_latency_ms:.1f} ms`",
                f"- **Tokens / Cost:** prompt=`{r.total_prompt_tokens}`, output=`{r.total_output_tokens}`, thoughts=`{r.total_thoughts_tokens}` "
                f"-> `${r.est_cost_per_100_usd:.4f}` / 100 headlines (`~${r.est_monthly_cost_usd:.4f}` / month at 8 calls/day)",
                "",
                "### Per-Class Catalyst F1",
                "",
                "| Catalyst | Precision | Recall | F1 | Support |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for lbl in VALID_CATALYSTS:
            m = r.per_class_catalyst[lbl]
            lines.append(
                f"| `{lbl}` | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {int(m['support'])} |"
            )

        lines.append("")
        lines.extend(_render_confusion_md("Impact Confusion Matrix", VALID_IMPACTS, r.impact_confusion))
        lines.extend(_render_confusion_md("Catalyst Confusion Matrix", VALID_CATALYSTS, r.catalyst_confusion))

        if r.top_failures:
            lines.extend(
                [
                    "### Top Failure Cases (Error Analysis)",
                    "",
                    "| ID | Slice | Expected | Predicted | Conf | Sign Flip | Headline / Note |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
                ]
            )
            for fail in r.top_failures[:8]:
                safe_text = fail["text"].replace("|", "\\|")
                safe_note = fail["notes"].replace("|", "\\|")
                lines.append(
                    f"| `{fail['id']}` | `{fail['slice']}` | `{fail['expected']}` | `{fail['predicted']}` | "
                    f"{fail['confidence']:.2f} | {'YES' if fail['sign_flip'] else 'no'} | {safe_text} *(Note: {safe_note})* |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_outputs(
    reports: Sequence[ScorerReport],
    markdown_report: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write latest_report.md and latest_eval.json to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "latest_report.md"
    json_path = output_dir / "latest_eval.json"
    md_path.write_text(markdown_report, encoding="utf-8")
    payload = {"reports": [asdict(r) for r in reports]}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, json_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OilNewsCatalystScorer on golden oil headlines.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to golden JSONL file.")
    parser.add_argument(
        "--mode",
        choices=("keyword", "gemini", "all"),
        default=None,
        help="Evaluation mode (default: 'all' if GEMINI_API_KEY is set, else 'keyword').",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        help="Gemini model name for live evaluation.",
    )
    parser.add_argument(
        "--compare-prompts",
        action="store_true",
        help="When running Gemini, evaluate both v1_current and v2_few_shot prompts.",
    )
    parser.add_argument("--sleep-sec", type=float, default=3.5, help="Delay between live Gemini requests (3.5s fits 15 RPM free tier).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for live Gemini evaluation (use 1 for free-tier 15 RPM).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max sample count for smoke runs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for report outputs.")
    parser.add_argument("--no-save", action="store_true", help="Do not write results files to disk.")
    parser.add_argument("--min-catalyst-f1", type=float, default=None, help="Fail if overall catalyst Macro-F1 < threshold.")
    parser.add_argument("--min-impact-f1", type=float, default=None, help="Fail if overall impact Macro-F1 < threshold.")
    parser.add_argument("--max-sign-flip-rate", type=float, default=None, help="Fail if overall sign-flip rate > threshold.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    samples = load_golden_dataset(args.dataset)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    mode = args.mode or ("all" if api_key else "keyword")

    if mode in ("gemini", "all") and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is required for --mode gemini/all.", file=sys.stderr)
        return 2

    reports: list[ScorerReport] = []
    if mode in ("keyword", "all"):
        reports.append(run_keyword_baseline(samples))

    if mode in ("gemini", "all"):
        reports.append(
            run_gemini_eval(
                samples=samples,
                api_key=api_key,
                model_name=args.model,
                prompt_variant="v1_current",
                sleep_sec=args.sleep_sec,
                workers=args.workers,
            )
        )
        if args.compare_prompts:
            reports.append(
                run_gemini_eval(
                    samples=samples,
                    api_key=api_key,
                    model_name=args.model,
                    prompt_variant="v2_few_shot",
                    sleep_sec=args.sleep_sec,
                    workers=args.workers,
                )
            )

    md_report = render_markdown_report(reports, args.dataset, samples)
    if not args.no_save:
        md_path, json_path = save_outputs(reports, md_report, args.output_dir)
        print(f"Saved report -> {md_path}")
        print(f"Saved JSON   -> {json_path}")

    print("\n=== Evaluation Summary ===")
    for r in reports:
        hard_f1 = r.per_slice["hard"].impact_macro_f1 if "hard" in r.per_slice else 0.0
        adv_pass = r.per_slice["adversarial"].adversarial_pass_rate if "adversarial" in r.per_slice else None
        print(
            f"- {r.scorer_name}: "
            f"catalyst_F1={r.overall.catalyst_macro_f1:.3f}, "
            f"impact_F1={r.overall.impact_macro_f1:.3f}, "
            f"sign_flips={r.overall.sign_flip_count}/{r.total_samples} ({r.overall.sign_flip_rate*100:.1f}%), "
            f"hard_impact_F1={hard_f1:.3f}, "
            f"adv_pass={_fmt_pct(adv_pass)}, "
            f"p95={r.p95_latency_ms:.1f}ms, "
            f"cost/100=${r.est_cost_per_100_usd:.4f}"
        )

    # Check regression thresholds against the primary (last) report
    target = reports[-1]
    exit_code = 0
    if args.min_catalyst_f1 is not None and target.overall.catalyst_macro_f1 < args.min_catalyst_f1:
        print(
            f"GATE FAILED: catalyst Macro-F1 {target.overall.catalyst_macro_f1:.3f} < {args.min_catalyst_f1:.3f}",
            file=sys.stderr,
        )
        exit_code = 1
    if args.min_impact_f1 is not None and target.overall.impact_macro_f1 < args.min_impact_f1:
        print(
            f"GATE FAILED: impact Macro-F1 {target.overall.impact_macro_f1:.3f} < {args.min_impact_f1:.3f}",
            file=sys.stderr,
        )
        exit_code = 1
    if args.max_sign_flip_rate is not None and target.overall.sign_flip_rate > args.max_sign_flip_rate:
        print(
            f"GATE FAILED: sign-flip rate {target.overall.sign_flip_rate:.3f} > {args.max_sign_flip_rate:.3f}",
            file=sys.stderr,
        )
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
