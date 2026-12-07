"""Retrieval & Grounded Synthesis Evaluation Harness for Oil Quant Semantic RAG.

Benchmarks lexical token overlap vs. dense semantic embeddings (gemini-embedding-001)
vs. hybrid retrieval across 20 oil-market paraphrase queries against the 76-headline
golden corpus, auditing Precision@3, Recall@5, MRR, nDCG@5, and zero-lookahead leakage.
In live mode, also evaluates RagBriefingSynthesizer grounding & date faithfulness.

Usage:
    # Offline deterministic lexical & zero-lookahead CI gate ($0 API cost)
    python evals/rag_eval.py --mode lexical --max-leakage-rate 0.0

    # Full comparison: Lexical vs. Dense Semantic vs. Hybrid + Grounded RAG Synthesis
    python evals/rag_eval.py --mode all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import EngineConfig, HeadlineCatalyst, compute_headline_hash  # noqa: E402
from embeddings import GeminiEmbeddingClient, format_catalyst_for_embedding  # noqa: E402
from evals.catalyst_eval import DEFAULT_DATASET_PATH, load_golden_dataset  # noqa: E402
from forecaster import OilForecast  # noqa: E402
from rag_synthesizer import RagBriefingSynthesizer  # noqa: E402
from regime_memory import MarketAnalog, NewsAnalog, RegimeRetriever  # noqa: E402


DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent / "rag_queries.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# Approximate Gemini embedding pricing (USD per 1M input tokens)
EMBEDDING_COST_PER_1M_TOKENS = 0.15


@dataclass(frozen=True)
class RagQuery:
    """One paraphrase retrieval evaluation query with strict causal cutoff."""

    id: str
    query_text: str
    before_market_date: str
    relevant_ids: tuple[str, ...]
    query_catalyst: str | None = None
    query_impact: str | None = None
    notes: str = ""


@dataclass
class QueryEvalRow:
    """Per-query retrieval scores for one retrieval mode."""

    query_id: str
    query_text: str
    before_market_date: str
    relevant_ids: list[str]
    retrieved_ids: list[str]
    retrieved_scores: list[float]
    precision_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    leakage_count: int
    top1_hit: bool
    notes: str = ""


@dataclass
class RetrievalModeReport:
    """Aggregated retrieval metrics for one mode (lexical, semantic, hybrid)."""

    mode_name: str
    num_queries: int
    precision_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    top1_hit_rate: float
    leakage_count: int
    leakage_rate: float
    latency_ms_total: float
    est_embed_cost_per_100_usd: float
    rows: list[QueryEvalRow]


@dataclass
class SynthesisEvalSummary:
    """Grounded RAG synthesis evaluation summary across sample daily snapshots."""

    num_snapshots: int
    llm_success_count: int
    grounding_pass_count: int
    grounding_pass_rate: float
    hallucinated_date_count: int
    polish_pass_rate: float
    mean_latency_ms: float
    total_prompt_tokens: int
    total_output_tokens: int
    samples: list[dict[str, Any]] = field(default_factory=list)


def load_rag_queries(path: Path = DEFAULT_QUERIES_PATH) -> list[RagQuery]:
    """Load and validate JSONL retrieval evaluation queries."""
    queries: list[RagQuery] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            qid = str(obj["id"])
            if qid in seen:
                raise ValueError(f"Duplicate query id {qid!r} at line {line_no}")
            seen.add(qid)
            rel = tuple(str(x) for x in obj["relevant_ids"])
            if not rel:
                raise ValueError(f"Query {qid!r} has empty relevant_ids")
            queries.append(
                RagQuery(
                    id=qid,
                    query_text=str(obj["query_text"]),
                    before_market_date=str(obj["before_market_date"]),
                    relevant_ids=rel,
                    query_catalyst=obj.get("query_catalyst"),
                    query_impact=obj.get("query_impact"),
                    notes=str(obj.get("notes", "")),
                )
            )
    if not queries:
        raise ValueError(f"Query file {path} is empty.")
    return queries


def build_corpus_from_golden(
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[list[HeadlineCatalyst], dict[str, str]]:
    """Build HeadlineCatalyst corpus from golden_headlines.jsonl and map hash -> sample_id."""
    samples = load_golden_dataset(dataset_path)
    catalysts: list[HeadlineCatalyst] = []
    hash_to_id: dict[str, str] = {}
    for s in samples:
        h = compute_headline_hash(s.text)
        hash_to_id[h] = s.id
        catalysts.append(
            HeadlineCatalyst(
                source=s.source,
                text=s.text,
                published_ts=s.published_ts,
                headline_hash=h,
                catalyst=s.expected_catalyst,
                oil_impact=s.expected_impact,
                confidence=0.80,
                horizon=s.expected_horizon,
                reason=s.notes or s.text,
            )
        )
    return catalysts, hash_to_id


def compute_ranking_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k_precision: int = 3,
    k_recall: int = 5,
) -> tuple[float, float, float, float]:
    """Compute Precision@3, Recall@5, MRR, and nDCG@5 for a ranked list."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0, 0.0, 0.0, 0.0

    top_p = list(retrieved_ids[:k_precision])
    top_r = list(retrieved_ids[:k_recall])

    p_at_k = sum(1 for doc_id in top_p if doc_id in rel_set) / float(k_precision)
    r_at_k = sum(1 for doc_id in top_r if doc_id in rel_set) / float(len(rel_set))

    mrr = 0.0
    for rank, doc_id in enumerate(top_r, start=1):
        if doc_id in rel_set:
            mrr = 1.0 / float(rank)
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(top_r, start=1)
        if doc_id in rel_set
    )
    ideal_hits = min(len(rel_set), k_recall)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return p_at_k, r_at_k, mrr, ndcg


def evaluate_retrieval_mode(
    *,
    mode_name: str,
    retrieval_mode: str,
    queries: Sequence[RagQuery],
    corpus: Sequence[HeadlineCatalyst],
    hash_to_id: Mapping[str, str],
    candidate_embeddings: Mapping[str, np.ndarray] | None = None,
    query_embeddings: Mapping[str, np.ndarray] | None = None,
    pass_metadata: bool = False,
    embed_latency_ms: float = 0.0,
    est_embed_cost_per_100: float = 0.0,
) -> RetrievalModeReport:
    """Run one retrieval mode across all queries and aggregate ranking & leakage metrics."""
    retriever = RegimeRetriever()
    rows: list[QueryEvalRow] = []
    t0 = time.perf_counter()

    for q in queries:
        q_vec = query_embeddings.get(q.id) if query_embeddings else None
        analogs: list[NewsAnalog] = retriever.find_news_analogs(
            catalysts=corpus,
            query_text=q.query_text,
            query_catalyst=q.query_catalyst if pass_metadata else None,
            query_impact=q.query_impact if pass_metadata else None,
            before_market_date=q.before_market_date,
            top_k=5,
            query_embedding=q_vec,
            candidate_embeddings=candidate_embeddings,
            retrieval_mode=retrieval_mode,
        )

        cutoff_utc = pd.Timestamp(q.before_market_date).tz_localize("UTC")
        retrieved_ids: list[str] = []
        retrieved_scores: list[float] = []
        leaks = 0
        for a in analogs:
            doc_id = hash_to_id.get(a.headline_hash, a.headline_hash[:8])
            retrieved_ids.append(doc_id)
            retrieved_scores.append(round(float(a.similarity), 4))
            pub_utc = pd.to_datetime(a.published_ts, utc=True, errors="coerce")
            if pd.notna(pub_utc) and pub_utc >= cutoff_utc:
                leaks += 1

        p3, r5, mrr, ndcg5 = compute_ranking_metrics(retrieved_ids, q.relevant_ids)
        rows.append(
            QueryEvalRow(
                query_id=q.id,
                query_text=q.query_text,
                before_market_date=q.before_market_date,
                relevant_ids=list(q.relevant_ids),
                retrieved_ids=retrieved_ids,
                retrieved_scores=retrieved_scores,
                precision_at_3=round(p3, 4),
                recall_at_5=round(r5, 4),
                mrr=round(mrr, 4),
                ndcg_at_5=round(ndcg5, 4),
                leakage_count=leaks,
                top1_hit=bool(retrieved_ids and retrieved_ids[0] in set(q.relevant_ids)),
                notes=q.notes,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 + embed_latency_ms
    n = len(rows)
    total_retrieved = sum(len(r.retrieved_ids) for r in rows)
    total_leaks = sum(r.leakage_count for r in rows)

    return RetrievalModeReport(
        mode_name=mode_name,
        num_queries=n,
        precision_at_3=round(float(np.mean([r.precision_at_3 for r in rows])) if n else 0.0, 4),
        recall_at_5=round(float(np.mean([r.recall_at_5 for r in rows])) if n else 0.0, 4),
        mrr=round(float(np.mean([r.mrr for r in rows])) if n else 0.0, 4),
        ndcg_at_5=round(float(np.mean([r.ndcg_at_5 for r in rows])) if n else 0.0, 4),
        top1_hit_rate=round(sum(1 for r in rows if r.top1_hit) / n if n else 0.0, 4),
        leakage_count=total_leaks,
        leakage_rate=round(total_leaks / total_retrieved if total_retrieved else 0.0, 4),
        latency_ms_total=round(elapsed_ms, 1),
        est_embed_cost_per_100_usd=round(est_embed_cost_per_100, 5),
        rows=rows,
    )


def evaluate_live_synthesis(
    *,
    api_key: str,
    model_name: str,
    corpus: Sequence[HeadlineCatalyst],
    queries: Sequence[RagQuery],
    candidate_embeddings: Mapping[str, np.ndarray],
    query_embeddings: Mapping[str, np.ndarray],
    num_snapshots: int = 5,
    sleep_sec: float = 3.5,
) -> SynthesisEvalSummary:
    """Evaluate RagBriefingSynthesizer date-grounding faithfulness on live Gemini."""
    cfg = EngineConfig(gemini_api_key=api_key, gemini_model=model_name, rag_synthesis_enabled=True)
    synthesizer = RagBriefingSynthesizer(config=cfg)
    retriever = RegimeRetriever()

    synthetic_market_analogs = [
        MarketAnalog("2025-04-11", 0.78, 0.28, 76.40, {5: 0.024, 10: 0.041}),
        MarketAnalog("2025-08-19", 0.74, 0.35, 73.10, {5: -0.011, 10: 0.018}),
        MarketAnalog("2026-02-06", 0.71, 0.41, 78.90, {5: 0.016, 10: 0.029}),
    ]
    forecasts = [
        OilForecast(5, 0.61, -0.025, 0.014, 0.052, 74.10, 77.06, 79.95),
        OilForecast(10, 0.58, -0.038, 0.021, 0.075, 73.11, 77.60, 81.70),
    ]

    samples_out: list[dict[str, Any]] = []
    llm_ok = 0
    ground_ok = 0
    hallucinated_total = 0
    polish_ok = 0
    latencies: list[float] = []
    p_tok_total = 0
    o_tok_total = 0

    for idx, q in enumerate(list(queries)[:num_snapshots]):
        news_analogs = retriever.find_news_analogs(
            catalysts=corpus,
            query_text=q.query_text,
            query_catalyst=q.query_catalyst,
            query_impact=q.query_impact,
            before_market_date=q.before_market_date,
            top_k=3,
            query_embedding=query_embeddings.get(q.id),
            candidate_embeddings=candidate_embeddings,
            retrieval_mode="hybrid",
        )
        res = synthesizer.synthesize(
            market_date=q.before_market_date,
            spot_price=76.00,
            forecasts=forecasts,
            market_analogs=synthetic_market_analogs,
            news_analogs=news_analogs,
        )
        if res.used_llm and not res.fallback_used:
            llm_ok += 1
        if res.grounded and res.used_llm and not res.fallback_used:
            ground_ok += 1
        if res.grounding_check is not None:
            hallucinated_total += len(res.grounding_check.hallucinated_dates)
            if res.grounding_check.polish_ok:
                polish_ok += 1
        elif res.summary_pl:
            polish_ok += 1
        latencies.append(res.latency_ms)
        p_tok_total += res.prompt_tokens
        o_tok_total += res.output_tokens
        samples_out.append(
            {
                "query_id": q.id,
                "used_llm": res.used_llm,
                "fallback_used": res.fallback_used,
                "grounded": res.grounded,
                "cited_dates": res.cited_dates,
                "summary_pl": res.summary_pl,
                "latency_ms": res.latency_ms,
                "error_message": res.error_message,
            }
        )
        if sleep_sec > 0 and idx < num_snapshots - 1:
            time.sleep(sleep_sec)

    n = len(samples_out)
    return SynthesisEvalSummary(
        num_snapshots=n,
        llm_success_count=llm_ok,
        grounding_pass_count=ground_ok,
        grounding_pass_rate=round(ground_ok / n if n else 0.0, 4),
        hallucinated_date_count=hallucinated_total,
        polish_pass_rate=round(polish_ok / n if n else 0.0, 4),
        mean_latency_ms=round(float(np.mean(latencies)) if latencies else 0.0, 1),
        total_prompt_tokens=p_tok_total,
        total_output_tokens=o_tok_total,
        samples=samples_out,
    )


def render_rag_markdown(
    reports: Sequence[RetrievalModeReport],
    synthesis: SynthesisEvalSummary | None,
    queries_path: Path,
    corpus_size: int,
) -> str:
    """Render portfolio-ready Markdown retrieval & grounding benchmark report."""
    lines: list[str] = [
        "# Oil Quant Semantic RAG — Retrieval & Grounding Evaluation",
        "",
        f"- **Corpus:** {corpus_size} scored oil headlines (`golden_headlines.jsonl`)",
        f"- **Queries:** {reports[0].num_queries if reports else 0} paraphrase/synonym queries (`{queries_path.name}`) with strict `before_market_date` cutoffs",
        "",
        "## Retrieval Comparison",
        "",
        "| Mode | Precision@3 | Recall@5 | MRR | nDCG@5 | Top-1 Hit | Lookahead Leakage | Est. Embed Cost / 100 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| **{r.mode_name}** | {r.precision_at_3:.3f} | {r.recall_at_5:.3f} | "
            f"{r.mrr:.3f} | {r.ndcg_at_5:.3f} | {r.top1_hit_rate * 100:.1f}% | "
            f"{r.leakage_rate * 100:.1f}% ({r.leakage_count}) | ${r.est_embed_cost_per_100_usd:.5f} |"
        )

    # Highlight paraphrase queries where semantic beat lexical
    if len(reports) >= 2:
        lex_map = {row.query_id: row for row in reports[0].rows}
        sem_report = reports[1]
        wins = [
            (lex_map[row.query_id], row)
            for row in sem_report.rows
            if row.mrr > lex_map[row.query_id].mrr
        ]
        if wins:
            lines.extend(
                [
                    "",
                    f"## Paraphrase Wins ({sem_report.mode_name} vs. {reports[0].mode_name})",
                    "",
                    "| Query ID | Paraphrase Query | Lexical MRR | Semantic MRR | Semantic Top-1 |",
                    "| :--- | :--- | :---: | :---: | :--- |",
                ]
            )
            for lex_r, sem_r in wins[:10]:
                q_safe = sem_r.query_text.replace("|", "\\|")
                top1 = sem_r.retrieved_ids[0] if sem_r.retrieved_ids else "none"
                lines.append(
                    f"| `{sem_r.query_id}` | {q_safe} | {lex_r.mrr:.3f} | **{sem_r.mrr:.3f}** | `{top1}` |"
                )

    if synthesis is not None:
        lines.extend(
            [
                "",
                "## Grounded Polish RAG Synthesis Check",
                "",
                f"- **Snapshots tested:** {synthesis.num_snapshots}",
                f"- **Grounded LLM pass rate:** {synthesis.grounding_pass_count}/{synthesis.num_snapshots} ({synthesis.grounding_pass_rate * 100:.1f}%)",
                f"- **Hallucinated dates:** {synthesis.hallucinated_date_count}",
                f"- **Polish compliance:** {synthesis.polish_pass_rate * 100:.1f}%",
                f"- **Mean latency:** {synthesis.mean_latency_ms:.1f} ms (tokens: prompt=`{synthesis.total_prompt_tokens}`, output=`{synthesis.total_output_tokens}`)",
                "",
            ]
        )
        for s in synthesis.samples[:3]:
            lines.append(
                f"- **`{s['query_id']}`** (grounded=`{s['grounded']}`, cited=`{', '.join(s['cited_dates'])}`): {s['summary_pl']}"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Oil Quant Semantic RAG retrieval and grounding.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument(
        "--mode",
        choices=("lexical", "all"),
        default=None,
        help="Evaluation mode (default: 'all' if GEMINI_API_KEY is set, else 'lexical').",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    )
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--synthesis-snapshots", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--max-leakage-rate", type=float, default=0.0)
    parser.add_argument("--min-mrr", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus, hash_to_id = build_corpus_from_golden(args.dataset)
    queries = load_rag_queries(args.queries)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    mode = args.mode or ("all" if api_key else "lexical")
    if mode == "all" and not api_key:
        print("ERROR: GEMINI_API_KEY is required for --mode all.", file=sys.stderr)
        return 2

    reports: list[RetrievalModeReport] = [
        evaluate_retrieval_mode(
            mode_name="Lexical Token Overlap (Baseline)",
            retrieval_mode="lexical",
            queries=queries,
            corpus=corpus,
            hash_to_id=hash_to_id,
            pass_metadata=False,
        )
    ]

    synthesis_summary: SynthesisEvalSummary | None = None
    if mode == "all":
        cfg = EngineConfig(
            gemini_api_key=api_key,
            gemini_model=args.model,
            gemini_embedding_model=args.embedding_model,
            embedding_dim=args.embedding_dim,
        )
        embed_client = GeminiEmbeddingClient(config=cfg)

        t_emb0 = time.perf_counter()
        doc_texts = [format_catalyst_for_embedding(c) for c in corpus]
        doc_vecs = embed_client.embed_documents(doc_texts)
        cand_map = {c.headline_hash: vec for c, vec in zip(corpus, doc_vecs)}

        q_vecs: dict[str, np.ndarray] = {}
        for q in queries:
            qv = embed_client.embed_query(q.query_text)
            if qv is not None:
                q_vecs[q.id] = qv
        emb_ms = (time.perf_counter() - t_emb0) * 1000.0

        # Estimate ~35 tokens per headline for embedding cost projection
        approx_tokens_100 = 100 * 35
        est_cost_100 = (approx_tokens_100 / 1_000_000.0) * EMBEDDING_COST_PER_1M_TOKENS

        reports.append(
            evaluate_retrieval_mode(
                mode_name=f"Dense Semantic ({args.embedding_model}, {args.embedding_dim}d)",
                retrieval_mode="semantic",
                queries=queries,
                corpus=corpus,
                hash_to_id=hash_to_id,
                candidate_embeddings=cand_map,
                query_embeddings=q_vecs,
                pass_metadata=False,
                embed_latency_ms=emb_ms,
                est_embed_cost_per_100=est_cost_100,
            )
        )
        reports.append(
            evaluate_retrieval_mode(
                mode_name=f"Hybrid (Semantic + Lexical + Catalyst)",
                retrieval_mode="hybrid",
                queries=queries,
                corpus=corpus,
                hash_to_id=hash_to_id,
                candidate_embeddings=cand_map,
                query_embeddings=q_vecs,
                pass_metadata=True,
                embed_latency_ms=emb_ms,
                est_embed_cost_per_100=est_cost_100,
            )
        )

        if args.synthesis_snapshots > 0:
            synthesis_summary = evaluate_live_synthesis(
                api_key=api_key,
                model_name=args.model,
                corpus=corpus,
                queries=queries,
                candidate_embeddings=cand_map,
                query_embeddings=q_vecs,
                num_snapshots=args.synthesis_snapshots,
            )

    md_report = render_rag_markdown(reports, synthesis_summary, args.queries, len(corpus))
    if not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        md_path = args.output_dir / "latest_rag_report.md"
        json_path = args.output_dir / "latest_rag_eval.json"
        md_path.write_text(md_report, encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "reports": [asdict(r) for r in reports],
                    "synthesis": asdict(synthesis_summary) if synthesis_summary else None,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved RAG report -> {md_path}")
        print(f"Saved RAG JSON   -> {json_path}")

    print("\n=== RAG Retrieval Summary ===")
    for r in reports:
        print(
            f"- {r.mode_name}: P@3={r.precision_at_3:.3f}, R@5={r.recall_at_5:.3f}, "
            f"MRR={r.mrr:.3f}, nDCG@5={r.ndcg_at_5:.3f}, top1={r.top1_hit_rate*100:.1f}%, "
            f"leakage={r.leakage_count}"
        )
    if synthesis_summary is not None:
        print(
            f"- Grounded RAG Synthesis: pass={synthesis_summary.grounding_pass_count}/{synthesis_summary.num_snapshots}, "
            f"hallucinated_dates={synthesis_summary.hallucinated_date_count}, "
            f"polish={synthesis_summary.polish_pass_rate*100:.1f}%, "
            f"mean_latency={synthesis_summary.mean_latency_ms:.0f}ms"
        )

    exit_code = 0
    for r in reports:
        if r.leakage_rate > args.max_leakage_rate:
            print(
                f"GATE FAILED: {r.mode_name} leakage_rate={r.leakage_rate:.4f} > {args.max_leakage_rate:.4f}",
                file=sys.stderr,
            )
            exit_code = 1
    if args.min_mrr is not None and reports[-1].mrr < args.min_mrr:
        print(
            f"GATE FAILED: {reports[-1].mode_name} MRR={reports[-1].mrr:.3f} < {args.min_mrr:.3f}",
            file=sys.stderr,
        )
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
