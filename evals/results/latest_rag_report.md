# Oil Quant Semantic RAG — Retrieval & Grounding Evaluation

- **Corpus:** 76 scored oil headlines (`golden_headlines.jsonl`)
- **Queries:** 20 paraphrase/synonym queries (`rag_queries.jsonl`) with strict `before_market_date` cutoffs

## Retrieval Comparison

| Mode | Precision@3 | Recall@5 | MRR | nDCG@5 | Top-1 Hit | Lookahead Leakage | Est. Embed Cost / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lexical Token Overlap (Baseline)** | 0.400 | 0.767 | 0.892 | 0.754 | 80.0% | 0.0% (0) | $0.00000 |
| **Dense Semantic (gemini-embedding-001, 768d)** | 0.567 | 0.946 | 1.000 | 0.935 | 100.0% | 0.0% (0) | $0.00052 |
| **Hybrid (Semantic + Lexical + Catalyst)** | 0.633 | 0.958 | 1.000 | 0.963 | 100.0% | 0.0% (0) | $0.00052 |

## Paraphrase Wins (Dense Semantic (gemini-embedding-001, 768d) vs. Lexical Token Overlap (Baseline))

| Query ID | Paraphrase Query | Lexical MRR | Semantic MRR | Semantic Top-1 |
| :--- | :--- | :---: | :---: | :--- |
| `rag_q04` | North Sea oilfield suffers electrical failure halting Norwegian barrels | 0.500 | **1.000** | `core_sc_07` |
| `rag_q05` | Cartel members pump well over agreed production limits for consecutive months | 0.333 | **1.000** | `hard_09` |
| `rag_q19` | Stronger U.S. currency and climbing bond yields pressure dollar-priced commodities | 0.500 | **1.000** | `core_usd_02` |
| `rag_q20` | Federal Reserve lowers interest rates and softens policy stance, weakening the greenback | 0.500 | **1.000** | `core_usd_03` |

## Grounded Polish RAG Synthesis Check

- **Snapshots tested:** 5
- **Grounded LLM pass rate:** 3/5 (60.0%)
- **Hallucinated dates:** 0
- **Polish compliance:** 100.0%
- **Mean latency:** 2888.1 ms (tokens: prompt=`1907`, output=`434`)

- **`rag_q01`** (grounded=`True`, cited=`2025-04-11, 2025-08-19, 2026-02-06`): Najbliższe podobne reżimy rynkowe (2025-04-11, 2025-08-19, 2026-02-06) przynosiły średnio +0.97% zmiany WTI w ciągu kolejnych 5 sesji.
- **`rag_q02`** (grounded=`True`, cited=`2025-04-11, 2025-08-19, 2026-02-06`): Najbliższe podobne reżimy rynkowe (2025-04-11, 2025-08-19, 2026-02-06) przynosiły średnio +0.97% zmiany WTI w ciągu kolejnych 5 sesji.
- **`rag_q03`** (grounded=`True`, cited=`2025-04-11, 2026-02-06, 2025-08-19`): Historyczne analogie z 2025-04-11 oraz 2026-02-06 wskazują na przewagę wzrostowych scenariuszy dla ropy WTI w krótkim terminie. Mimo mieszanych wyników z 2025-08-19, obecne prognozy ilościowe sugerują kontynuację trendu wzrostowego w horyzoncie 5 i 10 dni.
