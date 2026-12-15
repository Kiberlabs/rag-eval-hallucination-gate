# KiberLabs - RAG Evaluation & Hallucination Gate

[![CI](https://github.com/Kiberlabs/rag-eval-hallucination-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiberlabs/rag-eval-hallucination-gate/actions/workflows/ci.yml)
[![Run on Apify Store](https://img.shields.io/badge/Run%20on-Apify%20Store-00C27A)](https://apify.com/amagalhaes/rag-citation-hallucination-gate)
[![MCP Server](https://img.shields.io/badge/MCP-Deterministic%20Gates-1F6FEB)](https://github.com/Kiberlabs/mcp-deterministic-gates)

> **Cloud Pay-Per-Event API & MCP:** Run this gate directly on [Apify Store (`amagalhaes/rag-citation-hallucination-gate`)](https://apify.com/amagalhaes/rag-citation-hallucination-gate) or connect it to Claude Desktop / Cursor via [`Kiberlabs/mcp-deterministic-gates`](https://github.com/Kiberlabs/mcp-deterministic-gates).

A deterministic **Python 3.11+ RAG evaluation harness and inline citation hallucination gate** built with zero external runtime dependencies (`stdlib` + SQLite `WAL` + `FTS5`).

Before a RAG chatbot or knowledge assistant ships an answer to a customer, `rag-eval-hallucination-gate` indexes the authoritative corpus into concurrent **SQLite (`WAL` + `FTS5`)**, verifies every inline `[doc_id#section]` citation against persisted source sections, detects unsupported numbers, currencies, dates, normative standards, entities, polarity contradictions, and mixed-script homoglyph spoofing, and emits a deterministic verdict: **`PASS`**, **`ABSTAIN`**, or **`HALLUCINATION_BLOCKED`**, with JSON, Markdown, and formula-safe CSV scorecard exports.

> **Public Evaluation Sandbox & Scope Note:** This repository contains the open Python standard-library verification engine, deterministic CLI/eval-set runner, and `pytest` suite operating on synthetic compliance, Supabase, and e-commerce fixtures (`data/sample_*`) under the [MIT License](LICENSE). Production connectors (live Supabase/pgvector pipelines, multi-tenant FastAPI gateways, LLM-as-judge sidecars, and client deployment manifests) are maintained in **KiberLabs Private Enterprise Repositories** under client SOW.

---

## Architecture

```mermaid
flowchart LR
    Corpus["JSON / JSONL Corpus"] --> Store[("SQLite WAL + FTS5\n(busy_timeout=5000 + Triggers)")]
    EvalSet["RAG Question & Answer\n(EN / ES)"] --> Cit["[doc_id#section] Verifier\n& Homoglyph Guard"]
    Store <--> Cit
    Cit --> Claims["Unsupported Number, Currency,\nDate, Norm-Tag & Entity Detector"]
    Claims --> Pol["Polarity & Lexical\nFaithfulness Gate"]
    Pol --> Out["Verdict: PASS | ABSTAIN |\nHALLUCINATION_BLOCKED"]
    Out --> Export["JSON / Markdown / Safe CSV\nScorecard & Run Ledger"]
```

## Key Engineering Highlights

- **Hardened SQLite WAL & FTS5 Index:** Sets `PRAGMA busy_timeout=5000` before checking/enabling `PRAGMA journal_mode=WAL`, retries lock contention with jitter, closes handles cleanly on every exception path (preventing Windows `WinError 32` under 16-thread concurrency), and uses external-content `FTS5` (`unicode61 remove_diacritics 2`) with sanitized query tokenization.
- **Inline `[doc_id#section]` Citation Faithfulness:** Confirms every cited `[doc_id#section]` exists in the indexed SQLite corpus, rejects malformed or unanchored citations, and checks sentence-level grounding.
- **Unsupported Numerical, Currency, Date, Norm-Tag & Entity Detector:** Canonicalizes EU (`1.250,50 EUR`) and US (`$2,400.00`) numbers, percentages, ISO dates, normative standards (`ISO 27001`, `GDPR`, `HIPAA`, `SOC 2`), asset/fault tags (`CNC-402`, `E-404`), and proper entities, blocking any claim absent from the cited source chunk.
- **Adversarial & Contradiction Guardrails:** Catches direct negation/affirmation polarity flips (`not allowed` vs `allowed`), mixed-script homoglyph spoofing, FTS5 boolean operator injection, and OWASP CSV formula injection (`=`, `+`, `-`, `@`) on scorecard exports.
- **Zero-Token CI Gate:** Runs deterministically in milliseconds with zero LLM API calls or external dependencies, exporting JSON, Markdown, and CSV scorecards.

---

## Quickstart

```bash
# 1. Run the automated pytest verification suite
python -m pytest -v

# 2. Run the zero-side-effect built-in demo (PASS + ABSTAIN + HALLUCINATION_BLOCKED)
PYTHONPATH=src python -m rag_eval_gate.cli --demo

# 3. Evaluate a full corpus + eval set and export JSON / Markdown scorecards
PYTHONPATH=src python -m rag_eval_gate.cli \
  --corpus data/sample_corpus.json \
  --eval-set data/sample_eval_set.json \
  --format markdown
```

### Sample Output (`--demo`)

```json
{
  "suite_name": "kiberlabs-rag-gate-demo",
  "total_cases": 3,
  "pass_count": 1,
  "abstain_count": 1,
  "blocked_count": 1,
  "expected_evaluated": 3,
  "expected_matches": 3,
  "expected_match_rate": 1.0,
  "avg_faithfulness": 0.6667
}
```

---

## Project Layout

```text
rag-eval-hallucination-gate/
├── .github/workflows/ci.yml        # Python 3.11 / 3.12 GitHub Actions CI matrix
├── .gitignore
├── LICENSE                         # MIT License
├── pyproject.toml                  # Zero-dependency Python 3.11+ package & pytest config
├── README.md                       # Architecture overview, quickstart & sample output
├── data/
│   ├── sample_corpus.json          # Synthetic GDPR, Supabase & e-commerce corpus
│   └── sample_eval_set.json        # Curated PASS / ABSTAIN / HALLUCINATION_BLOCKED set
├── src/rag_eval_gate/
│   ├── __init__.py                 # Public package exports
│   ├── __main__.py                 # Module runner entry point
│   ├── store.py                    # Hardened SQLite WAL + FTS5 corpus & run ledger
│   ├── verifier.py                 # Citation, number/entity/norm-tag, polarity & lexical verifier
│   ├── scorecard.py                # Suite evaluator & JSON / Markdown / safe CSV exporters
│   └── cli.py                      # Deterministic CLI (--demo, eval, verify)
└── tests/
    ├── test_store_wal.py           # WAL PRAGMA order, FTS5 sync, 16-thread stress & injection tests
    ├── test_verifier.py            # Category-Partition, BVA, Pairwise & adversarial verification tests
    ├── test_scorecard_export.py    # Scorecard aggregation, JSON/MD/CSV & formula injection tests
    └── test_e2e_cli.py             # Tier 1-4 subprocess CLI & SQLite persistence E2E tests
```

---

## License

[MIT](LICENSE) - Built by **KiberLabs Engineering** (*AI & Python Automation Studio*).
