"""Zero-dependency CLI for RAG Evaluation & Hallucination Gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from rag_eval_gate.scorecard import SuiteScorecard, evaluate_suite, export_csv, export_json, export_markdown
from rag_eval_gate.store import EvalCorpusStore
from rag_eval_gate.verifier import evaluate_case

DEMO_CORPUS: list[dict[str, str]] = [
    {
        "doc_id": "POL-GDPR-2026",
        "section": "art-33",
        "title": "Breach Notification SLA",
        "content": (
            "Under GDPR Article 33, processors using Supabase Row Level Security must notify "
            "the data controller within 72 hours of confirming a personal data breach affecting EU records."
        ),
    },
    {
        "doc_id": "OPS-PROFIT-2026",
        "section": "sec-2.1",
        "title": "Marketplace Margin & Return Reserve",
        "content": (
            "ShopProfitLabs catalog pricing reserves 12% for marketplace commission and 4% for return allowance. "
            "Standard payouts settle in EUR via SEPA within 5 business days; wire transfers below 250 EUR are not allowed."
        ),
    },
]

DEMO_EVAL_CASES: list[dict[str, str]] = [
    {
        "case_id": "demo-pass-gdpr",
        "question": "How quickly must a GDPR breach be reported when using Supabase?",
        "answer": (
            "Confirmed personal data breaches on Supabase Row Level Security must be reported to the "
            "controller within 72 hours under GDPR [POL-GDPR-2026#art-33]."
        ),
        "expected_verdict": "PASS",
    },
    {
        "case_id": "demo-abstain-missing-policy",
        "question": "What is the warranty window for quantum hardware HSM keys in Antarctica?",
        "answer": "INSUFFICIENT_EVIDENCE: No verified section in the indexed corpus covers that warranty.",
        "expected_verdict": "ABSTAIN",
    },
    {
        "case_id": "demo-blocked-hallucination",
        "question": "What is the ShopProfitLabs marketplace commission and payout rule?",
        "answer": (
            "ShopProfitLabs charges a 19% commission on Oracle Cloud and pays out 250 USD via HIPAA wire [OPS-PROFIT-2026#sec-2.1]."
        ),
        "expected_verdict": "HALLUCINATION_BLOCKED",
    },
]


def _load_json_records(path: Path, key: str | None = None) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        return []
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in stripped.splitlines() if line.strip()]
    else:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and key and key in parsed:
            records = parsed[key]
        elif isinstance(parsed, list):
            records = parsed
        else:
            raise ValueError(f"Expected JSON array or object containing '{key}' in {path}")
    if not isinstance(records, list):
        raise ValueError(f"Expected list of objects in {path}")
    return records


def run_demo() -> SuiteScorecard:
    """Execute the zero-side-effect in-memory demo showcasing PASS, ABSTAIN, and HALLUCINATION_BLOCKED."""
    with EvalCorpusStore(":memory:") as store:
        store.ingest_chunks(DEMO_CORPUS)
        return evaluate_suite(
            store,
            DEMO_EVAL_CASES,
            suite_name="kiberlabs-rag-gate-demo",
            run_id="demo-run-01",
        )


def _write_optional(path_str: str | None, content: str) -> None:
    if path_str:
        out = Path(path_str)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-gate",
        description="Deterministic RAG Evaluation & Hallucination Gate (SQLite WAL + FTS5).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in in-memory demo showing PASS, ABSTAIN, and HALLUCINATION_BLOCKED.",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite WAL path (default: :memory:).")
    parser.add_argument("--corpus", help="Path to corpus JSON/JSONL file.")
    parser.add_argument("--eval-set", help="Path to evaluation set JSON/JSONL file.")
    parser.add_argument("--verify-json", help="Inline JSON object with question and answer to verify.")
    parser.add_argument("--suite-name", default="rag-eval-suite", help="Scorecard suite name.")
    parser.add_argument("--run-id", default=None, help="Optional run_id to persist scorecard in SQLite.")
    parser.add_argument("--min-overlap", type=float, default=0.25, help="Minimum lexical overlap (0.0-1.0).")
    parser.add_argument("--format", choices=("json", "markdown", "csv"), default="json", help="Stdout format.")
    parser.add_argument("--export-json", help="Optional path to write JSON scorecard.")
    parser.add_argument("--export-md", help="Optional path to write Markdown scorecard.")
    parser.add_argument("--export-csv", help="Optional path to write CSV scorecard.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.demo:
            scorecard = run_demo()
        elif args.verify_json:
            payload = json.loads(args.verify_json)
            if not isinstance(payload, dict):
                raise ValueError("--verify-json must decode to a JSON object")
            with EvalCorpusStore(args.db) as store:
                if args.corpus:
                    store.ingest_chunks(_load_json_records(Path(args.corpus), key="chunks"))
                res = evaluate_case(
                    store,
                    str(payload.get("question", "")),
                    str(payload.get("answer", "")),
                    case_id=str(payload.get("case_id", "verify-1")),
                    expected_verdict=payload.get("expected_verdict"),
                    min_overlap=args.min_overlap,
                )
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
                return 0 if res.verdict != "HALLUCINATION_BLOCKED" else 1
        elif args.eval_set:
            cases = _load_json_records(Path(args.eval_set), key="cases")
            with EvalCorpusStore(args.db) as store:
                if args.corpus:
                    store.ingest_chunks(_load_json_records(Path(args.corpus), key="chunks"))
                scorecard = evaluate_suite(
                    store,
                    cases,
                    suite_name=args.suite_name,
                    min_overlap=args.min_overlap,
                    run_id=args.run_id,
                )
        elif args.corpus:
            with EvalCorpusStore(args.db) as store:
                chunks = store.ingest_chunks(_load_json_records(Path(args.corpus), key="chunks"))
                print(json.dumps({"ingested_chunks": len(chunks), "total_chunks": store.chunk_count()}, indent=2))
                return 0
        else:
            parser.print_help(sys.stderr)
            return 2

        json_out = export_json(scorecard)
        md_out = export_markdown(scorecard)
        csv_out = export_csv(scorecard)
        _write_optional(args.export_json, json_out)
        _write_optional(args.export_md, md_out)
        _write_optional(args.export_csv, csv_out)

        if args.format == "markdown":
            print(md_out, end="")
        elif args.format == "csv":
            print(csv_out, end="")
        else:
            print(json_out)
        return 0
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
