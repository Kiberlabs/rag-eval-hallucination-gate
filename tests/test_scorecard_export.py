from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from rag_eval_gate.scorecard import (
    evaluate_suite,
    export_csv,
    export_json,
    export_markdown,
    sanitize_csv_cell,
)
from rag_eval_gate.store import EvalCorpusStore


def _sample_suite_and_store() -> tuple[EvalCorpusStore, list[dict[str, str]]]:
    store = EvalCorpusStore(":memory:")
    store.ingest_chunks([
        {
            "doc_id": "POL-1",
            "section": "s1",
            "title": "Retention",
            "content": "Logs are retained for 90 days in encrypted PostgreSQL storage.",
        }
    ])
    cases = [
        {
            "case_id": "c-pass",
            "question": "How long are logs retained?",
            "answer": "Logs are retained for 90 days in encrypted PostgreSQL storage [POL-1#s1].",
            "expected_verdict": "PASS",
        },
        {
            "case_id": "c-abstain",
            "question": "What is the CEO salary?",
            "answer": "INSUFFICIENT_EVIDENCE: No verified source covers executive pay.",
            "expected_verdict": "ABSTAIN",
        },
        {
            "case_id": "c-block",
            "question": "How long are logs retained?",
            "answer": "Logs are retained for 180 days in Oracle [POL-1#s1].",
            "expected_verdict": "HALLUCINATION_BLOCKED",
        },
    ]
    return store, cases


def test_evaluate_suite_metrics_and_run_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    with EvalCorpusStore(db_path) as store:
        store.upsert_chunk("POL-1", "s1", "Logs are retained for 90 days in PostgreSQL.")
        _, cases = _sample_suite_and_store()
        scorecard = evaluate_suite(store, cases, suite_name="unit-suite", run_id="run-001")
        assert scorecard.total_cases == 3
        assert scorecard.pass_count == 1
        assert scorecard.abstain_count == 1
        assert scorecard.blocked_count == 1
        assert scorecard.expected_matches == 3
        assert scorecard.expected_match_rate == 1.0
        persisted = store.get_eval_run("run-001")
        assert persisted is not None
        assert persisted["suite_name"] == "unit-suite"
        assert persisted["total_cases"] == 3


def test_evaluate_empty_suite() -> None:
    with EvalCorpusStore(":memory:") as store:
        scorecard = evaluate_suite(store, [], suite_name="empty")
        assert scorecard.total_cases == 0
        assert scorecard.avg_faithfulness == 0.0
        assert scorecard.expected_match_rate == 1.0


def test_export_json_roundtrip() -> None:
    store, cases = _sample_suite_and_store()
    with store:
        scorecard = evaluate_suite(store, cases, suite_name="json-test")
        parsed = json.loads(export_json(scorecard))
        assert parsed["suite_name"] == "json-test"
        assert len(parsed["results"]) == 3
        assert parsed["results"][0]["verdict"] == "PASS"


def test_export_markdown_contains_table_and_escapes_pipes() -> None:
    store, cases = _sample_suite_and_store()
    cases[0]["case_id"] = "case|pipe"
    with store:
        scorecard = evaluate_suite(store, cases, suite_name="md-test")
        md = export_markdown(scorecard)
        assert "# RAG Hallucination Gate Scorecard - md-test" in md
        assert "`case\\|pipe`" in md
        assert "`HALLUCINATION_BLOCKED`" in md


@pytest.mark.parametrize(
    "payload",
    [
        "=cmd|'/C calc'!A0",
        "+SUM(1,2)",
        "-1+1",
        "@SUM(A1:A2)",
        "  =HYPERLINK(\"http://evil.example\")",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
        "\ufeff=1+1",
        "\u200b=1+1",
        "\u00ad=1+1",
        "\uff1d1+1",
    ],
)
def test_csv_formula_injection_neutralized(payload: str) -> None:
    safe = sanitize_csv_cell(payload)
    assert safe.startswith("'")
    with EvalCorpusStore(":memory:") as store:
        scorecard = evaluate_suite(
            store,
            [{"case_id": payload, "question": payload, "answer": "INSUFFICIENT_EVIDENCE"}],
        )
        csv_text = export_csv(scorecard)
        rows = list(csv.reader(io.StringIO(csv_text)))
        assert len(rows) == 2
        assert rows[1][0].startswith("'")
        assert rows[1][7].startswith("'")


def test_csv_safe_normal_text_untouched() -> None:
    assert sanitize_csv_cell("Normal case 123") == "Normal case 123"
    assert sanitize_csv_cell(None) == ""
