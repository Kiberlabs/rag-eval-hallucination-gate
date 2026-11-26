"""Public API for rag-eval-hallucination-gate."""

from __future__ import annotations

from rag_eval_gate.scorecard import (
    SuiteScorecard,
    evaluate_suite,
    export_csv,
    export_json,
    export_markdown,
    sanitize_csv_cell,
)
from rag_eval_gate.store import (
    CorpusChunk,
    EvalCorpusStore,
    SearchHit,
    sanitize_fts_query,
    validate_identifier,
)
from rag_eval_gate.verifier import (
    EvalCaseResult,
    Verdict,
    Violation,
    evaluate_case,
    extract_citations,
    extract_entities,
    extract_normative_tags,
    extract_numbers,
    fold_text,
    normalize_text,
)

__version__ = "0.1.0"

__all__ = [
    "CorpusChunk",
    "EvalCaseResult",
    "EvalCorpusStore",
    "SearchHit",
    "SuiteScorecard",
    "Verdict",
    "Violation",
    "__version__",
    "evaluate_case",
    "evaluate_suite",
    "export_csv",
    "export_json",
    "export_markdown",
    "extract_citations",
    "extract_entities",
    "extract_normative_tags",
    "extract_numbers",
    "fold_text",
    "normalize_text",
    "sanitize_csv_cell",
    "sanitize_fts_query",
    "validate_identifier",
]
