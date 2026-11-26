"""Suite evaluation, metrics aggregation, and JSON/Markdown/CSV scorecard exports."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from typing import Any, Sequence
import unicodedata

from rag_eval_gate.store import EvalCorpusStore
from rag_eval_gate.verifier import EvalCaseResult, Verdict, evaluate_case

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


@dataclass(frozen=True, slots=True)
class SuiteScorecard:
    """Aggregated scorecard across an evaluation suite."""

    suite_name: str
    generated_at: str
    total_cases: int
    pass_count: int
    abstain_count: int
    blocked_count: int
    expected_evaluated: int
    expected_matches: int
    expected_match_rate: float
    avg_faithfulness: float
    results: tuple[EvalCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "generated_at": self.generated_at,
            "total_cases": self.total_cases,
            "pass_count": self.pass_count,
            "abstain_count": self.abstain_count,
            "blocked_count": self.blocked_count,
            "expected_evaluated": self.expected_evaluated,
            "expected_matches": self.expected_matches,
            "expected_match_rate": self.expected_match_rate,
            "avg_faithfulness": self.avg_faithfulness,
            "results": [r.to_dict() for r in self.results],
        }


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection payloads (OWASP CSV injection)."""
    text = "" if value is None else str(value)
    nfkc = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf").lstrip()
    if text.startswith(_CSV_FORMULA_PREFIXES) or stripped.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{text}"
    return text


def evaluate_suite(
    store: EvalCorpusStore,
    cases: Sequence[dict[str, Any]],
    *,
    suite_name: str = "rag-eval-suite",
    min_overlap: float = 0.25,
    run_id: str | None = None,
) -> SuiteScorecard:
    """Evaluate a sequence of test cases against the corpus store."""
    results: list[EvalCaseResult] = []
    pass_count = 0
    abstain_count = 0
    blocked_count = 0
    expected_evaluated = 0
    expected_matches = 0
    faithfulness_sum = 0.0

    for idx, case in enumerate(cases, start=1):
        case_id = str(case.get("case_id") or f"case-{idx:03d}")
        question = str(case.get("question") or "")
        answer = str(case.get("answer") or "")
        expected_raw = case.get("expected_verdict")
        result = evaluate_case(
            store,
            question,
            answer,
            case_id=case_id,
            expected_verdict=expected_raw,
            min_overlap=min_overlap,
        )
        results.append(result)
        faithfulness_sum += result.faithfulness_score
        if result.verdict == Verdict.PASS:
            pass_count += 1
        elif result.verdict == Verdict.ABSTAIN:
            abstain_count += 1
        else:
            blocked_count += 1
        if result.verdict_match is not None:
            expected_evaluated += 1
            if result.verdict_match:
                expected_matches += 1

    total = len(results)
    avg_faithfulness = round(faithfulness_sum / total, 4) if total else 0.0
    match_rate = round(expected_matches / expected_evaluated, 4) if expected_evaluated else 1.0
    scorecard = SuiteScorecard(
        suite_name=suite_name,
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        pass_count=pass_count,
        abstain_count=abstain_count,
        blocked_count=blocked_count,
        expected_evaluated=expected_evaluated,
        expected_matches=expected_matches,
        expected_match_rate=match_rate,
        avg_faithfulness=avg_faithfulness,
        results=tuple(results),
    )
    if run_id is not None:
        store.record_eval_run(run_id, suite_name, scorecard.to_dict())
    return scorecard


def export_json(scorecard: SuiteScorecard) -> str:
    """Render deterministic indented JSON scorecard."""
    return json.dumps(scorecard.to_dict(), indent=2, ensure_ascii=False)


def export_markdown(scorecard: SuiteScorecard) -> str:
    """Render human-readable Markdown scorecard table."""
    lines = [
        f"# RAG Hallucination Gate Scorecard - {scorecard.suite_name}",
        "",
        f"- **Generated (UTC):** `{scorecard.generated_at}`",
        f"- **Total Cases:** `{scorecard.total_cases}` (`PASS={scorecard.pass_count}`, `ABSTAIN={scorecard.abstain_count}`, `HALLUCINATION_BLOCKED={scorecard.blocked_count}`)",
        f"- **Average Faithfulness:** `{scorecard.avg_faithfulness:.4f}`",
        f"- **Expected Verdict Accuracy:** `{scorecard.expected_matches}/{scorecard.expected_evaluated}` (`{scorecard.expected_match_rate:.2%}`)",
        "",
        "| Case ID | Verdict | Expected | Match | Faithfulness | Citations | Violations |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for res in scorecard.results:
        exp_str = res.expected_verdict.value if res.expected_verdict else "-"
        match_str = "YES" if res.verdict_match is True else ("NO" if res.verdict_match is False else "-")
        cits = ", ".join(res.cited_refs) if res.cited_refs else "-"
        viols = ", ".join(v.code for v in res.violations) if res.violations else "NONE"
        safe_id = res.case_id.replace("|", "\\|")
        lines.append(
            f"| `{safe_id}` | `{res.verdict.value}` | `{exp_str}` | `{match_str}` | `{res.faithfulness_score:.2f}` | {cits} | `{viols}` |"
        )
    return "\n".join(lines) + "\n"


def export_csv(scorecard: SuiteScorecard) -> str:
    """Render RFC-4180 CSV scorecard with formula-injection neutralization."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "case_id",
        "verdict",
        "expected_verdict",
        "verdict_match",
        "faithfulness_score",
        "cited_refs",
        "violation_codes",
        "question",
    ])
    for res in scorecard.results:
        writer.writerow([
            sanitize_csv_cell(res.case_id),
            res.verdict.value,
            res.expected_verdict.value if res.expected_verdict else "",
            "" if res.verdict_match is None else str(res.verdict_match),
            f"{res.faithfulness_score:.4f}",
            sanitize_csv_cell(";".join(res.cited_refs)),
            sanitize_csv_cell(";".join(v.code for v in res.violations)),
            sanitize_csv_cell(res.question),
        ])
    return buf.getvalue()
