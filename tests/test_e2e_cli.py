from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rag_eval_gate.cli", *args],
        cwd=str(cwd),
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        shell=False,
        check=False,
    )


def test_t1_cli_demo_deterministic_and_zero_side_effects(tmp_path: Path) -> None:
    r1 = _run_cli(["--demo"], cwd=tmp_path)
    r2 = _run_cli(["--demo"], cwd=tmp_path)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert list(tmp_path.iterdir()) == []

    p1 = json.loads(r1.stdout)
    p2 = json.loads(r2.stdout)
    assert p1["total_cases"] == 3
    assert p1["pass_count"] == 1
    assert p1["abstain_count"] == 1
    assert p1["blocked_count"] == 1
    assert p1["expected_match_rate"] == 1.0
    assert [x["verdict"] for x in p1["results"]] == [
        "PASS",
        "ABSTAIN",
        "HALLUCINATION_BLOCKED",
    ]
    assert [x["verdict"] for x in p2["results"]] == [x["verdict"] for x in p1["results"]]


def test_t2_cli_eval_sample_files_and_exports(tmp_path: Path) -> None:
    corpus = REPO_ROOT / "data" / "sample_corpus.json"
    eval_set = REPO_ROOT / "data" / "sample_eval_set.json"
    out_json = tmp_path / "out" / "scorecard.json"
    out_md = tmp_path / "out" / "scorecard.md"
    out_csv = tmp_path / "out" / "scorecard.csv"

    res = _run_cli(
        [
            "--corpus",
            str(corpus),
            "--eval-set",
            str(eval_set),
            "--format",
            "markdown",
            "--export-json",
            str(out_json),
            "--export-md",
            str(out_md),
            "--export-csv",
            str(out_csv),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert "# RAG Hallucination Gate Scorecard" in res.stdout
    assert out_json.exists() and out_md.exists() and out_csv.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_cases"] == 5
    assert data["expected_matches"] == 5


def test_t3_cli_jsonl_ingest_and_persistent_wal_run(tmp_path: Path) -> None:
    db_path = tmp_path / "gate.db"
    corpus_jsonl = tmp_path / "corpus.jsonl"
    eval_jsonl = tmp_path / "eval.jsonl"
    corpus_jsonl.write_text(
        json.dumps({
            "doc_id": "KB-1",
            "section": "sec-1",
            "title": "API Rate Limit",
            "content": "FastAPI gateway allows 120 requests per minute per tenant.",
        }) + "\n",
        encoding="utf-8",
    )
    eval_jsonl.write_text(
        json.dumps({
            "case_id": "rate-ok",
            "question": "What is the API rate limit?",
            "answer": "FastAPI gateway allows 120 requests per minute [KB-1#sec-1].",
            "expected_verdict": "PASS",
        }) + "\n",
        encoding="utf-8",
    )

    ingest = _run_cli(["--db", str(db_path), "--corpus", str(corpus_jsonl)], cwd=tmp_path)
    assert ingest.returncode == 0, ingest.stderr
    assert json.loads(ingest.stdout)["ingested_chunks"] == 1

    ev = _run_cli(
        ["--db", str(db_path), "--eval-set", str(eval_jsonl), "--run-id", "ci-run-1"],
        cwd=tmp_path,
    )
    assert ev.returncode == 0, ev.stderr
    payload = json.loads(ev.stdout)
    assert payload["pass_count"] == 1


def test_t4_cli_verify_json_pass_and_blocked_exit_codes(tmp_path: Path) -> None:
    corpus = REPO_ROOT / "data" / "sample_corpus.json"
    ok_res = _run_cli(
        [
            "--corpus",
            str(corpus),
            "--verify-json",
            json.dumps({
                "question": "SLA?",
                "answer": "Processors using Supabase notify within 72 hours under GDPR [POL-GDPR-2026#art-33].",
            }),
        ],
        cwd=tmp_path,
    )
    bad_res = _run_cli(
        [
            "--corpus",
            str(corpus),
            "--verify-json",
            json.dumps({
                "question": "SLA?",
                "answer": "Processors notify within 24 hours [POL-GDPR-2026#art-33].",
            }),
        ],
        cwd=tmp_path,
    )
    assert ok_res.returncode == 0
    assert json.loads(ok_res.stdout)["verdict"] == "PASS"
    assert bad_res.returncode == 1
    assert json.loads(bad_res.stdout)["verdict"] == "HALLUCINATION_BLOCKED"


def test_t4_cli_error_paths_exit_2(tmp_path: Path) -> None:
    no_args = _run_cli([], cwd=tmp_path)
    bad_json = _run_cli(["--verify-json", "{invalid"], cwd=tmp_path)
    missing_file = _run_cli(["--eval-set", str(tmp_path / "missing.json")], cwd=tmp_path)
    assert no_args.returncode == 2
    assert bad_json.returncode == 2
    assert missing_file.returncode == 2


def test_t4_cli_csv_format_output(tmp_path: Path) -> None:
    res = _run_cli(["--demo", "--format", "csv"], cwd=tmp_path)
    assert res.returncode == 0
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("case_id,verdict,")
