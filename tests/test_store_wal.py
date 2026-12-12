from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile

import pytest

from rag_eval_gate.store import (
    EvalCorpusStore,
    sanitize_fts_query,
    validate_identifier,
)


def test_wal_mode_and_busy_timeout_configured(tmp_path: Path) -> None:
    db_path = tmp_path / "gate.db"
    with EvalCorpusStore(db_path) as store:
        conn = store._require_conn()
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        timeout = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert mode == "wal"
        assert timeout >= 5000


def test_temporary_directory_cleanup_zero_winerror32() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "ephemeral.db"
        with EvalCorpusStore(db_path) as store:
            store.upsert_chunk("DOC-1", "sec-1", "Clean handle closure on Windows.")
            assert store.chunk_count() == 1
    assert not Path(tmpdir).exists()


def test_upsert_idempotent_and_fts_triggers_sync(tmp_path: Path) -> None:
    db_path = tmp_path / "sync.db"
    with EvalCorpusStore(db_path) as store:
        c1 = store.upsert_chunk("POL-1", "art-1", "Original keyword alpha.", title="Policy One")
        c2 = store.upsert_chunk("POL-1", "art-1", "Updated keyword omega.", title="Policy One")
        assert store.chunk_count() == 1
        assert c1.sha256 != c2.sha256
        assert store.search_corpus("alpha") == []
        hits = store.search_corpus("omega")
        assert len(hits) == 1
        assert hits[0].chunk.ref == "[POL-1#art-1]"


def test_batch_ingest_atomic_rollback_on_invalid_chunk(tmp_path: Path) -> None:
    db_path = tmp_path / "atomic.db"
    with EvalCorpusStore(db_path) as store:
        with pytest.raises(ValueError):
            store.ingest_chunks([
                {"doc_id": "DOC-1", "section": "s1", "content": "Valid section."},
                {"doc_id": "DOC-2", "section": "s2", "content": "   "},
            ])
        assert store.chunk_count() == 0


def test_bilingual_accent_insensitive_fts_search() -> None:
    with EvalCorpusStore(":memory:") as store:
        store.upsert_chunk(
            "SLA-ES-1",
            "sec-2",
            "Notificación automática de incidencias críticas en 15 minutos.",
            title="Protocolo ES",
        )
        hits = store.search_corpus("notificacion automatica criticas")
        assert len(hits) == 1
        assert hits[0].chunk.doc_id == "SLA-ES-1"


@pytest.mark.parametrize(
    "doc_id,valid",
    [
        ("A", True),
        ("A" * 64, True),
        ("A" * 65, False),
        ("", False),
        ("-bad", False),
        ("DOC\x001", False),
        ("DOC_А", False),  # Cyrillic 'А' homoglyph
        ("DOC 1", False),
    ],
)
def test_identifier_bva_and_validation(doc_id: str, valid: bool) -> None:
    if valid:
        assert validate_identifier(doc_id, "doc_id") == doc_id
    else:
        with pytest.raises(ValueError):
            validate_identifier(doc_id, "doc_id")


def test_null_byte_guards() -> None:
    with pytest.raises(ValueError):
        EvalCorpusStore("bad\x00.db")
    with EvalCorpusStore(":memory:") as store:
        with pytest.raises(ValueError):
            store.upsert_chunk("DOC-1", "s1", "hello\x00world")
        with pytest.raises(ValueError):
            store.upsert_chunk("DOC-1", "s1", "valid", title="bad\x00title")
        with pytest.raises(ValueError):
            store.search_corpus("hello\x00world")


@pytest.mark.parametrize(
    "malicious_query",
    [
        "",
        "   ",
        "*",
        "AND OR NOT NEAR",
        'doc_id:secret OR "1=1"--',
        "(((*^^^)))",
        "'; DROP TABLE corpus_chunks; --",
        "near/5 (test OR *)",
    ],
)
def test_fts5_and_sql_injection_payloads_safe(malicious_query: str) -> None:
    with EvalCorpusStore(":memory:") as store:
        store.upsert_chunk("POL-1", "sec-1", "Normal retention window is 30 days.")
        hits = store.search_corpus(malicious_query)
        assert isinstance(hits, list)
        assert store.chunk_count() == 1


def test_sanitize_fts_query_strips_reserved_and_caps_tokens() -> None:
    many = " ".join(f"tok{i}" for i in range(50))
    tokens = sanitize_fts_query(f"AND OR NOT NEAR {many}")
    assert "and" not in tokens
    assert "or" not in tokens
    assert len(tokens) == 32


def test_16_thread_wal_concurrency_stress_and_clean_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "concurrent.db"
        with EvalCorpusStore(db_path) as init_store:
            init_store.upsert_chunk("SEED-1", "sec-0", "Seed SLA is 72 hours under GDPR.")

        def worker(idx: int) -> tuple[int, int]:
            with EvalCorpusStore(db_path) as worker_store:
                worker_store.upsert_chunk(
                    f"DOC-{idx}",
                    "sec-1",
                    f"Worker {idx} retention policy is {10 + idx} days under GDPR.",
                    title=f"Worker {idx}",
                )
                hits = worker_store.search_corpus("GDPR retention")
                worker_store.record_eval_run(
                    f"run-{idx}",
                    "stress",
                    {
                        "total_cases": 1,
                        "pass_count": 1,
                        "abstain_count": 0,
                        "blocked_count": 0,
                        "expected_match_rate": 1.0,
                        "avg_faithfulness": 1.0,
                    },
                )
                return idx, len(hits)

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(worker, range(16)))

        assert len(results) == 16
        assert all(hit_count >= 1 for _, hit_count in results)

        with EvalCorpusStore(db_path) as verify_store:
            assert verify_store.chunk_count() == 17
            assert verify_store.get_eval_run("run-15") is not None
    assert not Path(tmpdir).exists()


def test_closed_store_raises_and_context_manager_closes_on_error(tmp_path: Path) -> None:
    db_path = tmp_path / "closed.db"
    with pytest.raises(RuntimeError):
        with EvalCorpusStore(db_path) as store:
            store.upsert_chunk("D1", "s1", "hello")
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        store.chunk_count()


def test_search_limit_zero_returns_empty() -> None:
    with EvalCorpusStore(":memory:") as store:
        store.upsert_chunk("D1", "s1", "hello world")
        assert store.search_corpus("hello", limit=0) == []


def test_search_limit_int64_clamped_no_overflow() -> None:
    with EvalCorpusStore(":memory:") as store:
        store.upsert_chunk("D1", "s1", "GDPR compliance retention policy.")
        hits = store.search_corpus("GDPR", limit=2**63)
        assert len(hits) == 1
        assert hits[0].chunk.doc_id == "D1"


def test_get_chunk_invalid_identifier_returns_none() -> None:
    with EvalCorpusStore(":memory:") as store:
        assert store.get_chunk("INVALID SPACE", "s1") is None
        assert store.get_chunk("D1", "s1\x00bad") is None


def test_get_chunks_batch_and_external_wal_cache_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "batch_cache.db"
    with EvalCorpusStore(db_path) as s1, EvalCorpusStore(db_path) as s2:
        s1.upsert_chunk("DOC-1", "s1", "Retention period is 30 days.", title="Retention")
        batch = s1.get_chunks_batch([("DOC-1", "s1"), ("DOC-1", "missing"), ("BAD ID", "s1")])
        assert batch[("DOC-1", "s1")] is not None
        assert batch[("DOC-1", "missing")] is None
        assert batch[("BAD ID", "s1")] is None

        # Warm s2 cache then update from s1; s2 must observe updated content via PRAGMA data_version
        assert s2.get_chunk("DOC-1", "s1").content == "Retention period is 30 days."
        s1.upsert_chunk("DOC-1", "s1", "Retention period is 60 days.", title="Retention")
        assert s2.get_chunk("DOC-1", "s1").content == "Retention period is 60 days."


def test_get_chunks_batch_preserves_warm_hits_across_cache_eviction() -> None:
    with EvalCorpusStore(":memory:") as store:
        warm = store.upsert_chunk("WARM-DOC", "s0", "Warm cached policy clause.", title="Warm")
        # Ingest >= 256 extra chunks so batch fetch triggers _MAX_CHUNK_CACHE (256) eviction
        extra_pairs = [("WARM-DOC", "s0")]
        records = [
            {
                "doc_id": f"COLD-{idx:03d}",
                "section": "s1",
                "title": "Cold",
                "content": f"Cold chunk content {idx}.",
            }
            for idx in range(260)
        ]
        store.ingest_chunks(records)
        # Re-warm WARM-DOC and clear cache of COLD entries by filling with misses, or directly verify warm + 260 uncached
        store._chunk_cache.clear()
        assert store.get_chunk("WARM-DOC", "s0") == warm
        assert ("WARM-DOC", "s0") in store._chunk_cache
        for idx in range(260):
            extra_pairs.append((f"COLD-{idx:03d}", "s1"))
        batch = store.get_chunks_batch(extra_pairs)
        assert batch[("WARM-DOC", "s0")] == warm
        assert batch[("COLD-259", "s1")] is not None
