"""Hardened SQLite WAL + FTS5 corpus store and evaluation run ledger."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import threading
import time
from typing import Any, Iterator, Sequence
import unicodedata
import weakref

_INIT_MAX_ATTEMPTS = 20
_TX_MAX_ATTEMPTS = 20
_MAX_QUERY_TOKENS = 32
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FTS_RESERVED = frozenset({"and", "or", "not", "near"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS corpus_chunks (
    chunk_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    section TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(doc_id, section)
);

CREATE VIRTUAL TABLE IF NOT EXISTS corpus_chunks_fts USING fts5(
    doc_id,
    section,
    title,
    content,
    content='corpus_chunks',
    content_rowid='chunk_rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS corpus_chunks_ai AFTER INSERT ON corpus_chunks BEGIN
    INSERT INTO corpus_chunks_fts(rowid, doc_id, section, title, content)
    VALUES (new.chunk_rowid, new.doc_id, new.section, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS corpus_chunks_ad AFTER DELETE ON corpus_chunks BEGIN
    INSERT INTO corpus_chunks_fts(corpus_chunks_fts, rowid, doc_id, section, title, content)
    VALUES ('delete', old.chunk_rowid, old.doc_id, old.section, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS corpus_chunks_au AFTER UPDATE ON corpus_chunks BEGIN
    INSERT INTO corpus_chunks_fts(corpus_chunks_fts, rowid, doc_id, section, title, content)
    VALUES ('delete', old.chunk_rowid, old.doc_id, old.section, old.title, old.content);
    INSERT INTO corpus_chunks_fts(rowid, doc_id, section, title, content)
    VALUES (new.chunk_rowid, new.doc_id, new.section, new.title, new.content);
END;

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    pass_count INTEGER NOT NULL,
    abstain_count INTEGER NOT NULL,
    blocked_count INTEGER NOT NULL,
    expected_match_rate REAL NOT NULL,
    avg_faithfulness REAL NOT NULL,
    scorecard_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    """Indexed corpus section with provenance digest."""

    doc_id: str
    section: str
    title: str
    content: str
    sha256: str

    @property
    def ref(self) -> str:
        return f"[{self.doc_id}#{self.section}]"


@dataclass(frozen=True, slots=True)
class SearchHit:
    """FTS5 BM25 corpus search hit."""

    chunk: CorpusChunk
    rank: float


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _safe_close(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def _reject_null_bytes(value: str, field_name: str) -> str:
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain null bytes")
    return value


def validate_identifier(value: str, field_name: str) -> str:
    """Validate doc_id or section against strict ASCII identifier boundaries."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    _reject_null_bytes(value, field_name)
    cleaned = unicodedata.normalize("NFKC", value).strip()
    if not _IDENTIFIER_RE.fullmatch(cleaned):
        raise ValueError(
            f"{field_name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$: {value!r}"
        )
    return cleaned


def sanitize_fts_query(query: str) -> list[str]:
    """Extract safe FTS5 search tokens, neutralizing boolean/syntax injection."""
    if not isinstance(query, str):
        return []
    _reject_null_bytes(query, "query")
    normalized = unicodedata.normalize("NFKC", query)
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", normalized) if not unicodedata.combining(ch)
    ).lower()
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in _FTS_RESERVED or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
        if len(tokens) >= _MAX_QUERY_TOKENS:
            break
    return tokens


def chunk_digest(doc_id: str, section: str, title: str, content: str) -> str:
    payload = f"{doc_id}#{section}\n{title}\n{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class EvalCorpusStore:
    """Thread-safe SQLite WAL + FTS5 corpus and evaluation ledger store."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        raw_path = str(db_path)
        if "\x00" in raw_path:
            raise ValueError("db_path must not contain null bytes")
        self._is_memory = raw_path == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_memory else Path(db_path)
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._tx_depth = 0
        self._conn: sqlite3.Connection | None = self._open_with_retry()
        self._finalizer = weakref.finalize(self, _safe_close, self._conn)

    def _open_with_retry(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        for attempt in range(_INIT_MAX_ATTEMPTS):
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(
                    target,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                # Must set busy_timeout BEFORE checking or switching to WAL.
                conn.execute("PRAGMA busy_timeout=5000;")
                if not self._is_memory:
                    mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                    current_mode = str(mode_row[0]).lower() if mode_row else ""
                    if current_mode != "wal":
                        conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.executescript(SCHEMA_SQL)
                return conn
            except sqlite3.OperationalError as exc:
                _safe_close(conn)
                if _is_lock_error(exc) and attempt < _INIT_MAX_ATTEMPTS - 1:
                    time.sleep(0.015 * (attempt + 1) + random.uniform(0.0, 0.015))
                    continue
                raise
            except Exception:
                _safe_close(conn)
                raise
        raise sqlite3.OperationalError("Failed to initialize SQLite WAL store after retries")

    def __enter__(self) -> EvalCorpusStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._finalizer.detach()
                _safe_close(self._conn)
                self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise RuntimeError("EvalCorpusStore is closed")
        return self._conn

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._require_conn()
            if self._tx_depth > 0:
                yield conn
                return

            begin_stmt = "BEGIN IMMEDIATE;" if write else "BEGIN;"
            for attempt in range(_TX_MAX_ATTEMPTS):
                try:
                    conn.execute(begin_stmt)
                    break
                except sqlite3.OperationalError as exc:
                    if _is_lock_error(exc) and attempt < _TX_MAX_ATTEMPTS - 1:
                        time.sleep(0.01 * (attempt + 1) + random.uniform(0.0, 0.01))
                        continue
                    raise

            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            finally:
                self._tx_depth -= 1

    def upsert_chunk(
        self,
        doc_id: str,
        section: str,
        content: str,
        *,
        title: str = "",
    ) -> CorpusChunk:
        """Insert or update a corpus section idempotently."""
        clean_doc = validate_identifier(doc_id, "doc_id")
        clean_sec = validate_identifier(section, "section")
        if not isinstance(content, str) or not isinstance(title, str):
            raise ValueError("title and content must be strings")
        _reject_null_bytes(content, "content")
        _reject_null_bytes(title, "title")
        clean_content = unicodedata.normalize("NFKC", content).strip()
        clean_title = unicodedata.normalize("NFKC", title).strip()
        if not clean_content:
            raise ValueError("content must not be empty")

        digest = chunk_digest(clean_doc, clean_sec, clean_title, clean_content)
        now = datetime.now(timezone.utc).isoformat()
        with self._transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO corpus_chunks (doc_id, section, title, content, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, section) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    sha256 = excluded.sha256,
                    created_at = excluded.created_at
                """,
                (clean_doc, clean_sec, clean_title, clean_content, digest, now),
            )
        return CorpusChunk(
            doc_id=clean_doc,
            section=clean_sec,
            title=clean_title,
            content=clean_content,
            sha256=digest,
        )

    def ingest_chunks(self, records: Sequence[dict[str, Any]]) -> list[CorpusChunk]:
        """Atomically ingest a batch of chunk dicts into the WAL + FTS5 store."""
        prepared: list[tuple[str, str, str, str, str, str]] = []
        results: list[CorpusChunk] = []
        now = datetime.now(timezone.utc).isoformat()
        for item in records:
            clean_doc = validate_identifier(str(item.get("doc_id", "")), "doc_id")
            clean_sec = validate_identifier(str(item.get("section", "")), "section")
            raw_content = item.get("content", "")
            raw_title = item.get("title", "")
            if not isinstance(raw_content, str) or not isinstance(raw_title, str):
                raise ValueError("chunk title and content must be strings")
            _reject_null_bytes(raw_content, "content")
            _reject_null_bytes(raw_title, "title")
            clean_content = unicodedata.normalize("NFKC", raw_content).strip()
            clean_title = unicodedata.normalize("NFKC", raw_title).strip()
            if not clean_content:
                raise ValueError(f"chunk {clean_doc}#{clean_sec} has empty content")
            digest = chunk_digest(clean_doc, clean_sec, clean_title, clean_content)
            prepared.append((clean_doc, clean_sec, clean_title, clean_content, digest, now))
            results.append(
                CorpusChunk(
                    doc_id=clean_doc,
                    section=clean_sec,
                    title=clean_title,
                    content=clean_content,
                    sha256=digest,
                )
            )
        with self._transaction(write=True) as conn:
            conn.executemany(
                """
                INSERT INTO corpus_chunks (doc_id, section, title, content, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, section) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    sha256 = excluded.sha256,
                    created_at = excluded.created_at
                """,
                prepared,
            )
        return results

    def get_chunk(self, doc_id: str, section: str) -> CorpusChunk | None:
        """Fetch an exact verified chunk by doc_id and section."""
        try:
            clean_doc = validate_identifier(doc_id, "doc_id")
            clean_sec = validate_identifier(section, "section")
        except ValueError:
            return None
        with self._transaction(write=False) as conn:
            row = conn.execute(
                """
                SELECT doc_id, section, title, content, sha256
                FROM corpus_chunks
                WHERE doc_id = ? AND section = ?
                """,
                (clean_doc, clean_sec),
            ).fetchone()
        if row is None:
            return None
        return CorpusChunk(
            doc_id=str(row["doc_id"]),
            section=str(row["section"]),
            title=str(row["title"]),
            content=str(row["content"]),
            sha256=str(row["sha256"]),
        )

    def chunk_count(self) -> int:
        with self._transaction(write=False) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM corpus_chunks").fetchone()
            return int(row["cnt"]) if row else 0

    def search_corpus(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        """Search corpus using sanitized FTS5 BM25 ranking."""
        if limit <= 0:
            return []
        safe_limit = max(1, min(int(limit), 250))
        tokens = sanitize_fts_query(query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                """
                SELECT c.doc_id, c.section, c.title, c.content, c.sha256,
                       bm25(corpus_chunks_fts) AS rank
                FROM corpus_chunks_fts
                JOIN corpus_chunks AS c ON c.chunk_rowid = corpus_chunks_fts.rowid
                WHERE corpus_chunks_fts MATCH ?
                ORDER BY rank ASC, c.doc_id ASC, c.section ASC
                LIMIT ?
                """,
                (fts_expr, safe_limit),
            ).fetchall()
        hits: list[SearchHit] = []
        for row in rows:
            hits.append(
                SearchHit(
                    chunk=CorpusChunk(
                        doc_id=str(row["doc_id"]),
                        section=str(row["section"]),
                        title=str(row["title"]),
                        content=str(row["content"]),
                        sha256=str(row["sha256"]),
                    ),
                    rank=float(row["rank"]),
                )
            )
        return hits

    def record_eval_run(
        self,
        run_id: str,
        suite_name: str,
        summary: dict[str, Any],
    ) -> None:
        """Persist an evaluation run scorecard to SQLite WAL."""
        clean_run = validate_identifier(run_id, "run_id")
        _reject_null_bytes(suite_name, "suite_name")
        clean_suite = unicodedata.normalize("NFKC", suite_name).strip() or "default"
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(summary, ensure_ascii=False, sort_keys=True)
        with self._transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, suite_name, total_cases, pass_count, abstain_count,
                    blocked_count, expected_match_rate, avg_faithfulness,
                    scorecard_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    suite_name = excluded.suite_name,
                    total_cases = excluded.total_cases,
                    pass_count = excluded.pass_count,
                    abstain_count = excluded.abstain_count,
                    blocked_count = excluded.blocked_count,
                    expected_match_rate = excluded.expected_match_rate,
                    avg_faithfulness = excluded.avg_faithfulness,
                    scorecard_json = excluded.scorecard_json,
                    created_at = excluded.created_at
                """,
                (
                    clean_run,
                    clean_suite,
                    int(summary["total_cases"]),
                    int(summary["pass_count"]),
                    int(summary["abstain_count"]),
                    int(summary["blocked_count"]),
                    float(summary["expected_match_rate"]),
                    float(summary["avg_faithfulness"]),
                    payload,
                    now,
                ),
            )

    def get_eval_run(self, run_id: str) -> dict[str, Any] | None:
        clean_run = validate_identifier(run_id, "run_id")
        with self._transaction(write=False) as conn:
            row = conn.execute(
                "SELECT scorecard_json FROM eval_runs WHERE run_id = ?",
                (clean_run,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["scorecard_json"]))
