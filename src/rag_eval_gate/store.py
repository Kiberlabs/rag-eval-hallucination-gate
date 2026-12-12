"""Hardened SQLite WAL + FTS5 corpus store and evaluation run ledger."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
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
_MAX_CHUNK_CACHE = 256
_MAX_SEARCH_CACHE = 16
_BATCH_PAIR_LIMIT = 200
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FTS_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FTS_RESERVED = frozenset({"and", "or", "not", "near"})

_UPSERT_CHUNK_SQL = """
INSERT INTO corpus_chunks (doc_id, section, title, content, sha256, created_at)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(doc_id, section) DO UPDATE SET
    title = excluded.title,
    content = excluded.content,
    sha256 = excluded.sha256,
    created_at = excluded.created_at
"""

_CREATE_AI_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS corpus_chunks_ai AFTER INSERT ON corpus_chunks BEGIN
    INSERT INTO corpus_chunks_fts(rowid, doc_id, section, title, content)
    VALUES (new.chunk_rowid, new.doc_id, new.section, new.title, new.content);
END;
"""

_CREATE_AU_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS corpus_chunks_au AFTER UPDATE ON corpus_chunks BEGIN
    INSERT INTO corpus_chunks_fts(corpus_chunks_fts, rowid, doc_id, section, title, content)
    VALUES ('delete', old.chunk_rowid, old.doc_id, old.section, old.title, old.content);
    INSERT INTO corpus_chunks_fts(rowid, doc_id, section, title, content)
    VALUES (new.chunk_rowid, new.doc_id, new.section, new.title, new.content);
END;
"""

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


@lru_cache(maxsize=2048)
def _validate_identifier_cached(value: str) -> str | None:
    if "\x00" in value:
        return None
    cleaned = value.strip() if value.isascii() else unicodedata.normalize("NFKC", value).strip()
    if _IDENTIFIER_RE.fullmatch(cleaned):
        return cleaned
    return None


def validate_identifier(value: str, field_name: str) -> str:
    """Validate doc_id or section against strict ASCII identifier boundaries."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    res = _validate_identifier_cached(value)
    if res is not None:
        return res
    _reject_null_bytes(value, field_name)
    raise ValueError(
        f"{field_name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$: {value!r}"
    )


def _sanitize_fts_query_impl(query: str) -> tuple[str, ...]:
    _reject_null_bytes(query, "query")
    if query.isascii():
        folded = query.lower()
    else:
        normalized = unicodedata.normalize("NFKC", query)
        decomposed = unicodedata.normalize("NFKD", normalized)
        folded = "".join(
            ch for ch in decomposed if not unicodedata.combining(ch)
        ).lower()
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in _FTS_TOKEN_RE.findall(folded):
        if tok in _FTS_RESERVED or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
        if len(tokens) >= _MAX_QUERY_TOKENS:
            break
    return tuple(tokens)


@lru_cache(maxsize=512)
def _sanitize_fts_query_cached(query: str) -> tuple[str, ...]:
    return _sanitize_fts_query_impl(query)


def sanitize_fts_query(query: str) -> list[str]:
    """Extract safe FTS5 search tokens, neutralizing boolean/syntax injection."""
    if not isinstance(query, str):
        return []
    if len(query) <= 1024:
        return list(_sanitize_fts_query_cached(query))
    return list(_sanitize_fts_query_impl(query))


def chunk_digest(doc_id: str, section: str, title: str, content: str) -> str:
    payload = f"{doc_id}#{section}\n{title}\n{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _normalize_text_field(value: str) -> str:
    if value.isascii():
        return value.strip()
    return unicodedata.normalize("NFKC", value).strip()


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
        self._chunk_cache: dict[tuple[str, str], CorpusChunk | None] = {}
        self._search_cache: dict[tuple[tuple[str, ...], int], list[SearchHit]] = {}
        self._data_version: int = 0
        self._conn: sqlite3.Connection | None = self._open_with_retry()
        if not self._is_memory and self._conn is not None:
            row = self._conn.execute("PRAGMA data_version;").fetchone()
            self._data_version = int(row[0]) if row else 0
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
                conn.execute("PRAGMA temp_store=MEMORY;")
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
                self._chunk_cache.clear()
                self._search_cache.clear()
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
                if write:
                    self._chunk_cache.clear()
                    self._search_cache.clear()
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            finally:
                self._tx_depth -= 1

    def _exec_read(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            conn = self._require_conn()
            if self._tx_depth > 0:
                return conn.execute(sql, params)
            for attempt in range(_TX_MAX_ATTEMPTS):
                try:
                    return conn.execute(sql, params)
                except sqlite3.OperationalError as exc:
                    if _is_lock_error(exc) and attempt < _TX_MAX_ATTEMPTS - 1:
                        time.sleep(0.01 * (attempt + 1) + random.uniform(0.0, 0.01))
                        continue
                    raise
            raise sqlite3.OperationalError("Failed to execute SQLite read after retries")

    def _sync_external_writes_locked(self) -> None:
        if self._is_memory:
            return
        row = self._exec_read("PRAGMA data_version;").fetchone()
        ver = int(row[0]) if row else 0
        if ver != self._data_version:
            self._data_version = ver
            self._chunk_cache.clear()
            self._search_cache.clear()

    def _cache_put_chunk_locked(self, key: tuple[str, str], value: CorpusChunk | None) -> None:
        if key not in self._chunk_cache and len(self._chunk_cache) >= _MAX_CHUNK_CACHE:
            self._chunk_cache.clear()
        self._chunk_cache[key] = value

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
        clean_content = _normalize_text_field(content)
        clean_title = _normalize_text_field(title)
        if not clean_content:
            raise ValueError("content must not be empty")

        digest = chunk_digest(clean_doc, clean_sec, clean_title, clean_content)
        now = datetime.now(timezone.utc).isoformat()
        chunk = CorpusChunk(
            doc_id=clean_doc,
            section=clean_sec,
            title=clean_title,
            content=clean_content,
            sha256=digest,
        )
        with self._transaction(write=True) as conn:
            conn.execute(
                _UPSERT_CHUNK_SQL,
                (clean_doc, clean_sec, clean_title, clean_content, digest, now),
            )
            self._search_cache.clear()
            if self._tx_depth == 1:
                self._cache_put_chunk_locked((clean_doc, clean_sec), chunk)
            else:
                self._chunk_cache.clear()
        return chunk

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
            clean_content = _normalize_text_field(raw_content)
            clean_title = _normalize_text_field(raw_title)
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
        if not prepared:
            with self._lock:
                self._require_conn()
            return results

        with self._transaction(write=True) as conn:
            use_deferred_fts = False
            if len(prepared) >= 64:
                cnt_row = conn.execute("SELECT COUNT(*) FROM corpus_chunks").fetchone()
                existing_cnt = int(cnt_row[0]) if cnt_row else 0
                use_deferred_fts = existing_cnt == 0 or len(prepared) >= (existing_cnt >> 1)

            if use_deferred_fts:
                conn.execute("DROP TRIGGER IF EXISTS corpus_chunks_ai;")
                conn.execute("DROP TRIGGER IF EXISTS corpus_chunks_au;")
                conn.executemany(_UPSERT_CHUNK_SQL, prepared)
                conn.execute("INSERT INTO corpus_chunks_fts(corpus_chunks_fts) VALUES('rebuild');")
                conn.execute(_CREATE_AI_TRIGGER_SQL)
                conn.execute(_CREATE_AU_TRIGGER_SQL)
            else:
                conn.executemany(_UPSERT_CHUNK_SQL, prepared)

            self._search_cache.clear()
            if self._tx_depth == 1:
                if len(results) >= _MAX_CHUNK_CACHE:
                    self._chunk_cache.clear()
                for chunk in results[-_MAX_CHUNK_CACHE:]:
                    self._cache_put_chunk_locked((chunk.doc_id, chunk.section), chunk)
            else:
                self._chunk_cache.clear()
        return results

    def get_chunk(self, doc_id: str, section: str) -> CorpusChunk | None:
        """Fetch an exact verified chunk by doc_id and section."""
        try:
            clean_doc = validate_identifier(doc_id, "doc_id")
            clean_sec = validate_identifier(section, "section")
        except ValueError:
            return None
        key = (clean_doc, clean_sec)
        with self._lock:
            self._require_conn()
            if self._tx_depth == 0:
                self._sync_external_writes_locked()
                if key in self._chunk_cache:
                    return self._chunk_cache[key]
            row = self._exec_read(
                """
                SELECT doc_id, section, title, content, sha256
                FROM corpus_chunks
                WHERE doc_id = ? AND section = ?
                """,
                key,
            ).fetchone()
            chunk = (
                CorpusChunk(
                    doc_id=row[0],
                    section=row[1],
                    title=row[2],
                    content=row[3],
                    sha256=row[4],
                )
                if row is not None
                else None
            )
            if self._tx_depth == 0:
                self._cache_put_chunk_locked(key, chunk)
            return chunk

    def get_chunks_batch(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], CorpusChunk | None]:
        """Batch-fetch verified chunks by (doc_id, section) pairs with minimal SQLite round-trips."""
        out: dict[tuple[str, str], CorpusChunk | None] = {}
        clean_map: dict[tuple[str, str], tuple[str, str]] = {}
        unique_clean: list[tuple[str, str]] = []
        seen_clean: set[tuple[str, str]] = set()

        for raw_doc, raw_sec in pairs:
            raw_key = (raw_doc, raw_sec)
            if raw_key in clean_map or raw_key in out:
                continue
            try:
                clean_key = (
                    validate_identifier(raw_doc, "doc_id"),
                    validate_identifier(raw_sec, "section"),
                )
            except ValueError:
                out[raw_key] = None
                continue
            clean_map[raw_key] = clean_key
            if clean_key not in seen_clean:
                seen_clean.add(clean_key)
                unique_clean.append(clean_key)

        if not unique_clean:
            return out

        with self._lock:
            self._require_conn()
            use_cache = self._tx_depth == 0
            fetched: dict[tuple[str, str], CorpusChunk | None] = {}
            if use_cache:
                self._sync_external_writes_locked()
                missing: list[tuple[str, str]] = []
                for k in unique_clean:
                    if k in self._chunk_cache:
                        fetched[k] = self._chunk_cache[k]
                    else:
                        missing.append(k)
            else:
                missing = unique_clean

            if missing:
                for start in range(0, len(missing), _BATCH_PAIR_LIMIT):
                    batch = missing[start : start + _BATCH_PAIR_LIMIT]
                    placeholders = ", ".join("(?, ?)" for _ in batch)
                    flat_params: list[str] = []
                    for d, s in batch:
                        flat_params.append(d)
                        flat_params.append(s)
                    rows = self._exec_read(
                        f"""
                        WITH keys(d, s) AS (VALUES {placeholders})
                        SELECT c.doc_id, c.section, c.title, c.content, c.sha256
                        FROM keys
                        JOIN corpus_chunks AS c
                          ON c.doc_id = keys.d AND c.section = keys.s
                        """,
                        tuple(flat_params),
                    ).fetchall()
                    for row in rows:
                        chunk = CorpusChunk(
                            doc_id=row[0],
                            section=row[1],
                            title=row[2],
                            content=row[3],
                            sha256=row[4],
                        )
                        fetched[(chunk.doc_id, chunk.section)] = chunk
                for k in missing:
                    if k not in fetched:
                        fetched[k] = None
                    if use_cache:
                        self._cache_put_chunk_locked(k, fetched[k])

            for raw_key, clean_key in clean_map.items():
                out[raw_key] = fetched.get(clean_key)
        return out

    def chunk_count(self) -> int:
        with self._lock:
            self._require_conn()
            row = self._exec_read("SELECT COUNT(*) AS cnt FROM corpus_chunks").fetchone()
            return int(row[0]) if row else 0

    def search_corpus(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        """Search corpus using sanitized FTS5 BM25 ranking."""
        if limit <= 0:
            return []
        safe_limit = max(1, min(int(limit), 250))
        tokens = sanitize_fts_query(query)
        if not tokens:
            return []

        cache_key = (tuple(tokens), safe_limit)
        with self._lock:
            self._require_conn()
            use_cache = self._tx_depth == 0
            if use_cache:
                self._sync_external_writes_locked()
                cached = self._search_cache.get(cache_key)
                if cached is not None:
                    return list(cached)

            fts_expr = " OR ".join('"' + tok + '"' for tok in tokens)
            rows = self._exec_read(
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
                chunk = CorpusChunk(
                    doc_id=row[0],
                    section=row[1],
                    title=row[2],
                    content=row[3],
                    sha256=row[4],
                )
                if use_cache:
                    self._cache_put_chunk_locked((chunk.doc_id, chunk.section), chunk)
                hits.append(SearchHit(chunk=chunk, rank=float(row[5])))

            if use_cache:
                if len(self._search_cache) >= _MAX_SEARCH_CACHE:
                    self._search_cache.clear()
                self._search_cache[cache_key] = list(hits)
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
        clean_suite = _normalize_text_field(suite_name) or "default"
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
        with self._lock:
            self._require_conn()
            row = self._exec_read(
                "SELECT scorecard_json FROM eval_runs WHERE run_id = ?",
                (clean_run,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row[0]))
