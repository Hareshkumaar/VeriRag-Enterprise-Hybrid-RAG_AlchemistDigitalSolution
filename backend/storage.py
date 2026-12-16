"""SQLite persistence for document registry, canonical chunks, audit logs, and evaluations."""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import get_settings
from backend.telemetry import redact_secrets


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StorageManager:
    """Thread-safe SQLite storage manager for VeriRag."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    error_message TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    section_heading TEXT NOT NULL,
                    page_number INTEGER,
                    source_locator TEXT NOT NULL,
                    text TEXT NOT NULL,
                    flagged_injection INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_dept ON chunks(department);

                CREATE TABLE IF NOT EXISTS audit (
                    query_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    filters_json TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    abstention_reason TEXT,
                    answer TEXT NOT NULL,
                    cited_chunks_json TEXT NOT NULL,
                    stage_times_json TEXT NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cost_usd REAL,
                    usage_estimated INTEGER NOT NULL DEFAULT 0,
                    model_used TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 1,
                    stage_events_json TEXT NOT NULL DEFAULT '[]',
                    verification_reasons_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_audit_created ON audit(created_at DESC);

                CREATE TABLE IF NOT EXISTS evaluation_results (
                    query_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    scores_json TEXT NOT NULL,
                    judge_input_tokens INTEGER,
                    judge_output_tokens INTEGER,
                    judge_cost_usd REAL,
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )

    @property
    def mutation_lock(self) -> threading.RLock:
        return self._lock

    # --- Documents ---

    def find_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status IN ('ready', 'indexing')",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def create_document_indexing(
        self,
        document_id: str,
        document_name: str,
        department: str,
        file_hash: str,
        file_ext: str,
        file_size_bytes: int,
        uploaded_at: Optional[str] = None,
    ) -> None:
        ts = uploaded_at or utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, document_name, department, file_hash,
                    file_ext, file_size_bytes, status, chunk_count, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'indexing', 0, ?)
                """,
                (document_id, document_name, department, file_hash, file_ext, file_size_bytes, ts),
            )

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, document_name, department,
                    chunk_index, section_heading, page_number,
                    source_locator, text, flagged_injection, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        c["document_id"],
                        c["document_name"],
                        c["department"],
                        c["chunk_index"],
                        c["section_heading"],
                        c.get("page_number"),
                        c["source_locator"],
                        c["text"],
                        1 if c.get("flagged_injection") else 0,
                        c["uploaded_at"],
                    )
                    for c in chunks
                ],
            )

    def mark_document_ready(self, document_id: str, chunk_count: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = 'ready', chunk_count = ?, error_message = NULL WHERE document_id = ?",
                (chunk_count, document_id),
            )

    def mark_document_failed(self, document_id: str, error_message: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute(
                "UPDATE documents SET status = 'failed', chunk_count = 0, error_message = ? WHERE document_id = ?",
                (redact_secrets(error_message)[:500], document_id),
            )

    def mark_document_deleting(self, document_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET status = 'deleting' WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0

    def delete_document_records(self, document_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self, department: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if department:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE department = ? ORDER BY uploaded_at DESC",
                    (department,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_pending_cleanup_documents(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status IN ('deleting', 'indexing')"
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Chunks ---

    def get_ready_chunks(
        self,
        document_ids: Optional[List[str]] = None,
        department: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            query = """
                SELECT c.*
                FROM chunks c
                JOIN documents d ON c.document_id = d.document_id
                WHERE d.status = 'ready'
            """
            params: List[Any] = []
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                query += f" AND c.document_id IN ({placeholders})"
                params.extend(document_ids)
            if department:
                query += " AND c.department = ?"
                params.append(department)
            query += " ORDER BY c.chunk_id ASC"
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*, d.status AS document_status
                FROM chunks c
                JOIN documents d ON c.document_id = d.document_id
                WHERE c.chunk_id = ? AND d.status = 'ready'
                """,
                (chunk_id,),
            ).fetchone()
            return dict(row) if row else None

    # --- Audit ---

    def insert_audit(
        self,
        query_id: str,
        question: str,
        filters: Dict[str, Any],
        outcome: str,
        abstention_reason: Optional[str],
        answer: str,
        cited_chunks: List[Dict[str, Any]],
        stage_times: Dict[str, float],
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        cost_usd: Optional[float],
        usage_estimated: bool,
        model_used: Optional[str],
        attempt_count: int = 1,
        stage_events: Optional[List[Dict[str, Any]]] = None,
        verification_reasons: Optional[List[str]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit (
                    query_id, created_at, question, filters_json, outcome,
                    abstention_reason, answer, cited_chunks_json, stage_times_json,
                    input_tokens, output_tokens, cost_usd, usage_estimated,
                    model_used, attempt_count, stage_events_json, verification_reasons_json,
                    error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    utc_now_iso(),
                    redact_secrets(question),
                    json.dumps(filters),
                    outcome,
                    abstention_reason,
                    answer,
                    json.dumps(cited_chunks),
                    json.dumps(stage_times),
                    input_tokens,
                    output_tokens,
                    cost_usd,
                    1 if usage_estimated else 0,
                    model_used,
                    attempt_count,
                    json.dumps(stage_events or []),
                    json.dumps(verification_reasons or []),
                    redact_secrets(error_message) if error_message else None,
                ),
            )

    def get_audit_record(self, query_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM audit WHERE query_id = ?", (query_id,)
            ).fetchone()
            return self._hydrate_audit_row(row) if row else None

    def list_audit_records(self, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
            rows = conn.execute(
                "SELECT * FROM audit ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            items = [self._hydrate_audit_row(r) for r in rows]
            return {"total": total, "limit": limit, "offset": offset, "items": items}

    def _hydrate_audit_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["filters"] = json.loads(d.pop("filters_json"))
        d["cited_chunks"] = json.loads(d.pop("cited_chunks_json"))
        d["stage_times"] = json.loads(d.pop("stage_times_json"))
        d["stage_events"] = json.loads(d.pop("stage_events_json", "[]"))
        d["verification_reasons"] = json.loads(d.pop("verification_reasons_json", "[]"))
        d["usage_estimated"] = bool(d["usage_estimated"])
        return d

    def get_aggregate_metrics(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit").fetchall()
            total_queries = len(rows)
            answered = sum(1 for r in rows if r["outcome"] == "answered")
            abstained = sum(1 for r in rows if r["outcome"] == "abstained")
            errors = sum(1 for r in rows if r["outcome"] == "error")
            total_in = sum(r["input_tokens"] or 0 for r in rows)
            total_out = sum(r["output_tokens"] or 0 for r in rows)
            total_cost = round(sum(r["cost_usd"] or 0.0 for r in rows), 6)

            latencies = [
                json.loads(r["stage_times_json"]).get("total_ms", 0.0) for r in rows
            ]
            latencies_sorted = sorted(latencies)

            def _pct(p: float) -> float:
                if not latencies_sorted:
                    return 0.0
                idx = min(
                    len(latencies_sorted) - 1,
                    int(round(p * (len(latencies_sorted) - 1))),
                )
                return round(latencies_sorted[idx], 2)

            mean_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

            eval_rows = conn.execute("SELECT * FROM evaluation_results").fetchall()
            eval_summary = {
                "total": len(eval_rows),
                "completed": sum(1 for r in eval_rows if r["status"] == "completed"),
                "pending": sum(1 for r in eval_rows if r["status"] == "pending"),
                "error": sum(1 for r in eval_rows if r["status"] == "error"),
                "judge_cost_usd": round(
                    sum(r["judge_cost_usd"] or 0.0 for r in eval_rows), 6
                ),
            }

            return {
                "total_queries": total_queries,
                "outcomes": {
                    "answered": answered,
                    "abstained": abstained,
                    "error": errors,
                },
                "tokens": {
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                },
                "total_cost_usd": total_cost,
                "latency_ms": {
                    "mean": mean_ms,
                    "p50": _pct(0.50),
                    "p95": _pct(0.95),
                },
                "live_evaluation": eval_summary,
            }

    # --- Evaluation Results ---

    def upsert_evaluation_result(
        self,
        query_id: str,
        status: str,
        scores: Dict[str, Any],
        judge_input_tokens: Optional[int] = None,
        judge_output_tokens: Optional[int] = None,
        judge_cost_usd: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_results (
                    query_id, status, scores_json, judge_input_tokens,
                    judge_output_tokens, judge_cost_usd, error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query_id) DO UPDATE SET
                    status = excluded.status,
                    scores_json = excluded.scores_json,
                    judge_input_tokens = excluded.judge_input_tokens,
                    judge_output_tokens = excluded.judge_output_tokens,
                    judge_cost_usd = excluded.judge_cost_usd,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    query_id,
                    status,
                    json.dumps(scores),
                    judge_input_tokens,
                    judge_output_tokens,
                    judge_cost_usd,
                    redact_secrets(error_message) if error_message else None,
                    utc_now_iso(),
                ),
            )

    def get_evaluation_result(self, query_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evaluation_results WHERE query_id = ?", (query_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["scores"] = json.loads(d.pop("scores_json"))
            return d

    def mark_interrupted_evaluations_on_startup(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE evaluation_results
                SET status = 'error',
                    error_message = 'Interrupted by server restart',
                    updated_at = ?
                WHERE status = 'pending'
                """,
                (utc_now_iso(),),
            )
            return cur.rowcount
