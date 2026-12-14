"""SQLite WAL state persistence for CARPNN batch jobs."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress_percent INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    delivery_status TEXT,
                    delivery_complete INTEGER NOT NULL DEFAULT 0,
                    job_dir TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    error_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                )
                """
            )
            conn.commit()

    def recover_interrupted_jobs(self) -> int:
        now = utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    delivery_status = 'interrupted',
                    delivery_complete = 0,
                    message = 'Service restarted while job was active',
                    error_json = ?,
                    updated_at = ?,
                    finished_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (json.dumps({"code": "SERVICE_RESTARTED", "message": "Service restarted while job was active"}), now, now),
            )
            conn.commit()
            return cur.rowcount

    def create_job(
        self,
        *,
        job_id: str,
        job_dir: Path,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, stage, progress_percent, message,
                    delivery_status, delivery_complete, job_dir, params_json,
                    error_json, created_at, updated_at
                ) VALUES (?, 'queued', 'queued', 0, 'Queued for execution', NULL, 0, ?, ?, NULL, ?, ?)
                """,
                (job_id, str(job_dir), json.dumps(dict(params), ensure_ascii=False), now, now),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row)

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress_percent: int | None = None,
        message: str | None = None,
        delivery_status: str | None = None,
        delivery_complete: bool | None = None,
        error: Mapping[str, Any] | None = None,
        started: bool = False,
        finished: bool = False,
    ) -> dict[str, Any] | None:
        now = utc_now()
        sets = ["updated_at = ?"]
        vals: list[Any] = [now]
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if stage is not None:
            sets.append("stage = ?")
            vals.append(stage)
        if progress_percent is not None:
            sets.append("progress_percent = ?")
            vals.append(int(progress_percent))
        if message is not None:
            sets.append("message = ?")
            vals.append(message)
        if delivery_status is not None:
            sets.append("delivery_status = ?")
            vals.append(delivery_status)
        if delivery_complete is not None:
            sets.append("delivery_complete = ?")
            vals.append(1 if delivery_complete else 0)
        if error is not None:
            sets.append("error_json = ?")
            vals.append(json.dumps(dict(error), ensure_ascii=False))
        if started:
            sets.append("started_at = ?")
            vals.append(now)
        if finished:
            sets.append("finished_at = ?")
            vals.append(now)

        vals.append(job_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", vals)
            conn.commit()
        return self.get_job(job_id)

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "stage": row["stage"],
            "progress_percent": row["progress_percent"],
            "message": row["message"],
            "delivery_status": row["delivery_status"],
            "delivery_complete": bool(row["delivery_complete"]),
            "job_dir": row["job_dir"],
            "params": json.loads(row["params_json"]),
            "error": json.loads(row["error_json"]) if row["error_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM jobs WHERE job_id = ? AND status IN ('completed', 'incomplete', 'failed', 'cancelled')",
                (job_id,),
            )
            return cur.rowcount == 1

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]
