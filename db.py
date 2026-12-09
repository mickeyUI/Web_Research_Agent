import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("research_jobs.db")
_DB_LOCK = threading.Lock()


# Returns the current UTC timestamp in ISO-8601 format.
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Opens a SQLite connection configured with WAL mode and a busy timeout for concurrent access.
def _get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


# Initializes the research_jobs table in SQLite if it does not already exist.
def init_db(db_path: Path | str = DB_PATH) -> None:
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_jobs (
                    job_id TEXT PRIMARY KEY,
                    target_url TEXT,
                    college_name TEXT,
                    status TEXT NOT NULL,
                    progress_json TEXT,
                    result_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()


# Inserts a new queued research job record into SQLite and returns its initial payload.
def create_job(
    job_id: str,
    target_url: str | None = None,
    college_name: str | None = None,
    db_path: Path | str = DB_PATH,
) -> dict:
    now = _utc_now()
    progress = {"stage": "queued", "fields_found": 0}
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO research_jobs (
                    job_id, target_url, college_name, status,
                    progress_json, result_json, error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?);
                """,
                (
                    job_id,
                    target_url,
                    college_name,
                    "queued",
                    json.dumps(progress),
                    now,
                    now,
                ),
            )
            conn.commit()
    return {
        "job_id": job_id,
        "status": "queued",
        "target_url": target_url,
        "college_name": college_name,
        "progress": progress,
        "created_at": now,
    }


# Updates the status and optional progress metadata for an existing research job.
def update_job_status(
    job_id: str,
    status: str,
    progress: dict | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    now = _utc_now()
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            if progress is not None:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = ?, progress_json = ?, updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (status, json.dumps(progress), now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = ?, updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (status, now, job_id),
                )
            conn.commit()


# Updates only the progress JSON payload for a running research job.
def update_job_progress(
    job_id: str, progress: dict, db_path: Path | str = DB_PATH
) -> None:
    now = _utc_now()
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            conn.execute(
                """
                UPDATE research_jobs
                SET progress_json = ?, updated_at = ?
                WHERE job_id = ?;
                """,
                (json.dumps(progress), now, job_id),
            )
            conn.commit()


# Marks a research job as completed and stores the serialized result JSON in SQLite.
def complete_job(
    job_id: str,
    result: dict,
    progress: dict | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    now = _utc_now()
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            if progress is not None:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = 'completed', progress_json = ?, result_json = ?, error = NULL, updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (json.dumps(progress), json.dumps(result, ensure_ascii=False), now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = 'completed', result_json = ?, error = NULL, updated_at = ?
                    WHERE job_id = ?;
                    """,
                    (json.dumps(result, ensure_ascii=False), now, job_id),
                )
            conn.commit()


# Marks a research job as failed and records the error message in SQLite.
def fail_job(job_id: str, error: str, db_path: Path | str = DB_PATH) -> None:
    now = _utc_now()
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            conn.execute(
                """
                UPDATE research_jobs
                SET status = 'failed', error = ?, updated_at = ?
                WHERE job_id = ?;
                """,
                (error, now, job_id),
            )
            conn.commit()


# Converts a SQLite row from research_jobs into a clean JSON-serializable dictionary.
def _row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "job_id": row["job_id"],
        "target_url": row["target_url"],
        "college_name": row["college_name"],
        "status": row["status"],
        "progress": json.loads(row["progress_json"]) if row["progress_json"] else None,
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


# Fetches a single research job record by job_id, or returns None if not found.
def get_job(job_id: str, db_path: Path | str = DB_PATH) -> dict | None:
    with closing(_get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM research_jobs WHERE job_id = ?;", (job_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


# Fetches the most recently updated completed research job, or None if none exist.
def get_latest_completed_job(db_path: Path | str = DB_PATH) -> dict | None:
    with closing(_get_connection(db_path)) as conn:
        row = conn.execute(
            """
            SELECT * FROM research_jobs
            WHERE status = 'completed' AND result_json IS NOT NULL
            ORDER BY updated_at DESC
            LIMIT 1;
            """
        ).fetchone()
    return _row_to_dict(row) if row else None


# Marks any leftover queued or running jobs as failed on server startup after a crash/restart.
def mark_stale_jobs_failed(db_path: Path | str = DB_PATH) -> int:
    now = _utc_now()
    with _DB_LOCK:
        with closing(_get_connection(db_path)) as conn, conn:
            cur = conn.execute(
                """
                UPDATE research_jobs
                SET status = 'failed',
                    error = 'Server restarted before job completed.',
                    updated_at = ?
                WHERE status IN ('queued', 'running');
                """,
                (now,),
            )
            conn.commit()
            return cur.rowcount
