import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

logger = logging.getLogger(__name__)

# Kept for signature compatibility with callers/tests that pass db_path.
DB_PATH = Path("research_jobs.db")
_DB_LOCK = threading.Lock()
_SUPABASE_CLIENT: Client | None = None


# Returns the current UTC timestamp in ISO-8601 format.
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Safely decodes JSON strings or passes through already-parsed dict/list JSONB values.
def _parse_json_field(value):
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return value


# Resolves Supabase URL and secret/service-role key from environment variables and returns a cached Client.
def _get_supabase() -> Client:
    global _SUPABASE_CLIENT
    with _DB_LOCK:
        if _SUPABASE_CLIENT is not None:
            return _SUPABASE_CLIENT

        url = (os.getenv("SUPABASE_URL") or os.getenv("supabase_url") or "").strip()
        key = (
            os.getenv("SUPABASE_SECRET_KEY")
            or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
            or os.getenv("supabase_secret_key")
            or os.getenv("supabase_service_role_key")
            or ""
        ).strip()

        if not key:
            pub_key = (
                os.getenv("SUPABASE_PUBLISHABLE_KEY")
                or os.getenv("supabase_publishable_key")
                or ""
            ).strip()
            if pub_key:
                logger.warning(
                    "SUPABASE_SECRET_KEY is not set; falling back to publishable key (RLS will block writes on private tables)."
                )
                key = pub_key

        if not url or not key:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SECRET_KEY must be set in .env or environment."
            )

        _SUPABASE_CLIENT = create_client(url, key)
        return _SUPABASE_CLIENT


# Inserts a job's in-memory trace events into research_job_events in sequence.
def _insert_job_events(client: Client, job_id: str, events: list[dict] | None) -> None:
    if not events:
        return

    rows = [
        {
            "job_id": job_id,
            "event_index": event["sequence"],
            "event_type": event["event_type"],
            "recorded_at": event["recorded_at"],
            "event_json": event,
        }
        for event in events
    ]
    client.table("research_job_events").upsert(
        rows, on_conflict="job_id,event_index"
    ).execute()


# Initializes and validates the Supabase client connection on application startup.
def init_db(db_path: Path | str = DB_PATH) -> None:
    _get_supabase()


# Inserts a new queued research or verification job record into Supabase and returns its initial payload.
def create_job(
    job_id: str,
    target_url: str | None = None,
    college_name: str | None = None,
    mode: str = "extract",
    entity_type: str = "auto",
    db_path: Path | str = DB_PATH,
) -> dict:
    now = _utc_now()
    progress = {
        "stage": "queued",
        "mode": mode,
        "entity_type": entity_type,
        "fields_found": 0,
    }
    client = _get_supabase()
    client.table("research_jobs").insert(
        {
            "job_id": job_id,
            "target_url": target_url,
            "college_name": college_name,
            "mode": mode,
            "entity_type": entity_type,
            "status": "queued",
            "progress_json": progress,
            "result_json": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
    ).execute()
    return {
        "job_id": job_id,
        "status": "queued",
        "mode": mode,
        "entity_type": entity_type,
        "target_url": target_url,
        "college_name": college_name,
        "progress": progress,
        "created_at": now,
    }


# Updates the status and optional progress metadata for an existing research job (unless cancelled).
def update_job_status(
    job_id: str,
    status: str,
    progress: dict | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    now = _utc_now()
    payload: dict = {"status": status, "updated_at": now}
    if progress is not None:
        payload["progress_json"] = progress
    client = _get_supabase()
    client.table("research_jobs").update(payload).eq("job_id", job_id).neq(
        "status", "cancelled"
    ).execute()


# Updates only the progress JSON payload for a running research job (unless cancelled).
def update_job_progress(
    job_id: str, progress: dict, db_path: Path | str = DB_PATH
) -> None:
    now = _utc_now()
    client = _get_supabase()
    client.table("research_jobs").update(
        {"progress_json": progress, "updated_at": now}
    ).eq("job_id", job_id).neq("status", "cancelled").execute()


# Marks a job completed in Supabase and stores its result, usage, duration, stage timings, and trace events.
def complete_job(
    job_id: str,
    result: dict,
    progress: dict | None = None,
    execution_duration_seconds: float | None = None,
    total_tokens: int | None = None,
    db_path: Path | str = DB_PATH,
    stage_timings: dict | None = None,
    trace_events: list[dict] | None = None,
) -> None:
    now = _utc_now()
    payload: dict = {
        "status": "completed",
        "result_json": result,
        "error": None,
        "updated_at": now,
    }
    if progress is not None:
        payload["progress_json"] = progress
    if execution_duration_seconds is not None:
        payload["execution_duration_seconds"] = execution_duration_seconds
    if total_tokens is not None:
        payload["total_tokens"] = total_tokens
    if stage_timings is not None:
        payload["stage_timings_json"] = stage_timings

    client = _get_supabase()
    client.table("research_jobs").update(payload).eq("job_id", job_id).neq(
        "status", "cancelled"
    ).execute()
    _insert_job_events(client, job_id, trace_events)


# Inserts or updates a completed job result, duration, and token usage in Supabase.
def save_job_result(
    job_id: str,
    result: dict,
    mode: str = "extract",
    entity_type: str = "auto",
    target_url: str | None = None,
    college_name: str | None = None,
    progress: dict | None = None,
    execution_duration_seconds: float | None = None,
    total_tokens: int | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    now = _utc_now()
    row: dict = {
        "job_id": job_id,
        "target_url": target_url,
        "college_name": college_name,
        "mode": mode,
        "entity_type": entity_type,
        "status": "completed",
        "result_json": result,
        "error": None,
        "updated_at": now,
    }
    if progress is not None:
        row["progress_json"] = progress
    if execution_duration_seconds is not None:
        row["execution_duration_seconds"] = execution_duration_seconds
    if total_tokens is not None:
        row["total_tokens"] = total_tokens

    client = _get_supabase()
    existing = get_job(job_id)
    if existing is None:
        row["created_at"] = now
    client.table("research_jobs").upsert(row, on_conflict="job_id").execute()


# Marks a job failed in Supabase and stores its error, usage, duration, stage timings, and trace events.
def fail_job(
    job_id: str,
    error: str,
    execution_duration_seconds: float | None = None,
    total_tokens: int | None = None,
    db_path: Path | str = DB_PATH,
    stage_timings: dict | None = None,
    trace_events: list[dict] | None = None,
) -> None:
    now = _utc_now()
    payload: dict = {
        "status": "failed",
        "error": error,
        "updated_at": now,
    }
    if execution_duration_seconds is not None:
        payload["execution_duration_seconds"] = execution_duration_seconds
    if total_tokens is not None:
        payload["total_tokens"] = total_tokens
    if stage_timings is not None:
        payload["stage_timings_json"] = stage_timings

    client = _get_supabase()
    client.table("research_jobs").update(payload).eq("job_id", job_id).neq(
        "status", "cancelled"
    ).execute()
    _insert_job_events(client, job_id, trace_events)


# Marks a job cancelled in Supabase and stores available duration, token usage, stage timings, and trace events.
def cancel_job(
    job_id: str,
    error: str = "Cancelled by user.",
    execution_duration_seconds: float | None = None,
    total_tokens: int | None = None,
    db_path: Path | str = DB_PATH,
    stage_timings: dict | None = None,
    trace_events: list[dict] | None = None,
) -> dict | None:
    now = _utc_now()
    payload: dict = {
        "status": "cancelled",
        "error": error,
        "updated_at": now,
    }
    if execution_duration_seconds is not None:
        payload["execution_duration_seconds"] = execution_duration_seconds
    if total_tokens is not None:
        payload["total_tokens"] = total_tokens
    if stage_timings is not None:
        payload["stage_timings_json"] = stage_timings

    client = _get_supabase()
    client.table("research_jobs").update(payload).eq("job_id", job_id).in_(
        "status", ["queued", "running", "cancelled"]
    ).execute()
    _insert_job_events(client, job_id, trace_events)
    return get_job(job_id, db_path=db_path)


# Converts a Supabase research_jobs row dict into the API job payload format.
def _row_to_dict(row: dict) -> dict:
    return {
        "job_id": row["job_id"],
        "target_url": row.get("target_url"),
        "college_name": row.get("college_name"),
        "mode": row.get("mode") or "extract",
        "entity_type": row.get("entity_type") or "auto",
        "status": row["status"],
        "progress": _parse_json_field(row.get("progress_json")),
        "result": _parse_json_field(row.get("result_json")),
        "error": row.get("error"),
        "stage_timings": _parse_json_field(row.get("stage_timings_json")),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


# Fetches a single research job record by job_id from Supabase, or returns None if not found.
def get_job(job_id: str, db_path: Path | str = DB_PATH) -> dict | None:
    client = _get_supabase()
    resp = (
        client.table("research_jobs")
        .select("*")
        .eq("job_id", job_id)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    return _row_to_dict(rows[0]) if rows else None


# Fetches structured trace events for a single research job in execution order from Supabase.
def get_job_events(
    job_id: str, db_path: Path | str = DB_PATH
) -> list[dict]:
    client = _get_supabase()
    resp = (
        client.table("research_job_events")
        .select("event_json")
        .eq("job_id", job_id)
        .order("event_index")
        .execute()
    )
    return [_parse_json_field(row["event_json"]) for row in (resp.data or [])]


# Fetches the most recently updated completed research job from Supabase, or None if none exist.
def get_latest_completed_job(db_path: Path | str = DB_PATH) -> dict | None:
    client = _get_supabase()
    resp = (
        client.table("research_jobs")
        .select("*")
        .eq("status", "completed")
        .not_.is_("result_json", "null")
        .order("updated_at", desc=True)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    return _row_to_dict(rows[0]) if rows else None


# Marks any leftover queued or running jobs as failed on server startup after a crash/restart.
def mark_stale_jobs_failed(db_path: Path | str = DB_PATH) -> int:
    now = _utc_now()
    client = _get_supabase()
    resp = (
        client.table("research_jobs")
        .update(
            {
                "status": "failed",
                "error": "Server restarted before job completed.",
                "updated_at": now,
            }
        )
        .in_("status", ["queued", "running"])
        .execute()
    )
    return len(resp.data or [])
