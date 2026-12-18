import asyncio
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app_logging import (
    LOGGER_NAMESPACE,
    configure_application_logging,
    safe_url_for_log,
)

configure_application_logging()

from browserbase_utils import browserbase_manager
from db import (
    cancel_job,
    create_job,
    get_job,
    get_job_events,
    init_db,
    mark_stale_jobs_failed,
)
from helper_functions import normalize_college_name, previous_result
from playwright_tools import start_researching

logger = logging.getLogger(f"{LOGGER_NAMESPACE}.{__name__}")

executor = ThreadPoolExecutor(max_workers=3)
ACTIVE_JOBS: dict[str, dict] = {}
ACTIVE_JOBS_LOCK = threading.Lock()


# Tracks an active job's Future and cancel_event and cleans up automatically when finished.
def _submit_job(job_id: str, **kwargs) -> None:
    cancel_event = threading.Event()
    with ACTIVE_JOBS_LOCK:
        ACTIVE_JOBS[job_id] = {"future": None, "cancel_event": cancel_event}

    future = executor.submit(
        start_researching,
        job_id=job_id,
        cancel_event=cancel_event,
        **kwargs,
    )
    with ACTIVE_JOBS_LOCK:
        if job_id in ACTIVE_JOBS:
            ACTIVE_JOBS[job_id]["future"] = future

    # Removes the job entry from ACTIVE_JOBS once execution finishes or is cancelled.
    def _cleanup(_fut):
        with ACTIVE_JOBS_LOCK:
            ACTIVE_JOBS.pop(job_id, None)

    future.add_done_callback(_cleanup)


# Initializes SQLite job storage on startup and cleanly shuts down the worker pool on exit.
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    init_db()
    mark_stale_jobs_failed()
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False
        executor.shutdown(wait=False)


app = FastAPI(title="SUDEVA - Scholarship & University Data Extraction and Verification Agent", lifespan=lifespan)
app.state.ready = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://unigress.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    url: str | None = None
    college_name: str | None = None
    fresh: bool = False
    entity_type: Literal["auto", "university", "scholarship"] = "auto"
    priority_fields: list[str] | None = None


class VerifyRequest(BaseModel):
    url: str
    college_name: str | None = None
    entity_type: Literal["auto", "university", "scholarship"] = "auto"
    fields_to_verify: list[str] | None = None
    existing_data: dict[str, Any] = {}


# Queues an asynchronous extraction job in SQLite and returns its job_id immediately.
@app.post("/research", status_code=202)
async def research_endpoint(payload: ResearchRequest):
    if browserbase_manager.is_unavailable():
        raise HTTPException(
            status_code=503,
            detail="Research service is temporarily unavailable. Please try again later.",
        )
    job_id = str(uuid.uuid4())
    college_name = normalize_college_name(payload.college_name)
    job = create_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=college_name,
        mode="extract",
        entity_type=payload.entity_type,
    )
    _submit_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=college_name,
        fresh=payload.fresh,
        mode="extract",
        entity_type=payload.entity_type,
        priority_fields=payload.priority_fields,
    )
    logger.info(
        "job=%s queued (mode=extract, target=%s).",
        job_id[:8],
        safe_url_for_log(payload.url),
    )
    return job


# Queues an asynchronous verification job against existing database/contribution values.
@app.post("/verify", status_code=202)
async def verify_endpoint(payload: VerifyRequest):
    if browserbase_manager.is_unavailable():
        raise HTTPException(
            status_code=503,
            detail="Research service is temporarily unavailable. Please try again later.",
        )
    job_id = str(uuid.uuid4())
    college_name = normalize_college_name(payload.college_name)
    job = create_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=college_name,
        mode="verify",
        entity_type=payload.entity_type,
    )
    _submit_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=college_name,
        fresh=True,
        mode="verify",
        entity_type=payload.entity_type,
        priority_fields=payload.fields_to_verify,
        existing_data=payload.existing_data,
    )
    logger.info(
        "job=%s queued (mode=verify, target=%s).",
        job_id[:8],
        safe_url_for_log(payload.url),
    )
    return job


# Cancels a queued or running research/verification job by job_id.
@app.post("/cancel")
async def cancel_endpoint(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job.get("status") in ("completed", "failed", "cancelled"):
        return job

    with ACTIVE_JOBS_LOCK:
        entry = ACTIVE_JOBS.get(job_id)

    if entry is not None:
        entry["cancel_event"].set()
        future = entry.get("future")
        if future is not None:
            future.cancel()

    updated = cancel_job(job_id)
    logger.info("job=%s cancellation requested.", job_id[:8])
    return updated or {"job_id": job_id, "status": "cancelled"}


# Formats a Server-Sent Event (SSE) frame with event name and JSON payload.
def _format_sse(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# Streams live job progress via Server-Sent Events and pushes the final result once saved to SQLite.
@app.get("/get_results")
async def get_research_result(job_id: str, request: Request):
    initial_job = get_job(job_id)
    if initial_job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    # Async generator that watches SQLite for progress updates and emits the final completed/failed event.
    async def event_stream():
        last_signature = None
        last_heartbeat = time.monotonic()

        while True:
            if await request.is_disconnected():
                break

            job = get_job(job_id)
            if job is None:
                yield _format_sse("failed", {"job_id": job_id, "error": "Job not found."})
                break

            status = job.get("status")
            if status == "completed":
                yield _format_sse("completed", job)
                break
            if status == "failed":
                yield _format_sse("failed", job)
                break
            if status == "cancelled":
                yield _format_sse("cancelled", job)
                break

            signature = (status, json.dumps(job.get("progress"), sort_keys=True))
            if signature != last_signature:
                last_signature = signature
                last_heartbeat = time.monotonic()
                yield _format_sse("progress", job)
            elif time.monotonic() - last_heartbeat >= 15.0:
                last_heartbeat = time.monotonic()
                yield ": keepalive\n\n"

            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# Returns a previously saved result by job_id, or the most recent completed result if omitted.
@app.get("/previous_results")
async def get_previous_result(job_id: str | None = None):
    try:
        return previous_result(job_id=job_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/job_trace")
async def get_research_job_trace(job_id: str):
    """Return sanitized model and tool traces without prompt or page contents."""
    if get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"job_id": job_id, "events": get_job_events(job_id)}


# Lightweight liveness endpoint for platform deploy checks during startup.
@app.get("/live")
async def live_endpoint():
    return {"status": "alive"}


# Fast non-blocking readiness endpoint polled by the frontend before showing the research form.
@app.get("/health")
async def health_endpoint():
    if not getattr(app.state, "ready", False):
        return JSONResponse(status_code=503, content={"status": "initializing"})
    return {"status": "ok"}
