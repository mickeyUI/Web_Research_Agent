import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from db import create_job, get_job, init_db, mark_stale_jobs_failed
from helper_functions import previous_result
from playwright_tools import start_researching

executor = ThreadPoolExecutor(max_workers=3)


# Initializes SQLite job storage on startup and cleanly shuts down the worker pool on exit.
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    mark_stale_jobs_failed()
    yield
    executor.shutdown(wait=False)


app = FastAPI(title="SUDEVA - Scholarship & University Data Extraction and Verification Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
    job_id = str(uuid.uuid4())
    job = create_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=payload.college_name,
        mode="extract",
        entity_type=payload.entity_type,
    )
    executor.submit(
        start_researching,
        target_url=payload.url,
        college_name=payload.college_name,
        fresh=payload.fresh,
        job_id=job_id,
        mode="extract",
        entity_type=payload.entity_type,
        priority_fields=payload.priority_fields,
    )
    return job


# Queues an asynchronous verification job against existing database/contribution values.
@app.post("/verify", status_code=202)
async def verify_endpoint(payload: VerifyRequest):
    job_id = str(uuid.uuid4())
    job = create_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=payload.college_name,
        mode="verify",
        entity_type=payload.entity_type,
    )
    executor.submit(
        start_researching,
        target_url=payload.url,
        college_name=payload.college_name,
        fresh=True,
        job_id=job_id,
        mode="verify",
        entity_type=payload.entity_type,
        priority_fields=payload.fields_to_verify,
        existing_data=payload.existing_data,
    )
    return job


# Polls SQLite for the status, progress, and final result of a queued/running research or verification job.
@app.get("/get_results")
async def get_research_result(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


# Returns a previously saved result by job_id, or the most recent completed result if omitted.
@app.get("/previous_results")
async def get_previous_result(job_id: str | None = None):
    try:
        return previous_result(job_id=job_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
