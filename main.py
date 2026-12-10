import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, model_validator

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


app = FastAPI(title="Web Research Agent API", lifespan=lifespan)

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

    @model_validator(mode="after")
    def require_target(self) -> "ResearchRequest":
        if self.url is None and self.college_name is None:
            raise ValueError("Either 'url' or 'college_name' must be provided.")
        return self


# Queues an asynchronous research job in SQLite and returns its job_id immediately.
@app.post("/research", status_code=202)
async def research_endpoint(payload: ResearchRequest):
    job_id = str(uuid.uuid4())
    job = create_job(
        job_id=job_id,
        target_url=payload.url,
        college_name=payload.college_name,
    )
    executor.submit(
        start_researching,
        target_url=payload.url,
        college_name=payload.college_name,
        fresh=payload.fresh,
        job_id=job_id,
    )
    return job


# Polls SQLite for the status, progress, and final result of a queued/running research job.
@app.get("/get_results")
async def get_research_result(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


# Returns a previously saved research result by job_id, or the most recent completed result if omitted.
@app.get("/previous_results")
async def get_previous_result(job_id: str | None = None):
    try:
        return previous_result(job_id=job_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
