import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from db import (
    cancel_job,
    complete_job,
    create_job,
    fail_job,
    get_job,
    get_job_events,
    init_db,
)
from fastapi import HTTPException
from helper_functions import ResearchSession, timed_stage, trace_event
from main import get_research_job_trace
from playwright_tools import _trace_argument_summary


class StageTimingTests(unittest.TestCase):
    def test_timed_stage_records_success_and_exception(self):
        session = ResearchSession()

        with timed_stage(session, "browser_navigation"):
            pass

        with self.assertRaises(RuntimeError):
            with timed_stage(session, "browser_navigation"):
                raise RuntimeError("navigation failed")

        timing = session.stage_timings["browser_navigation"]
        self.assertEqual(timing["count"], 2)
        self.assertGreaterEqual(timing["total_seconds"], 0)
        self.assertGreaterEqual(timing["max_seconds"], 0)

    def test_stage_timings_persist_and_return_with_job(self):
        timings = {
            "browser_navigation": {
                "count": 2,
                "total_seconds": 1.25,
                "max_seconds": 0.9,
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "jobs.db"
            init_db(db_path)
            create_job("timed-job", db_path=db_path)
            complete_job(
                "timed-job",
                {},
                db_path=db_path,
                stage_timings=timings,
            )

            job = get_job("timed-job", db_path=db_path)

        self.assertIsNotNone(job)
        self.assertEqual(job["stage_timings"], timings)

    def test_stage_timings_persist_for_failed_and_cancelled_jobs(self):
        timings = {
            "retry_wait": {
                "count": 1,
                "total_seconds": 2.0,
                "max_seconds": 2.0,
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "jobs.db"
            init_db(db_path)
            create_job("failed-job", db_path=db_path)
            create_job("cancelled-job", db_path=db_path)
            fail_job(
                "failed-job",
                "test failure",
                db_path=db_path,
                stage_timings=timings,
            )
            cancel_job(
                "cancelled-job",
                db_path=db_path,
                stage_timings=timings,
            )

            failed_job = get_job("failed-job", db_path=db_path)
            cancelled_job = get_job("cancelled-job", db_path=db_path)

        self.assertIsNotNone(failed_job)
        self.assertIsNotNone(cancelled_job)
        self.assertEqual(failed_job["stage_timings"], timings)
        self.assertEqual(cancelled_job["stage_timings"], timings)

    def test_init_db_migrates_existing_jobs_table(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "legacy-jobs.db"
            connection = sqlite3.connect(db_path)
            try:
                connection.execute(
                    """
                    CREATE TABLE research_jobs (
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
                connection.commit()
            finally:
                connection.close()

            init_db(db_path)

            connection = sqlite3.connect(db_path)
            try:
                columns = {
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(research_jobs);"
                    )
                }
            finally:
                connection.close()

        self.assertIn("stage_timings_json", columns)


class JobTraceTests(unittest.TestCase):
    def test_trace_endpoint_returns_events_and_404_for_unknown_jobs(self):
        events = [{"sequence": 1, "event_type": "model_request"}]
        with patch("main.get_job", return_value={"job_id": "trace-job"}), patch(
            "main.get_job_events", return_value=events
        ):
            result = asyncio.run(get_research_job_trace("trace-job"))

        self.assertEqual(result, {"job_id": "trace-job", "events": events})

        with patch("main.get_job", return_value=None):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(get_research_job_trace("missing-job"))
        self.assertEqual(raised.exception.status_code, 404)

    def test_tool_argument_summary_omits_query_secrets_and_values(self):
        summary = _trace_argument_summary(
            {
                "url": "https://user:password@example.edu/admissions?token=private",
                "field": "tuition",
                "value": "private page content",
            }
        )

        self.assertEqual(summary["url"], {"host": "example.edu", "path": "/admissions"})
        self.assertEqual(summary["field"], "tuition")
        self.assertEqual(summary["value"], {"type": "str", "length": 20})
        self.assertNotIn("private", str(summary))

    def test_trace_event_records_success_and_error_without_error_message(self):
        session = ResearchSession()

        with trace_event(session, "model_request", stage="navigator_llm") as event:
            event["response_category"] = "tool_calls"

        with self.assertRaisesRegex(RuntimeError, "private details"):
            with trace_event(session, "tool_call", tool_name="openPage"):
                raise RuntimeError("private details")

        successful, failed = session.trace_events
        self.assertEqual(successful["sequence"], 1)
        self.assertEqual(successful["outcome"], "success")
        self.assertEqual(successful["response_category"], "tool_calls")
        self.assertEqual(failed["sequence"], 2)
        self.assertEqual(failed["outcome"], "error")
        self.assertEqual(failed["error_type"], "RuntimeError")
        self.assertNotIn("private details", str(failed))
        self.assertGreaterEqual(failed["duration_seconds"], 0)

    def test_job_trace_persists_in_execution_order_on_terminal_paths(self):
        session = ResearchSession()
        with trace_event(session, "model_request", stage="navigator_llm") as model:
            model["tool_names"] = ["openPage"]
        with trace_event(
            session,
            "tool_call",
            parent_sequence=model["sequence"],
            tool_name="openPage",
        ):
            pass

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "trace-jobs.db"
            init_db(db_path)
            create_job("completed-trace", db_path=db_path)
            create_job("failed-trace", db_path=db_path)
            create_job("cancelled-trace", db_path=db_path)
            complete_job(
                "completed-trace",
                {},
                db_path=db_path,
                trace_events=session.trace_events,
            )
            fail_job(
                "failed-trace",
                "test failure",
                db_path=db_path,
                trace_events=session.trace_events,
            )
            cancel_job(
                "cancelled-trace",
                db_path=db_path,
                trace_events=session.trace_events,
            )

            completed = get_job_events("completed-trace", db_path=db_path)
            failed = get_job_events("failed-trace", db_path=db_path)
            cancelled = get_job_events("cancelled-trace", db_path=db_path)

        self.assertEqual([event["sequence"] for event in completed], [1, 2])
        self.assertEqual(completed[1]["parent_sequence"], completed[0]["sequence"])
        self.assertEqual(failed, completed)
        self.assertEqual(cancelled, completed)


if __name__ == "__main__":
    unittest.main()
