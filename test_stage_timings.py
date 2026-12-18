import asyncio
import unittest
from types import SimpleNamespace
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


# In-memory query builder simulating Supabase PostgREST table operations for unit tests.
class _FakeTableQuery:
    # Initializes query state against an in-memory table list and conflict key configuration.
    def __init__(self, rows: list[dict], conflict_keys: tuple[str, ...]):
        self._rows = rows
        self._conflict_keys = conflict_keys
        self._op: str | None = None
        self._payload = None
        self._filters: list = []
        self._order_col: str | None = None
        self._order_desc = False
        self._limit: int | None = None

    # Marks the query as a SELECT operation.
    def select(self, *_args):
        self._op = "select"
        return self

    # Marks the query as an INSERT operation with the given row or list of rows.
    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    # Marks the query as an UPSERT operation with the given row or list of rows.
    def upsert(self, payload, **_kwargs):
        self._op = "upsert"
        self._payload = payload
        return self

    # Marks the query as an UPDATE operation with the given column updates.
    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    # Adds an equality filter on a column.
    def eq(self, col: str, val):
        self._filters.append(lambda r: r.get(col) == val)
        return self

    # Adds an inequality filter on a column.
    def neq(self, col: str, val):
        self._filters.append(lambda r: r.get(col) != val)
        return self

    # Adds an IN filter on a column.
    def in_(self, col: str, vals):
        self._filters.append(lambda r: r.get(col) in vals)
        return self

    # Adds an ordering clause for SELECT results.
    def order(self, col: str, desc: bool = False):
        self._order_col = col
        self._order_desc = desc
        return self

    # Limits the number of returned SELECT rows.
    def limit(self, n: int):
        self._limit = n
        return self

    # Executes the configured in-memory operation and returns a SimpleNamespace(data=...).
    def execute(self):
        if self._op == "insert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            for item in items:
                self._rows.append(dict(item))
            return SimpleNamespace(data=items)

        if self._op == "upsert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            for item in items:
                match = next(
                    (
                        row
                        for row in self._rows
                        if all(row.get(k) == item.get(k) for k in self._conflict_keys)
                    ),
                    None,
                )
                if match is not None:
                    match.update(item)
                else:
                    self._rows.append(dict(item))
            return SimpleNamespace(data=items)

        if self._op == "update":
            updated = []
            for row in self._rows:
                if all(f(row) for f in self._filters):
                    row.update(self._payload)
                    updated.append(dict(row))
            return SimpleNamespace(data=updated)

        matched = [dict(r) for r in self._rows if all(f(r) for f in self._filters)]
        if self._order_col is not None:
            matched.sort(key=lambda r: r.get(self._order_col), reverse=self._order_desc)
        if self._limit is not None:
            matched = matched[: self._limit]
        return SimpleNamespace(data=matched)


# In-memory Supabase client stub storing research_jobs and research_job_events tables.
class _FakeSupabaseClient:
    # Initializes empty in-memory tables for jobs and trace events.
    def __init__(self):
        self.tables: dict[str, list[dict]] = {
            "research_jobs": [],
            "research_job_events": [],
        }
        self._conflict_keys = {
            "research_jobs": ("job_id",),
            "research_job_events": ("job_id", "event_index"),
        }

    # Returns a query builder bound to the requested in-memory table.
    def table(self, name: str) -> _FakeTableQuery:
        return _FakeTableQuery(self.tables[name], self._conflict_keys[name])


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

    # Verifies stage_timings persist through complete_job and are returned by get_job.
    def test_stage_timings_persist_and_return_with_job(self):
        timings = {
            "browser_navigation": {
                "count": 2,
                "total_seconds": 1.25,
                "max_seconds": 0.9,
            }
        }
        fake_client = _FakeSupabaseClient()

        with patch("db._get_supabase", return_value=fake_client):
            init_db()
            create_job("timed-job")
            complete_job(
                "timed-job",
                {},
                stage_timings=timings,
            )

            job = get_job("timed-job")

        self.assertIsNotNone(job)
        self.assertEqual(job["stage_timings"], timings)

    # Verifies stage_timings persist for both failed and cancelled jobs.
    def test_stage_timings_persist_for_failed_and_cancelled_jobs(self):
        timings = {
            "retry_wait": {
                "count": 1,
                "total_seconds": 2.0,
                "max_seconds": 2.0,
            }
        }
        fake_client = _FakeSupabaseClient()

        with patch("db._get_supabase", return_value=fake_client):
            init_db()
            create_job("failed-job")
            create_job("cancelled-job")
            fail_job(
                "failed-job",
                "test failure",
                stage_timings=timings,
            )
            cancel_job(
                "cancelled-job",
                stage_timings=timings,
            )

            failed_job = get_job("failed-job")
            cancelled_job = get_job("cancelled-job")

        self.assertIsNotNone(failed_job)
        self.assertIsNotNone(cancelled_job)
        self.assertEqual(failed_job["stage_timings"], timings)
        self.assertEqual(cancelled_job["stage_timings"], timings)

    # Verifies init_db initializes and validates the Supabase client connection.
    def test_init_db_validates_supabase_client(self):
        fake_client = _FakeSupabaseClient()
        with patch("db._get_supabase", return_value=fake_client) as mock_get:
            init_db()
        mock_get.assert_called_once()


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

        fake_client = _FakeSupabaseClient()
        with patch("db._get_supabase", return_value=fake_client):
            init_db()
            create_job("completed-trace")
            create_job("failed-trace")
            create_job("cancelled-trace")
            complete_job(
                "completed-trace",
                {},
                trace_events=session.trace_events,
            )
            fail_job(
                "failed-trace",
                "test failure",
                trace_events=session.trace_events,
            )
            cancel_job(
                "cancelled-trace",
                trace_events=session.trace_events,
            )

            completed = get_job_events("completed-trace")
            failed = get_job_events("failed-trace")
            cancelled = get_job_events("cancelled-trace")

        self.assertEqual([event["sequence"] for event in completed], [1, 2])
        self.assertEqual(completed[1]["parent_sequence"], completed[0]["sequence"])
        self.assertEqual(failed, completed)
        self.assertEqual(cancelled, completed)


if __name__ == "__main__":
    unittest.main()
