import asyncio
import unittest
from unittest.mock import patch

from helper_functions import (
    ResearchSession,
    UNIVERSITY_NOTE_FIELDS,
    get_ext_tools,
    normalize_college_name,
    resolve_college_name,
    save_notes,
    select_obvious_controls,
    trace_event,
)
from main import ResearchRequest, VerifyRequest, research_endpoint, verify_endpoint
from playwright_tools import (
    _navigator_bad_request_details,
    _trace_argument_summary,
    _to_gemini_tools,
    prune_older_get_links,
    reveal_relevant_hidden_content,
    runFunction,
)


class CrawlerOptimizationTests(unittest.TestCase):
    def test_batch_save_preserves_validation_source_and_target_status(self):
        session = ResearchSession(start_url="https://amherst.edu")
        session.page = type("FakePage", (), {"url": "https://amherst.edu/admission"})()
        first_field, second_field = UNIVERSITY_NOTE_FIELDS[:2]
        session.target_manager = [
            {"target": first_field, "status": "unknown"},
            {"target": second_field, "status": "unknown"},
        ]
        session.target_field = {"target": first_field, "status": "unknown"}

        result = runFunction(
            "save_notes",
            {
                "notes": [
                    {"field": first_field, "value": "First fact"},
                    {"field": "not_a_valid_field", "value": "Rejected fact"},
                    {"field": second_field, "value": "Second fact"},
                    {"field": second_field},
                ]
            },
            session=session,
        )

        self.assertIn("saved 2/4 entries", result)
        self.assertIn("unknown field", result)
        self.assertEqual(len(session.notes), 2)
        self.assertEqual(
            [note["field"] for note in session.notes],
            [first_field, second_field],
        )
        self.assertTrue(
            all(
                note["source"] == "https://amherst.edu/admission"
                for note in session.notes
            )
        )
        self.assertEqual(session.target_manager[0]["status"], "found")
        self.assertEqual(session.target_manager[1]["status"], "found")
        self.assertEqual(session.target_field["status"], "found")

    def test_empty_batch_is_a_successful_no_op(self):
        session = ResearchSession()
        result = runFunction("save_notes", {"notes": []}, session=session)

        self.assertEqual(result, "no supported facts to save")
        self.assertEqual(session.notes, [])

    def test_extraction_schema_exposes_batch_array_as_gemini_tool(self):
        tools = get_ext_tools("university")
        self.assertEqual(tools[0]["function"]["name"], "save_notes")
        notes_schema = tools[0]["function"]["parameters"]["properties"]["notes"]
        self.assertEqual(notes_schema["type"], "array")
        self.assertEqual(
            notes_schema["items"]["properties"]["field"]["enum"],
            UNIVERSITY_NOTE_FIELDS,
        )

        gemini_tools = _to_gemini_tools(tools)
        self.assertEqual(gemini_tools[0]["name"], "save_notes")
        self.assertEqual(
            gemini_tools[0]["parameters"]["properties"]["notes"]["type"], "array"
        )

    def test_batch_trace_summary_records_count_without_fact_values(self):
        private_value = "private extracted content"
        summary = _trace_argument_summary(
            {
                "notes": [
                    {"field": "organization", "value": private_value},
                    {"field": "country_located", "value": private_value},
                ]
            }
        )

        self.assertEqual(summary["notes"], {"type": "list", "length": 2})
        self.assertNotIn(private_value, str(summary))

    def test_college_name_normalization_and_resolution(self):
        self.assertIsNone(normalize_college_name("  string  "))
        self.assertIsNone(normalize_college_name("   "))
        self.assertEqual(normalize_college_name("  Amherst   College "), "Amherst College")
        self.assertEqual(
            resolve_college_name(
                None,
                "https://www.amherst.edu/admission",
                [{"field": "organization", "value": "Amherst College"}],
            ),
            "Amherst College",
        )
        self.assertEqual(
            resolve_college_name(
                "string",
                "https://www.amherst.edu/admission",
                notes_for_session=[],
            ),
            "Amherst",
        )
        self.assertEqual(
            resolve_college_name(
                "Provided Name",
                "https://www.amherst.edu/admission",
                [{"field": "organization", "value": "Other Name"}],
            ),
            "Provided Name",
        )

    def test_api_does_not_persist_schema_placeholder_college_name(self):
        with patch("main.create_job", return_value={"job_id": "test-job"}) as create_job, patch(
            "main._submit_job"
        ) as submit_job:
            asyncio.run(
                research_endpoint(
                    ResearchRequest(url="https://www.amherst.edu/", college_name="string")
                )
            )
            asyncio.run(
                verify_endpoint(
                    VerifyRequest(url="https://www.amherst.edu/", college_name=" string ")
                )
            )

        self.assertIsNone(create_job.call_args_list[0].kwargs["college_name"])
        self.assertIsNone(create_job.call_args_list[1].kwargs["college_name"])
        self.assertIsNone(submit_job.call_args_list[0].kwargs["college_name"])
        self.assertIsNone(submit_job.call_args_list[1].kwargs["college_name"])

    def test_bad_request_metadata_is_classified_without_storing_message(self):
        class FakeProviderError(Exception):
            status_code = 400
            code = 400
            body = {
                "error": {
                    "code": "tool_use_failed",
                    "message": "private provider response",
                }
            }

            def __str__(self):
                return "tool_use_failed: private provider response"

        provider_error = FakeProviderError()
        details = _navigator_bad_request_details(provider_error)
        self.assertEqual(details["retry_classification"], "tool_use_failed")
        self.assertEqual(
            details["retry_action"], "append_tool_guidance_and_retry"
        )
        self.assertEqual(details["provider_status_code"], 400)
        self.assertEqual(details["provider_error_code"], "tool_use_failed")
        self.assertNotIn("private provider response", str(details))

        session = ResearchSession()
        with self.assertRaises(FakeProviderError):
            with trace_event(session, "model_request") as event:
                raise provider_error
        event.update(details)
        self.assertEqual(
            session.trace_events[0]["retry_classification"], "tool_use_failed"
        )
        self.assertNotIn("private provider response", str(session.trace_events[0]))

        class OtherBadRequest(FakeProviderError):
            body = {"error": {"code": "invalid_request", "message": "private"}}

            def __str__(self):
                return "invalid_request: private"

        other_details = _navigator_bad_request_details(OtherBadRequest())
        self.assertEqual(other_details["retry_classification"], "bad_request")
        self.assertEqual(other_details["retry_action"], "stop")
        self.assertNotIn("private", str(other_details))

    def test_context_compaction_preserves_tool_pairs_and_recent_results(self):
        session = ResearchSession()
        session.tool_names = {
            "scan-old": "scanAndExtract",
            "scan-new": "scanAndExtract",
            "links-old": "get_links",
            "links-new": "get_links",
        }
        session.link_list_info = {
            "links-old": {"path": "/admission", "count": "14"},
        }
        messages = [
            {"role": "system", "content": "Keep these instructions."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "scan-old"},
                    {"id": "links-old"},
                    {"id": "scan-new"},
                    {"id": "links-new"},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "scan-old",
                "content": "old extraction result " * 20,
            },
            {
                "role": "tool",
                "tool_call_id": "links-old",
                "content": "[get_links] " + "old links " * 20,
            },
            {
                "role": "tool",
                "tool_call_id": "scan-new",
                "content": "recent extraction result",
            },
            {
                "role": "tool",
                "tool_call_id": "links-new",
                "content": "[get_links] recent links",
            },
        ]

        original_count = len(messages)
        original_ids = [
            message["tool_call_id"]
            for message in messages
            if message.get("role") == "tool"
        ]
        result = prune_older_get_links(messages, session=session)

        self.assertIs(result, messages)
        self.assertEqual(len(result), original_count)
        self.assertEqual(
            [
                message["tool_call_id"]
                for message in result
                if message.get("role") == "tool"
            ],
            original_ids,
        )
        assistant_call_ids = {
            call["id"]
            for message in result
            if message.get("role") == "assistant"
            for call in message.get("tool_calls", [])
        }
        self.assertEqual(assistant_call_ids, set(original_ids))
        self.assertIn("Older extraction result omitted", result[2]["content"])
        self.assertIn("Older link list", result[3]["content"])
        self.assertEqual(result[4]["content"], "recent extraction result")
        self.assertEqual(result[5]["content"], "[get_links] recent links")

    def test_control_selection_uses_rules_and_calls_llm_only_for_ambiguous(self):
        controls = [
            {
                "id": 1,
                "control_text": "Financial Aid",
                "nearby_heading": "",
                "target_text": "",
                "location": "main content",
                "target_hidden": True,
            },
            {
                "id": 2,
                "control_text": "Alumni Events",
                "nearby_heading": "",
                "target_text": "",
                "location": "main content",
                "target_hidden": True,
            },
            {
                "id": 3,
                "control_text": "Admissions",
                "nearby_heading": "",
                "target_text": "",
                "location": "navigation",
                "target_hidden": True,
            },
            {
                "id": 4,
                "control_text": "More Information",
                "nearby_heading": "Student Services",
                "target_text": "",
                "location": "main content",
                "target_hidden": True,
            },
        ]
        selected, ambiguous = select_obvious_controls(controls)
        self.assertEqual(selected, [1])
        self.assertEqual([control["id"] for control in ambiguous], [4])

        class FakePage:
            def wait_for_timeout(self, _milliseconds):
                pass

        page = FakePage()
        with patch("playwright_tools.get_expandable_controls", return_value=controls), patch(
            "playwright_tools.ask_llm_for_relevant_controls", return_value=[4]
        ) as ask_llm, patch(
            "playwright_tools.expand_selected_controls", return_value=2
        ) as expand:
            reveal_relevant_hidden_content(page, max_rounds=1)

        ask_llm.assert_called_once_with([controls[3]])
        expand.assert_called_once_with(page, [1, 4])


if __name__ == "__main__":
    unittest.main()
