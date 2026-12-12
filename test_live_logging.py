import logging
import os
import unittest
from unittest.mock import patch

from app_logging import (
    LOGGER_NAMESPACE,
    configure_application_logging,
    safe_url_for_log,
)
from helper_functions import ResearchSession, UNIVERSITY_NOTE_FIELDS, save_note
from playwright_tools import openPage


class LiveLoggingTests(unittest.TestCase):
    def test_logging_configuration_is_tiered_and_idempotent(self):
        logger = logging.getLogger(LOGGER_NAMESPACE)
        original_level = logger.level
        original_propagate = logger.propagate
        original_levels = {
            handler: handler.level
            for handler in logger.handlers
            if getattr(handler, "_web_research_agent_console", False)
        }

        try:
            with patch.dict(os.environ, {"WEB_RESEARCH_LOG_LEVEL": "DEBUG"}):
                configure_application_logging()
                configure_application_logging()

            handlers = [
                handler
                for handler in logger.handlers
                if getattr(handler, "_web_research_agent_console", False)
            ]
            self.assertEqual(len(handlers), 1)
            self.assertEqual(logger.level, logging.DEBUG)
            self.assertEqual(handlers[0].level, logging.DEBUG)
            self.assertEqual(
                handlers[0].formatter._fmt,
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            )
        finally:
            logger.setLevel(original_level)
            logger.propagate = original_propagate
            for handler, level in original_levels.items():
                handler.setLevel(level)
            for handler in list(logger.handlers):
                if (
                    getattr(handler, "_web_research_agent_console", False)
                    and handler not in original_levels
                ):
                    logger.removeHandler(handler)

    def test_safe_url_removes_credentials_query_and_fragment(self):
        result = safe_url_for_log(
            "https://user:password@example.edu/admissions?token=secret#section"
        )

        self.assertEqual(result, "https://example.edu/admissions")
        self.assertNotIn("password", result)
        self.assertNotIn("secret", result)

    def test_navigation_progress_logs_safe_url_and_job_context(self):
        session = ResearchSession()

        class FakePage:
            url = "about:blank"

            def goto(self, url, timeout, wait_until):
                self.url = url

        page = FakePage()
        target_url = "https://user:password@example.edu/admissions?token=secret"

        with patch("playwright_tools.reveal_relevant_hidden_content"), self.assertLogs(
            f"{LOGGER_NAMESPACE}.playwright_tools", level="INFO"
        ) as captured:
            result = openPage(url=target_url, page=page, session=session)

        output = "\n".join(captured.output)
        self.assertEqual(result, f"navigated to link: {target_url}")
        self.assertIn(f"job={session.job_id[:8]}", output)
        self.assertIn("https://example.edu/admissions", output)
        self.assertNotIn("password", output)
        self.assertNotIn("secret", output)

    def test_saved_note_log_omits_extracted_value(self):
        session = ResearchSession()
        field = UNIVERSITY_NOTE_FIELDS[0]
        private_value = "sensitive extracted value"
        page = type("FakePage", (), {"url": "https://example.edu/admissions"})()

        with self.assertLogs(
            f"{LOGGER_NAMESPACE}.helper_functions", level="INFO"
        ) as captured:
            result = save_note(field, private_value, page=page, session=session)

        self.assertIn("saved", result)
        self.assertIn(field, "\n".join(captured.output))
        self.assertNotIn(private_value, "\n".join(captured.output))


if __name__ == "__main__":
    unittest.main()
