import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import playwright_tools
from helper_functions import ResearchSession, TabWorkerContext


class MultiTabCrawlerTests(unittest.TestCase):
    # Verifies that try_claim_url atomically allows only one concurrent worker to claim the same URL.
    def test_try_claim_url_atomic_across_threads(self):
        session = ResearchSession(
            start_url="https://example.edu/",
            entity_type="university",
            mode="extract",
        )
        results = []
        barrier = threading.Barrier(6)

        # Worker that waits at a barrier and attempts to claim the same normalized URL.
        def _claim_worker(raw_url):
            barrier.wait()
            results.append(session.try_claim_url(raw_url))

        urls = [
            "https://example.edu/admissions/",
            "https://example.edu/admissions",
            "https://example.edu/admissions/#deadlines",
            "https://example.edu/admissions/",
            "https://example.edu/admissions",
            "https://example.edu/admissions/#top",
        ]
        threads = [threading.Thread(target=_claim_worker, args=(u,)) for u in urls]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 5)

    # Verifies that TabWorkerContext keeps button_registry, tool_names, and link_list_info isolated per tab.
    def test_tab_worker_context_isolation(self):
        tab_a = TabWorkerContext(tab_id="hub_a")
        tab_b = TabWorkerContext(tab_id="hub_b")

        tab_a.button_registry[0] = "International Tab"
        tab_a.tool_names["get_links"] = ["call_1"]
        tab_a.link_list_info["call_1"] = 120

        self.assertEqual(tab_b.button_registry, {})
        self.assertEqual(tab_b.tool_names, {})
        self.assertEqual(tab_b.link_list_info, {})

    # Verifies _start_researching_async opens 1 browser/context, runs 3 hub tabs concurrently, and invokes Gap-Resolver.
    def test_start_researching_async_single_browser_multi_tab_and_gap_resolver(self):
        session = ResearchSession(
            start_url="https://example.edu/",
            college_name="Example University",
            job_id="job-multi-1234",
            mode="extract",
            entity_type="university",
        )
        session.save_results = MagicMock(return_value={"organization": "Example University"})

        created_pages = []
        closed_pages = []

        # Builds a lightweight async mock Playwright Page object matching real JS evaluate contracts.
        def _make_mock_page():
            page = MagicMock()
            page.url = "https://example.edu/"
            page.goto = AsyncMock(return_value=None)
            page.wait_for_timeout = AsyncMock(return_value=None)
            page.title = AsyncMock(return_value="Example University")
            page.inner_text = AsyncMock(return_value="Admissions and Financial Aid")

            # Simulates Playwright evaluate() for SCAN_JS, _GET_LINKS_JS, and button scan.
            async def _eval(script, arg=None):
                if isinstance(arg, dict) and {"always", "headfoot", "guarded"} <= set(arg.keys()):
                    return "Example University offers engineering."
                if isinstance(arg, list):
                    return {
                        "total": 1,
                        "items": [
                            {
                                "href": "/admissions",
                                "label": "Admissions",
                                "region": "nav",
                                "ctx": "",
                            }
                        ],
                    }
                return []

            page.evaluate = AsyncMock(side_effect=_eval)

            mock_locator = MagicMock()
            mock_locator.evaluate_all = AsyncMock(
                return_value=[
                    {
                        "id": 0,
                        "control_text": "International Requirements",
                        "location": "main content",
                        "nearby_heading": "Admissions",
                        "target_hidden": True,
                        "target_text": "TOEFL required",
                    }
                ]
            )
            mock_nth = MagicMock()
            mock_nth.count = AsyncMock(return_value=1)
            mock_nth.is_visible = AsyncMock(return_value=True)
            mock_nth.get_attribute = AsyncMock(return_value="false")
            mock_nth.evaluate = AsyncMock(return_value="button")
            mock_nth.scroll_into_view_if_needed = AsyncMock(return_value=None)
            mock_nth.click = AsyncMock(return_value=None)
            mock_locator.nth = MagicMock(return_value=mock_nth)
            page.locator = MagicMock(return_value=mock_locator)

            # Records page closure on the mock tab.
            async def _close():
                closed_pages.append(page)

            page.close = _close
            created_pages.append(page)
            return page

        scout_page = _make_mock_page()
        mock_context = MagicMock()
        mock_context.new_page = AsyncMock(side_effect=_make_mock_page)
        mock_context.pages = [scout_page]

        mock_browser = MagicMock()
        mock_browser.contexts = [mock_context]
        mock_browser.close = AsyncMock(return_value=None)

        mock_playwright = MagicMock()

        class _MockAsyncPlaywrightCM:
            # Enters the mocked async_playwright context manager.
            async def __aenter__(self):
                return mock_playwright

            # Exits the mocked async_playwright context manager.
            async def __aexit__(self, exc_type, exc, tb):
                return False

        # Mock AsyncGroq client that ends each hub immediately via save_results tool call.
        mock_async_groq = MagicMock()
        mock_tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="save_results", arguments="{}"),
        )
        mock_resp = SimpleNamespace(
            usage=SimpleNamespace(total_tokens=42),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning="",
                        tool_calls=[mock_tc],
                    )
                )
            ],
        )
        mock_async_groq.chat.completions.create = AsyncMock(return_value=mock_resp)

        # Mock Gemini interaction returning no function calls so scan & gap-resolver finish cleanly.
        mock_interaction = SimpleNamespace(id="int_1", steps=[], usage=None)

        with (
            patch.object(
                playwright_tools,
                "async_playwright",
                return_value=_MockAsyncPlaywrightCM(),
            ),
            patch.object(
                playwright_tools,
                "start_browser_async",
                new=AsyncMock(return_value=(mock_browser, mock_context, scout_page)),
            ) as mock_browserbase_async,
            patch.object(
                playwright_tools.groq_manager,
                "get_async_client",
                return_value=mock_async_groq,
            ),
            patch.object(
                playwright_tools.genai_client.interactions,
                "create",
                return_value=mock_interaction,
            ),
            patch.object(
                playwright_tools,
                "run_commonapp_fallback_async",
                new=AsyncMock(return_value=[]),
            ) as mock_commonapp,
            patch.object(playwright_tools, "update_job_status"),
            patch.object(playwright_tools, "update_job_progress"),
            patch.object(playwright_tools, "complete_job") as mock_complete,
        ):
            result = asyncio.run(
                playwright_tools._start_researching_async(
                    session, start=0.0, job_id="job-multi-1234"
                )
            )

        self.assertEqual(result, {"organization": "Example University"})
        mock_browserbase_async.assert_awaited_once()
        mock_browser.close.assert_awaited_once()
        # 1 Scout tab + 3 Hub tabs + 1 Common App tab >= 5 tabs inside the Browserbase session
        self.assertGreaterEqual(len(created_pages), 5)
        self.assertEqual(len(closed_pages), len(created_pages) - 1)
        mock_commonapp.assert_awaited()
        mock_complete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
