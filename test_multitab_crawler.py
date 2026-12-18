import asyncio
import os
import sys
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import browserbase_utils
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

    # Verifies BrowserbaseKeyManager discovers BROWSERBASE_API_KEY* env vars, rotates round-robin, and fails over on error.
    def test_browserbase_key_manager_rotation_and_failover(self):
        env_patch = {
            "BROWSERBASE_API_KEY": "bb-key-1",
            "BROWSERBASE_API_KEY2": "bb-key-2",
            "BROWSERBASE_API_KEY_DUP": "bb-key-1",
        }
        used_keys = []

        class _FakeSessions:
            # Initializes a fake Browserbase sessions resource for one API key.
            def __init__(self, api_key):
                self.api_key = api_key

            # Simulates session creation, failing on bb-key-1 during failover testing.
            def create(self, api_timeout=3600):
                used_keys.append(self.api_key)
                if fail_on_first["active"] and self.api_key == "bb-key-1":
                    raise RuntimeError("429 Too Many Requests")
                return SimpleNamespace(id=f"sess-{self.api_key}", connect_url="wss://fake")

        class _FakeBrowserbase:
            # Initializes a fake Browserbase client storing the passed API key.
            def __init__(self, api_key):
                self.sessions = _FakeSessions(api_key)

        fake_mod = ModuleType("browserbase")
        fake_mod.Browserbase = _FakeBrowserbase
        fail_on_first = {"active": False}

        with (
            patch.dict(os.environ, env_patch, clear=True),
            patch.dict(sys.modules, {"browserbase": fake_mod}),
        ):
            mgr = browserbase_utils.BrowserbaseKeyManager()
            self.assertEqual(mgr.keys[:2], ["bb-key-1", "bb-key-2"])
            self.assertEqual(mgr.keys.count("bb-key-1"), 1)

            # Round-robin across two calls
            s1 = mgr.create_session_with_rotation()
            s2 = mgr.create_session_with_rotation()
            self.assertEqual(s1.id, "sess-bb-key-1")
            self.assertEqual(s2.id, "sess-bb-key-2")

            # Failover when bb-key-1 fails
            used_keys.clear()
            fail_on_first["active"] = True
            s3 = mgr.create_session_with_rotation()
            self.assertEqual(s3.id, "sess-bb-key-2")
            self.assertEqual(used_keys, ["bb-key-1", "bb-key-2"])

    # Verifies CDP connect failures rotate keys, exhaustion raises BrowserServiceUnavailableError, and cooldown returns 503.
    def test_browserbase_cdp_rotation_exhaustion_and_503(self):
        env_patch = {
            "BROWSERBASE_API_KEY": "bb-key-1",
            "BROWSERBASE_API_KEY2": "bb-key-2",
        }
        timeouts = []

        class _FakeSessions:
            # Initializes a fake Browserbase sessions resource.
            def __init__(self, api_key):
                self.api_key = api_key

            # Records api_timeout and returns a fake session for CDP connection.
            def create(self, api_timeout=540):
                timeouts.append(api_timeout)
                return SimpleNamespace(
                    id=f"sess-{self.api_key}",
                    connect_url=f"wss://{self.api_key}",
                )

        class _FakeBrowserbase:
            # Initializes a fake Browserbase client.
            def __init__(self, api_key):
                self.sessions = _FakeSessions(api_key)

        fake_mod = ModuleType("browserbase")
        fake_mod.Browserbase = _FakeBrowserbase

        mock_page = MagicMock()
        mock_context = MagicMock()
        mock_context.pages = [mock_page]
        mock_browser = MagicMock()
        mock_browser.contexts = [mock_context]

        cdp_calls = []

        # Fails CDP handshake on the first URL and succeeds on the second.
        async def _connect_cdp(url):
            cdp_calls.append(url)
            if len(cdp_calls) == 1:
                raise RuntimeError("CDP handshake failed")
            return mock_browser

        mock_pw = MagicMock()
        mock_pw.chromium.connect_over_cdp = AsyncMock(side_effect=_connect_cdp)

        with (
            patch.dict(os.environ, env_patch, clear=True),
            patch.dict(sys.modules, {"browserbase": fake_mod}),
        ):
            browserbase_utils.browserbase_manager.reload_keys()
            browser, context, page = asyncio.run(
                browserbase_utils.start_browser_async(mock_pw)
            )
            self.assertIs(browser, mock_browser)
            self.assertEqual(timeouts, [540, 540])
            self.assertEqual(len(cdp_calls), 2)
            self.assertFalse(browserbase_utils.browserbase_manager.is_unavailable())

            # Now fail all CDP connections to trigger exhaustion + cooldown
            mock_pw.chromium.connect_over_cdp = AsyncMock(
                side_effect=RuntimeError("Quota exhausted")
            )
            with self.assertRaises(browserbase_utils.BrowserServiceUnavailableError):
                asyncio.run(browserbase_utils.start_browser_async(mock_pw))
            self.assertTrue(browserbase_utils.browserbase_manager.is_unavailable())

            # Verify /research returns 503 during cooldown
            from fastapi.testclient import TestClient
            import main

            client = TestClient(main.app)
            resp = client.post("/research", json={"url": "https://example.edu/"})
            self.assertEqual(resp.status_code, 503)
            browserbase_utils.browserbase_manager.clear_unavailable()

    # Verifies /health returns 503 while initializing and 200 when ready, while /live always returns 200.
    def test_health_and_live_endpoints(self):
        from fastapi.testclient import TestClient
        import main

        main.app.state.ready = False
        unstarted_client = TestClient(main.app)
        self.assertEqual(unstarted_client.get("/live").status_code, 200)
        resp_not_ready = unstarted_client.get("/health")
        self.assertEqual(resp_not_ready.status_code, 503)
        self.assertEqual(resp_not_ready.json(), {"status": "initializing"})

        with TestClient(main.app) as started_client:
            resp_ready = started_client.get("/health")
            self.assertEqual(resp_ready.status_code, 200)
            self.assertEqual(resp_ready.json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
