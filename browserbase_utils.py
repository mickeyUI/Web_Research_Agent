import asyncio
import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


# Creates a Browserbase cloud session synchronously and connects via Playwright CDP.
def start_browser_page(playwright):
    """Create and connect to a Browserbase session; never launch a local browser."""
    api_key = os.getenv("BROWSERBASE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "BROWSERBASE_API_KEY is required. Set it in your environment or .env file."
        )

    from browserbase import Browserbase

    session = Browserbase(api_key=api_key).sessions.create(api_timeout=3600)
    logger.info("Browserbase session started: https://browserbase.com/sessions/%s", session.id)
    browser = playwright.chromium.connect_over_cdp(session.connect_url)
    context = browser.contexts[0]
    page = context.pages[0] if context.pages else context.new_page()
    return browser, context, page


# Creates a Browserbase cloud session asynchronously and connects via async Playwright CDP.
async def start_browser_async(playwright):
    """Create and connect to a remote Browserbase browser session for multi-tab async crawling."""
    api_key = os.getenv("BROWSERBASE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "BROWSERBASE_API_KEY is required. Set it in your environment or .env file."
        )

    from browserbase import Browserbase

    session = await asyncio.to_thread(
        lambda: Browserbase(api_key=api_key).sessions.create(api_timeout=3600)
    )
    logger.info("Browserbase async session started: https://browserbase.com/sessions/%s", session.id)
    browser = await playwright.chromium.connect_over_cdp(session.connect_url)
    context = browser.contexts[0] if browser.contexts else await browser.new_context()
    page = context.pages[0] if context.pages else await context.new_page()
    return browser, context, page
