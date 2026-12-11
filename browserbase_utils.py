import os

from dotenv import load_dotenv

load_dotenv()


def start_browser_page(playwright):
    """Create and connect to a Browserbase session; never launch a local browser."""
    api_key = os.getenv("BROWSERBASE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "BROWSERBASE_API_KEY is required. Set it in your environment or .env file."
        )

    from browserbase import Browserbase

    session = Browserbase(api_key=api_key).sessions.create(api_timeout=3600)
    print(f"Browserbase session: https://browserbase.com/sessions/{session.id}")
    browser = playwright.chromium.connect_over_cdp(session.connect_url)
    context = browser.contexts[0]
    page = context.pages[0] if context.pages else context.new_page()
    return browser, context, page
