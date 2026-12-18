import asyncio
import logging
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_BROWSERBASE_TIMEOUT_SECONDS = 540  # 9 minutes
DEFAULT_UNAVAILABLE_COOLDOWN_SECONDS = 300  # 5 minutes


class BrowserServiceUnavailableError(RuntimeError):
    """Raised when all Browserbase API keys are exhausted, missing, or unreachable."""


class BrowserbaseKeyManager:
    """Manages a pool of Browserbase API keys with thread-safe round-robin rotation, failover, and cooldown."""

    # Collects unique BROWSERBASE_API_KEY* env vars into a thread-safe key pool.
    def __init__(self):
        self._lock = threading.Lock()
        self.keys = []
        self.current_idx = 0
        self._unavailable_until = 0.0
        self.reload_keys()

    # Scans environment variables for BROWSERBASE_API_KEY* entries and refreshes the key pool.
    def reload_keys(self) -> list[str]:
        with self._lock:
            keys = []
            primary = os.getenv("BROWSERBASE_API_KEY", "").strip()
            if primary:
                keys.append(primary)
            for k, v in sorted(os.environ.items()):
                if k.startswith("BROWSERBASE_API_KEY") and v and v.strip():
                    val = v.strip()
                    if val not in keys:
                        keys.append(val)
            self.keys = keys
            if self.current_idx >= len(self.keys):
                self.current_idx = 0
            self._unavailable_until = 0.0
            if not self.keys:
                logger.warning("No Browserbase API keys found in the environment.")
            else:
                logger.info("Initialized Browserbase key pool with %d key(s).", len(self.keys))
            return list(self.keys)

    # Returns True if the service is currently in a temporary cooldown after all keys failed.
    def is_unavailable(self) -> bool:
        with self._lock:
            return time.monotonic() < self._unavailable_until

    # Marks the Browserbase service temporarily unavailable for the given cooldown duration.
    def mark_unavailable(self, cooldown_seconds: int = DEFAULT_UNAVAILABLE_COOLDOWN_SECONDS) -> None:
        with self._lock:
            self._unavailable_until = time.monotonic() + cooldown_seconds

    # Clears any active unavailability cooldown (e.g., after a successful session connection).
    def clear_unavailable(self) -> None:
        with self._lock:
            self._unavailable_until = 0.0

    # Reserves a starting key index and returns the ordered candidate (idx, api_key) pairs for one attempt cycle.
    def _next_key_candidates(self) -> list[tuple[int, str]]:
        with self._lock:
            if not self.keys:
                raise BrowserServiceUnavailableError(
                    "Research service is temporarily unavailable. Please try again later."
                )
            pool_size = len(self.keys)
            start_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % pool_size
            return [
                ((start_idx + offset) % pool_size, self.keys[(start_idx + offset) % pool_size])
                for offset in range(pool_size)
            ]

    # Returns the currently active Browserbase API key, raising BrowserServiceUnavailableError if none are configured.
    def get_key(self) -> str:
        with self._lock:
            if not self.keys:
                raise BrowserServiceUnavailableError(
                    "Research service is temporarily unavailable. Please try again later."
                )
            return self.keys[self.current_idx]

    # Advances the active Browserbase key index to the next key in the pool and returns it.
    def rotate_to_next_key(self) -> str:
        with self._lock:
            if not self.keys:
                raise BrowserServiceUnavailableError(
                    "Research service is temporarily unavailable. Please try again later."
                )
            old_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.keys)
            logger.debug(
                "Rotated Browserbase key index from %d to %d (pool size=%d).",
                old_idx,
                self.current_idx,
                len(self.keys),
            )
            return self.keys[self.current_idx]

    # Creates a Browserbase session, distributing load round-robin and failing over across all keys on error.
    def create_session_with_rotation(self, api_timeout: int = DEFAULT_BROWSERBASE_TIMEOUT_SECONDS):
        from browserbase import Browserbase

        candidates = self._next_key_candidates()
        for pos, (idx, api_key) in enumerate(candidates):
            try:
                session = Browserbase(api_key=api_key).sessions.create(
                    api_timeout=api_timeout
                )
                self.clear_unavailable()
                return session
            except Exception as exc:
                logger.warning(
                    "Browserbase session creation failed on key #%d (%s); %s.",
                    idx,
                    type(exc).__name__,
                    "rotating to next key" if pos + 1 < len(candidates) else "no keys left",
                )
        self.mark_unavailable()
        raise BrowserServiceUnavailableError(
            "Research service is temporarily unavailable. Please try again later."
        )


browserbase_manager = BrowserbaseKeyManager()


# Creates and connects to a Browserbase session synchronously, rotating keys across both session creation and CDP connect.
def start_browser_page(playwright, api_timeout: int = DEFAULT_BROWSERBASE_TIMEOUT_SECONDS):
    """Create and connect to a Browserbase session; never launch a local browser."""
    from browserbase import Browserbase

    candidates = browserbase_manager._next_key_candidates()
    for pos, (idx, api_key) in enumerate(candidates):
        try:
            session = Browserbase(api_key=api_key).sessions.create(
                api_timeout=api_timeout
            )
            logger.info("Browserbase session started: https://browserbase.com/sessions/%s", session.id)
            browser = playwright.chromium.connect_over_cdp(session.connect_url)
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else context.new_page()
            browserbase_manager.clear_unavailable()
            return browser, context, page
        except Exception as exc:
            logger.warning(
                "Browserbase sync connection failed on key #%d (%s); %s.",
                idx,
                type(exc).__name__,
                "rotating to next key" if pos + 1 < len(candidates) else "no keys left",
            )
    browserbase_manager.mark_unavailable()
    raise BrowserServiceUnavailableError(
        "Research service is temporarily unavailable. Please try again later."
    )


# Creates and connects to a Browserbase session asynchronously, rotating keys across both session creation and CDP connect.
async def start_browser_async(playwright, api_timeout: int = DEFAULT_BROWSERBASE_TIMEOUT_SECONDS):
    """Create and connect to a remote Browserbase browser session for multi-tab async crawling."""
    from browserbase import Browserbase

    candidates = browserbase_manager._next_key_candidates()
    for pos, (idx, api_key) in enumerate(candidates):
        try:
            session = await asyncio.to_thread(
                lambda k=api_key: Browserbase(api_key=k).sessions.create(
                    api_timeout=api_timeout
                )
            )
            logger.info("Browserbase async session started: https://browserbase.com/sessions/%s", session.id)
            browser = await playwright.chromium.connect_over_cdp(session.connect_url)
            context = browser.contexts[0] if browser.contexts else await browser.new_context()
            page = context.pages[0] if context.pages else await context.new_page()
            browserbase_manager.clear_unavailable()
            return browser, context, page
        except Exception as exc:
            logger.warning(
                "Browserbase async connection failed on key #%d (%s); %s.",
                idx,
                type(exc).__name__,
                "rotating to next key" if pos + 1 < len(candidates) else "no keys left",
            )
    browserbase_manager.mark_unavailable()
    raise BrowserServiceUnavailableError(
        "Research service is temporarily unavailable. Please try again later."
    )
