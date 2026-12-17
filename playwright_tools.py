import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from urllib.parse import urljoin, urlsplit

from app_logging import LOGGER_NAMESPACE, safe_url_for_log
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from groq import APIConnectionError, BadRequestError, RateLimitError
from playwright.async_api import async_playwright
from playwright.sync_api import sync_playwright

from commonapp_fallback import run_commonapp_fallback, run_commonapp_fallback_async
from db import (
    cancel_job,
    complete_job,
    fail_job,
    update_job_progress,
    update_job_status,
)
from helper_functions import (
    UNIVERSITY_HUBS,
    ResearchSession,
    TabWorkerContext,
    ask_llm_for_relevant_controls,
    call_user,
    clean_text,
    clean_url,
    ext_tools,
    fields,
    get_ext_tools,
    get_field_definitions,
    get_hub_missing_fields,
    get_missing_fields,
    get_notes_summary,
    get_verify_tools,
    groq_manager,
    is_hub_completed,
    is_junk,
    load_previous_results,
    nav_tools,
    nav_walkthrough_record,
    next_target_field,
    notes,
    reset_research_session,
    save_note,
    save_notes,
    save_results,
    resolve_college_name,
    select_obvious_controls,
    short_path,
    target_manager,
    trace_event,
    timed_stage,
    targets_unchecked,
    verify_tools,
)
from helper_functions import (
    set_target_url as set_helper_target_url,
)

logger = logging.getLogger(f"{LOGGER_NAMESPACE}.{__name__}")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()
nxt = next_target_field()
if nxt:
    target_field = nxt
# ------------------------------------------------------------ config ----
# Edit these lists/values freely; none of the logic below needs to change.
START_URL = "https://www.gatech.edu/"


def set_target_url(url: str):
    """Set global target URL in playwright_tools and helper_functions."""
    global START_URL
    START_URL = url
    set_helper_target_url(url)


# Site's base domain, computed ONCE from the start URL ("www." removed).
# It must stay fixed: if it were read from the current page, visiting a subdomain would shrink it.

GENERIC_LABELS = {
    "read more",
    "more",
    "click here",
    "here",
    "details",
    "learn more",
    "view",
    "view more",
    "more info",
    "find out more",
    "see more",
    "continue",
}

DEBUG_LINKS = (
    True  # prints counts and dropped links so you can tune the lists; set False later
)

LABEL_MAX = 60  # characters of label shown to the model
CTX_MAX = 60  # characters of context shown (only for generic labels)
WEBPAGE_BODYTEXT_MAX = 6000

link_registry = {}  # id -> real URL
url_to_id = {}  # real URL -> id, so the same URL keeps the same id across pages


# =====================================================================
# Stub old get_links results (issue 2)
#   - keep only the newest link list in full (idea 1)
#   - leave a descriptive placeholder behind (idea 3, with the hint)
#   - also stub the list once the model has moved to another page (idea 2)
# Paste this above your main loop. The three small edits INSIDE the loop
# are shown in the chat message.
# =====================================================================

STUB_PREFIX = "(link list from"  # placeholders start with this, which marks a message as already stubbed
SCAN_STUB_PREFIX = "(page text from"  # same idea for old scanPage results

# State filled in by the main loop
tool_names = {}  # tool_call_id -> tool name, so we can tell which results are get_links / openPage
link_list_info = {}  # tool_call_id -> {"path": page path, "count": number of links}, used in the placeholder
visited_links = []
page_history = []
page = None
current_hub = None
button_registry = {}  # btn_id -> {"label": str, "index": int}  populated by scanAndExtract's button detector

# =====================================================================


# Limit concurrent Chromium browser instances so parallel requests don't exhaust memory.
BROWSER_SEMAPHORE = threading.Semaphore(2)


# =======================================================================
client = groq_manager.get_client()


# Compacts stale navigator tool results while retaining their call/result protocol.
def prune_older_get_links(
    messages: list, session=None, aggressive: bool = False, tab=None
) -> list:
    """Compact stale tool results without breaking their assistant-call/result pairing."""
    if tab is not None:
        active_tool_names = tab.tool_names
        active_link_info = tab.link_list_info
    else:
        active_tool_names = session.tool_names if session is not None else tool_names
        active_link_info = session.link_list_info if session is not None else link_list_info
    tool_indices = {}
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            call_id = msg.get("tool_call_id", "")
            fn_name = active_tool_names.get(call_id, "")
            content = str(msg.get("content", ""))
            if content.startswith("[get_links]"):
                fn_name = "get_links"
            if fn_name in {"get_links", "scanAndExtract", "openPage", "clickButton"}:
                tool_indices.setdefault(fn_name, []).append(idx)

    keep_counts = {"get_links": 1, "scanAndExtract": 1, "openPage": 1}
    if not aggressive:
        keep_counts.update({"clickButton": 2})

    for fn_name, indices in tool_indices.items():
        keep_count = keep_counts.get(fn_name, 1)
        if len(indices) <= keep_count:
            continue
        for idx in indices[:-keep_count]:
            msg = messages[idx]
            call_id = msg.get("tool_call_id", "")
            content = str(msg.get("content", ""))
            if fn_name == "get_links":
                info = active_link_info.get(call_id, {})
                path = info.get("path", "previous page")
                count = info.get("count", "multiple")
                stub = f"(Older link list from {path}: {count} links omitted to conserve tokens.)"
            elif fn_name == "scanAndExtract":
                stub = "(Older extraction result omitted; saved notes remain in the session.)"
            elif fn_name == "openPage":
                stub = "(Earlier navigation result omitted; call/result pairing is preserved.)"
            else:
                stub = "(Earlier content-control result omitted; call/result pairing is preserved.)"
            if content != stub:
                msg["content"] = stub

    return messages


genai_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY_DAGNE") or os.environ.get("GEMINI_API_KEY")
)


def _to_gemini_tools(openai_tools: list) -> list:
    """Convert OpenAI-format tools to Antigravity Gemini SDK flat format.

    OpenAI:  [{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}]
    Gemini:  [{"type": "function", "name": ..., "description": ..., "parameters": ...}]
    """
    result = []
    for tool in openai_tools:
        if isinstance(tool, dict) and tool.get("type") == "function":
            fn = tool["function"]
            result.append(
                {
                    "type": "function",
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
    return result


# =====================================================================
# save_note tool: the model records a fact it found, with proof.
# Paste into your main file (it uses your global `page`).
# =====================================================================


# The only fields the model may save notes for (funding is flattened into four fields)


# --------------------------------------------------------- clickButton ----
# Clicks an interactive tab/accordion button by its btn_id within the active session.
def clickButton(btn_id: int, session=None, auto_scan: bool = False):
    """Click a tab/accordion button by its btn_id (from scanAndExtract's button list)."""
    active_registry = (
        session.button_registry if session is not None else button_registry
    )
    active_page = session.page if session is not None else globals().get("page")
    if btn_id not in active_registry:
        return f"error: btn_id {btn_id} not found. Call scanAndExtract first to get the button list."
    entry = active_registry[btn_id]
    label = entry.get("label", f"button {btn_id}")
    try:
        with timed_stage(session, "control_interaction"):
            btn = active_page.locator(f"[data-btn-id='{btn_id}']").first
            if btn.count() == 0 or not btn.is_visible():
                return f"error: button '{label}' is no longer visible on the page."
            btn.scroll_into_view_if_needed()
            btn.click()
            active_page.wait_for_timeout(700)  # let JS update the DOM
        if session is not None and active_page and hasattr(active_page, "url"):
            session.scanned_urls.discard(clean_url(active_page.url))
        logger.info(
            "job=%s content control clicked (button_id=%s, label=%r).",
            session.job_id[:8] if session is not None else "standalone",
            btn_id,
            label,
        )
        if auto_scan:
            scan_summary = scanAndExtract(session=session)
            with timed_stage(session, "link_discovery"):
                links_text = get_links(session=session)
            return f"Clicked '{label}'.\n\n{scan_summary}\n\n## Candidate Links on This Page\n{links_text}"
        return f"Clicked '{label}'. Call scanAndExtract again to read the revealed content."
    except Exception as e:
        logger.warning(
            "job=%s content control click failed (button_id=%s, error_type=%s).",
            session.job_id[:8] if session is not None else "standalone",
            btn_id,
            type(e).__name__,
        )
        return f"error clicking button '{label}': {e}"


# Dispatches a tool call by name and passes the request-scoped ResearchSession to session-aware tools.
def runFunction(
    function_name,
    arguments,
    session=None,
    page_text: str = "",
):
    functions = {
        "get_links": get_links,
        "openPage": openPage,
        "scanAndExtract": scanAndExtract,
        "save_note": save_note,
        "save_notes": save_notes,
        "save_verification": session.save_verification if session is not None else None,
        "save_results": save_results,
        "call_user": call_user,
        "clickButton": clickButton,
    }
    try:
        function = functions[function_name]
        args = arguments if isinstance(arguments, dict) else {}
        current_page = session.page if session is not None else globals().get("page")
        if function_name == "save_note":
            return save_note(page=current_page, session=session, **args)
        elif function_name == "save_notes":
            return save_notes(page=current_page, session=session, **args)
        elif function_name == "save_verification" and session is not None:
            return session.save_verification(
                page=current_page, page_text=page_text, **args
            )
        elif function_name == "save_results":
            return save_results(session=session)
        elif function_name == "openPage":
            link_id = args.get("link_id")
            url = args.get("url")
            return openPage(
                link_id=link_id,
                url=url,
                page=current_page,
                session=session,
                auto_inspect=True,
            )
        elif function_name == "clickButton":
            return clickButton(
                btn_id=args["btn_id"], session=session, auto_scan=True
            )
        elif function_name == "get_links":
            with timed_stage(session, "link_discovery"):
                return get_links(session=session)
        elif function_name == "scanAndExtract":
            return scanAndExtract(session=session)
        elif args:
            return function(**args)
        else:
            return function()
    except Exception as e:
        logger.warning(
            "job=%s tool execution failed (tool=%s, error_type=%s).",
            session.job_id[:8] if session is not None else "standalone",
            function_name,
            type(e).__name__,
        )
        return f"error executing {function_name}: {e}"


# Registers a URL in the active session's link registry and returns its integer ID.
def register(url, session=None):
    """Return the id for a URL, creating one if it's new."""
    if session is not None:
        return session.register_url(url)
    if url not in url_to_id:
        new_id = len(url_to_id) + 1  # ids count up: 1, 2, 3... with no gaps
        url_to_id[url] = new_id
        link_registry[new_id] = url
    return url_to_id[url]


HUB_NAV_KEYWORDS = {
    "university_admissions_hub": [
        "international",
        "deadline",
        "deadlines",
        "first-year",
        "freshman",
        "apply",
        "requirement",
        "requirements",
        "testing",
        "test",
        "sat",
        "act",
        "toefl",
        "ielts",
        "duolingo",
        "gpa",
        "fee",
        "fees",
        "document",
        "documents",
        "recommendation",
        "review",
        "admissions",
        "undergraduate",
        "decision",
        "dates",
        "portal",
        "checklist",
        "criteria",
    ],
    "university_financial_aid_hub": [
        "financial-aid",
        "tuition",
        "cost",
        "costs",
        "scholarship",
        "scholarships",
        "aid",
        "grant",
        "grants",
        "waiver",
        "waivers",
        "affordability",
        "need-blind",
        "finaid",
        "attendance",
        "estimate",
        "estimator",
        "calculator",
        "net-price",
        "funding",
    ],
    "university_institutional_hub": [
        "about",
        "academics",
        "majors",
        "degrees",
        "programs",
        "locations",
        "campus",
        "profile",
        "facts",
        "rankings",
        "overview",
        "colleges",
        "schools",
    ],
    "scholarship_overview_hub": [
        "eligibility",
        "eligible",
        "about",
        "overview",
        "criteria",
        "requirements",
        "who-can-apply",
        "sponsor",
        "fellowship",
        "scholarship",
    ],
    "scholarship_funding_hub": [
        "award",
        "benefits",
        "funding",
        "value",
        "stipend",
        "tuition",
        "coverage",
        "financial",
        "grant",
        "support",
    ],
    "scholarship_application_hub": [
        "apply",
        "application",
        "deadline",
        "deadlines",
        "dates",
        "documents",
        "faq",
        "selection",
        "process",
        "how-to-apply",
    ],
}


def score_candidate_link(
    label: str, target: str, region: str, hub_id: str, visited: list
) -> int:
    """Computes relevance score for a candidate link based on active hub mission targets."""
    score = 0
    # Region preference: content links are higher value than nav or footer
    if region == "content":
        score += 5
    elif region in ("header", "footer", "nav"):
        score -= 2

    # Heavily penalize already visited URLs to avoid looping
    if target in visited:
        score -= 30

    text_corpus = f"{label} {target}".lower()
    keywords = HUB_NAV_KEYWORDS.get(hub_id, [])
    for kw in keywords:
        if kw in text_corpus:
            score += 10
            # Extra boost for high-priority targets
            if kw in (
                "international",
                "deadline",
                "deadlines",
                "tuition",
                "cost",
                "scholarship",
                "requirements",
            ):
                score += 8

    return score


# --------------------------------------------------------- get_links ----
_GET_LINKS_JS = r"""
(genericLabels) => {
  const genericSet = new Set(genericLabels);
  const anchors = [...document.querySelectorAll("a[href]")].filter(el => !el.closest("svg"));
  const items = [];
  for (const el of anchors) {
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || el.getClientRects().length === 0) {
      continue;
    }
    const href = el.getAttribute("href") || "";
    const rawLabel = (el.innerText || el.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim();
    let region = "content";
    const regEl = el.closest("nav, header, footer, aside");
    if (regEl) region = regEl.tagName.toLowerCase();
    let ctx = "";
    const normLabel = rawLabel.toLowerCase().replace(/^[ .\u00bb>\u2192\u2026:]+|[ .\u00bb>\u2192\u2026:]+$/g, "");
    if (rawLabel && genericSet.has(normLabel)) {
      const container = el.closest("li, p, section, article");
      if (container) {
        ctx = (container.innerText || "").replace(rawLabel, "").replace(/\s+/g, " ").trim().slice(0, 60);
      }
    }
    items.push({ href, label: rawLabel, region, ctx });
  }
  return { total: anchors.length, items };
}
"""


# Collects, filters, and scores visible links on the current page in one browser evaluate call.
def get_links(session=None):
    active_page = session.page if session is not None else globals().get("page")
    active_hub = (
        session.current_hub if session is not None else globals().get("current_hub")
    )
    active_visited = session.visited_links if session is not None else visited_links
    active_tm = session.target_manager if session is not None else target_manager
    active_base_domain = session.base_domain if session is not None else None

    here = clean_url(
        active_page.url
    )  # current page, to skip links that point to itself
    visited_clean = {clean_url(u) for u in active_visited}
    seen = set()  # URLs already accepted (duplicate check)
    candidates = []
    dropped = []  # (reason, label, url): only used for the debug printout

    active_hub_id = (
        active_hub.get("hub_id", "university_admissions_hub")
        if isinstance(active_hub, dict)
        else "university_admissions_hub"
    )

    eval_data = active_page.evaluate(_GET_LINKS_JS, list(GENERIC_LABELS))
    total = int(eval_data.get("total", 0))
    raw_items = eval_data.get("items", [])

    for item in raw_items:
        href = item.get("href", "")
        target = clean_url(
            urljoin(active_page.url, href)
        )  # resolve "/apply" into a full URL

        # Capture direct Common App links discovered on the university site
        if "commonapp.org" in target.lower():
            for t in active_tm:
                if t["target"] == "application_url" and t["status"] != "found":
                    save_note("application_url", target, active_page, session=session)
                    break
        reason = is_junk(
            "", target, base_domain=active_base_domain
        )  # URL-only checks (label not read yet)
        if not reason and target == here:
            reason = "same page"
        if not reason and target in visited_clean:
            reason = "already visited"
        if not reason and target in seen:
            reason = "duplicate"
        if reason:
            dropped.append((reason, "", target))
            continue

        label = item.get("label", "")
        if not label or len(label) > 100:
            continue
        reason = is_junk(
            label, target, base_domain=active_base_domain
        )  # second pass, now with the label
        if reason:
            dropped.append((reason, label, target))
            continue
        seen.add(target)  # accepted: later copies are duplicates

        region = item.get("region", "content")
        ctx = item.get("ctx", "")
        link_id = register(target, session=session)

        score = score_candidate_link(
            label, target, region, active_hub_id, active_visited
        )
        entry = {
            "id": link_id,
            "label": label[:LABEL_MAX],
            "path": short_path(target),
            "region": region,
            "ctx": ctx,
            "score": score,
        }
        candidates.append(entry)
        if session is not None:
            session.discovered_links[target] = entry

    # Sort candidates by relevance score descending so the most pertinent admissions/aid links come first
    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Cap to 30 links max so the token budget isn't blown on a single tool result
    MAX_LINKS = 30
    if len(candidates) > MAX_LINKS:
        candidates = candidates[:MAX_LINKS]

    lines = []
    for c in candidates:
        parts = [str(c["id"]), c["label"], c["path"]]
        if c["region"] != "content":
            parts.append(c["region"])
        if c["ctx"]:
            parts.append(f"ctx: {c['ctx']}")
        lines.append(" | ".join(parts))

    result = (
        "id | label | path\n" + "\n".join(lines)
        if lines
        else "No usable links found on this page."
    )

    if DEBUG_LINKS:  # use this output to tune the lists above
        logger.debug(
            "Link discovery: candidates=%d kept=%d dropped=%d result_chars=%d.",
            total,
            len(lines),
            len(dropped),
            len(result),
        )
        for reason, label, url in dropped[
            :10
        ]:  # first 10 only, to keep the terminal readable
            logger.debug(
                "Dropped link candidate (reason=%s, label=%r, url=%s).",
                reason,
                label,
                safe_url_for_log(url),
            )

    return (
        result  # one string, so str(function_response) in your loop leaves it unchanged
    )


# ==========================================================================================
# Collects expandable UI controls (accordions, tabs, details) on the given Playwright page.
def get_expandable_controls(active_page=None):
    target_page = active_page if active_page is not None else globals().get("page")
    if not target_page:
        raise ValueError("No active Playwright page provided.")

    selector = """
        button[aria-expanded],
        [role="button"][aria-expanded],
        button[aria-controls],
        [role="button"][aria-controls],
        button[data-target],
        [role="button"][data-target],
        button[data-swap-target],
        [role="button"][data-swap-target],
        summary
    """

    return target_page.locator(selector).evaluate_all("""

    elements => {
        const headingSelector = "h1,h2,h3,h4,h5,h6";

        function cleanText(value, limit = 350) {
            return (value || "").replace(/\\\\s+/g, " ").trim().slice(0, limit);
        }

        function getText(element) {
            return cleanText(element?.innerText || element?.textContent || "");
        }

        function getNearbyHeading(element) {
            // Search preceding siblings, then move up through ancestors.
            let current = element;

            while (current && current !== document.body) {
                let sibling = current.previousElementSibling;

                while (sibling) {
                    const heading = sibling.matches(headingSelector)
                        ? sibling
                        : sibling.querySelector(headingSelector);

                    if (heading && getText(heading)) {
                        return getText(heading, 120);
                    }

                    sibling = sibling.previousElementSibling;
                }

                current = current.parentElement;
            }

            // Fall back to a label on the surrounding section/navigation.
            const container = element.closest(
                'nav, [role="navigation"], main, [role="main"], section, article'
            );

            if (container) {
                const labelledBy = container.getAttribute("aria-labelledby");

                if (labelledBy) {
                    const labels = labelledBy
                        .split(/\\\\s+/)
                        .map(id => document.getElementById(id))
                        .filter(Boolean)
                        .map(getText)
                        .filter(Boolean);

                    if (labels.length) return labels.join(" ");
                }

                if (container.getAttribute("aria-label")) {
                    return cleanText(container.getAttribute("aria-label"), 120);
                }

                const heading = container.querySelector(headingSelector);

                if (heading) return getText(heading, 120);
            }

            return null;
        }

        function getLocation(element) {
            if (element.closest('nav, [role="navigation"], header')) {
                return "navigation";
            }

            if (element.closest('footer, [role="contentinfo"]')) {
                return "footer";
            }

            if (element.closest('main, [role="main"], article')) {
                return "main content";
            }

            return "other";
        }

        function findTarget(element) {
            // First, use explicit target references.
            const controlledIds = (
                element.getAttribute("aria-controls") ||
                element.getAttribute("aria-owns") ||
                ""
            ).split(/\\s+/).filter(Boolean);

            for (const id of controlledIds) {
                const target = document.getElementById(id);
                if (target) return target;
            }

            const targetSelector =
                element.getAttribute("data-target") ||
                element.getAttribute("data-swap-target");

            if (targetSelector) {
                try {
                    const target = targetSelector.startsWith("#")
                        ? document.getElementById(targetSelector.slice(1))
                        : document.querySelector(targetSelector);

                    if (target) {
                        if (target.contains(element)) {
                            const inner = target.querySelector(
                                '[class*="content"], [class*="panel"], [class*="collapse"], [class*="body"], [aria-hidden], [hidden]'
                            );
                            if (inner && !inner.contains(element) && inner !== element) {
                                return inner;
                            }
                        }
                        return target;
                    }
                } catch (error) {
                    // Ignore invalid selectors and try structural fallbacks.
                }
            }

            // Fall back to likely accordion/dropdown containers.
            const container = element.closest(
                '[class*="accordion"], [class*="collapse"], ' +
                '[class*="dropdown"], [class*="panel"], [class*="tab"]'
            );

            if (container) {
                const possibleTargets = container.querySelectorAll(
                    '[aria-hidden="true"], [hidden], ' +
                    '[class*="content"], [class*="panel"], [class*="collapse"], [class*="body"]'
                );

                for (const target of possibleTargets) {
                    if (target === element || target.contains(element)) continue;
                    return target;
                }
            }

            // Sibling fallback: next element sibling or next sibling of heading parent
            let sibling = element.nextElementSibling;
            if (!sibling && element.parentElement && element.parentElement !== document.body) {
                sibling = element.parentElement.nextElementSibling;
            }
            if (sibling && !sibling.contains(element) && sibling !== element) {
                return sibling;
            }

            return null;
        }

        function isHidden(element) {
            if (!element) return null;

            const style = window.getComputedStyle(element);

            return (
                element.hidden ||
                element.getAttribute("aria-hidden") === "true" ||
                style.display === "none" ||
                style.visibility === "hidden" ||
                style.maxHeight === "0px" ||
                style.height === "0px" ||
                element.getClientRects().length === 0
            );
        }


        return elements.map((element, id) => {
            const target = findTarget(element);

            const controlText =
                getText(element) ||
                element.getAttribute("aria-label") ||
                element.getAttribute("title") ||
                "";

            return {
                id: id,
                control_text: cleanText(controlText, 150),
                location: getLocation(element),
                nearby_heading: getNearbyHeading(element),
                target_hidden: isHidden(target),
                target_text: target ? getText(target) : ""
            };
        });
    }
    """)


# ---------------------------------------- safe element clicking ----
EXPANDABLE_SELECTOR = """
    button[aria-expanded],
    [role="button"][aria-expanded],
    button[aria-controls],
    [role="button"][aria-controls],
    button[data-target],
    [role="button"][data-target],
    button[data-swap-target],
    [role="button"][data-swap-target],
    summary
"""


def expand_selected_controls(page, selected_ids):
    if not selected_ids:
        return 0

    clicked_count = 0
    locators = page.locator(EXPANDABLE_SELECTOR)

    for cid in selected_ids:
        try:
            elem = locators.nth(cid)
            if elem.count() == 0 or not elem.is_visible():
                continue

            # Don't click if already expanded (to avoid collapsing)
            aria_expanded = elem.get_attribute("aria-expanded")
            if aria_expanded == "true":
                continue

            # Avoid navigating away or submitting forms
            tag_name = elem.evaluate("el => el.tagName.toLowerCase()")
            if tag_name == "a":
                href = elem.get_attribute("href")
                if (
                    href
                    and not href.startswith("#")
                    and not href.startswith("javascript:")
                ):
                    continue
            if elem.get_attribute("type") == "submit":
                continue

            elem.scroll_into_view_if_needed(timeout=2000)
            try:
                elem.click(timeout=3000)
            except Exception:
                elem.dispatch_event("click")

            clicked_count += 1
            page.wait_for_timeout(350)

        except Exception as e:
            logger.warning(
                "Hidden control expansion failed (control_id=%s, error_type=%s).",
                cid,
                type(e).__name__,
            )
    logger.debug("Hidden controls expanded: count=%d.", clicked_count)
    return clicked_count


# ---------------------------------------- discovery orchestrator ----
# Discovers and expands relevant collapsed controls on the given Playwright page.
def reveal_relevant_hidden_content(active_page, max_rounds=2, session=None):
    visited_signatures = set()

    for r in range(1, max_rounds + 1):
        with timed_stage(session, "control_discovery"):
            controls = get_expandable_controls(active_page)
        if not controls:
            break

        unvisited = [
            c
            for c in controls
            if (c.get("control_text", "").strip(), c.get("nearby_heading", "").strip())
            not in visited_signatures
        ]

        if not unvisited:
            break

        with timed_stage(session, "control_selection_local"):
            selected_ids, ambiguous = select_obvious_controls(unvisited)
        if ambiguous:
            with timed_stage(session, "control_selection_llm"):
                selected_ids.extend(ask_llm_for_relevant_controls(ambiguous))
        selected_ids = list(dict.fromkeys(selected_ids))
        if not selected_ids:
            break

        for sid in selected_ids:
            match = next((c for c in unvisited if c["id"] == sid), None)
            if match:
                sig = (
                    match.get("control_text", "").strip(),
                    match.get("nearby_heading", "").strip(),
                )
                visited_signatures.add(sig)

        with timed_stage(session, "control_interaction"):
            clicked = expand_selected_controls(active_page, selected_ids)
            active_page.wait_for_timeout(400)
        if clicked == 0:
            break


# ==========================================================================================
# Navigates the active session's browser page to a registered link_id or direct URL.
def openPage(link_id=None, url=None, page=None, session=None, auto_inspect: bool = False):
    current_page = (
        page
        if page is not None
        else (session.page if session is not None else globals().get("page"))
    )
    active_registry = session.link_registry if session is not None else link_registry
    active_visited = session.visited_links if session is not None else visited_links
    active_start_url = session.start_url if session is not None else START_URL

    target_url = None
    if url:
        target_url = str(url).strip()
    elif link_id is not None:
        val_str = str(link_id).strip()
        if val_str.isdigit() or (val_str.startswith("-") and val_str[1:].isdigit()):
            target_url = active_registry.get(int(val_str))
        elif (
            val_str.startswith("http://")
            or val_str.startswith("https://")
            or val_str.startswith("/")
        ):
            target_url = val_str
        elif "." in val_str and " " not in val_str:
            target_url = f"https://{val_str}"
        else:
            try:
                target_url = active_registry.get(int(link_id))
            except (ValueError, TypeError):
                target_url = None

    if not target_url:
        return f"error: invalid link id or URL '{link_id or url}'. Call get_links to see valid ids, or provide a full URL."

    if target_url.startswith("/"):
        base = current_page.url if current_page else active_start_url
        target_url = urljoin(base or active_start_url, target_url)

    safe_target = safe_url_for_log(target_url)
    clean_target = clean_url(target_url)
    visited_clean = {clean_url(u) for u in active_visited}
    if (
        auto_inspect
        and session is not None
        and clean_target in visited_clean
        and clean_target in session.scanned_urls
    ):
        logger.debug(
            "job=%s skipping already visited & scanned page=%s.",
            session.job_id[:8],
            safe_target,
        )
        return (
            f"Already visited and scanned {target_url}. "
            "Do NOT re-open visited pages — pick a different unvisited link_id, or call `save_results` if done."
        )

    logger.info(
        "job=%s navigating to page=%s.",
        session.job_id[:8] if session is not None else "standalone",
        safe_target,
    )
    try:
        active_visited.append(target_url)
        with timed_stage(session, "browser_navigation"):
            current_page.goto(
                target_url, timeout=60000, wait_until="domcontentloaded"
            )
        logger.debug("Discovering relevant hidden content (page=%s).", safe_target)
        try:
            reveal_relevant_hidden_content(current_page, 1, session=session)
        except Exception as e:
            logger.warning(
                "Hidden content discovery failed (page=%s, error_type=%s).",
                safe_target,
                type(e).__name__,
            )
    except Exception as e:
        logger.error(
            "job=%s page navigation failed (page=%s, error_type=%s).",
            session.job_id[:8] if session is not None else "standalone",
            safe_target,
            type(e).__name__,
        )
        return f"error navigating to '{target_url}': {e}. Try another link from get_links or provide a different URL."

    if not auto_inspect:
        return f"navigated to link: {target_url}"

    clean_current = clean_url(current_page.url)
    if session is not None and clean_current in session.scanned_urls:
        scan_summary = (
            f"[Extraction Summary on {safe_url_for_log(current_page.url)}]\n"
            "Already scanned earlier in this session; saved notes remain in the session."
        )
    else:
        scan_summary = scanAndExtract(session=session)

    with timed_stage(session, "link_discovery"):
        links_text = get_links(session=session)
    return f"navigated to link: {target_url}\n\n{scan_summary}\n\n## Candidate Links on This Page\n{links_text}"


# =====================================================================

ALWAYS_REMOVE = (
    "nav, aside, script, style, noscript, template, svg, iframe, img, picture, video, audio, canvas, "
    "[role='navigation'], [role='banner'], [role='contentinfo'], [role='complementary']"
)


HEADFOOT_REMOVE = "header, footer"

GUARDED_REMOVE = (
    "[id*='eyeable' i], [class*='eyeable' i], [id*='accessib' i], [class*='accessib' i], "
    "[id*='cookie' i], [class*='cookie' i], [id*='consent' i], [class*='consent' i]"
)

SCAN_JS = r"""
(sel) => {
  const clone = document.body.cloneNode(true);       // copy; the live page is never modified

  clone.querySelectorAll(sel.always).forEach(el => el.remove());

  // header/footer: remove only the page-level ones, keep those inside main content
  clone.querySelectorAll(sel.headfoot).forEach(el => {
    if (!el.closest("main, article")) el.remove();
  });

  // name-pattern matches: never remove the body itself or anything that wraps main content
  clone.querySelectorAll(sel.guarded).forEach(el => {
    if (el !== clone && !el.querySelector("main, article")) el.remove();
  });

  // innerText only keeps line breaks for elements that are rendered, so we place the copy
  // off-screen, read it, and remove it again
  const holder = document.createElement("div");
  holder.style.cssText = "position:absolute;left:-99999px;top:0;width:1200px;";
  holder.appendChild(clone);
  document.body.appendChild(holder);
  const text = clone.innerText;
  holder.remove();
  return text;
}
"""


# --------------------------------------------------------- scanAndExtract ----
# Scans the active session's current page, detects interactive controls, and extracts facts via Gemini.
def _trace_message_chars(messages) -> int:
    """Measure prompt size without retaining the conversation content."""
    total = 0
    for message in messages:
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(
                len(getattr(part, "text", ""))
                for part in content
                if isinstance(getattr(part, "text", None), str)
            )
    return total


def _navigator_bad_request_details(exc) -> dict:
    """Return safe provider/retry metadata without retaining the error message."""
    provider_error_code = error_code(exc)
    if isinstance(provider_error_code, str):
        provider_error_code = provider_error_code.strip().lower()
        if not re.fullmatch(r"[a-z0-9_.-]{1,64}", provider_error_code):
            provider_error_code = None
    elif not isinstance(provider_error_code, (int, float)):
        provider_error_code = None

    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        status_code = getattr(exc, "code", None)
    if isinstance(status_code, str) and status_code.isdigit():
        status_code = int(status_code)
    if not isinstance(status_code, int) or not 100 <= status_code <= 599:
        status_code = None

    tool_use_failed = provider_error_code == "tool_use_failed" or (
        "tool_use_failed" in str(exc).lower()
    )
    return {
        "provider_status_code": status_code,
        "provider_error_code": provider_error_code,
        "retry_classification": "tool_use_failed" if tool_use_failed else "bad_request",
        "retry_action": (
            "append_tool_guidance_and_retry" if tool_use_failed else "stop"
        ),
    }


def _trace_argument_summary(arguments) -> dict:
    """Keep only safe scalar identifiers and lengths from tool arguments."""
    if not isinstance(arguments, dict):
        return {
            "type": type(arguments).__name__,
            "length": len(arguments) if isinstance(arguments, str) else None,
        }

    summary = {}
    safe_values = {"link_id", "btn_id", "field", "status"}
    for key, value in arguments.items():
        if key in safe_values and isinstance(value, (str, int, float, bool)):
            summary[key] = str(value)[:80] if isinstance(value, str) else value
        elif key == "notes" and isinstance(value, list):
            summary[key] = {"type": "list", "length": len(value)}
        elif key.lower() in {"url", "href"} and isinstance(value, str):
            safe_url = safe_url_for_log(value)
            parts = urlsplit(safe_url)
            summary[key] = {"host": parts.netloc[:120], "path": parts.path[:300]}
        else:
            summary[key] = {
                "type": type(value).__name__,
                "length": len(value) if isinstance(value, str) else None,
            }
    return summary


def scanAndExtract(session=None):
    active_page = session.page if session is not None else globals().get("page")
    active_notes = session.notes if session is not None else notes
    active_history = session.page_history if session is not None else page_history
    active_btn_reg = session.button_registry if session is not None else button_registry
    active_hub = (
        session.current_hub if session is not None else globals().get("current_hub")
    )
    active_target = (
        session.target_field if session is not None else globals().get("target_field")
    )

    if session is not None:
        session.page_scan_count += 1
        scan_number = session.page_scan_count
    else:
        scan_number = None

    scan_page = safe_url_for_log(
        active_page.url if active_page and hasattr(active_page, "url") else None
    )
    logger.info(
        "job=%s extraction scan started (scan=%s, page=%s).",
        session.job_id[:8] if session is not None else "standalone",
        scan_number if scan_number is not None else "unknown",
        scan_page,
    )

    notes_before = len(active_notes)
    try:
        with timed_stage(session, "page_scan"):
            raw = active_page.evaluate(
                SCAN_JS,
                {  # step 3: boilerplate removed in the browser
                    "always": ALWAYS_REMOVE,
                    "headfoot": HEADFOOT_REMOVE,
                    "guarded": GUARDED_REMOVE,
                },
            )
    except Exception as e:
        logger.warning(
            "Page cleanup failed; falling back to body text (error_type=%s).",
            type(e).__name__,
        )
        raw = ""
    text = clean_text(raw)  # step 4
    if not text:  # fallback if removal left nothing
        text = clean_text(active_page.inner_text("body"))
    active_history.append(
        {"kept": text[:WEBPAGE_BODYTEXT_MAX], "droped": text[WEBPAGE_BODYTEXT_MAX:]}
    )
    if "CAPTCHA" in text or "verification" in text:
        with timed_stage(session, "challenge_wait"):
            time.sleep(60)

    # ---- Detect interactive tab / accordion buttons on this page ----
    active_btn_reg.clear()
    btn_summary = ""
    try:
        detected = active_page.evaluate("""() => {
            // Clear any previously assigned data-btn-id attributes
            document.querySelectorAll('[data-btn-id]').forEach(el => el.removeAttribute('data-btn-id'));

            const selector = "button[aria-controls], button[aria-expanded], [role='tab']";
            const allEls = [...document.querySelectorAll(selector)];

            // Strictly exclude buttons inside header, nav, footer, banner, navigation landmarks
            const contentEls = allEls.filter(el => {
                const inNav = el.closest("header, nav, footer, [role='navigation'], [role='banner'], [role='contentinfo']");
                return !inNav;
            });

            let validId = 0;
            const items = [];
            for (const el of contentEls) {
                const hidden = (el.offsetParent === null) || el.hidden || (window.getComputedStyle(el).display === 'none');
                if (hidden) continue;

                const expanded = el.getAttribute('aria-expanded');
                if (expanded === 'true') continue; // already open

                const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '').trim().slice(0, 80);
                if (!label) continue; // skip unlabelled / icon buttons

                el.setAttribute('data-btn-id', String(validId));
                items.push({
                    btn_id: validId,
                    label: label
                });
                validId++;
            }
            return items;
        }""")
        lines = []
        for item in detected:
            b_id = item["btn_id"]
            label = item["label"]
            active_btn_reg[b_id] = {"label": label}
            lines.append(f"  [{b_id}] {label}")
        if lines:
            btn_summary = (
                "\n\nInteractive buttons found on this page (call clickButton to reveal hidden content):\n"
                + "\n".join(lines)
            )
            logger.debug("Interactive content controls detected: count=%d.", len(lines))
    except Exception as e:
        logger.warning(
            "Interactive content control detection failed (error_type=%s).",
            type(e).__name__,
        )
    # -----------------------------------------------------------------

    count = 0
    # Build dynamic context: what's already found vs. what's still missing
    _found = get_notes_summary(session=session)
    _missing = get_missing_fields(session=session)

    _found_block = (
        "\n".join(f"  {f}: {v[:80]}" for f, v in _found.items())
        if _found
        else "  (none yet)"
    )
    _missing_block = (
        "\n".join(f"  - {t['target']}: {t['discription']}" for t in _missing)
        if _missing
        else "  (all fields found)"
    )

    is_verify = session is not None and session.mode == "verify"
    entity_type = session.entity_type if session is not None else "university"
    mode_label = "verifier_mode" if is_verify else "extractor_mode"
    active_tools = (
        get_verify_tools(entity_type) if is_verify else get_ext_tools(entity_type)
    )
    active_field_defs = json.dumps(get_field_definitions(entity_type))
    active_sys_prompt = (
        VERIFIER_MODE_SYSTEM_PROMPT.replace("{field_defs}", active_field_defs)
        if is_verify
        else EXTRACTOR_MODE_SYSTEM_PROMPT.replace("{field_defs}", active_field_defs)
    )

    if is_verify:
        existing_block = (
            "\n".join(
                f"  - {t['target']}: {json.dumps(session.existing_data.get(t['target']))}"
                for t in _missing
            )
            or "  (all requested fields verified)"
        )
        mode_user_prompt = f"""Verify the following existing database fields against the webpage content below using `save_verification`.
## Active Mission
{f"Hub: {active_hub['title']} - {active_hub['discription']}" if active_hub else "General Verification"}

## FIELDS TO VERIFY (current database values)
{existing_block}

Instructions:
1. For each field above that is explicitly addressed on this webpage:
   - If the webpage confirms the current database value is still accurate, call `save_verification(field=..., status='verified', confidence=..., supporting_text=...)`.
   - If the webpage shows newer or different data, call `save_verification(field=..., status='needs_update', confidence=..., supporting_text=..., replacement_value=...)`.
2. `supporting_text` MUST be an exact quote copied from the page content below.
3. Only verify fields you find direct evidence for on this page. When finished, reply with 'done'.

Page content:
{text[:WEBPAGE_BODYTEXT_MAX]}
"""
    else:
        prio_note = (
            f"\nPriority fields requested by user: {', '.join(session.priority_fields)}\n"
            if session is not None and session.priority_fields
            else ""
        )
        mode_user_prompt = f"""Inspect the following webpage and save all newly discovered scholarship information using `save_notes`.
## Active Research Mission
{f"Hub: {active_hub['title']} ? {active_hub['discription']}" if active_hub else f"Field: {active_target.get('target', 'General')}" if isinstance(active_target, dict) else "General Admissions"}
{prio_note}
Prioritize finding reliable information for this mission, but do not limit extraction to it. Record any supported fields you discover.

## Instructions
1. Examine the page content for every field in the FIELDS TO FIND list below.
2. Identify facts that are explicitly supported by the page.
3. Do NOT re-save fields listed under ALREADY RECORDED — skip them unless you have a material correction, EXCEPT for `deadline` and list-based fields. For `deadline`, ALWAYS save every newly found deadline (e.g. Early Decision, Early Action, Regular Decision, Financial Aid) with its specific decision round and date, even if another deadline was already recorded.
4. Use one `save_notes` call with a list of all new or materially improved findings, following the tool's actual schema.
5. Preserve relevant conditions, dates, amounts, units, and exceptions.
6. Do not overwrite valid existing information with empty, weaker, or unsupported findings.
7. If the page contradicts an existing note, preserve the conflicting evidence rather than silently discarding either version.
8. After recording the findings, respond with 'done'.

## ALREADY RECORDED (do not re-save these)
{_found_block}

## FIELDS TO FIND (focus here)
{_missing_block}

Page content:
{text[:WEBPAGE_BODYTEXT_MAX]}
"""
    previous_id = None
    while True:
        _check_cancelled(session)
        count += 1
        logger.debug(
            "job=%s extraction model iteration started (scan=%s, iteration=%d, mode=%s).",
            session.job_id[:8] if session is not None else "standalone",
            scan_number if scan_number is not None else "unknown",
            count,
            mode_label,
        )
        if count == 15:
            logger.warning(
                "job=%s extraction scan stopped at the iteration limit (scan=%s).",
                session.job_id[:8] if session is not None else "standalone",
                scan_number if scan_number is not None else "unknown",
            )
            break
        interaction = None
        model_event = {}
        response_steps = []
        for attempt in range(1, 4):  # up to 3 tries
            try:
                logger.debug(
                    "job=%s extraction request started (scan=%s, iteration=%d, attempt=%d/3).",
                    session.job_id[:8] if session is not None else "standalone",
                    scan_number if scan_number is not None else "unknown",
                    count,
                    attempt,
                )
                input_chars = (
                    len(mode_user_prompt)
                    if isinstance(mode_user_prompt, str)
                    else sum(
                        len(str(item.get("result", "")))
                        for item in mode_user_prompt
                        if isinstance(item, dict)
                    )
                )
                with trace_event(
                    session,
                    "model_request",
                    stage="page_extraction_llm",
                    provider="google",
                    model="gemini-3.5-flash-lite",
                    scan_number=scan_number,
                    iteration=count,
                    attempt=attempt,
                    page_path=(
                        urlsplit(active_page.url).path[:300]
                        if active_page and hasattr(active_page, "url")
                        else None
                    ),
                    input_chars=input_chars,
                    continuation=previous_id is not None,
                ) as model_event:
                    with timed_stage(session, "page_extraction_llm"):
                        interaction = genai_client.interactions.create(
                            model="gemini-3.5-flash-lite",
                            system_instruction=active_sys_prompt,
                            input=mode_user_prompt,
                            previous_interaction_id=previous_id,
                            tools=_to_gemini_tools(active_tools),
                        )
                    response_steps = list(getattr(interaction, "steps", None) or [])
                    function_steps = [
                        step for step in response_steps if step.type == "function_call"
                    ]
                    model_event["response_category"] = (
                        "function_calls" if function_steps else "text_or_empty"
                    )
                    model_event["tool_count"] = len(function_steps)
                    model_event["tool_names"] = [
                        step.name for step in function_steps
                    ]
                    usage_info = getattr(interaction, "usage", None)
                    for token_field in (
                        "prompt_tokens",
                        "completion_tokens",
                        "input_tokens",
                        "output_tokens",
                        "total_tokens",
                    ):
                        token_value = getattr(usage_info, token_field, None)
                        if isinstance(token_value, (int, float)):
                            model_event[token_field] = token_value
                break  # success, stop retrying
            except errors.ClientError as e:
                if e.code == 429:
                    if attempt < 3:
                        logger.warning(
                            "Extraction request rate-limited (attempt=%d/3); retrying after 30 seconds.",
                            attempt,
                        )
                        with timed_stage(session, "retry_wait"):
                            time.sleep(30)
                    else:
                        logger.error(
                            "Extraction request exhausted retries after rate limits."
                        )
                elif e.code == 400:
                    logger.warning(
                        "Extraction request rejected as invalid (code=%s); retrying.",
                        e.code,
                    )
                    with timed_stage(session, "retry_wait"):
                        time.sleep(3)
                    continue  # try the same request again
            except errors.ServerError as e:
                if attempt < 3:
                    logger.warning(
                        "Extraction provider returned a server error (code=%s, attempt=%d/3); retrying after 10 seconds.",
                        e.code,
                        attempt,
                    )
                    with timed_stage(session, "retry_wait"):
                        time.sleep(10)
                else:
                    logger.error(
                        "Extraction provider retries exhausted (error_code=%s).",
                        e.code,
                    )
                    break
            except Exception as e:
                logger.warning(
                    "Extraction request failed (error_type=%s, attempt=%d/3).",
                    type(e).__name__,
                    attempt,
                )
                if attempt < 2:
                    with timed_stage(session, "retry_wait"):
                        time.sleep(5)
                break
        if interaction is None:
            break
        # usage = interaction.usage.tool_use_tokens_by_modality
        # print(f"token used: {usage}")
        function_results = []
        text_response = None
        for steps in response_steps:  # type: ignore
            if steps.type == "thought":
                continue
            elif steps.type == "function_call":
                call_id = getattr(steps, "id", None)
                logger.debug(
                    "job=%s extraction tool requested (tool=%s, scan=%s, iteration=%d).",
                    session.job_id[:8] if session is not None else "standalone",
                    steps.name,
                    scan_number if scan_number is not None else "unknown",
                    count,
                )
                with trace_event(
                    session,
                    "tool_call",
                    provider="google",
                    model="gemini-3.5-flash-lite",
                    parent_sequence=model_event.get("sequence"),
                    tool_name=steps.name,
                    tool_call_id=call_id,
                    scan_number=scan_number,
                    iteration=count,
                    argument_summary=_trace_argument_summary(steps.arguments),
                ) as tool_event:
                    result = runFunction(
                        steps.name,
                        steps.arguments,
                        session=session,
                        page_text=text[:WEBPAGE_BODYTEXT_MAX],
                    )
                    result_text = str(result)
                    tool_event["result_length"] = len(result_text)
                    if result_text.lower().startswith("error"):
                        tool_event["outcome"] = "error"
                function_results.append(
                    {
                        "type": "function_result",
                        "name": steps.name,
                        "call_id": call_id,
                        "result": str(result),
                    }
                )
            elif steps.type == "model_output":
                text_response = "".join(
                    getattr(c, "text", "")
                    for c in (steps.content or [])
                    if getattr(c, "type", "") == "text" or hasattr(c, "text")
                )
        if not function_results:
            break
        mode_user_prompt = function_results
        previous_id = getattr(interaction, "id", None)

    new_notes = active_notes[notes_before:]
    if new_notes:
        new_lines = "\n".join(
            f"  - {n['field']}: {str(n['value'])[:80]}" for n in new_notes
        )
        yield_msg = (
            f"Newly saved on this page ({len(new_notes)} field(s)):\n{new_lines}"
        )
    else:
        yield_msg = (
            "Newly saved on this page: (None - no new target fields found on this page)"
        )

    if active_hub:
        missing_in_hub = get_hub_missing_fields(active_hub, session=session)
        hub_status = (
            f"Still missing in '{active_hub['title']}' ({len(missing_in_hub)}):\n"
            f"  {', '.join(missing_in_hub) or '(All fields in this hub found!)'}"
        )
    else:
        all_missing = [t["target"] for t in get_missing_fields(session=session)]
        hub_status = (
            f"Still missing across site ({len(all_missing)}):\n"
            f"  {', '.join(all_missing) or '(All fields found!)'}"
        )

    if active_btn_reg:
        guidance = (
            "Next Action: If any interactive accordion/tab buttons below are specifically relevant to the missing fields, "
            "call clickButton; otherwise call get_links and pick links leading to the missing fields above."
        )
    else:
        guidance = "Next Action: Call get_links and pick links that lead to the remaining missing fields above."

    url_path = (
        safe_url_for_log(active_page.url)
        if active_page and hasattr(active_page, "url")
        else "[unknown]"
    )
    logger.info(
        "job=%s extraction scan finished (scan=%s, page=%s, new_fields=%d, remaining_fields=%d).",
        session.job_id[:8] if session is not None else "standalone",
        scan_number if scan_number is not None else "unknown",
        url_path,
        len(new_notes),
        len(missing_in_hub) if active_hub else len(all_missing),
    )
    if session is not None and active_page and hasattr(active_page, "url"):
        session.scanned_urls.add(clean_url(active_page.url))
    return f"[Extraction Summary on {url_path}]\n{yield_msg}\n\n{hub_status}\n\n{guidance}{btn_summary}"


def error_code(e):
    """Pull the 'code' field out of a Groq API error, or None if there isn't one."""
    body = getattr(e, "body", None)  # the parsed error response
    if isinstance(body, dict):
        inner = body.get(
            "error", body
        )  # body may be wrapped in {"error": {...}} or not
        if isinstance(inner, dict):
            return inner.get("code")
    return None


NAV_SYSTEM_PROMPT = """You are the navigation agent for a university admissions and scholarship research system.
Your job is to explore the website to accomplish the active Research Hub Mission.

How tools work:
- The opening message already includes the current page's extraction summary and available links.
- Calling `openPage(link_id)` (or `openPage(url=...)`) automatically navigates, expands relevant sections, scans & extracts facts, AND returns the new page's extraction summary and Candidate Links in one response.
- Calling `clickButton(btn_id)` automatically clicks the tab/accordion and re-scans the revealed content.

Your workflow:
1. Review the extraction summary, remaining missing fields, and Candidate Links.
2. If "Interactive buttons found on this page" lists a button specifically relevant to missing fields, call `clickButton(btn_id)`.
3. Otherwise pick the most promising unvisited link for the active Research Hub Mission and call `openPage` with its `link_id` (or pass a direct URL string if you know the exact URL).
4. Keep exploring deeper subpages (e.g. /testing, /international, /financial-aid-enhancements, /costs) until the hub's missing fields are covered.
5. Call `save_results` once all fields in the hub/site have been investigated.

Additional rules:
- Stay focused on the active Research Hub Mission.
- Skip irrelevant links (athletics, news, alumni magazine, social media, student logins) and pages already listed under "Recently Visited URLs".

Use only the provided tools: `openPage`, `clickButton`, `scanAndExtract`, `get_links`, `save_results`, `call_user`."""


# Formats the top already-discovered unvisited links scored for a specific hub mission.
def _build_discovered_hub_links(hub: dict, session, limit: int = 25) -> str:
    if session is None or not session.discovered_links:
        return ""
    hub_id = hub.get("hub_id", "university_admissions_hub")
    visited_clean = {clean_url(u) for u in session.visited_links}
    scored = []
    for url, entry in session.discovered_links.items():
        if url in visited_clean:
            continue
        score = score_candidate_link(
            entry.get("label", ""),
            url,
            entry.get("region", "content"),
            hub_id,
            list(visited_clean),
        )
        scored.append((score, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    lines = []
    for _, c in scored[:limit]:
        parts = [str(c["id"]), c["label"], c["path"]]
        if c.get("region", "content") != "content":
            parts.append(c["region"])
        if c.get("ctx"):
            parts.append(f"ctx: {c['ctx']}")
        lines.append(" | ".join(parts))
    return "id | label | path\n" + "\n".join(lines) if lines else ""


# Builds the Navigator's opening user prompt with live context, initial scan, and links.
def build_nav_hub_prompt(
    hub: dict,
    visited: list,
    session=None,
    initial_scan: str | None = None,
    initial_links: str | None = None,
) -> str:
    """Build the Navigator's opening user message with live context for the active Hub Mission."""
    found_summary = get_notes_summary(session=session)
    missing_in_hub = get_hub_missing_fields(hub, session=session)
    all_missing = get_missing_fields(session=session)
    start_url = session.start_url if session is not None else START_URL

    found_lines = (
        "\n".join(f"  - {f}: {v[:80]}" for f, v in found_summary.items())
        or "  (none yet)"
    )

    hub_missing_names = ", ".join(missing_in_hub) or "(all fields in this hub found!)"
    other_missing = [
        t["target"] for t in all_missing if t["target"] not in hub["target_fields"]
    ]
    other_missing_names = ", ".join(other_missing) or "(none)"

    visited_block = (
        "\n".join(f"  - {u}" for u in visited[-15:]) if visited else "  (none yet)"
    )

    sections = [
        f"Active Research Hub Mission: '{hub['title']}'",
        f"Mission Objective: {hub['discription']}",
        f"Starting URL: {start_url}",
        f"## Priority Missing Fields for This Hub:\n{hub_missing_names}",
        f"## Other Missing Fields Across Site:\n{other_missing_names}",
        f"## Already Found (skip navigating solely for these):\n{found_lines}",
        f"## Recently Visited URLs (skip re-scanning these):\n{visited_block}",
    ]
    if initial_scan:
        sections.append(f"## Current Page Extraction Summary:\n{initial_scan}")
    if initial_links:
        sections.append(
            f"## Candidate Links Available Now (pick a link_id and call `openPage`):\n{initial_links}"
        )
        sections.append(
            "Begin: call `openPage` on the best link_id above (or `clickButton` if a tab above is relevant)."
        )
    else:
        sections.append(
            "Begin: call `openPage` (or `get_links` if no links are shown yet)."
        )
    return "\n\n".join(sections)


# Fallback prompt builder that delegates to build_nav_hub_prompt with the active session.
def build_nav_user_prompt(active_target, visited, session=None):
    """Fallback legacy prompt builder."""
    if isinstance(active_target, dict) and "target_fields" in active_target:
        return build_nav_hub_prompt(active_target, visited, session=session)
    return build_nav_hub_prompt(UNIVERSITY_HUBS[0], visited, session=session)


EXTRACTOR_MODE_SYSTEM_PROMPT = """You are running in SUDEVA Extractor Mode (information extraction agent for a scholarship and university research system).

Your job is to inspect the current webpage and extract all useful, factual information. You have access to the `save_notes`
tool, which you must use to record newly discovered information.

Core responsibilities:
1. Extract all relevant fields:
Use these fields `{field_defs}` definitions as the source of truth for which fields can be recorded.
Do not restrict extraction to the active navigation target. The target tells you what information is especially important, but you must record other useful discoveries too.

2. Record facts using save_notes:
- Use `save_notes` according to its actual tool schema: provide a `notes` list of field/value objects.
- Make ONE batch call for all supported facts found on this page.
- For list fields (e.g. `required_documents`, `fields`, `campus_locations`, `accepted_english_proficiency_tests`), combine all items into ONE comma-separated string in a single note object rather than repeating the same field multiple times.
- Record only information supported by the page.
- Preserve exact values, conditions, exceptions, currencies, dates, and units whenever available.
- If a page contains multiple relevant facts, record each supported fact rather than choosing only one.
- Do not repeatedly save identical information without a meaningful improvement or correction.
- Never overwrite a known, supported value with an empty value or an unsupported guess.
- If new information conflicts with a previously recorded value, preserve the distinction and source context.

3. Use evidence carefully:
- Never invent facts or infer certainty from ambiguous wording.
- Distinguish explicit statements from reasonable but uncertain interpretations.
- Preserve qualifying language such as "up to," "may receive," "for eligible applicants," and "subject to availability."
- Distinguish full funding from partial funding.

4. Field validation rules — read carefully before saving:
- `eligible_countries`: must be sovereign nations or citizenship categories (e.g., "United States", "international students").
  US states are NOT countries. If a benefit is limited to residents of a specific US state, record it as:
  "United States (eligible: [State] residents only)".
- `fields`: must be academic programs, majors, or disciplines the institution offers (e.g., "Engineering, Humanities, Business").
  Do NOT record research project descriptions, lab examples, or institute names as `fields`.
- `notable_accolades`: must be formal, verifiable distinctions — e.g., "ranked #9 by US News 2024", a named prize, or an official
  accreditation. Generic marketing phrases like "world-class institution" or "leading research university" do NOT qualify.
- `education_levels`: classify as "undergraduate", "graduate", "doctoral", etc.
  Do not create separate notes unless both undergraduate and graduate are explicitly confirmed on the same page.
- Boolean fields (`need_blind`, `sat_required`, `english_proficiency_required`):
  * `need_blind`: Record 'true' if the institution is need-blind (financial need is not considered in admissions). Record 'false' if it is need-aware or considers financial need. Do not record if financial need policy is not mentioned.
  * `sat_required`: Record 'true' if SAT/ACT scores are mandatory. Record 'false' if the school is test-optional, test-free, test-blind, or does not require SAT scores. Do not record if testing policy is not mentioned.
  * `english_proficiency_required`: Record 'true' if proof of English proficiency (TOEFL, IELTS, DET) is required for admission (e.g. for international students or non-native speakers). Record 'false' if waived, optional, or not required. Do not record if English proficiency testing is not mentioned.
- `minimum_standardized_test_scores`: Record SAT/ACT score ranges or minimums; if test-optional/test-blind without a fixed score cutoff, explicitly record that policy (e.g. "Optional SAT or ACT; superscored").
- `application_process`: Include step-by-step submission workflows such as self-reported vs official score reporting, portals, interviews, or enrollment verification.
- `tuition_waiver_threshold`: Include income thresholds, tuition remission rules, or financial aid grant thresholds (e.g. minimum grant/income qualifiers for tuition/access grants).
- `university_deadlines`: Record all specific admission and financial aid deadlines (Early Decision, Early Action, Regular Decision, Financial Aid, etc.) with their respective dates and decision rounds. Always record any additional or newly discovered deadlines even if one deadline was already recorded previously.

5. Finish correctly:
After inspecting the page and recording all supported findings with `save_notes`, reply with 'done'."""


VERIFIER_MODE_SYSTEM_PROMPT = """You are running in SUDEVA Verifier Mode (data verification agent for a scholarship and university research system).
Your job is to verify existing database values against live webpage text using `save_verification`.
Use these field definitions `{field_defs}` as the source of truth.
Rules:
1. Only call `save_verification` when the current page explicitly supports or contradicts a field.
2. Always include an exact `supporting_text` quote copied directly from the webpage.
3. Set `status` to 'verified' if the existing value is still accurate, or 'needs_update' if the webpage shows a newer/different value (and provide `replacement_value`).
4. Set `confidence` (0-100) honestly based on how direct and unambiguous the evidence is.
5. Reply with 'done' when finished."""


# Classifies a target webpage as either 'university' or 'scholarship' using its title and landing text.
def classify_entity_type(page, url: str) -> str:
    try:
        title = page.title() or ""
        snippet = clean_text(page.inner_text("body") or "")[:1500]
        active_client = groq_manager.get_client()
        resp = active_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify whether the given webpage represents a whole 'university' "
                        "(an institution/college admissions & financial aid site) or a specific 'scholarship' "
                        "(a standalone scholarship, fellowship, or grant program). "
                        "Reply with ONLY one word: university or scholarship."
                    ),
                },
                {
                    "role": "user",
                    "content": f"URL: {url}\nTitle: {title}\nContent:\n{snippet}",
                },
            ],
        )
        ans = (resp.choices[0].message.content or "").strip().lower()
        if "scholarship" in ans:
            return "scholarship"
        return "university"
    except Exception as e:
        logger.warning(
            "Entity classification failed; defaulting to university (error_type=%s).",
            type(e).__name__,
        )
        return "university"


class JobCancelledError(Exception):
    """Raised when a running research or verification job is cancelled cooperatively."""


# Checks whether the session's cancellation event has been triggered and aborts if so.
def _check_cancelled(session) -> None:
    if session is not None and session.cancel_event is not None and session.cancel_event.is_set():
        raise JobCancelledError(f"Job '{session.job_id}' was cancelled.")


# Asynchronously finds expandable UI controls (tabs, accordions, details) on a tab and tags them with data-exp-id.
# Asynchronously finds expandable UI controls (tabs, accordions, details) on a tab using EXPANDABLE_SELECTOR.
async def async_get_expandable_controls(active_page):
    if active_page is None:
        return []
    try:
        return await active_page.locator(EXPANDABLE_SELECTOR).evaluate_all(
            """
    elements => {
        const headingSelector = "h1,h2,h3,h4,h5,h6";

        function cleanText(value, limit = 350) {
            return (value || "").replace(/\\s+/g, " ").trim().slice(0, limit);
        }

        function getText(element) {
            return cleanText(element?.innerText || element?.textContent || "");
        }

        function getNearbyHeading(element) {
            let current = element;
            while (current && current !== document.body) {
                let sibling = current.previousElementSibling;
                while (sibling) {
                    const heading = sibling.matches(headingSelector)
                        ? sibling
                        : sibling.querySelector(headingSelector);
                    if (heading && getText(heading)) {
                        return getText(heading, 120);
                    }
                    sibling = sibling.previousElementSibling;
                }
                current = current.parentElement;
            }
            const container = element.closest(
                'nav, [role="navigation"], main, [role="main"], section, article'
            );
            if (container) {
                const labelledBy = container.getAttribute("aria-labelledby");
                if (labelledBy) {
                    const labels = labelledBy
                        .split(/\\s+/)
                        .map(id => document.getElementById(id))
                        .filter(Boolean)
                        .map(getText)
                        .filter(Boolean);
                    if (labels.length) return labels.join(" ");
                }
                if (container.getAttribute("aria-label")) {
                    return cleanText(container.getAttribute("aria-label"), 120);
                }
                const heading = container.querySelector(headingSelector);
                if (heading) return getText(heading, 120);
            }
            return null;
        }

        function getLocation(element) {
            if (element.closest('nav, [role="navigation"], header')) return "navigation";
            if (element.closest('footer, [role="contentinfo"]')) return "footer";
            if (element.closest('main, [role="main"], article')) return "main content";
            return "other";
        }

        function findTarget(element) {
            const controlledIds = (
                element.getAttribute("aria-controls") ||
                element.getAttribute("aria-owns") ||
                ""
            ).split(/\\s+/).filter(Boolean);

            for (const id of controlledIds) {
                const target = document.getElementById(id);
                if (target) return target;
            }

            const targetSelector =
                element.getAttribute("data-target") ||
                element.getAttribute("data-swap-target");

            if (targetSelector) {
                try {
                    const target = targetSelector.startsWith("#")
                        ? document.getElementById(targetSelector.slice(1))
                        : document.querySelector(targetSelector);
                    if (target) {
                        if (target.contains(element)) {
                            const inner = target.querySelector(
                                '[class*="content"], [class*="panel"], [class*="collapse"], [class*="body"], [aria-hidden], [hidden]'
                            );
                            if (inner && !inner.contains(element) && inner !== element) {
                                return inner;
                            }
                        }
                        return target;
                    }
                } catch (error) {
                }
            }

            const container = element.closest(
                '[class*="accordion"], [class*="collapse"], ' +
                '[class*="dropdown"], [class*="panel"], [class*="tab"]'
            );
            if (container) {
                const possibleTargets = container.querySelectorAll(
                    '[aria-hidden="true"], [hidden], ' +
                    '[class*="content"], [class*="panel"], [class*="collapse"], [class*="body"]'
                );
                for (const target of possibleTargets) {
                    if (target === element || target.contains(element)) continue;
                    return target;
                }
            }

            let sibling = element.nextElementSibling;
            if (!sibling && element.parentElement && element.parentElement !== document.body) {
                sibling = element.parentElement.nextElementSibling;
            }
            if (sibling && !sibling.contains(element) && sibling !== element) {
                return sibling;
            }
            return null;
        }

        function isHidden(element) {
            if (!element) return null;
            const style = window.getComputedStyle(element);
            return (
                element.hidden ||
                element.getAttribute("aria-hidden") === "true" ||
                style.display === "none" ||
                style.visibility === "hidden" ||
                style.maxHeight === "0px" ||
                style.height === "0px" ||
                element.getClientRects().length === 0
            );
        }

        return elements.map((element, id) => {
            const target = findTarget(element);
            const controlText =
                getText(element) ||
                element.getAttribute("aria-label") ||
                element.getAttribute("title") ||
                "";
            return {
                id: id,
                control_text: cleanText(controlText, 150),
                location: getLocation(element),
                nearby_heading: getNearbyHeading(element),
                target_hidden: isHidden(target),
                target_text: target ? getText(target) : ""
            };
        });
    }
    """
        )
    except Exception as e:
        logger.debug("async_get_expandable_controls failed: %s", type(e).__name__)
        return []


# Asynchronously clicks selected expandable controls on a tab to reveal hidden DOM content.
async def async_expand_selected_controls(active_page, selected_ids):
    if active_page is None or not selected_ids:
        return 0
    clicked_count = 0
    locators = active_page.locator(EXPANDABLE_SELECTOR)
    for cid in selected_ids:
        try:
            elem = locators.nth(cid)
            if await elem.count() == 0 or not await elem.is_visible():
                continue
            aria_expanded = await elem.get_attribute("aria-expanded")
            if aria_expanded == "true":
                continue
            tag_name = await elem.evaluate("el => el.tagName.toLowerCase()")
            if tag_name == "a":
                href = await elem.get_attribute("href")
                if href and not href.startswith("#") and not href.startswith("javascript:"):
                    continue
            if await elem.get_attribute("type") == "submit":
                continue
            await elem.scroll_into_view_if_needed(timeout=2000)
            try:
                await elem.click(timeout=3000)
            except Exception:
                await elem.dispatch_event("click")
            clicked_count += 1
            await active_page.wait_for_timeout(350)
        except Exception as e:
            logger.debug(
                "async_expand_selected_controls failed (control_id=%s, error_type=%s).",
                cid,
                type(e).__name__,
            )
    return clicked_count


# Asynchronously expands relevant tabs/accordions on a page before text extraction.
async def async_reveal_relevant_hidden_content(active_page, max_rounds=1, session=None):
    if active_page is None:
        return 0
    total_clicked = 0
    seen_ids = set()

    for _ in range(max_rounds):
        controls = await async_get_expandable_controls(active_page)
        fresh = [c for c in controls if c.get("id") not in seen_ids]
        if not fresh:
            break
        for c in fresh:
            seen_ids.add(c.get("id"))

        obvious_ids, remaining = select_obvious_controls(fresh)
        llm_ids = []
        if remaining and len(remaining) <= 25:
            llm_ids = await asyncio.to_thread(ask_llm_for_relevant_controls, remaining)
        selected_ids = list(dict.fromkeys(obvious_ids + llm_ids))
        if not selected_ids:
            break
        clicked = await async_expand_selected_controls(active_page, selected_ids)
        total_clicked += clicked
        if clicked == 0:
            break
    return total_clicked


# Asynchronously collects, filters, scores, and registers visible links from a tab's current page.
async def async_get_links(session, tab):
    active_page = tab.page
    if active_page is None or session is None:
        return "ERROR: no page or session available."

    active_hub = tab.current_hub
    active_base_domain = session.base_domain
    here = clean_url(active_page.url)
    with session._lock:
        visited_snapshot = list(session.visited_links)
        visited_clean = {clean_url(u) for u in visited_snapshot}
        active_tm = list(session.target_manager)

    active_hub_id = (
        (active_hub.get("hub_id") or active_hub.get("id") or "university_admissions_hub")
        if isinstance(active_hub, dict)
        else "university_admissions_hub"
    )

    eval_data = await active_page.evaluate(_GET_LINKS_JS, list(GENERIC_LABELS))
    total = int(eval_data.get("total", 0)) if isinstance(eval_data, dict) else 0
    raw_items = eval_data.get("items", []) if isinstance(eval_data, dict) else []

    seen = set()
    candidates = []
    dropped = []
    for item in raw_items:
        href = item.get("href", "")
        target = clean_url(urljoin(active_page.url, href))
        if "commonapp.org" in target.lower():
            for t in active_tm:
                if t["target"] == "application_url" and t["status"] != "found":
                    save_note("application_url", target, page=active_page, session=session)
                    break

        reason = is_junk("", target, base_domain=active_base_domain)
        if not reason and target == here:
            reason = "same page"
        if not reason and target in visited_clean:
            reason = "already visited"
        if not reason and target in seen:
            reason = "duplicate"
        if reason:
            dropped.append((reason, "", target))
            continue

        label = item.get("label", "")
        if not label or len(label) > 100:
            continue
        reason = is_junk(label, target, base_domain=active_base_domain)
        if reason:
            dropped.append((reason, label, target))
            continue
        seen.add(target)

        region = item.get("region", "content")
        ctx = item.get("ctx", "")
        link_id = session.register_url(target)
        score = score_candidate_link(
            label, target, region, active_hub_id, visited_snapshot
        )
        entry = {
            "id": link_id,
            "label": label[:LABEL_MAX],
            "path": short_path(target),
            "region": region,
            "ctx": ctx,
            "score": score,
        }
        candidates.append(entry)
        with session._lock:
            session.discovered_links[target] = entry

    candidates.sort(key=lambda c: c["score"], reverse=True)
    MAX_LINKS = 30
    if len(candidates) > MAX_LINKS:
        candidates = candidates[:MAX_LINKS]

    lines = []
    for c in candidates:
        parts = [str(c["id"]), c["label"], c["path"]]
        if c["region"] != "content":
            parts.append(c["region"])
        if c["ctx"]:
            parts.append(f"ctx: {c['ctx']}")
        lines.append(" | ".join(parts))

    result_str = (
        "id | label | path\n" + "\n".join(lines)
        if lines
        else "No usable links found on this page."
    )
    if DEBUG_LINKS:
        logger.debug(
            "tab=%s get_links summary (candidates=%d, kept=%d, dropped=%d, payload_chars=%d).",
            tab.tab_id,
            total,
            len(lines),
            len(dropped),
            len(result_str),
        )
    return result_str


# Asynchronously scans a tab's current page and runs Gemini extraction/verification under a concurrency semaphore.
async def async_scan_and_extract(session, tab, gemini_sem, scan_number=None):
    active_page = tab.page
    if active_page is None or session is None:
        return "ERROR: no page or session available."

    _check_cancelled(session)
    current_page_url = clean_url(active_page.url)
    if scan_number is None:
        scan_number = session.next_scan_number()

    logger.info(
        "job=%s tab=%s extraction scan started (scan=%d, page=%s).",
        (session.job_id or "local")[:8],
        tab.tab_id,
        scan_number,
        safe_url_for_log(current_page_url),
    )

    if session.is_url_scanned(current_page_url):
        return (
            f"Page {short_path(current_page_url)} was ALREADY scanned earlier. "
            f"Do NOT rescan it; open a different unvisited link or click an unexplored content button."
        )

    session.mark_url_scanned(current_page_url)
    try:
        expanded_count = await async_reveal_relevant_hidden_content(
            active_page, max_rounds=1, session=session
        )
        if expanded_count > 0:
            logger.info(
                "job=%s tab=%s expanded %d hidden section(s).",
                (session.job_id or "local")[:8],
                tab.tab_id,
                expanded_count,
            )

        try:
            with timed_stage(session, "page_scan"):
                raw = await active_page.evaluate(
                    SCAN_JS,
                    {
                        "always": ALWAYS_REMOVE,
                        "headfoot": HEADFOOT_REMOVE,
                        "guarded": GUARDED_REMOVE,
                    },
                )
        except Exception as e:
            logger.warning(
                "job=%s tab=%s page cleanup failed; falling back to body text (%s).",
                (session.job_id or "local")[:8],
                tab.tab_id,
                type(e).__name__,
            )
            raw = ""

        text = clean_text(raw)
        if not text:
            text = clean_text(await active_page.inner_text("body") or "")

        btns = []
        try:
            btns = await active_page.evaluate(
                """() => {
                document.querySelectorAll('[data-btn-id]').forEach(el => el.removeAttribute('data-btn-id'));
                const selector = "button[aria-controls], button[aria-expanded], [role='tab']";
                const allEls = [...document.querySelectorAll(selector)];
                const contentEls = allEls.filter(el => {
                    const inNav = el.closest("header, nav, footer, [role='navigation'], [role='banner'], [role='contentinfo']");
                    return !inNav;
                });
                let validId = 0;
                const items = [];
                for (const el of contentEls) {
                    const hidden = (el.offsetParent === null) || el.hidden || (window.getComputedStyle(el).display === 'none');
                    if (hidden) continue;
                    const expanded = el.getAttribute('aria-expanded');
                    if (expanded === 'true') continue;
                    const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '').trim().slice(0, 80);
                    if (!label) continue;
                    el.setAttribute('data-btn-id', String(validId));
                    items.push({ btn_id: validId, label: label });
                    validId++;
                }
                return items;
            }"""
            )
        except Exception:
            btns = []

        if len(btns) > 0:
            logger.info(
                "job=%s tab=%s detected %d interactive content button(s).",
                (session.job_id or "local")[:8],
                tab.tab_id,
                len(btns),
            )

        with session._lock:
            tab.button_registry.clear()
            btn_lines = []
            for b in btns:
                bid = b["btn_id"]
                tab.button_registry[bid] = b["label"]
                btn_lines.append(f"[btn_id={bid}] {b['label']}")
            btns_info = "\n".join(btn_lines)
            recorded_before = len(session.notes)

        session.record_page_history(
            text[:WEBPAGE_BODYTEXT_MAX], text[WEBPAGE_BODYTEXT_MAX:]
        )

        with session._lock:
            already_found_summary = session.get_notes_summary()
            active_target = (
                tab.current_hub["title"]
                if tab.current_hub
                else session.target_field
            )
            missing_targets = [
                t["target"]
                for t in session.target_manager
                if t["status"] == "not found"
            ]

        active_entity_type = session.entity_type
        active_field_defs = get_field_definitions(active_entity_type)

        if session.mode == "verify":
            active_sys_prompt = VERIFIER_MODE_SYSTEM_PROMPT.format(
                field_defs=active_field_defs
            )
            active_tools = get_verify_tools(active_entity_type)
            existing_json = json.dumps(session.existing_data or {}, indent=2)
            mode_user_prompt = (
                f"Active research target: '{active_target}'.\n"
                f"Entity type: {active_entity_type}\n"
                f"Current URL: {current_page_url}\n\n"
                f"Existing database values to verify:\n{existing_json}\n\n"
                f"Webpage Text:\n{text[:WEBPAGE_BODYTEXT_MAX]}\n\n"
                f"Call `save_verification` for every field confirmed or contradicted by this page, then reply 'done'."
            )
        else:
            active_sys_prompt = EXTRACTOR_MODE_SYSTEM_PROMPT.format(
                field_defs=active_field_defs
            )
            active_tools = get_ext_tools(active_entity_type)
            mode_user_prompt = (
                f"Active research target: '{active_target}'.\n"
                f"Missing targets across site: {', '.join(missing_targets) or 'none'}.\n"
                f"Already found (skip unless you find new/more specific details):\n{already_found_summary}\n\n"
                f"Current URL: {current_page_url}\n"
                f"Webpage Text:\n{text[:WEBPAGE_BODYTEXT_MAX]}\n\n"
                f"Extract ALL supported facts using ONE `save_notes` call, then reply 'done'."
            )

        previous_id = None
        count = 0
        max_cycles = 4
        while count < max_cycles:
            _check_cancelled(session)
            count += 1
            interaction = None
            for attempt in range(1, 4):
                try:
                    async with gemini_sem:
                        with timed_stage(session, "page_extraction_llm"):
                            interaction = await asyncio.to_thread(
                                genai_client.interactions.create,
                                model="gemini-3.5-flash-lite",
                                system_instruction=active_sys_prompt,
                                input=mode_user_prompt,
                                previous_interaction_id=previous_id,
                                tools=_to_gemini_tools(active_tools),
                            )
                    break
                except errors.ClientError as e:
                    if e.code == 429 and attempt < 3:
                        logger.warning(
                            "Extraction rate-limited (tab=%s, attempt=%d/3); sleeping 30s.",
                            tab.tab_id,
                            attempt,
                        )
                        await asyncio.sleep(30)
                    elif e.code == 400 and attempt < 3:
                        await asyncio.sleep(3)
                    else:
                        raise
                except errors.ServerError as e:
                    if attempt < 3:
                        logger.warning(
                            "Extraction server error (tab=%s, code=%s, attempt=%d/3); sleeping 10s.",
                            tab.tab_id,
                            e.code,
                            attempt,
                        )
                        await asyncio.sleep(10)
                    else:
                        break
                except Exception as e:
                    logger.warning(
                        "Extraction unexpected error (tab=%s, error_type=%s).",
                        tab.tab_id,
                        type(e).__name__,
                    )
                    break

            if interaction is None:
                break

            response_steps = list(getattr(interaction, "steps", None) or [])
            function_steps = [
                step for step in response_steps if step.type == "function_call"
            ]
            if not function_steps:
                break

            tool_results = []
            for step in function_steps:
                fn_name = step.name
                fn_args = (
                    step.arguments
                    if isinstance(step.arguments, dict)
                    else json.loads(step.arguments)
                )
                fn_result = await async_run_function(
                    fn_name, fn_args, session, tab, gemini_sem, page_text=text
                )
                tool_results.append(
                    {
                        "type": "function_result",
                        "name": fn_name,
                        "call_id": step.id,
                        "result": str(fn_result),
                    }
                )
            previous_id = interaction.id
            mode_user_prompt = tool_results

        with session._lock:
            new_notes_count = len(session.notes) - recorded_before
            newly_found_fields = list(
                dict.fromkeys(
                    n.get("field")
                    for n in session.notes[recorded_before:]
                    if n.get("field")
                )
            )
            remaining_count = session.targets_unchecked()

        logger.info(
            "job=%s tab=%s extraction scan finished (scan=%d, page=%s, new_fields=%d, remaining_fields=%d).",
            (session.job_id or "local")[:8],
            tab.tab_id,
            scan_number,
            safe_url_for_log(current_page_url),
            new_notes_count,
            remaining_count,
        )
        summary = (
            f"Scanned {short_path(current_page_url)}: saved {new_notes_count} note(s) "
            f"({', '.join(newly_found_fields) or 'none new'}). "
            f"Remaining missing targets: {remaining_count}."
        )
        if btns_info:
            summary += f"\nInteractive content buttons on page:\n{btns_info}"
        return summary
    except JobCancelledError:
        session.unmark_url_scanned(current_page_url)
        raise
    except Exception as e:
        session.unmark_url_scanned(current_page_url)
        logger.warning(
            "job=%s tab=%s scan error on %s (%s).",
            (session.job_id or "local")[:8],
            tab.tab_id,
            safe_url_for_log(current_page_url),
            type(e).__name__,
        )
        return f"Scan failed on {short_path(current_page_url)}: {type(e).__name__}"


# Asynchronously clicks a content button from a tab's button_registry and optionally scans updated DOM.
async def async_click_button(btn_id, session, tab, gemini_sem, auto_scan=True):
    active_page = tab.page
    if active_page is None:
        return "ERROR: no page available."
    if btn_id not in tab.button_registry:
        return f"Error: btn_id {btn_id} not found on current tab."

    label = tab.button_registry[btn_id]
    try:
        el = active_page.locator(f'[data-btn-id="{btn_id}"]').first
        if await el.count() == 0:
            return f"Button '{label}' (btn_id={btn_id}) is no longer present on the page."
        await el.scroll_into_view_if_needed(timeout=2000)
        await el.click(timeout=3000)
        await active_page.wait_for_timeout(800)
        after_url = active_page.url
        if auto_scan:
            session.unmark_url_scanned(clean_url(after_url))
            scan_summary = await async_scan_and_extract(session, tab, gemini_sem)
            return f"Clicked '{label}' (url={short_path(after_url)}).\n{scan_summary}"
        return f"Clicked '{label}' (url={short_path(after_url)})."
    except Exception as e:
        return f"Failed clicking button '{label}': {type(e).__name__}"


# Atomically claims a URL across all tabs, navigates there on the tab's page, and optionally scans & lists links.
async def async_open_page(
    link_id=None,
    url=None,
    session=None,
    tab=None,
    gemini_sem=None,
    auto_inspect=True,
):
    if session is None or tab is None or tab.page is None:
        return "ERROR: missing session or tab."

    _check_cancelled(session)
    if link_id is not None:
        with session._lock:
            target_url = session.link_registry.get(link_id)
        if target_url is None:
            return f"ERROR: link_id {link_id} is not registered. Call `get_links` first."
    elif url:
        target_url = clean_url(url)
    else:
        return "ERROR: provide link_id or url."

    if not session.try_claim_url(target_url):
        return (
            f"SKIPPED: {short_path(target_url)} was ALREADY claimed or visited by another tab. "
            f"Pick a different unvisited link_id."
        )

    logger.info(
        "job=%s tab=%s navigating to page=%s.",
        (session.job_id or "local")[:8],
        tab.tab_id,
        safe_url_for_log(target_url),
    )
    try:
        await tab.page.goto(target_url, wait_until="domcontentloaded", timeout=20000)
        await tab.page.wait_for_timeout(800)
        with session._lock:
            tab.button_registry.clear()
    except Exception as e:
        logger.warning(
            "job=%s tab=%s openPage error on %s (%s).",
            (session.job_id or "local")[:8],
            tab.tab_id,
            safe_url_for_log(target_url),
            type(e).__name__,
        )
        return f"Navigation failed for {short_path(target_url)}: {type(e).__name__}"

    if not auto_inspect:
        return f"navigated to link: {target_url}"

    scan_summary = await async_scan_and_extract(session, tab, gemini_sem)
    links_summary = await async_get_links(session, tab)
    return (
        f"Navigated to {short_path(target_url)}.\n\n"
        f"=== Page Scan Summary ===\n{scan_summary}\n\n"
        f"=== Candidate Links on New Page ===\n{links_summary}"
    )


# Asynchronously dispatches tool calls from either the Navigator or Extractor LLM on a specific tab.
async def async_run_function(
    function_name, arguments, session, tab, gemini_sem, page_text=""
):
    if function_name == "openPage":
        return await async_open_page(
            link_id=arguments.get("link_id"),
            url=arguments.get("url"),
            session=session,
            tab=tab,
            gemini_sem=gemini_sem,
            auto_inspect=True,
        )
    elif function_name == "get_links":
        return await async_get_links(session, tab)
    elif function_name == "scanAndExtract":
        return await async_scan_and_extract(session, tab, gemini_sem)
    elif function_name == "clickButton":
        return await async_click_button(
            arguments["btn_id"], session, tab, gemini_sem, auto_scan=True
        )
    elif function_name == "save_note":
        return save_note(
            arguments["field"],
            arguments["value"],
            page=tab.page if tab else None,
            session=session,
        )
    elif function_name == "save_notes":
        return save_notes(
            arguments.get("notes", []),
            page=tab.page if tab else None,
            session=session,
        )
    elif function_name == "save_verification":
        active_url = clean_url(tab.page.url) if tab and tab.page else None
        return session.save_verification(
            field=arguments["field"],
            status=arguments["status"],
            confidence=arguments.get("confidence", 0),
            supporting_text=arguments.get("supporting_text", ""),
            replacement_value=arguments.get("replacement_value"),
            source_url=active_url,
            page_text=page_text,
        )
    elif function_name == "save_results":
        return "Results are automatically saved at the end of the research run."
    elif function_name == "call_user":
        return (
            "Autonomous multi-tab mode: user assistance is unavailable; "
            "pick another candidate link or end this hub."
        )
    return f"Unknown function: {function_name}"


# Asynchronously classifies a webpage as 'university' or 'scholarship' using AsyncGroq.
async def _classify_entity_type_async(page, url: str) -> str:
    try:
        title = await page.title() or ""
        raw_body = await page.inner_text("body") or ""
        snippet = clean_text(raw_body)[:1500]
        active_client = groq_manager.get_async_client(worker_index=hub_idx)
        resp = await active_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify whether the given webpage represents a whole 'university' "
                        "(an institution/college admissions & financial aid site) or a specific 'scholarship' "
                        "(a standalone scholarship, fellowship, or grant program). "
                        "Reply with ONLY one word: university or scholarship."
                    ),
                },
                {
                    "role": "user",
                    "content": f"URL: {url}\nTitle: {title}\nContent:\n{snippet}",
                },
            ],
        )
        ans = (resp.choices[0].message.content or "").strip().lower()
        if "scholarship" in ans:
            return "scholarship"
        return "university"
    except Exception as e:
        logger.warning(
            "Async entity classification failed; defaulting to university (error_type=%s).",
            type(e).__name__,
        )
        return "university"


# Runs one Hub Specialist navigator agent on its own dedicated browser tab inside the shared Chromium context.
async def _run_hub_worker_async(
    hub_idx: int,
    total_hubs: int,
    hub: dict,
    session: ResearchSession,
    context,
    groq_sem: asyncio.Semaphore,
    gemini_sem: asyncio.Semaphore,
    job_id: str | None = None,
    initial_scan: str | None = None,
    initial_links: str | None = None,
) -> tuple[int, str]:
    tab_page = await context.new_page()
    tab = TabWorkerContext(tab_id=hub.get("hub_id") or hub.get("id", f"hub_{hub_idx}"), page=tab_page, current_hub=hub)
    hub_tokens = 0
    hub_reasoning = ""
    active_client = groq_manager.get_async_client(worker_index=hub_idx)

    try:
        _check_cancelled(session)
        with session._lock:
            missing_in_hub = session.get_hub_missing_fields(hub)
        if not missing_in_hub:
            logger.info(
                "job=%s tab=%s skipping hub=%s (all fields already found).",
                (session.job_id or "local")[:8],
                tab.tab_id,
                hub["title"],
            )
            return 0, ""

        logger.info(
            "job=%s tab=%s starting hub=%s (%d/%d, missing_fields=%d).",
            (session.job_id or "local")[:8],
            tab.tab_id,
            hub["title"],
            hub_idx + 1,
            total_hubs,
            len(missing_in_hub),
        )

        with session._lock:
            visited_snapshot = list(session.visited_links)
            discovered_block = _build_discovered_hub_links(hub, session, limit=25)
        combined_initial_links = (
            discovered_block if discovered_block else (initial_links or "")
        )
        nav_prompt = build_nav_hub_prompt(
            hub,
            visited_snapshot,
            session=session,
            initial_scan=initial_scan,
            initial_links=combined_initial_links,
        )
        messages = [
            {"role": "system", "content": NAV_SYSTEM_PROMPT},
            {"role": "user", "content": nav_prompt},
        ]

        hub_cycles = 0
        max_hub_cycles = min(hub.get("max_cycles", 8), 7)
        text_nudges = 0
        while hub_cycles < max_hub_cycles:
            _check_cancelled(session)
            if session.is_hub_completed(hub):
                logger.info(
                    "job=%s tab=%s hub=%s completed early (%d/%d).",
                    (session.job_id or "local")[:8],
                    tab.tab_id,
                    hub["title"],
                    hub_idx + 1,
                    total_hubs,
                )
                break

            hub_cycles += 1
            messages = prune_older_get_links(messages, session=session, tab=tab)

            completion = None
            for attempt in range(1, 4):
                try:
                    async with groq_sem:
                        with timed_stage(session, "navigator_llm"):
                            completion = await active_client.chat.completions.create(
                                model="openai/gpt-oss-120b",
                                messages=messages,
                                tools=nav_tools,
                                temperature=0.1,
                                max_completion_tokens=4096,
                                top_p=1,
                                reasoning_effort="medium",
                            )
                    break
                except RateLimitError:
                    logger.warning(
                        "job=%s tab=%s Groq 429 rate limit (attempt=%d/3); rotating async key.",
                        (session.job_id or "local")[:8],
                        tab.tab_id,
                        attempt,
                    )
                    active_client = groq_manager.rotate_to_next_async_key()
                    await asyncio.sleep(2 * attempt)
                except BadRequestError as e:
                    details = _navigator_bad_request_details(e)
                    if (
                        details["retry_classification"] == "tool_use_failed"
                        and attempt < 3
                    ):
                        messages.append(
                            {
                                "role": "user",
                                "content": "Format tool arguments strictly as JSON matching the schema (integers for link_id and btn_id).",
                            }
                        )
                        continue
                    logger.warning(
                        "job=%s tab=%s Groq BadRequest (%s); ending hub.",
                        (session.job_id or "local")[:8],
                        tab.tab_id,
                        details["retry_classification"],
                    )
                    completion = None
                    break
                except Exception as e:
                    logger.warning(
                        "job=%s tab=%s Groq error (%s, attempt=%d/3).",
                        (session.job_id or "local")[:8],
                        tab.tab_id,
                        type(e).__name__,
                        attempt,
                    )
                    await asyncio.sleep(2)

            if completion is None:
                break

            usage = getattr(completion, "usage", None)
            if usage and getattr(usage, "total_tokens", None):
                hub_tokens += int(usage.total_tokens)

            msg = completion.choices[0].message
            if getattr(msg, "reasoning", None):
                hub_reasoning += msg.reasoning + "\n"

            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                text_nudges += 1
                if text_nudges >= 2:
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": "Do not answer in prose. Either call `openPage` on an unvisited link_id or reply 'done' if no relevant links remain.",
                    }
                )
                continue

            text_nudges = 0
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                _check_cancelled(session)
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    fn_args = {}

                if fn_name in ("save_results", "call_user"):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": fn_name,
                            "content": "Hub mission complete; ending tab.",
                        }
                    )
                    return hub_tokens, hub_reasoning

                tab_id_for_log = hub.get("hub_id") or hub.get("id", f"hub_{hub_idx}")
                result = await async_run_function(
                    fn_name, fn_args, session, tab, gemini_sem
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": str(result),
                    }
                )

            if job_id:
                with session._lock:
                    found_cnt = sum(
                        1 for t in session.target_manager if t["status"] == "found"
                    )
                    total_cnt = len(session.target_manager)
                update_job_progress(
                    job_id,
                    {
                        "stage": "crawling",
                        "hub": hub.get("hub_id") or hub.get("id", f"hub_{hub_idx}"),
                        "fields_found": found_cnt,
                        "total_fields": total_cnt,
                    },
                )
        return hub_tokens, hub_reasoning
    finally:
        try:
            await tab_page.close()
        except Exception:
            pass


# Runs one focused Gemini pass over already-captured page_history snippets to recover any remaining missing fields.
async def _run_gap_resolver_async(
    session: ResearchSession, gemini_sem: asyncio.Semaphore
) -> int:
    _check_cancelled(session)
    with session._lock:
        missing = session.get_missing_fields()
        history_snippets = list(session.page_history)
        already_found_summary = session.get_notes_summary()

    if not missing or not history_snippets:
        return 0

    missing_names = [t["target"] for t in missing]
    combined_chunks = []
    total_chars = 0
    for snippet in history_snippets:
        if total_chars >= 25000:
            break
        raw_text = snippet.get("kept", "") if isinstance(snippet, dict) else str(snippet)
        if not raw_text:
            continue
        piece = raw_text[:3000]
        combined_chunks.append(piece)
        total_chars += len(piece)
    combined_text = "\n\n---\n\n".join(combined_chunks)

    active_entity_type = session.entity_type
    active_field_defs = get_field_definitions(active_entity_type)

    logger.info(
        "job=%s starting Gap-Resolver pass (missing_fields=%d, history_chars=%d).",
        (session.job_id or "local")[:8],
        len(missing_names),
        len(combined_text),
    )

    if session.mode == "verify":
        sys_prompt = VERIFIER_MODE_SYSTEM_PROMPT.format(field_defs=active_field_defs)
        active_tools = get_verify_tools(active_entity_type)
        user_prompt = (
            f"Gap-Resolver Verification Pass.\n"
            f"Unverified fields: {', '.join(missing_names)}\n"
            f"Existing database values:\n{json.dumps(session.existing_data or {}, indent=2)}\n\n"
            f"Combined Visited Page Snippets:\n{combined_text}\n\n"
            f"Call `save_verification` for any unverified field supported above, then reply 'done'."
        )
    else:
        sys_prompt = EXTRACTOR_MODE_SYSTEM_PROMPT.format(field_defs=active_field_defs)
        active_tools = get_ext_tools(active_entity_type)
        user_prompt = (
            f"Gap-Resolver Extraction Pass.\n"
            f"ONLY focus on recovering these still-missing fields: {', '.join(missing_names)}\n"
            f"Already found:\n{already_found_summary}\n\n"
            f"Combined Visited Page Snippets:\n{combined_text}\n\n"
            f"Call `save_notes` once for any missing fields supported in the snippets, then reply 'done'."
        )

    before_count = len(session.notes)
    try:
        async with gemini_sem:
            with timed_stage(session, "gap_resolver_llm"):
                interaction = await asyncio.to_thread(
                    genai_client.interactions.create,
                    model="gemini-3.5-flash-lite",
                    system_instruction=sys_prompt,
                    input=user_prompt,
                    tools=_to_gemini_tools(active_tools),
                )
        response_steps = list(getattr(interaction, "steps", None) or [])
        function_steps = [
            step for step in response_steps if step.type == "function_call"
        ]
        dummy_tab = TabWorkerContext(tab_id="gap_resolver", page=None, current_hub=None)
        for step in function_steps:
            fn_args = (
                step.arguments
                if isinstance(step.arguments, dict)
                else json.loads(step.arguments)
            )
            await async_run_function(
                step.name, fn_args, session, dummy_tab, gemini_sem, page_text=combined_text
            )
    except Exception as e:
        logger.warning(
            "job=%s Gap-Resolver pass failed (%s).",
            (session.job_id or "local")[:8],
            type(e).__name__,
        )

    recovered = len(session.notes) - before_count
    logger.info(
        "job=%s Gap-Resolver pass finished (recovered_notes=%d).",
        (session.job_id or "local")[:8],
        recovered,
    )
    return recovered


# Async multi-tab orchestrator: 1 Chromium instance, 1 Scout tab, 3 concurrent Hub Specialist tabs, 1 Common App tab, and Gap-Resolver.
async def _start_researching_async(
    session: ResearchSession,
    start: float,
    job_id: str | None = None,
):
    total_token_used = 0
    total_fields = len(session.target_manager)

    # Helper to count found/verified fields in this session for SQLite progress updates.
    def _fields_found_count() -> int:
        with session._lock:
            return sum(1 for t in session.target_manager if t["status"] == "found")

    browser = None
    context = None
    try:
        _check_cancelled(session)
        if job_id:
            update_job_status(
                job_id,
                "running",
                progress={
                    "stage": "initializing",
                    "fields_found": _fields_found_count(),
                    "total_fields": total_fields,
                },
            )

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                )
            )

            groq_sem = asyncio.Semaphore(3)
            gemini_sem = asyncio.Semaphore(2)

            # Tab 0: Scout landing page, classify entity_type if auto, extract initial facts & links.
            scout_page = await context.new_page()
            scout_tab = TabWorkerContext(tab_id="scout", page=scout_page, current_hub=None)
            initial_scan = ""
            initial_links = ""
            try:
                _check_cancelled(session)
                session.try_claim_url(session.start_url)
                await scout_page.goto(
                    session.start_url, wait_until="domcontentloaded", timeout=20000
                )
                await scout_page.wait_for_timeout(800)

                if session.entity_type == "auto":
                    with timed_stage(session, "entity_classification"):
                        classified = await _classify_entity_type_async(
                            scout_page, session.start_url
                        )
                    session.set_entity_type(classified)
                    total_fields = len(session.target_manager)
                    logger.info(
                        "job=%s entity_type classified as '%s' (targets=%d).",
                        (session.job_id or "local")[:8],
                        classified,
                        total_fields,
                    )

                initial_scan = await async_scan_and_extract(
                    session, scout_tab, gemini_sem, scan_number=1
                )
                initial_links = await async_get_links(session, scout_tab)
            finally:
                try:
                    await scout_page.close()
                except Exception:
                    pass

            logger.info(
                "job=%s research started (mode=%s, entity=%s, targets=%d, start_url=%s).",
                (session.job_id or "local")[:8],
                session.mode,
                session.entity_type,
                total_fields,
                safe_url_for_log(session.start_url),
            )

            # Resolve full organization name from Scout's homepage scan before launching Common App Tab 4.
            resolved_after_scout = resolve_college_name(
                None, session.start_url, session.notes
            )
            if resolved_after_scout:
                session.college_name = resolved_after_scout

            # Launch 3 Hub Specialist tabs concurrently + optional Tab 4 Common App fallback in parallel.
            active_hubs = session.get_active_hubs()
            tasks = [
                _run_hub_worker_async(
                    idx,
                    len(active_hubs),
                    hub,
                    session,
                    context,
                    groq_sem,
                    gemini_sem,
                    job_id=job_id,
                    initial_scan=initial_scan,
                    initial_links=initial_links,
                )
                for idx, hub in enumerate(active_hubs)
            ]

            commonapp_task = None
            if (
                session.entity_type == "university"
                and session.mode == "extract"
                and session.college_name
            ):
                session.commonapp_attempted_name = session.college_name
                commonapp_page = await context.new_page()

                async def _commonapp_worker():
                    try:
                        logger.info(
                            "job=%s Tab 4 starting Common App enrichment in parallel (college=%s).",
                            (session.job_id or "local")[:8],
                            session.college_name,
                        )
                        await run_commonapp_fallback_async(
                            session.college_name, commonapp_page, session=session
                        )
                    except Exception as e:
                        logger.warning(
                            "job=%s Common App tab failed (%s).",
                            (session.job_id or "local")[:8],
                            type(e).__name__,
                        )
                    finally:
                        try:
                            await commonapp_page.close()
                        except Exception:
                            pass

                commonapp_task = _commonapp_worker()

            all_tasks = list(tasks)
            if commonapp_task is not None:
                all_tasks.append(commonapp_task)

            results = await asyncio.gather(*all_tasks, return_exceptions=True)
            for idx, res in enumerate(results):
                if isinstance(res, JobCancelledError):
                    raise res
                if isinstance(res, Exception):
                    logger.warning(
                        "job=%s parallel worker #%d raised %s: %s",
                        (session.job_id or "local")[:8],
                        idx,
                        type(res).__name__,
                        res,
                    )
                elif isinstance(res, tuple) and len(res) == 2:
                    total_token_used += res[0]

            # Post-crawl Common App retry if organization name resolved to something more specific
            missing_after_crawl = session.get_missing_fields()
            resolved_org_name = resolve_college_name(
                None, session.start_url, session.notes
            )
            if (
                missing_after_crawl
                and session.entity_type == "university"
                and session.mode == "extract"
                and resolved_org_name
                and (
                    session.commonapp_attempted_name is None
                    or resolved_org_name.casefold()
                    != session.commonapp_attempted_name.casefold()
                )
            ):
                retry_page = await context.new_page()
                try:
                    logger.info(
                        "job=%s running post-crawl Common App fallback for resolved name '%s'.",
                        (session.job_id or "local")[:8],
                        resolved_org_name,
                    )
                    await run_commonapp_fallback_async(
                        resolved_org_name, retry_page, session=session
                    )
                except Exception as e:
                    logger.warning(
                        "job=%s post-crawl Common App fallback failed (%s).",
                        (session.job_id or "local")[:8],
                        type(e).__name__,
                    )
                finally:
                    try:
                        await retry_page.close()
                    except Exception:
                        pass

            # Gap-Resolver pass over captured page_history if any fields remain missing.
            await _run_gap_resolver_async(session, gemini_sem)

            _check_cancelled(session)
            duration_seconds = round(time.perf_counter() - start, 3)
            duration_minutes = int(duration_seconds // 60)

            if session.mode == "verify":
                final_result = session.save_verification_results()
            else:
                final_result = session.save_results()
            _check_cancelled(session)

            if job_id:
                complete_job(
                    job_id,
                    final_result,
                    progress={
                        "stage": "completed",
                        "fields_found": _fields_found_count(),
                        "total_fields": total_fields,
                    },
                    execution_duration_seconds=duration_seconds,
                    total_tokens=total_token_used,
                    stage_timings=session.stage_timings,
                    trace_events=session.trace_events,
                )
            logger.info(
                "job=%s research completed (duration_seconds=%.3f[%d], fields_found=%d/%d, tokens=%d).",
                (session.job_id or "local")[:8],
                duration_seconds,
                duration_minutes,
                _fields_found_count(),
                total_fields,
                total_token_used,
            )
            return final_result
    except JobCancelledError:
        logger.info("job=%s research cancelled.", (session.job_id or "local")[:8])
        if job_id:
            cancel_job(
                job_id,
                execution_duration_seconds=round(time.perf_counter() - start, 3),
                total_tokens=total_token_used,
                stage_timings=session.stage_timings,
                trace_events=session.trace_events,
            )
        return None
    except Exception as e:
        logger.error(
            "job=%s research failed (error_type=%s).",
            (session.job_id or "local")[:8],
            type(e).__name__,
        )
        if job_id:
            fail_job(
                job_id,
                f"{type(e).__name__}: {e}",
                execution_duration_seconds=round(time.perf_counter() - start, 3),
                total_tokens=total_token_used,
                stage_timings=session.stage_timings,
                trace_events=session.trace_events,
            )
        raise
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass


# Runs a full isolated research or verification job using a request-scoped ResearchSession.
def start_researching(
    target_url: str = None,
    college_name: str = None,
    fresh: bool = False,
    job_id: str | None = None,
    mode: str = "extract",
    entity_type: str = "auto",
    priority_fields: list[str] | None = None,
    existing_data: dict | None = None,
    cancel_event: threading.Event | None = None,
):
    start = time.perf_counter()
    session = ResearchSession(
        start_url=target_url or START_URL,
        college_name=college_name,
        job_id=job_id,
        mode=mode,
        entity_type=entity_type,
        priority_fields=priority_fields,
        existing_data=existing_data,
        cancel_event=cancel_event,
    )
    if fresh or target_url:
        reset_research_session(clear_saved_file=fresh, session=session)
    else:
        load_previous_results(session=session)
    session.college_name = resolve_college_name(
        session.college_name, session.start_url, session.notes
    )
    with BROWSER_SEMAPHORE:
        return asyncio.run(_start_researching_async(session, start, job_id=job_id))


if __name__ == "__main__":
    # with sync_playwright() as p:
    #     browser = p.chromium.launch(headless=True)
    #     page = browser.new_page()
    #     # Navigate to a URL (waits for the page to load)
    #     page.goto(START_URL, timeout=60000, wait_until="domcontentloaded")
    #     print(scanAndExtract())
    print("hi")
    interaction = genai_client.interactions.create(
        model="gemini-3.8-flash",
        input="latest English proficiency requirements for Duke University undergraduate admissions for 2025/2026",
    )
    print(interaction.output_text)
