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
from playwright.sync_api import sync_playwright

from commonapp_fallback import run_commonapp_fallback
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
    messages: list, session=None, aggressive: bool = False
) -> list:
    """Compact stale tool results without breaking their assistant-call/result pairing."""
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
    nav_reasoning = ""
    total_token_used = 0
    active_client = groq_manager.get_client()
    total_fields = len(session.target_manager)

    # Helper to count found/verified fields in this session for SQLite progress updates.
    def _fields_found_count() -> int:
        return sum(1 for t in session.target_manager if t["status"] == "found")

    p = None
    browser = None
    try:
        with BROWSER_SEMAPHORE:
            _check_cancelled(session)
            if job_id:
                update_job_status(
                    job_id,
                    "running",
                    progress={
                        "stage": "classifying"
                        if session.entity_type == "auto"
                        else "initializing",
                        "mode": session.mode,
                        "entity_type": session.entity_type,
                        "fields_found": _fields_found_count(),
                        "total_fields": total_fields,
                    },
                )
            with timed_stage(session, "browser_startup"):
                p = sync_playwright().start()
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
            session.page = page

            # Auto-classify entity_type ('university' vs 'scholarship') on landing page if needed
            if session.entity_type == "auto":
                try:
                    with timed_stage(session, "browser_navigation"):
                        page.goto(
                            session.start_url,
                            timeout=60000,
                            wait_until="domcontentloaded",
                        )
                    with timed_stage(session, "entity_classification_llm"):
                        detected_type = classify_entity_type(
                            page, session.start_url
                        )
                except Exception as e:
                    logger.warning(
                        "job=%s landing-page classification failed; defaulting to university (error_type=%s).",
                        session.job_id[:8],
                        type(e).__name__,
                    )
                    detected_type = "university"
                session.set_entity_type(detected_type)
                total_fields = len(session.target_manager)
            logger.info(
                "job=%s research started (mode=%s, entity=%s, targets=%d, start_url=%s).",
                session.job_id[:8],
                session.mode,
                session.entity_type,
                total_fields,
                safe_url_for_log(session.start_url),
            )

            # =====================================================================
            # Phase 1: Common App Pre-flight Enrichment (universities in extract mode only)
            # =====================================================================
            if session.entity_type == "university" and session.mode == "extract":
                if job_id:
                    update_job_progress(
                        job_id,
                        {
                            "stage": "commonapp_preflight",
                            "mode": session.mode,
                            "entity_type": session.entity_type,
                            "fields_found": _fields_found_count(),
                            "total_fields": total_fields,
                        },
                    )
                logger.info(
                    "job=%s running Common App pre-flight enrichment.",
                    session.job_id[:8],
                )

                if session.college_name:
                    session.commonapp_attempted_name = session.college_name
                    try:
                        run_commonapp_fallback(
                            session.college_name, playwright_instance=p, session=session
                        )
                        resolved_after_preflight = resolve_college_name(
                            None, session.start_url, session.notes
                        )
                        if resolved_after_preflight:
                            session.commonapp_attempted_name = resolved_after_preflight
                    except Exception as e:
                        logger.warning(
                            "job=%s Common App pre-flight failed (error_type=%s).",
                            session.job_id[:8],
                            type(e).__name__,
                        )
                else:
                    logger.warning(
                        "job=%s skipping Common App pre-flight; no usable college name.",
                        session.job_id[:8],
                    )

                # Refresh next target after Common App pre-flight
                nxt = next_target_field(session=session)
                if nxt:
                    session.target_field = nxt
                    logger.info(
                        "job=%s continuing primary crawl; next target=%s.",
                        session.job_id[:8],
                        session.target_field["target"],
                    )
                else:
                    logger.info(
                        "job=%s Common App pre-flight satisfied all research targets.",
                        session.job_id[:8],
                    )
            else:
                logger.debug(
                    "job=%s Common App pre-flight skipped (mode=%s, entity=%s).",
                    session.job_id[:8],
                    session.mode,
                    session.entity_type,
                )

            # =====================================================================
            # Phase 2: Autonomous Hub Missions Navigation
            # =====================================================================
            active_hubs = session.get_active_hubs()
            logger.info(
                "job=%s starting crawl across %d research hub(s).",
                session.job_id[:8],
                len(active_hubs),
            )

            model_result = None
            finish_requested = False

            for hub_idx, hub in enumerate(active_hubs, 1):
                _check_cancelled(session)
                session.current_hub = hub
                if targets_unchecked(session=session) == 0:
                    logger.info(
                        "job=%s all research targets are satisfied.",
                        session.job_id[:8],
                    )
                    break

                missing_in_hub = get_hub_missing_fields(hub, session=session)
                if not missing_in_hub:
                    logger.debug(
                        "job=%s skipping completed hub=%s (%d/%d).",
                        session.job_id[:8],
                        hub["title"],
                        hub_idx,
                        len(active_hubs),
                    )
                    continue

                logger.info(
                    "job=%s starting hub=%s (%d/%d, missing_fields=%d).",
                    session.job_id[:8],
                    hub["title"],
                    hub_idx,
                    len(active_hubs),
                    len(missing_in_hub),
                )

                if job_id:
                    update_job_progress(
                        job_id,
                        {
                            "stage": hub["hub_id"],
                            "hub_title": hub["title"],
                            "hub_index": hub_idx,
                            "total_hubs": len(active_hubs),
                            "fields_found": _fields_found_count(),
                            "total_fields": total_fields,
                        },
                    )

                # Pre-load initial scan & scored links for this hub without re-scanning already-scanned landing pages.
                clean_start = clean_url(session.start_url)
                if clean_start not in session.scanned_urls:
                    if clean_url(page.url) != clean_start:
                        with timed_stage(session, "browser_navigation"):
                            page.goto(
                                session.start_url,
                                timeout=60000,
                                wait_until="domcontentloaded",
                            )
                    try:
                        reveal_relevant_hidden_content(page, 1, session=session)
                    except Exception:
                        pass
                    initial_scan = scanAndExtract(session=session)
                    with timed_stage(session, "link_discovery"):
                        initial_links = get_links(session=session)
                else:
                    initial_scan = (
                        f"Landing page ({safe_url_for_log(session.start_url)}) was already scanned earlier; "
                        "jumping directly from discovered links below."
                    )
                    initial_links = _build_discovered_hub_links(hub, session)
                    if not initial_links:
                        if clean_url(page.url) != clean_start:
                            with timed_stage(session, "browser_navigation"):
                                page.goto(
                                    session.start_url,
                                    timeout=60000,
                                    wait_until="domcontentloaded",
                                )
                        with timed_stage(session, "link_discovery"):
                            initial_links = get_links(session=session)

                message: list = [
                    {"role": "system", "content": NAV_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_nav_hub_prompt(
                            hub,
                            session.visited_links,
                            session=session,
                            initial_scan=initial_scan,
                            initial_links=initial_links,
                        ),
                    },
                ]

                max_cycles = hub.get("max_cycles", 20)
                hub_cycle = 0
                no_tool_retries = 0

                while hub_cycle < max_cycles:
                    _check_cancelled(session)
                    # Early exit if all target fields in this hub have been extracted
                    if is_hub_completed(hub, session=session):
                        logger.info(
                            "job=%s hub completed early (hub=%s, index=%d/%d).",
                            session.job_id[:8],
                            hub["title"],
                            hub_idx,
                            len(active_hubs),
                        )
                        break

                    hub_cycle += 1
                    logger.debug(
                        "job=%s navigator cycle started (hub=%s, cycle=%d/%d).",
                        session.job_id[:8],
                        hub["hub_id"],
                        hub_cycle,
                        max_cycles,
                    )

                    chat_completion = None
                    model_event = {}
                    for attempt in range(1, 4):
                        try:
                            message_count_before_prune = len(message)
                            input_chars_before_prune = _trace_message_chars(message)
                            message = prune_older_get_links(message, session=session)
                            input_chars_after_prune = _trace_message_chars(message)
                            logger.debug(
                                "job=%s navigator request started (hub=%s, cycle=%d, attempt=%d/3).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                attempt,
                            )
                            with trace_event(
                                session,
                                "model_request",
                                stage="navigator_llm",
                                provider="groq",
                                model="openai/gpt-oss-120b",
                                hub_id=hub.get("hub_id"),
                                hub_title=hub.get("title"),
                                cycle=hub_cycle,
                                attempt=attempt,
                                page_path=urlsplit(page.url).path[:300],
                                message_count=len(message),
                                input_chars_before_prune=input_chars_before_prune,
                                input_chars=input_chars_after_prune,
                                message_count_before_prune=message_count_before_prune,
                            ) as model_event:
                                with timed_stage(session, "navigator_llm"):
                                    chat_completion = active_client.chat.completions.create(
                                        messages=message,
                                        model="openai/gpt-oss-120b",
                                        tools=nav_tools,
                                    )
                                response_message = (
                                    chat_completion.choices[0].message
                                )
                                response_tools = (
                                    getattr(response_message, "tool_calls", None)
                                    or []
                                )
                                model_event["response_category"] = (
                                    "tool_calls" if response_tools else "text_or_empty"
                                )
                                model_event["tool_count"] = len(response_tools)
                                model_event["tool_names"] = [
                                    call.function.name for call in response_tools
                                ]
                                model_event["tool_call_ids"] = [
                                    call.id for call in response_tools
                                ]
                                usage_info = getattr(chat_completion, "usage", None)
                                for token_field in (
                                    "prompt_tokens",
                                    "completion_tokens",
                                    "total_tokens",
                                ):
                                    token_value = getattr(usage_info, token_field, None)
                                    if isinstance(token_value, (int, float)):
                                        model_event[token_field] = token_value
                            break
                        except RateLimitError as e:
                            logger.warning(
                                "job=%s navigator request rate-limited (hub=%s, cycle=%d, attempt=%d/3); rotating key and retrying.",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                attempt,
                            )
                            active_client = groq_manager.rotate_to_next_key()
                            with timed_stage(session, "retry_wait"):
                                time.sleep(1)
                            continue
                        except APIConnectionError as e:
                            logger.warning(
                                "job=%s navigator connection failed (hub=%s, cycle=%d, attempt=%d/3, error_type=%s).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                attempt,
                                type(e).__name__,
                            )
                            if attempt < 3:
                                with timed_stage(session, "retry_wait"):
                                    time.sleep(10)
                            else:
                                break
                        except BadRequestError as e:
                            retry_details = _navigator_bad_request_details(e)
                            model_event.update(retry_details)
                            if retry_details["retry_classification"] == "tool_use_failed":
                                message.append(
                                    {
                                        "role": "user",
                                        "content": "openPage accepts link_id as an integer from get_links or a full URL string (e.g. 'https://...'). get_links and scanAndExtract take NO arguments.",
                                    }
                                )
                                logger.warning(
                                    "job=%s navigator tool request was invalid (hub=%s, cycle=%d); retrying with corrected guidance.",
                                    session.job_id[:8],
                                    hub["hub_id"],
                                    hub_cycle,
                                )
                                with timed_stage(session, "retry_wait"):
                                    time.sleep(2)
                                continue
                            logger.error(
                                "job=%s navigator request rejected (hub=%s, cycle=%d, error_code=%s).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                error_code(e),
                            )
                            break
                        except Exception as e:
                            if (
                                "429" in str(e)
                                or "rate_limit" in str(e).lower()
                                or "tpm" in str(e).lower()
                            ):
                                logger.warning(
                                    "job=%s navigator quota limit detected (hub=%s, cycle=%d, attempt=%d/3); rotating key.",
                                    session.job_id[:8],
                                    hub["hub_id"],
                                    hub_cycle,
                                    attempt,
                                )
                                active_client = groq_manager.rotate_to_next_key()
                                with timed_stage(session, "retry_wait"):
                                    time.sleep(1)
                                continue
                            if "413" in str(e):
                                logger.warning(
                                    "job=%s navigator request exceeded provider size limits (hub=%s, cycle=%d); pruning history.",
                                    session.job_id[:8],
                                    hub["hub_id"],
                                    hub_cycle,
                                )
                                before_compaction = _trace_message_chars(message)
                                message = prune_older_get_links(
                                    message, session=session, aggressive=True
                                )
                                after_compaction = _trace_message_chars(message)
                                if after_compaction < before_compaction:
                                    continue
                                logger.error(
                                    "job=%s navigator context could not be safely compacted further (hub=%s, cycle=%d).",
                                    session.job_id[:8],
                                    hub["hub_id"],
                                    hub_cycle,
                                )
                                break
                            if "openPage" in str(e) or "get_links" in str(e):
                                message.append(
                                    {
                                        "role": "user",
                                        "content": "scanAndExtract and get_links take NO arguments. openPage takes integer link_id or direct URL string.",
                                    }
                                )
                                continue
                            logger.error(
                                "job=%s navigator request failed (hub=%s, cycle=%d, error_type=%s).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                type(e).__name__,
                            )
                            break

                    if chat_completion is None:
                        logger.warning(
                            "job=%s ending hub after no successful navigator response (hub=%s, index=%d/%d).",
                            session.job_id[:8],
                            hub["hub_id"],
                            hub_idx,
                            len(active_hubs),
                        )
                        break

                    usage = chat_completion.usage.prompt_tokens  # type: ignore
                    total_token_used += int(usage)
                    try:
                        reasoning = chat_completion.choices[0].message.reasoning
                        if reasoning:
                            nav_reasoning += str(reasoning)
                    except Exception:
                        pass
                    logger.debug(
                        "job=%s navigator response received (hub=%s, cycle=%d, prompt_tokens=%s).",
                        session.job_id[:8],
                        hub["hub_id"],
                        hub_cycle,
                        usage,
                    )

                    response = chat_completion.choices[0].message
                    message.append(response)

                    if response.tool_calls:
                        no_tool_retries = 0
                        for tool_call in response.tool_calls:
                            function_name = tool_call.function.name.split("<|")[
                                0
                            ].strip()
                            session.tool_names[tool_call.id] = function_name
                            args_raw = tool_call.function.arguments
                            arguments = json.loads(args_raw) if args_raw else ""
                            logger.debug(
                                "job=%s navigator tool requested (hub=%s, cycle=%d, tool=%s, arguments=%s).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_cycle,
                                function_name,
                                _trace_argument_summary(arguments),
                            )
                            with trace_event(
                                session,
                                "tool_call",
                                provider="groq",
                                model="openai/gpt-oss-120b",
                                parent_sequence=model_event.get("sequence"),
                                tool_name=function_name,
                                tool_call_id=tool_call.id,
                                hub_id=hub.get("hub_id"),
                                cycle=hub_cycle,
                                argument_summary=_trace_argument_summary(arguments),
                            ) as tool_event:
                                function_response = runFunction(
                                    function_name, arguments, session=session
                                )
                                response_text = str(function_response)
                                tool_event["result_length"] = len(response_text)
                                if response_text.lower().startswith("error"):
                                    tool_event["outcome"] = "error"
                            if function_name == "get_links":
                                session.link_list_info[tool_call.id] = {
                                    "path": short_path(page.url),
                                    "count": str(function_response).count("\n"),
                                }
                            elif function_name == "save_results":
                                finish_requested = True
                            message.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": str(function_response),
                                }
                            )
                            nav_reasoning += f". function response: {function_response}"
                        if finish_requested:
                            logger.info(
                                "job=%s hub research completed by navigator (hub=%s, index=%d/%d).",
                                session.job_id[:8],
                                hub["hub_id"],
                                hub_idx,
                                len(active_hubs),
                            )
                            finish_requested = False
                            break
                    else:
                        no_tool_retries += 1
                        logger.debug(
                            "job=%s navigator response contained no tool calls (hub=%s, cycle=%d, consecutive=%d/3).",
                            session.job_id[:8],
                            hub["hub_id"],
                            hub_cycle,
                            no_tool_retries,
                        )
                        if no_tool_retries >= 3:
                            logger.warning(
                                "job=%s advancing after three consecutive navigator responses without tool calls (hub=%s).",
                                session.job_id[:8],
                                hub["hub_id"],
                            )
                            break
                        message.append(
                            {
                                "role": "user",
                                "content": (
                                    f"You responded with text instead of calling a tool. You must use your navigation tools to make progress. "
                                    f"Please continue researching for '{hub['title']}' using `get_links`, `openPage`, `scanAndExtract`, or `clickButton`."
                                ),
                            }
                        )

            # Fallback: If missing fields remain after primary site crawl (universities in extract mode only), enrich via Common App
            missing_fields = get_missing_fields(session=session)  # marked
            resolved_org_name = resolve_college_name(
                None, session.start_url, session.notes
            )
            should_run_post_commonapp = (
                missing_fields
                and session.entity_type == "university"
                and session.mode == "extract"
                and (
                    session.commonapp_attempted_name is None
                    or (
                        resolved_org_name
                        and resolved_org_name.casefold()
                        != session.commonapp_attempted_name.casefold()
                    )
                )
            )
            if should_run_post_commonapp:
                fallback_name = resolved_org_name or session.college_name
                logger.info(
                    "job=%s primary crawl finished with %d missing field(s); starting Common App fallback.",
                    session.job_id[:8],
                    len(missing_fields),
                )

                if job_id:
                    update_job_progress(
                        job_id,
                        {
                            "stage": "commonapp_fallback",
                            "fields_found": _fields_found_count(),
                            "total_fields": total_fields,
                        },
                    )
                if fallback_name:
                    try:
                        run_commonapp_fallback(
                            fallback_name, playwright_instance=p, session=session
                        )
                    except Exception as e:
                        logger.error(
                            "job=%s Common App fallback failed (error_type=%s).",
                            session.job_id[:8],
                            type(e).__name__,
                        )
                else:
                    logger.warning(
                        "job=%s skipping Common App fallback; no usable college name.",
                        session.job_id[:8],
                    )
            end = time.perf_counter()
            duration_seconds = round(end - start, 3)
            duration_minutes = int(duration_seconds/60)
            total_excution_duration = f"total excution duration: {duration_seconds:.3f} or {int(duration_seconds / 60)} minutes"
            nav_walkthrough_record(
                message,
                session.page_history,
                session.visited_links,
                nav_reasoning,
                total_excution_duration,
                total_token_used,
                session_notes=session.notes,
            )
            # Assemble result from this session's notes or verifications into SQLite.
            if session.mode == "verify":
                final_result = session.save_verification_results()
            else:
                final_result = session.save_results()
            _check_cancelled(session)
            complete_job(
                session.job_id,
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
                session.job_id[:8],
                duration_seconds,
                duration_minutes,
                _fields_found_count(),
                total_fields,
                total_token_used,
            )
            return final_result
    except JobCancelledError:
        logger.info("job=%s research cancelled.", session.job_id[:8])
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
            session.job_id[:8],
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
        try:
            if browser is not None:
                browser.close()
        finally:
            if p is not None:
                p.stop()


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
