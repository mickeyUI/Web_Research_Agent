import logging
import os
import sys
from urllib.parse import urlsplit


LOGGER_NAMESPACE = "web_research_agent"
_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def configure_application_logging() -> None:
    """Configure one console handler for application logs without changing Uvicorn."""
    level_name = os.getenv("WEB_RESEARCH_LOG_LEVEL", "INFO").upper()
    if level_name not in _LOG_LEVELS:
        valid_levels = ", ".join(_LOG_LEVELS)
        raise ValueError(
            f"WEB_RESEARCH_LOG_LEVEL must be one of: {valid_levels}"
        )

    level = _LOG_LEVELS[level_name]
    logger = logging.getLogger(LOGGER_NAMESPACE)
    logger.setLevel(level)
    logger.propagate = False

    handler = next(
        (
            candidate
            for candidate in logger.handlers
            if getattr(candidate, "_web_research_agent_console", False)
        ),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        setattr(handler, "_web_research_agent_console", True)
        logger.addHandler(handler)

    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )


def safe_url_for_log(url: str | None, max_length: int = 300) -> str:
    """Return a bounded URL label without credentials, query strings, or fragments."""
    if not url:
        return "[unknown]"

    try:
        parts = urlsplit(str(url))
        hostname = parts.hostname
        if not hostname:
            return (parts.path or "[unknown]")[:max_length]

        port = f":{parts.port}" if parts.port is not None else ""
        scheme = f"{parts.scheme}://" if parts.scheme else ""
        return f"{scheme}{hostname}{port}{parts.path}"[:max_length]
    except ValueError:
        return "[invalid-url]"
