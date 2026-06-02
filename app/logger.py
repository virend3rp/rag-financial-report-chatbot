"""
Structured JSON logger for the RAG Financial Chatbot.

Every request and Q&A pair is logged as a JSON line to stdout, which can be
forwarded to any log aggregator (Datadog, CloudWatch, Loki, etc.).

Q&A logging is intentional: every logged query is a candidate annotation
sample for future LLM eval dataset construction.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


_SKIP_KEYS = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "taskName",
})


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        for key, val in vars(record).items():
            if key not in _SKIP_KEYS:
                payload[key] = val
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str = "rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# Module-level singleton used across app
log = get_logger("rag")
