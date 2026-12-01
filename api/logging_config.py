"""Structured event logging without request text or exception messages."""
import json
import logging
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {"time": datetime.now(UTC).isoformat(), "level": record.levelname,
                 "event": record.getMessage()}
        for name in ("model", "device", "duration_ms", "batch_size", "error_type"):
            if hasattr(record, name):
                event[name] = getattr(record, name)
        return json.dumps(event, ensure_ascii=False)


def get_logger() -> logging.Logger:
    logger = logging.getLogger("sentiment_api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
