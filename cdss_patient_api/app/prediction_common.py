"""Shared time and strict JSON helpers for C2 requests and results."""
from datetime import datetime, timedelta, timezone


KST = timezone(timedelta(hours=9))


def local_time(value: datetime) -> datetime:
    return value.replace(tzinfo=KST) if value.tzinfo is None else value.astimezone(KST)


def reject_invalid_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")
