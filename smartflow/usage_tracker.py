"""Thread-safe SQLite daily API usage tracker resetting at 00:00 America/Los_Angeles."""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from smartflow.paths import get_app_dir

logger = logging.getLogger(__name__)

_PST_OFFSET = timedelta(hours=-8)
_PDT_OFFSET = timedelta(hours=-7)
_DST_DELTA = timedelta(hours=1)
_ZERO_DELTA = timedelta(0)


def _nth_sunday_day(year: int, month: int, nth: int) -> int:
    """Return the day-of-month (1-based) of the `nth` Sunday in `year`/`month`."""
    first_of_month = datetime(year, month, 1)
    first_sunday = 1 + (6 - first_of_month.weekday()) % 7
    return first_sunday + (nth - 1) * 7


class _PacificTimeZone(tzinfo):
    """Pure-Python US Pacific (PST/PDT) tzinfo fallback when tzdata is unavailable."""

    def _dst_bounds_utc(self, year: int) -> tuple[datetime, datetime]:
        # 2nd Sunday of March at 02:00 PST (10:00 UTC) -> PDT
        # 1st Sunday of November at 02:00 PDT (09:00 UTC) -> PST
        start_day = _nth_sunday_day(year, 3, 2)
        end_day = _nth_sunday_day(year, 11, 1)
        start_utc = datetime(year, 3, start_day, 10, 0, tzinfo=timezone.utc)
        end_utc = datetime(year, 11, end_day, 9, 0, tzinfo=timezone.utc)
        return start_utc, end_utc

    def _is_dst_local(self, dt: datetime) -> bool:
        start_day = _nth_sunday_day(dt.year, 3, 2)
        end_day = _nth_sunday_day(dt.year, 11, 1)
        naive = dt.replace(tzinfo=None)
        dst_start = datetime(dt.year, 3, start_day, 2, 0)
        dst_end_fold_0 = datetime(dt.year, 11, end_day, 2, 0)
        dst_end_fold_1 = datetime(dt.year, 11, end_day, 1, 0)

        if naive < dst_start:
            return False
        if naive >= dst_end_fold_0:
            return False
        if naive >= dst_end_fold_1 and dt.fold == 1:
            return False
        return True

    def utcoffset(self, dt: datetime | None) -> timedelta:
        if dt is None:
            return _PST_OFFSET
        return _PDT_OFFSET if self._is_dst_local(dt) else _PST_OFFSET

    def dst(self, dt: datetime | None) -> timedelta:
        if dt is None:
            return _ZERO_DELTA
        return _DST_DELTA if self._is_dst_local(dt) else _ZERO_DELTA

    def tzname(self, dt: datetime | None) -> str:
        if dt is None:
            return "PST"
        return "PDT" if self._is_dst_local(dt) else "PST"

    def fromutc(self, dt: datetime) -> datetime:
        if dt.tzinfo is not self:
            raise ValueError("fromutc: dt.tzinfo is not self")
        utc_dt = dt.replace(tzinfo=timezone.utc)
        start_utc, end_utc = self._dst_bounds_utc(utc_dt.year)
        if start_utc <= utc_dt < end_utc:
            local = utc_dt + _PDT_OFFSET
            return local.replace(tzinfo=self, fold=0)
        local = utc_dt + _PST_OFFSET
        # Mark the repeated 01:00-01:59 hour on fall-back Sunday with fold=1
        fold = 1 if end_utc <= utc_dt < end_utc + _DST_DELTA else 0
        return local.replace(tzinfo=self, fold=fold)


_FALLBACK_PACIFIC_TZ = _PacificTimeZone()


def _resolve_timezone(timezone_name: str) -> tzinfo:
    """Resolve `timezone_name` via ZoneInfo, falling back safely on Windows without tzdata."""
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, KeyError) as exc:
        if timezone_name in ("America/Los_Angeles", "US/Pacific", "PST8PDT"):
            logger.debug(
                "ZoneInfo unavailable for %s (%s); using built-in US Pacific DST tzinfo.",
                timezone_name,
                exc,
            )
            return _FALLBACK_PACIFIC_TZ
        logger.warning(
            "ZoneInfo unavailable for %s (%s); falling back to US Pacific DST tzinfo.",
            timezone_name,
            exc,
        )
        return _FALLBACK_PACIFIC_TZ


class UsageTracker:
    """Tracks daily Gemini API calls in SQLite, keyed by calendar day in Pacific Time."""

    def __init__(
        self,
        db_path: str | Path = "smartflow_usage.db",
        timezone_name: str = "America/Los_Angeles",
    ) -> None:
        raw_db_str = str(db_path)
        is_special = raw_db_str == ":memory:" or raw_db_str.startswith("file:")
        candidate_path = Path(db_path)
        if not is_special and not candidate_path.is_absolute():
            candidate_path = get_app_dir() / candidate_path

        self.db_path = candidate_path
        self.timezone_name = timezone_name
        self._tz = _resolve_timezone(timezone_name)
        self._lock = threading.Lock()

        db_str = raw_db_str if is_special else str(self.db_path)
        if not is_special:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn: sqlite3.Connection | None = sqlite3.connect(
            db_str, check_same_thread=False
        )
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_usage (
                    day_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    call_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (day_key, model)
                )
                """
            )
            self._conn.commit()

    def current_day_key(self, now: datetime | None = None) -> str:
        """Return `YYYY-MM-DD` for `now` (naive treated as UTC) in the configured timezone."""
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        local_dt = now.astimezone(self._tz)
        return local_dt.strftime("%Y-%m-%d")

    def record_call(self, model: str, count: int = 1) -> int:
        """Atomically increment today's call count for `model` and return the updated total."""
        if count < 0:
            raise ValueError("count must be non-negative")
        day_key = self.current_day_key()
        updated_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO api_usage (day_key, model, call_count, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day_key, model) DO UPDATE SET
                    call_count = api_usage.call_count + excluded.call_count,
                    updated_at = excluded.updated_at
                """,
                (day_key, model, count, updated_at),
            )
            row = conn.execute(
                "SELECT call_count FROM api_usage WHERE day_key = ? AND model = ?",
                (day_key, model),
            ).fetchone()
            conn.commit()
        return int(row[0]) if row is not None else 0

    def get_today_counts(self) -> dict[str, int]:
        """Return a `{model: count}` mapping for the current day key."""
        day_key = self.current_day_key()
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT model, call_count
                FROM api_usage
                WHERE day_key = ?
                ORDER BY model ASC
                """,
                (day_key,),
            ).fetchall()
        return {str(model): int(call_count) for model, call_count in rows}

    def get_total_today(self) -> int:
        """Return total API calls recorded for the current day key."""
        day_key = self.current_day_key()
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT COALESCE(SUM(call_count), 0) FROM api_usage WHERE day_key = ?",
                (day_key,),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def format_summary(self) -> str:
        """Format a human-readable summary of today's API usage."""
        day_key = self.current_day_key()
        counts = self.get_today_counts()
        total = sum(counts.values())
        if not counts:
            return f"Daily Usage ({day_key}, {self.timezone_name}): 0 calls"
        breakdown = ", ".join(f"{model}: {count}" for model, count in counts.items())
        return (
            f"Daily Usage ({day_key}, {self.timezone_name}): "
            f"{total} total ({breakdown})"
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("UsageTracker database connection is closed")
        return self._conn
