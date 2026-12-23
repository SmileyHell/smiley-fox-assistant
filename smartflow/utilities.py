"""Local zero-API daily utilities: timers, SQLite quick notes, and short-term context."""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import operator
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo

from smartflow.paths import get_app_dir

logger = logging.getLogger(__name__)

_NUMBER_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_NUMBER_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_UNIT_SECONDS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}

_MAX_TIMER_SECONDS = 86400.0

_UNIT_TOKEN_RE = r"(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
_NUM_WORDS = sorted(
    {*_NUMBER_UNITS.keys(), *_NUMBER_TENS.keys(), "a", "an", "half"},
    key=len,
    reverse=True,
)
_NUM_WORD_ALT = "|".join(re.escape(w) for w in _NUM_WORDS)
_VALUE_PATTERN = rf"(?:\d+(?:\.\d+)?|(?:{_NUM_WORD_ALT})(?:[\s\-]+(?:{_NUM_WORD_ALT}))?)"
_DURATION_CHUNK_RE = re.compile(
    rf"(?P<value>{_VALUE_PATTERN})\s*(?:of\s+)?(?:an?\s+)?(?P<unit>{_UNIT_TOKEN_RE})\b",
    re.IGNORECASE,
)

_TIMER_FOR_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:(?:set|start|create|make)\s+)?(?:a\s+)?timer\s+for\s+(?P<duration>.+?)\s*$",
    re.IGNORECASE,
)
_TIMER_INLINE_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:set|start|create|make)\s+(?:a\s+)?(?P<duration>.+?)\s+timer\s*$",
    re.IGNORECASE,
)

_NOTE_SAVE_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|hey\s+)?"
    r"(?:"
    r"capture\s+(?:a\s+)?note(?:\s+that)?|"
    r"quick\s+note(?:\s+that)?|"
    r"note\s+that|"
    r"remember\s+that|"
    r"take\s+a\s+note(?:\s+that)?|"
    r"save\s+a\s+note(?:\s+that)?"
    r")\s+(?P<content>.+?)\s*$",
    re.IGNORECASE,
)

_NOTE_RECALL_ABOUT_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:"
    r"what\s+(?:did|do)\s+i\s+(?:note|remember|write\s+down)\s+(?:about|on|for|regarding)|"
    r"what\s+(?:are|were)\s+my\s+notes?\s+(?:about|on|for|regarding)|"
    r"(?:find|search|check|recall|show|read)\s+my\s+notes?\s+(?:about|on|for|regarding)"
    r")\s+(?P<query>.+?)\s*$",
    re.IGNORECASE,
)

_NOTE_RECALL_BARE_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+)?what\s+did\s+i\s+(?:note|remember)(?:\s+(?:down|lately|recently))?\s*$",
    re.IGNORECASE,
)

_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")
_SEARCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "i",
        "is",
        "are",
        "was",
        "were",
        "did",
        "do",
        "about",
        "for",
        "on",
        "in",
        "to",
        "of",
        "that",
        "this",
        "it",
        "me",
        "please",
    }
)
_PRONOUN_ONLY_REFS: frozenset[str] = frozenset({"it", "that", "this"})


@dataclass(slots=True)
class TimerSpec:
    """Parsed duration for a local zero-API countdown timer."""

    duration_seconds: float
    label: str


@dataclass(slots=True)
class ConversationTurn:
    """Single recent user/assistant turn held in short-term memory."""

    user_text: str
    assistant_text: str
    intent: str
    timestamp: str
    window_title: str = ""
    monotonic_ts: float = 0.0


def _parse_numeric_value(raw: str) -> float | None:
    cleaned = " ".join(raw.lower().replace("-", " ").split()).strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        pass

    if cleaned in ("a", "an"):
        return 1.0
    if cleaned in ("half", "half a", "half an"):
        return 0.5
    if cleaned in _NUMBER_UNITS:
        return float(_NUMBER_UNITS[cleaned])
    if cleaned in _NUMBER_TENS:
        return float(_NUMBER_TENS[cleaned])

    parts = cleaned.split()
    if len(parts) == 2:
        if parts[0] in _NUMBER_TENS and parts[1] in _NUMBER_UNITS and _NUMBER_UNITS[parts[1]] < 10:
            return float(_NUMBER_TENS[parts[0]] + _NUMBER_UNITS[parts[1]])
        if parts[0] == "a" and parts[1] == "half":
            return 0.5
    return None


def format_duration(duration_seconds: float) -> str:
    """Format a duration in seconds as a natural spoken label (e.g., '2 minutes 30 seconds')."""
    total = int(round(max(0.0, float(duration_seconds))))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" if hours == 1 else f"{hours} hours")
    if minutes:
        parts.append(f"{minutes} minute" if minutes == 1 else f"{minutes} minutes")
    if seconds or not parts:
        parts.append(f"{seconds} second" if seconds == 1 else f"{seconds} seconds")
    return " ".join(parts)


def parse_timer_command(transcript: str) -> TimerSpec | None:
    """Parse a spoken timer request into a ``TimerSpec``, or ``None`` if not a timer command."""
    if not isinstance(transcript, str):
        return None
    cleaned = _TRAILING_PUNCT_RE.sub("", " ".join(transcript.strip().split()))
    if not cleaned:
        return None

    match = _TIMER_FOR_RE.match(cleaned) or _TIMER_INLINE_RE.match(cleaned)
    if not match:
        return None

    duration_text = match.group("duration").strip()
    duration_text = re.sub(r"\band\s+a\s+half\b", "and half", duration_text, flags=re.IGNORECASE)
    # Handle "one and a half minutes" / "1.5 minutes"
    half_match = re.fullmatch(
        rf"(?P<base>{_VALUE_PATTERN})\s+and\s+half\s+(?P<unit>{_UNIT_TOKEN_RE})",
        duration_text,
        flags=re.IGNORECASE,
    )
    total_seconds = 0.0
    if half_match:
        base_val = _parse_numeric_value(half_match.group("base"))
        unit_sec = _UNIT_SECONDS.get(half_match.group("unit").lower())
        if base_val is None or unit_sec is None:
            return None
        total_seconds = (base_val + 0.5) * unit_sec
    else:
        chunks = list(_DURATION_CHUNK_RE.finditer(duration_text))
        if not chunks:
            return None

        # Verify no trailing/unexpected non-connector text sits between chunks.
        leftover_parts: list[str] = []
        cursor = 0
        for chunk in chunks:
            between = duration_text[cursor : chunk.start()].strip()
            if between:
                leftover_parts.append(between)
            value = _parse_numeric_value(chunk.group("value"))
            unit_sec = _UNIT_SECONDS.get(chunk.group("unit").lower())
            if value is None or unit_sec is None:
                return None
            total_seconds += value * unit_sec
            cursor = chunk.end()
        tail = duration_text[cursor:].strip()
        if tail:
            leftover_parts.append(tail)

        for leftover in leftover_parts:
            norm_left = re.sub(r"[\s,\-]+", " ", leftover.lower()).strip()
            if norm_left and norm_left not in ("and", "for", "a", "an", "please"):
                return None

    if total_seconds <= 0.0 or total_seconds > _MAX_TIMER_SECONDS:
        return None

    return TimerSpec(duration_seconds=total_seconds, label=format_duration(total_seconds))


def parse_note_save_command(transcript: str) -> str | None:
    """Extract note text from 'note that ...' / 'remember that ...', else return None."""
    if not isinstance(transcript, str):
        return None
    cleaned = _TRAILING_PUNCT_RE.sub("", " ".join(transcript.strip().split()))
    if not cleaned:
        return None
    match = _NOTE_SAVE_RE.match(cleaned)
    if not match:
        return None
    content = match.group("content").strip()
    return content if content else None


def parse_note_recall_command(transcript: str) -> str | None:
    """Extract recall query from 'what did I note about ...', '' for bare recall, or None."""
    if not isinstance(transcript, str):
        return None
    cleaned = _TRAILING_PUNCT_RE.sub("", " ".join(transcript.strip().split()))
    if not cleaned:
        return None
    match = _NOTE_RECALL_ABOUT_RE.match(cleaned)
    if match:
        query = match.group("query").strip()
        return query
    if _NOTE_RECALL_BARE_RE.match(cleaned):
        return ""
    return None


def _tokenize_search_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    filtered = [w for w in words if w not in _SEARCH_STOPWORDS]
    return filtered or words


class NotesStore:
    """Lightweight SQLite store for quick local voice notes."""

    def __init__(self, db_path: str | Path = "notes.db") -> None:
        raw_path = str(db_path)
        if raw_path == ":memory:":
            self.db_path: str | Path = ":memory:"
        else:
            candidate = Path(db_path)
            if not candidate.is_absolute():
                candidate = get_app_dir() / candidate
            candidate.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = candidate

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def add_note(self, content: str, created_at: datetime | None = None) -> int:
        """Save a note and return its SQLite row id."""
        cleaned = (content or "").strip()
        if not cleaned:
            raise ValueError("Note content must not be empty.")
        ts = (created_at or datetime.now(timezone.utc)).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO notes (content, created_at) VALUES (?, ?)",
                (cleaned, ts),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_recent(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return the most recent notes, newest first."""
        safe_limit = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, created_at FROM notes ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_notes(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Search notes by substring and keyword overlap, ordered by relevance then recency."""
        safe_limit = max(1, int(limit))
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return self.get_recent(limit=safe_limit)

        q_lower = cleaned_query.lower()
        q_tokens = set(_tokenize_search_words(cleaned_query))

        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, created_at FROM notes ORDER BY id DESC"
            ).fetchall()

        scored: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            content_lower = str(item["content"]).lower()
            exact_hit = 1 if q_lower in content_lower else 0
            note_tokens = set(_tokenize_search_words(content_lower))
            overlap = len(q_tokens & note_tokens) if q_tokens else 0
            if exact_hit or overlap > 0:
                scored.append(((exact_hit, overlap, int(item["id"])), item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _score, item in scored[:safe_limit]]

    def close(self) -> None:
        """Close the SQLite database connection."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                logger.debug("Error closing NotesStore SQLite connection", exc_info=True)


def format_notes_recall_reply(query: str, matches: list[dict[str, Any]]) -> str:
    """Format recalled SQLite notes into a concise 1-2 sentence spoken response."""
    cleaned_query = (query or "").strip()
    if not matches:
        if cleaned_query:
            return f"I didn't find any notes about {cleaned_query}."
        return "You don't have any saved notes yet."

    if len(matches) == 1:
        content = str(matches[0].get("content", "")).strip()
        if cleaned_query:
            return f"You noted about {cleaned_query}: {content}"
        return f"Your latest note is: {content}"

    snippets = [str(m.get("content", "")).strip() for m in matches[:2] if str(m.get("content", "")).strip()]
    joined = "; and ".join(snippets)
    if cleaned_query:
        return f"I found {len(matches)} notes about {cleaned_query}: {joined}."
    return f"Your recent notes are: {joined}."


def append_markdown_note(
    content: str,
    app_dir: Path | None = None,
    created_at: datetime | None = None,
    window_title: str = "",
) -> Path:
    """Append a timestamped markdown note line to ``notes.md`` in ``app_dir``."""
    cleaned = " ".join((content or "").strip().split())
    if not cleaned:
        raise ValueError("Note content must not be empty.")
    target_dir = Path(app_dir) if app_dir is not None else get_app_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    notes_path = target_dir / "notes.md"
    stamp = (created_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    win = " ".join((window_title or "").strip().split())
    if win:
        line = f"- [{stamp}] ({win}) {cleaned}\n"
    else:
        line = f"- [{stamp}] {cleaned}\n"
    with notes_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return notes_path


_CITY_TIMEZONES: dict[str, tuple[str, str]] = {
    "new york": ("New York", "America/New_York"),
    "nyc": ("New York", "America/New_York"),
    "boston": ("Boston", "America/New_York"),
    "miami": ("Miami", "America/New_York"),
    "washington": ("Washington", "America/New_York"),
    "atlanta": ("Atlanta", "America/New_York"),
    "toronto": ("Toronto", "America/Toronto"),
    "montreal": ("Montreal", "America/Toronto"),
    "chicago": ("Chicago", "America/Chicago"),
    "dallas": ("Dallas", "America/Chicago"),
    "houston": ("Houston", "America/Chicago"),
    "austin": ("Austin", "America/Chicago"),
    "mexico city": ("Mexico City", "America/Mexico_City"),
    "denver": ("Denver", "America/Denver"),
    "phoenix": ("Phoenix", "America/Phoenix"),
    "los angeles": ("Los Angeles", "America/Los_Angeles"),
    "la": ("Los Angeles", "America/Los_Angeles"),
    "san francisco": ("San Francisco", "America/Los_Angeles"),
    "sf": ("San Francisco", "America/Los_Angeles"),
    "seattle": ("Seattle", "America/Los_Angeles"),
    "vancouver": ("Vancouver", "America/Vancouver"),
    "las vegas": ("Las Vegas", "America/Los_Angeles"),
    "honolulu": ("Honolulu", "Pacific/Honolulu"),
    "anchorage": ("Anchorage", "America/Anchorage"),
    "sao paulo": ("São Paulo", "America/Sao_Paulo"),
    "rio": ("Rio de Janeiro", "America/Sao_Paulo"),
    "buenos aires": ("Buenos Aires", "America/Argentina/Buenos_Aires"),
    "santiago": ("Santiago", "America/Santiago"),
    "bogota": ("Bogotá", "America/Bogota"),
    "london": ("London", "Europe/London"),
    "dublin": ("Dublin", "Europe/Dublin"),
    "lisbon": ("Lisbon", "Europe/Lisbon"),
    "paris": ("Paris", "Europe/Paris"),
    "madrid": ("Madrid", "Europe/Madrid"),
    "barcelona": ("Barcelona", "Europe/Madrid"),
    "amsterdam": ("Amsterdam", "Europe/Amsterdam"),
    "brussels": ("Brussels", "Europe/Brussels"),
    "berlin": ("Berlin", "Europe/Berlin"),
    "munich": ("Munich", "Europe/Berlin"),
    "zurich": ("Zurich", "Europe/Zurich"),
    "geneva": ("Geneva", "Europe/Zurich"),
    "rome": ("Rome", "Europe/Rome"),
    "milan": ("Milan", "Europe/Rome"),
    "vienna": ("Vienna", "Europe/Vienna"),
    "prague": ("Prague", "Europe/Prague"),
    "stockholm": ("Stockholm", "Europe/Stockholm"),
    "oslo": ("Oslo", "Europe/Oslo"),
    "copenhagen": ("Copenhagen", "Europe/Copenhagen"),
    "warsaw": ("Warsaw", "Europe/Warsaw"),
    "athens": ("Athens", "Europe/Athens"),
    "istanbul": ("Istanbul", "Europe/Istanbul"),
    "moscow": ("Moscow", "Europe/Moscow"),
    "cairo": ("Cairo", "Africa/Cairo"),
    "johannesburg": ("Johannesburg", "Africa/Johannesburg"),
    "lagos": ("Lagos", "Africa/Lagos"),
    "nairobi": ("Nairobi", "Africa/Nairobi"),
    "dubai": ("Dubai", "Asia/Dubai"),
    "riyadh": ("Riyadh", "Asia/Riyadh"),
    "tel aviv": ("Tel Aviv", "Asia/Jerusalem"),
    "jerusalem": ("Jerusalem", "Asia/Jerusalem"),
    "mumbai": ("Mumbai", "Asia/Kolkata"),
    "delhi": ("Delhi", "Asia/Kolkata"),
    "new delhi": ("New Delhi", "Asia/Kolkata"),
    "bangalore": ("Bangalore", "Asia/Kolkata"),
    "bengaluru": ("Bengaluru", "Asia/Kolkata"),
    "karachi": ("Karachi", "Asia/Karachi"),
    "bangkok": ("Bangkok", "Asia/Bangkok"),
    "jakarta": ("Jakarta", "Asia/Jakarta"),
    "singapore": ("Singapore", "Asia/Singapore"),
    "kuala lumpur": ("Kuala Lumpur", "Asia/Kuala_Lumpur"),
    "manila": ("Manila", "Asia/Manila"),
    "hong kong": ("Hong Kong", "Asia/Hong_Kong"),
    "taipei": ("Taipei", "Asia/Taipei"),
    "shanghai": ("Shanghai", "Asia/Shanghai"),
    "beijing": ("Beijing", "Asia/Shanghai"),
    "seoul": ("Seoul", "Asia/Seoul"),
    "tokyo": ("Tokyo", "Asia/Tokyo"),
    "osaka": ("Osaka", "Asia/Tokyo"),
    "sydney": ("Sydney", "Australia/Sydney"),
    "melbourne": ("Melbourne", "Australia/Melbourne"),
    "brisbane": ("Brisbane", "Australia/Brisbane"),
    "perth": ("Perth", "Australia/Perth"),
    "auckland": ("Auckland", "Pacific/Auckland"),
    "utc": ("UTC", "UTC"),
    "gmt": ("GMT", "UTC"),
}

_TIME_QUERY_RE = re.compile(
    r"^\s*(?:what\s+(?:time\s+is\s+it|is\s+the\s+time)|what'?s\s+the\s+time|tell\s+me\s+the\s+time|current\s+time|time)\s+in\s+(?P<city>[a-zA-Z\s.\-]+?)\s*$",
    re.IGNORECASE,
)

_UNIT_ALIASES: dict[str, str] = {
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "mi": "miles",
    "mile": "miles",
    "miles": "miles",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "lb": "lbs",
    "lbs": "lbs",
    "pound": "lbs",
    "pounds": "lbs",
    "c": "c",
    "celsius": "c",
    "centigrade": "c",
    "degrees c": "c",
    "degrees celsius": "c",
    "f": "f",
    "fahrenheit": "f",
    "degrees f": "f",
    "degrees fahrenheit": "f",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "in": "inches",
    "inch": "inches",
    "inches": "inches",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "ft": "feet",
    "foot": "feet",
    "feet": "feet",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "l": "liters",
    "liter": "liters",
    "liters": "liters",
    "litre": "liters",
    "litres": "liters",
    "gal": "gallons",
    "gallon": "gallons",
    "gallons": "gallons",
}

_UNIT_ALT = "|".join(re.escape(k) for k in sorted(_UNIT_ALIASES.keys(), key=len, reverse=True))
_UNIT_CONVERT_RE = re.compile(
    rf"^\s*(?:convert\s+|what(?:'s|\s+is)\s+)?(?P<value>-?\d+(?:\.\d+)?)\s*°?\s*(?P<src>{_UNIT_ALT})\s+(?:to|in|into)\s+°?(?P<dst>{_UNIT_ALT})\s*$",
    re.IGNORECASE,
)

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_PERCENT_OF_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+|calculate\s+|compute\s+)?(?P<pct>-?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?P<base>-?\d+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_SQRT_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+(?:the\s+)?|calculate\s+)?(?:square\s+root\s+of|sqrt\s*\(?)\s*(?P<val>\d+(?:\.\d+)?)\s*\)?\s*$",
    re.IGNORECASE,
)
_MATH_PREFIX_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+|calculate\s+|compute\s+|solve\s+)(.+)$",
    re.IGNORECASE,
)
_SAFE_EXPR_CHARS_RE = re.compile(r"^[0-9\s.+\-*/%()]+$")


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("Non-finite result")
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _convert_units(value: float, src_unit: str, dst_unit: str) -> str | None:
    src = _UNIT_ALIASES.get(src_unit.strip().lower())
    dst = _UNIT_ALIASES.get(dst_unit.strip().lower())
    if not src or not dst or src == dst:
        return None
    result: float | None = None
    pair = (src, dst)
    if pair == ("km", "miles"):
        result = value * 0.621371
    elif pair == ("miles", "km"):
        result = value * 1.609344
    elif pair == ("kg", "lbs"):
        result = value * 2.20462262
    elif pair == ("lbs", "kg"):
        result = value * 0.45359237
    elif pair == ("c", "f"):
        result = (value * 9.0 / 5.0) + 32.0
    elif pair == ("f", "c"):
        result = (value - 32.0) * 5.0 / 9.0
    elif pair == ("cm", "inches"):
        result = value / 2.54
    elif pair == ("inches", "cm"):
        result = value * 2.54
    elif pair == ("m", "feet"):
        result = value * 3.28084
    elif pair == ("feet", "m"):
        result = value / 3.28084
    elif pair == ("g", "oz"):
        result = value / 28.349523125
    elif pair == ("oz", "g"):
        result = value * 28.349523125
    elif pair == ("liters", "gallons"):
        result = value * 0.264172
    elif pair == ("gallons", "liters"):
        result = value * 3.78541
    if result is None:
        return None
    return f"{_format_number(value)} {src} is {_format_number(result)} {dst}."


def _normalize_math_words(expr: str) -> str:
    s = expr.lower()
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-")
    s = re.sub(r"\bmultiplied\s+by\b", "*", s)
    s = re.sub(r"\bdivided\s+by\b", "/", s)
    s = re.sub(r"\bto\s+the\s+power\s+of\b", "**", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\bminus\b", "-", s)
    s = re.sub(r"\btimes\b", "*", s)
    s = re.sub(r"\bmodulo\b|\bmod\b", "%", s)
    s = re.sub(r"\bover\b", "/", s)
    return s.strip()


def try_evaluate_local_query(
    transcript: str,
    now_utc: datetime | None = None,
) -> tuple[str, str] | None:
    """Evaluate local zero-token math, unit conversions, and city timezones in <5ms.

    Returns ``(kind, spoken_result)`` where ``kind`` is ``'math'``, ``'unit'``,
    or ``'timezone'``, or ``None`` if the transcript is not a local calculation.
    """
    if not isinstance(transcript, str):
        return None
    cleaned = _TRAILING_PUNCT_RE.sub("", " ".join(transcript.strip().split()))
    if not cleaned:
        return None

    # 1. Timezone lookup
    time_m = _TIME_QUERY_RE.match(cleaned)
    if time_m:
        city_raw = " ".join(time_m.group("city").lower().replace(".", "").split())
        entry = _CITY_TIMEZONES.get(city_raw)
        if entry is not None:
            city_label, tz_name = entry
            try:
                ref_utc = now_utc if now_utc is not None else datetime.now(timezone.utc)
                local_dt = ref_utc.astimezone(ZoneInfo(tz_name))
                hour_12 = local_dt.hour % 12 or 12
                ampm = "AM" if local_dt.hour < 12 else "PM"
                return ("timezone", f"It is {hour_12}:{local_dt.minute:02d} {ampm} in {city_label}.")
            except Exception:
                logger.debug("ZoneInfo lookup failed for %r (%s)", city_raw, tz_name, exc_info=True)
                return None

    # 2. Unit conversion
    unit_m = _UNIT_CONVERT_RE.match(cleaned)
    if unit_m:
        try:
            val = float(unit_m.group("value"))
            converted = _convert_units(val, unit_m.group("src"), unit_m.group("dst"))
            if converted is not None:
                return ("unit", converted)
        except ValueError:
            pass

    # 3. Percent of
    pct_m = _PERCENT_OF_RE.match(cleaned)
    if pct_m:
        try:
            pct = float(pct_m.group("pct"))
            base = float(pct_m.group("base"))
            return ("math", _format_number((pct / 100.0) * base))
        except ValueError:
            pass

    # 4. Square root
    sqrt_m = _SQRT_RE.match(cleaned)
    if sqrt_m:
        try:
            val = float(sqrt_m.group("val"))
            if val >= 0:
                return ("math", _format_number(math.sqrt(val)))
        except ValueError:
            pass

    # 5. Safe AST arithmetic
    prefix_m = _MATH_PREFIX_RE.match(cleaned)
    candidate_expr = prefix_m.group(1).strip() if prefix_m else cleaned
    norm_expr = _normalize_math_words(candidate_expr)
    if (
        norm_expr
        and any(op in norm_expr for op in ("+", "-", "*", "/", "%"))
        and any(ch.isdigit() for ch in norm_expr)
        and _SAFE_EXPR_CHARS_RE.match(norm_expr)
    ):
        # Require at least two numbers so single negative numbers or dates don't falsely trigger.
        if len(re.findall(r"\d+(?:\.\d+)?", norm_expr)) >= 2:
            try:
                tree = ast.parse(norm_expr, mode="eval")
                result = _safe_eval_ast(tree)
                return ("math", _format_number(result))
            except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
                return None

    return None


def _compact_one_line(text: str, max_chars: int = 220) -> str:
    collapsed = " ".join((text or "").strip().split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


class ConversationContext:
    """Thread-safe rolling short-term memory of recent assistant turns with TTL expiry."""

    def __init__(
        self,
        max_turns: int = 5,
        ttl_seconds: float = 90.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_turns = max(1, int(max_turns))
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._turns: deque[ConversationTurn] = deque(maxlen=self._max_turns)
        self._last_activity_ts: float | None = None
        self._last_screen_summary: str = ""
        self._last_screen_window: str = ""
        self._lock = threading.Lock()

    def _prune_if_expired_locked(self) -> None:
        if self._last_activity_ts is None or self._ttl_seconds <= 0.0:
            return
        now = float(self._clock())
        if (now - self._last_activity_ts) > self._ttl_seconds:
            self._turns.clear()
            self._last_screen_summary = ""
            self._last_screen_window = ""
            self._last_activity_ts = None

    def add_turn(
        self,
        user_text: str,
        assistant_text: str,
        intent: str = "",
        timestamp: str | None = None,
        window_title: str = "",
    ) -> None:
        """Record one completed assistant interaction turn."""
        u = " ".join((user_text or "").strip().split())
        a = " ".join((assistant_text or "").strip().split())
        if not u and not a:
            return
        ts = timestamp or datetime.now().strftime("%H:%M:%S")
        now_mono = float(self._clock())
        with self._lock:
            self._prune_if_expired_locked()
            self._turns.append(
                ConversationTurn(
                    user_text=u,
                    assistant_text=a,
                    intent=(intent or "").strip(),
                    timestamp=ts,
                    window_title=" ".join((window_title or "").strip().split()),
                    monotonic_ts=now_mono,
                )
            )
            self._last_activity_ts = now_mono

    def set_last_screen_summary(self, summary: str, window_title: str = "") -> None:
        """Store a compact 1-line summary of the most recent screen inspection."""
        compact = _compact_one_line(summary, max_chars=220)
        if not compact:
            return
        now_mono = float(self._clock())
        with self._lock:
            self._prune_if_expired_locked()
            self._last_screen_summary = compact
            self._last_screen_window = " ".join((window_title or "").strip().split())
            self._last_activity_ts = now_mono

    def get_last_screen_summary(self) -> str:
        """Return the last non-expired compact screen summary, or ''."""
        with self._lock:
            self._prune_if_expired_locked()
            return self._last_screen_summary

    def get_turns(self) -> list[ConversationTurn]:
        """Return a snapshot list of non-expired stored turns, oldest first."""
        with self._lock:
            self._prune_if_expired_locked()
            return list(self._turns)

    def clear(self) -> None:
        """Clear all stored conversation turns and screen summary."""
        with self._lock:
            self._turns.clear()
            self._last_screen_summary = ""
            self._last_screen_window = ""
            self._last_activity_ts = None

    def format_for_prompt(self) -> str:
        """Render recent turns and screen summary as compact context for LLM follow-up resolution."""
        with self._lock:
            self._prune_if_expired_locked()
            turns = list(self._turns)
            screen_summary = self._last_screen_summary
            screen_window = self._last_screen_window

        if not turns and not screen_summary:
            return ""
        lines: list[str] = []
        if screen_summary:
            win_label = f" ({screen_window})" if screen_window else ""
            lines.append(f"Last screen inspection{win_label}: {screen_summary}")
        for idx, turn in enumerate(turns, start=1):
            label = f" [{turn.intent}]" if turn.intent else ""
            win_tag = f" ({turn.window_title})" if turn.window_title else ""
            if turn.user_text and turn.assistant_text:
                lines.append(
                    f"{idx}.{label}{win_tag} User: {turn.user_text} | Assistant: {turn.assistant_text}"
                )
            elif turn.user_text:
                lines.append(f"{idx}.{label}{win_tag} User: {turn.user_text}")
            elif turn.assistant_text:
                lines.append(f"{idx}.{label}{win_tag} Assistant: {turn.assistant_text}")
        return "\n".join(lines)

    def resolve_pronoun_reference(self, text: str) -> str | None:
        """Resolve a bare pronoun ('it', 'that', 'this') to the most recent turn or screen summary."""
        norm = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
        if norm not in _PRONOUN_ONLY_REFS:
            return None
        with self._lock:
            self._prune_if_expired_locked()
            if not self._turns:
                return self._last_screen_summary or None
            latest = self._turns[-1]
            return latest.assistant_text or latest.user_text or self._last_screen_summary or None
