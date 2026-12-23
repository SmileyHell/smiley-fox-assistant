"""Optional Google Calendar & Tasks OAuth 2.0 integration for Smiley Fox Assistant."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import socket
import sys
import threading
from typing import Any

from smartflow.paths import get_app_dir, get_resource_path

logger = logging.getLogger(__name__)

GOOGLE_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/tasks",
)

try:
    from google.auth.transport.requests import Request as GoogleAuthRequest
    from google.oauth2.credentials import Credentials as GoogleCredentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build as google_api_build

    _GOOGLE_LIBS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional runtime dependency fallback
    GoogleAuthRequest = None  # type: ignore[assignment]
    GoogleCredentials = None  # type: ignore[assignment]
    InstalledAppFlow = None  # type: ignore[assignment]
    google_api_build = None  # type: ignore[assignment]
    _GOOGLE_LIBS_AVAILABLE = False

_CODE_FENCE_START_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_CODE_FENCE_END_RE = re.compile(r"\s*```$")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")

_CALENDAR_ADD_SCREEN_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:add|put|save|schedule)\s+(?:this|that|it)?\s*(?:to|on|onto|in|into)\s+(?:my\s+)?calendar"
    r"(?:\s+please)?\s*$",
    re.IGNORECASE,
)
_TASK_ADD_SCREEN_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:add|put|save)\s+(?:this|that|it)\s+(?:to|on|onto|in|into)\s+"
    r"(?:my\s+)?(?:to[\s\-]?do\s+list|to[\s\-]?do|tasks?(?:\s+list)?)"
    r"(?:\s+please)?\s*$",
    re.IGNORECASE,
)
_TASK_ADD_VOICE_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:add|put|save)\s+(?P<task>.+?)\s+(?:to|on|onto|in|into)\s+"
    r"(?:my\s+)?(?:to[\s\-]?do\s+list|to[\s\-]?do|tasks?(?:\s+list)?)"
    r"(?:\s+please)?\s*$",
    re.IGNORECASE,
)
_CALENDAR_TODAY_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:"
    r"what(?:'s|\s+is)\s+on\s+my\s+calendar(?:\s+today)?|"
    r"what\s+do\s+i\s+have\s+(?:on\s+my\s+calendar|scheduled)\s+today|"
    r"(?:check|read|show|tell\s+me)\s+my\s+(?:calendar|schedule)\s+today|"
    r"my\s+schedule\s+today"
    r")\s*$",
    re.IGNORECASE,
)
_CALENDAR_NEXT_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:"
    r"what(?:'s|\s+is)\s+my\s+next\s+(?:meeting|event|appointment)|"
    r"when\s+is\s+my\s+next\s+(?:meeting|event|appointment)|"
    r"what(?:'s|\s+is)\s+next\s+on\s+my\s+calendar"
    r")\s*$",
    re.IGNORECASE,
)


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_START_RE.sub("", cleaned)
        cleaned = _CODE_FENCE_END_RE.sub("", cleaned).strip()
    return cleaned


def _local_tz() -> Any:
    return datetime.now().astimezone().tzinfo or timezone.utc


def _parse_iso_datetime(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_local_tz())
    return dt


def _format_spoken_time(dt: datetime) -> str:
    local_dt = dt.astimezone(_local_tz())
    hour_12 = local_dt.hour % 12 or 12
    ampm = "AM" if local_dt.hour < 12 else "PM"
    if local_dt.minute == 0:
        return f"{hour_12} {ampm}"
    return f"{hour_12}:{local_dt.minute:02d} {ampm}"


@dataclass(slots=True)
class CalendarEventPayload:
    """Structured event extracted from screen content for Google Calendar."""

    title: str
    start_iso: str
    end_iso: str
    location: str = ""
    description: str = ""

    def to_google_event_body(self, timezone_name: str | None = None) -> dict[str, Any]:
        """Convert to a Google Calendar API ``events.insert`` request body."""
        start_clean = self.start_iso.strip()
        end_clean = self.end_iso.strip()
        if _DATE_ONLY_RE.match(start_clean):
            start_obj: dict[str, Any] = {"date": start_clean}
            if _DATE_ONLY_RE.match(end_clean) and end_clean > start_clean:
                end_obj: dict[str, Any] = {"date": end_clean}
            else:
                next_day = date.fromisoformat(start_clean) + timedelta(days=1)
                end_obj = {"date": next_day.isoformat()}
        else:
            start_dt = _parse_iso_datetime(start_clean)
            try:
                end_dt = _parse_iso_datetime(end_clean)
            except ValueError:
                end_dt = start_dt + timedelta(hours=1)
            if end_dt <= start_dt:
                end_dt = start_dt + timedelta(hours=1)
            start_obj = {"dateTime": start_dt.isoformat()}
            end_obj = {"dateTime": end_dt.isoformat()}
            if timezone_name:
                start_obj["timeZone"] = timezone_name
                end_obj["timeZone"] = timezone_name

        body: dict[str, Any] = {
            "summary": self.title.strip(),
            "start": start_obj,
            "end": end_obj,
        }
        if self.location.strip():
            body["location"] = self.location.strip()
        if self.description.strip():
            body["description"] = self.description.strip()
        return body


@dataclass(slots=True)
class GoogleTaskPayload:
    """Structured task extracted from voice or screen content for Google Tasks."""

    title: str
    due_iso: str | None = None
    notes: str = ""

    def to_google_task_body(self) -> dict[str, Any]:
        """Convert to a Google Tasks API ``tasks.insert`` request body."""
        body: dict[str, Any] = {"title": self.title.strip()}
        if self.notes.strip():
            body["notes"] = self.notes.strip()
        if self.due_iso and self.due_iso.strip():
            raw_due = self.due_iso.strip()
            try:
                if _DATE_ONLY_RE.match(raw_due):
                    due_dt = datetime.fromisoformat(f"{raw_due}T00:00:00+00:00")
                else:
                    due_dt = _parse_iso_datetime(raw_due).astimezone(timezone.utc)
                body["due"] = due_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
            except ValueError:
                logger.warning("Ignoring unparseable task due_iso=%r", raw_due)
        return body


def parse_calendar_event_json(
    raw_json: str,
    default_now: datetime | None = None,
) -> CalendarEventPayload:
    """Parse Gemini JSON output into a validated ``CalendarEventPayload``."""
    if not isinstance(raw_json, str):
        raise ValueError("Calendar event response must be a string.")
    cleaned = _strip_code_fences(raw_json)
    if not cleaned:
        raise ValueError("Empty calendar event response.")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in calendar event response: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Calendar event JSON must be an object.")

    title = str(data.get("title") or "").strip()
    if not title:
        raise ValueError("Calendar event JSON requires a non-empty 'title'.")

    raw_start = str(data.get("start_iso") or "").strip()
    if not raw_start:
        raise ValueError("Calendar event JSON requires a non-empty 'start_iso'.")

    raw_end = str(data.get("end_iso") or "").strip()
    if _DATE_ONLY_RE.match(raw_start):
        start_date = date.fromisoformat(raw_start)
        start_iso = start_date.isoformat()
        if raw_end and _DATE_ONLY_RE.match(raw_end):
            end_date = date.fromisoformat(raw_end)
            end_iso = end_date.isoformat() if end_date > start_date else (start_date + timedelta(days=1)).isoformat()
        else:
            end_iso = (start_date + timedelta(days=1)).isoformat()
    else:
        start_dt = _parse_iso_datetime(raw_start)
        if default_now is not None and start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=default_now.tzinfo or _local_tz())
        start_iso = start_dt.isoformat()
        if raw_end:
            try:
                end_dt = _parse_iso_datetime(raw_end)
            except ValueError:
                end_dt = start_dt + timedelta(hours=1)
        else:
            end_dt = start_dt + timedelta(hours=1)
        if end_dt <= start_dt:
            end_dt = start_dt + timedelta(hours=1)
        end_iso = end_dt.isoformat()

    location = str(data.get("location") or "").strip()
    description = str(data.get("description") or "").strip()
    return CalendarEventPayload(
        title=title,
        start_iso=start_iso,
        end_iso=end_iso,
        location=location,
        description=description,
    )


def parse_task_json(raw_json: str) -> GoogleTaskPayload:
    """Parse Gemini JSON output into a validated ``GoogleTaskPayload``."""
    if not isinstance(raw_json, str):
        raise ValueError("Task response must be a string.")
    cleaned = _strip_code_fences(raw_json)
    if not cleaned:
        raise ValueError("Empty task response.")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in task response: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Task JSON must be an object.")

    title = str(data.get("title") or "").strip()
    if not title:
        raise ValueError("Task JSON requires a non-empty 'title'.")

    raw_due = data.get("due_iso")
    due_iso: str | None = None
    if raw_due is not None:
        due_str = str(raw_due).strip()
        if due_str:
            if _DATE_ONLY_RE.match(due_str):
                date.fromisoformat(due_str)
                due_iso = due_str
            else:
                due_dt = _parse_iso_datetime(due_str).astimezone(timezone.utc)
                due_iso = due_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    notes = str(data.get("notes") or "").strip()
    return GoogleTaskPayload(title=title, due_iso=due_iso, notes=notes)


def classify_google_workspace_intent(transcript: str) -> tuple[str, str] | None:
    """Classify Google Calendar / Tasks voice requests into ``(kind, payload_text)``."""
    if not isinstance(transcript, str):
        return None
    cleaned = _TRAILING_PUNCT_RE.sub("", " ".join(transcript.strip().split()))
    if not cleaned:
        return None

    if _CALENDAR_TODAY_RE.match(cleaned):
        return ("calendar_today", cleaned)
    if _CALENDAR_NEXT_RE.match(cleaned):
        return ("calendar_next", cleaned)
    if _CALENDAR_ADD_SCREEN_RE.match(cleaned):
        return ("calendar_add_screen", cleaned)
    if _TASK_ADD_SCREEN_RE.match(cleaned):
        return ("task_add_screen", cleaned)
    voice_task_match = _TASK_ADD_VOICE_RE.match(cleaned)
    if voice_task_match:
        task_text = voice_task_match.group("task").strip()
        if task_text:
            if task_text.lower() in ("this", "that", "it"):
                return ("task_add_screen", cleaned)
            return ("task_add_voice", task_text)
    return None


def _event_sort_key(event: dict[str, Any]) -> tuple[int, str]:
    start = event.get("start") or {}
    if isinstance(start, dict):
        dt_str = start.get("dateTime")
        if dt_str:
            try:
                return (1, _parse_iso_datetime(str(dt_str)).astimezone(timezone.utc).isoformat())
            except ValueError:
                pass
        d_str = start.get("date")
        if d_str:
            return (0, str(d_str))
    return (2, "")


def _describe_event(event: dict[str, Any]) -> str:
    title = str(event.get("summary") or "Untitled event").strip()
    start = event.get("start") or {}
    location = str(event.get("location") or "").strip()
    if isinstance(start, dict) and start.get("dateTime"):
        try:
            time_str = _format_spoken_time(_parse_iso_datetime(str(start["dateTime"])))
            base = f"{title} at {time_str}"
        except ValueError:
            base = title
    elif isinstance(start, dict) and start.get("date"):
        base = f"{title} all day"
    else:
        base = title
    if location:
        return f"{base} in {location}"
    return base


def format_events_summary(
    events: list[dict[str, Any]],
    *,
    mode: str = "today",
    now: datetime | None = None,
) -> str:
    """Summarize Google Calendar events into 1-2 crisp sentences suitable for TTS."""
    if not events:
        if mode == "next":
            return "You have no more meetings scheduled for today."
        return "Your calendar is clear today."

    ordered = sorted(events, key=_event_sort_key)
    ref_now = (now or datetime.now().astimezone()).astimezone(timezone.utc)

    if mode == "next":
        upcoming: list[dict[str, Any]] = []
        for event in ordered:
            start = event.get("start") or {}
            if isinstance(start, dict) and start.get("dateTime"):
                try:
                    start_dt = _parse_iso_datetime(str(start["dateTime"])).astimezone(timezone.utc)
                    if start_dt >= ref_now:
                        upcoming.append(event)
                except ValueError:
                    continue
        if not upcoming:
            return "You have no more upcoming meetings today."
        return f"Your next meeting is {_describe_event(upcoming[0])}."

    count = len(ordered)
    if count == 1:
        return f"You have 1 event today: {_describe_event(ordered[0])}."
    shown = ", ".join(_describe_event(ev) for ev in ordered[:3])
    if count <= 3:
        return f"You have {count} events today: {shown}."
    return f"You have {count} events today, starting with {shown}."


_EXPIRED_SESSION_MESSAGE = "Google session expired — reconnect in Settings"
OAUTH_TIMEOUT_SECONDS = 120
OAUTH_SUCCESS_MESSAGE = (
    "Smiley Fox Assistant is now connected to Google Calendar & Tasks. "
    "You may close this tab."
)


def _is_oauth_timeout_error(exc: Exception) -> bool:
    """Return True if an exception indicates a local OAuth callback timeout."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    cls_name = type(exc).__name__.lower()
    if "timeout" in cls_name:
        return True
    return "timed out" in str(exc).lower()


def _is_refresh_error(exc: Exception) -> bool:
    """Return True if an exception indicates an expired/revoked Google OAuth refresh token."""
    cls_name = type(exc).__name__.lower()
    if "refresherror" in cls_name:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("invalid_grant", "token has been expired", "revoked"))


class GoogleWorkspaceClient:
    """Optional OAuth 2.0 desktop-app client for Google Calendar and Google Tasks."""

    def __init__(
        self,
        app_dir: Path | None = None,
        *,
        calendar_service: Any | None = None,
        tasks_service: Any | None = None,
    ) -> None:
        self.app_dir = Path(app_dir) if app_dir is not None else get_app_dir()
        self._allow_bundled_credentials = (app_dir is None) or bool(getattr(sys, "frozen", False))
        self.credentials_path = self._resolve_credentials_path()
        self.token_path = self.app_dir / "token.json"
        self._creds: Any | None = None
        self._auth_notice: str = ""
        self._oauth_lock = threading.Lock()
        self._oauth_generation: int = 0
        self._calendar_service: Any | None = calendar_service
        self._tasks_service: Any | None = tasks_service

        if calendar_service is None and tasks_service is None:
            self._try_load_saved_token()

    def _resolve_credentials_path(self) -> Path:
        """Prefer user override in app_dir, falling back to bundled resource credentials.json."""
        app_candidate = self.app_dir / "credentials.json"
        if app_candidate.is_file():
            return app_candidate
        if getattr(self, "_allow_bundled_credentials", False):
            resource_candidate = get_resource_path("credentials.json")
            if resource_candidate.is_file():
                return resource_candidate
        return app_candidate

    def _clear_session(self, notice: str = "") -> None:
        self._creds = None
        self._calendar_service = None
        self._tasks_service = None
        self._auth_notice = notice

    def _try_load_saved_token(self) -> None:
        if not _GOOGLE_LIBS_AVAILABLE or GoogleCredentials is None:
            return
        if not self.token_path.is_file():
            return
        try:
            creds = GoogleCredentials.from_authorized_user_file(
                str(self.token_path), list(GOOGLE_SCOPES)
            )
            self._creds = creds
            ok, _msg = self._ensure_valid_credentials(allow_load=False)
            if not ok:
                return
        except Exception as exc:
            if _is_refresh_error(exc):
                logger.warning("Saved Google OAuth token expired/revoked: %s", exc)
                self._clear_session(_EXPIRED_SESSION_MESSAGE)
            else:
                logger.warning("Failed loading saved Google token %s: %s", self.token_path, exc)

    def _ensure_valid_credentials(self, *, allow_load: bool = True) -> tuple[bool, str]:
        """Ensure saved OAuth credentials are valid, refreshing expired tokens cleanly."""
        if self._creds is None:
            if self._calendar_service is not None or self._tasks_service is not None:
                return (True, "Connected")
            if allow_load and _GOOGLE_LIBS_AVAILABLE and GoogleCredentials is not None and self.token_path.is_file():
                try:
                    self._creds = GoogleCredentials.from_authorized_user_file(
                        str(self.token_path), list(GOOGLE_SCOPES)
                    )
                except Exception as exc:
                    logger.warning("Failed loading saved Google token %s: %s", self.token_path, exc)
                    return (False, self._auth_notice or "Not connected")
            else:
                return (False, self._auth_notice or "Not connected")

        creds = self._creds
        try:
            if getattr(creds, "expired", False):
                refresh_token = getattr(creds, "refresh_token", None)
                if refresh_token and GoogleAuthRequest is not None:
                    creds.refresh(GoogleAuthRequest())
                    self._persist_token(creds)
                    logger.info("Refreshed expired Google OAuth token cleanly.")
                else:
                    logger.warning("Google OAuth token expired without refresh token.")
                    self._clear_session(_EXPIRED_SESSION_MESSAGE)
                    return (False, _EXPIRED_SESSION_MESSAGE)

            if getattr(creds, "valid", False):
                self._auth_notice = ""
                if self._calendar_service is None or self._tasks_service is None:
                    self._build_services(creds)
                return (True, "Connected")

            self._clear_session(_EXPIRED_SESSION_MESSAGE)
            return (False, _EXPIRED_SESSION_MESSAGE)
        except Exception as exc:
            if _is_refresh_error(exc):
                logger.warning("Google OAuth token refresh expired/revoked: %s", exc)
                self._clear_session(_EXPIRED_SESSION_MESSAGE)
                return (False, _EXPIRED_SESSION_MESSAGE)
            logger.warning("Google OAuth token refresh failed: %s", exc)
            return (False, f"Google token refresh failed: {exc}")

    def _persist_token(self, creds: Any) -> None:
        try:
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.token_path.with_suffix(".json.tmp")
            tmp_path.write_text(creds.to_json(), encoding="utf-8")
            tmp_path.replace(self.token_path)
        except OSError as exc:
            logger.warning("Failed saving Google token %s: %s", self.token_path, exc)

    def _build_services(self, creds: Any) -> None:
        if google_api_build is None:
            raise RuntimeError("google-api-python-client is not installed.")
        self._calendar_service = google_api_build(
            "calendar", "v3", credentials=creds, cache_discovery=False
        )
        self._tasks_service = google_api_build(
            "tasks", "v1", credentials=creds, cache_discovery=False
        )

    def has_credentials_file(self) -> bool:
        """Return True if ``credentials.json`` exists in ``app_dir`` or bundled resources."""
        if self.credentials_path.is_file():
            return True
        self.credentials_path = self._resolve_credentials_path()
        return self.credentials_path.is_file()

    def is_connected(self) -> bool:
        """Return True when Calendar and Tasks API services are ready."""
        return self._calendar_service is not None and self._tasks_service is not None

    def get_status_message(self) -> tuple[bool, str]:
        """Return ``(connected, human_readable_status)`` for GUI display."""
        if self.is_connected():
            return (True, "Connected")
        if self._auth_notice:
            return (False, self._auth_notice)
        if not _GOOGLE_LIBS_AVAILABLE:
            return (False, "Google libraries missing")
        if not self.has_credentials_file():
            return (False, "Place credentials.json in app folder")
        return (False, "Not connected")

    def disconnect(self) -> None:
        """Clear in-memory Google session state and auth notice."""
        self.cancel_pending_connect()
        self._clear_session("")

    def cancel_pending_connect(self) -> int:
        """Advance generation so any stale in-flight OAuth thread is cleanly superseded."""
        lock = getattr(self, "_oauth_lock", None)
        if lock is not None:
            with lock:
                self._oauth_generation = int(getattr(self, "_oauth_generation", 0)) + 1
                return self._oauth_generation
        self._oauth_generation = int(getattr(self, "_oauth_generation", 0)) + 1
        return self._oauth_generation

    def connect(
        self,
        interactive: bool = True,
        timeout_seconds: int = OAUTH_TIMEOUT_SECONDS,
    ) -> tuple[bool, str]:
        """Authenticate with Google OAuth 2.0 (desktop flow) and persist ``token.json``."""
        if self.is_connected() and not interactive:
            ok, msg = self._ensure_valid_credentials(allow_load=False)
            if ok:
                return (True, "Connected")
            return (False, msg)
        if not _GOOGLE_LIBS_AVAILABLE or GoogleCredentials is None or InstalledAppFlow is None:
            return (
                False,
                "Google API packages missing. Install google-api-python-client and google-auth-oauthlib.",
            )

        safe_timeout = max(5, int(timeout_seconds))
        lock = getattr(self, "_oauth_lock", None)
        if lock is not None:
            with lock:
                my_gen = int(getattr(self, "_oauth_generation", 0))
        else:
            my_gen = int(getattr(self, "_oauth_generation", 0))

        creds: Any | None = None
        if self.token_path.is_file():
            try:
                creds = GoogleCredentials.from_authorized_user_file(
                    str(self.token_path), list(GOOGLE_SCOPES)
                )
            except Exception as exc:
                logger.warning("Could not parse existing token.json (%s); re-authenticating.", exc)
                creds = None

        try:
            if creds and creds.expired and creds.refresh_token and GoogleAuthRequest is not None:
                try:
                    creds.refresh(GoogleAuthRequest())
                    self._persist_token(creds)
                except Exception as exc:
                    if _is_refresh_error(exc):
                        logger.warning("Saved Google token expired/revoked during connect: %s", exc)
                        self._clear_session(_EXPIRED_SESSION_MESSAGE)
                        creds = None
                        if not interactive:
                            return (False, _EXPIRED_SESSION_MESSAGE)
                    else:
                        raise

            if not creds or not creds.valid:
                if not self.has_credentials_file():
                    return (
                        False,
                        f"Missing credentials.json in {self.app_dir}. Download OAuth desktop credentials from Google Cloud Console.",
                    )
                if not interactive:
                    return (False, self._auth_notice or "Not connected")
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self.credentials_path), list(GOOGLE_SCOPES)
                )
                try:
                    creds = flow.run_local_server(
                        port=0,
                        open_browser=True,
                        timeout_seconds=safe_timeout,
                        success_message=OAUTH_SUCCESS_MESSAGE,
                    )
                except TypeError:
                    # Fallback for legacy test fakes expecting only port=0
                    creds = flow.run_local_server(port=0)

                if my_gen != int(getattr(self, "_oauth_generation", my_gen)):
                    logger.info("Ignoring stale Google OAuth completion (superseded by a newer attempt).")
                    return (False, "Google sign-in cancelled by a newer attempt.")
                self._persist_token(creds)

            if my_gen != int(getattr(self, "_oauth_generation", my_gen)):
                return (False, "Google sign-in cancelled by a newer attempt.")

            self._creds = creds
            self._auth_notice = ""
            self._build_services(creds)
            logger.info("Google Calendar & Tasks connected successfully.")
            return (True, "Connected")
        except Exception as exc:
            if _is_oauth_timeout_error(exc):
                msg = f"Google sign-in timed out after {safe_timeout}s. Please try again."
                logger.warning("Google OAuth timed out after %ds: %s", safe_timeout, exc)
                self._auth_notice = msg
                return (False, msg)
            logger.exception("Google OAuth connection failed")
            msg = f"Google sign-in failed: {exc}"
            self._auth_notice = msg
            return (False, msg)

    def create_calendar_event(
        self,
        payload: CalendarEventPayload,
        calendar_id: str = "primary",
    ) -> dict[str, Any]:
        """Insert a Calendar event and return the created Google API event dict."""
        if self._creds is not None or (self._calendar_service is None and self.token_path.is_file()):
            ok, msg = self._ensure_valid_credentials()
            if not ok:
                raise RuntimeError(msg)
        if self._calendar_service is None:
            raise RuntimeError("Google Calendar is not connected.")
        body = payload.to_google_event_body()
        return self._calendar_service.events().insert(calendarId=calendar_id, body=body).execute()

    def create_task(
        self,
        payload: GoogleTaskPayload,
        tasklist_id: str = "@default",
    ) -> dict[str, Any]:
        """Insert a Google Task and return the created task dict."""
        if self._creds is not None or (self._tasks_service is None and self.token_path.is_file()):
            ok, msg = self._ensure_valid_credentials()
            if not ok:
                raise RuntimeError(msg)
        if self._tasks_service is None:
            raise RuntimeError("Google Tasks is not connected.")
        body = payload.to_google_task_body()
        return self._tasks_service.tasks().insert(tasklist=tasklist_id, body=body).execute()

    def get_today_events(
        self,
        now: datetime | None = None,
        calendar_id: str = "primary",
    ) -> list[dict[str, Any]]:
        """Fetch today's events (local day bounds) ordered by start time."""
        if self._creds is not None or (self._calendar_service is None and self.token_path.is_file()):
            ok, msg = self._ensure_valid_credentials()
            if not ok:
                raise RuntimeError(msg)
        if self._calendar_service is None:
            raise RuntimeError("Google Calendar is not connected.")
        ref = now.astimezone(_local_tz()) if now is not None else datetime.now().astimezone()
        start_of_day = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)
        result = (
            self._calendar_service.events()
            .list(
                calendarId=calendar_id,
                timeMin=start_of_day.isoformat(),
                timeMax=end_of_day.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        items = result.get("items", []) if isinstance(result, dict) else []
        return list(items)
