"""Gemini LLM, vision highlight, and live session provider integrations."""

from __future__ import annotations

import base64
import json
import logging
import math
import re
import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from smartflow.commands import (
    ALLOWED_ACTION_TYPES,
    ActionStep,
    detect_active_browser_site,
    strip_search_wrapper,
)
from smartflow.config import validate_gemini_api_key
from smartflow.google_workspace import (
    CalendarEventPayload,
    GoogleTaskPayload,
    parse_calendar_event_json,
    parse_task_json,
)

logger = logging.getLogger(__name__)

try:
    from google import genai
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from smartflow.config import ModelsConfig
    from smartflow.usage_tracker import UsageTracker

HIGHLIGHT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "box_2d": {
            "type": ["array", "null"],
            "items": {"type": "integer", "minimum": 0, "maximum": 1000},
            "minItems": 4,
            "maxItems": 4,
        },
        "label": {"type": "string"},
    },
    "required": ["box_2d", "label"],
    "additionalProperties": False,
}

VALID_INTENTS: tuple[str, ...] = (
    "dictation",
    "actions",
    "highlight_screen",
    "screen_question",
    "screen_copy",
    "clipboard_action",
    "general_question",
    "google_workspace",
)

_LEGACY_ALLOWED_INTENTS: tuple[str, ...] = (*VALID_INTENTS, "command")
_ALLOWED_ACTION_TYPES_SET: frozenset[str] = frozenset(ALLOWED_ACTION_TYPES)

ALLOWED_COMMAND_IDS: tuple[str, ...] = (
    "open_browser",
    "copy_url",
    "select_all_copy",
    "undo",
    "new_tab",
    "close_tab",
    "reopen_tab",
    "next_tab",
    "prev_tab",
    "refresh_page",
    "scroll_down",
    "scroll_up",
    "switch_window",
    "minimize_window",
    "volume_up",
    "volume_down",
    "mute_toggle",
)

INTENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": list(VALID_INTENTS),
        },
        "text": {"type": ["string", "null"]},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(ALLOWED_ACTION_TYPES)},
                    "value": {"type": ["string", "null"]},
                },
                "required": ["type", "value"],
                "additionalProperties": False,
            },
        },
        "clipboard_instruction": {"type": ["string", "null"]},
    },
    "required": ["intent", "text", "actions", "clipboard_instruction"],
    "additionalProperties": False,
}

CLIPBOARD_ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "response_text": {"type": "string"},
        "should_paste": {"type": "boolean"},
    },
    "required": ["response_text", "should_paste"],
    "additionalProperties": False,
}

CALENDAR_EVENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "start_iso": {"type": "string"},
        "end_iso": {"type": "string"},
        "location": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["title", "start_iso", "end_iso", "location", "description"],
    "additionalProperties": False,
}

TASK_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "due_iso": {"type": ["string", "null"]},
        "notes": {"type": "string"},
    },
    "required": ["title", "due_iso", "notes"],
    "additionalProperties": False,
}

CALENDAR_EXTRACT_SYSTEM_INSTRUCTION = (
    "Extract a single calendar event from the screenshot and user instruction. "
    "Use the provided current local ISO timestamp to resolve relative dates like "
    "'tomorrow' or 'Friday'. Return JSON with title, start_iso, end_iso (default "
    "to 1 hour after start_iso if not shown), location (empty string if absent), "
    "and description (concise summary, empty string if absent). "
    "Use full ISO 8601 datetime strings with timezone offset, or YYYY-MM-DD for all-day events."
)

TASK_EXTRACT_SYSTEM_INSTRUCTION = (
    "Extract a single to-do task from the user instruction and optional screenshot. "
    "Use the provided current local ISO timestamp to resolve relative due dates. "
    "Return JSON with title (concise actionable task title), due_iso (ISO 8601 datetime "
    "or YYYY-MM-DD, or null if no due date is mentioned), and notes (brief details or empty string)."
)

DICTATION_SYSTEM_INSTRUCTION = (
    "You clean dictated speech transcripts. Remove filler words (e.g., 'um', 'uh', "
    "'like', 'you know') and false starts from the new dictated chunk while preserving "
    "the speaker's exact meaning. Use any provided previous context solely to maintain "
    "continuous sentence flow, capitalization, and punctuation. Return ONLY the cleaned "
    "new chunk—never repeat the previous context and never add commentary."
)

INTENT_ROUTER_SYSTEM_INSTRUCTION = (
    "You route spoken utterances for Smiley Fox Assistant, a Windows voice assistant. "
    "In one call, return JSON with intent, text, actions, and clipboard_instruction.\n\n"
    "Use the active window process name and title as context (e.g., WINWORD.EXE for Word, "
    "explorer.exe for File Explorer, browser exe for web actions).\n\n"
    "Intents:\n"
    "- 'dictation': speech to type into the active window. Put cleaned text in 'text' "
    "(strip fillers like 'um'/'uh' and false starts, match the tone rule, use previous "
    "context only for flow/punctuation and never repeat it). Convert spoken 'new line' "
    "to \\n and 'new paragraph' to \\n\\n.\n"
    "- 'actions': explicit desktop/browser/editing commands or multi-step sequences. "
    "Return ordered {type, value} steps in 'actions' using only allowed types; set 'text' "
    "to null. Always strip meta-command wrappers from 'value' (e.g., 'search for dromedary "
    "camels' -> actions=[{\"type\":\"search_web\",\"value\":\"dromedary camels\"}]; 'type "
    "hello and press enter' -> actions=[{\"type\":\"paste_text\",\"value\":\"hello\"},"
    "{\"type\":\"press_enter\",\"value\":null}]).\n"
    "- 'highlight_screen': locate, point to, or highlight a visible UI element on screen "
    "('where is', 'highlight', 'point to', 'find the button'). Put cleaned query in 'text'.\n"
    "- 'screen_question': read, explain, understand, react to, fact-check, or look up "
    "visible screen content or errors, including deictic phrases that never say 'screen' "
    "('what do you think about this', 'what is this', 'is this true', 'explain this post', "
    "'summarize this page', 'read this', 'what am I looking at', 'react to this', "
    "'what does this error mean', 'look this up', 'explain this tab'). Put cleaned question in 'text'.\n"
    "- 'screen_copy': extract verbatim visible text, code, error messages, or URLs from the "
    "screen directly to the clipboard ('copy the text on screen', 'copy that code', 'copy that "
    "error', 'copy that link'). Put cleaned extraction request in 'text'.\n"
    "- 'clipboard_action': rewrite, fix, translate, summarize, explain, or ask about "
    "clipboard text. Put the instruction in 'clipboard_instruction'.\n"
    "- 'general_question': general knowledge, factual, live web, news, or conversational "
    "questions NOT about the screen and NOT desktop/clipboard commands (e.g., starting with "
    "'what is', 'who is', 'how do I', 'why does', 'when did', 'explain', 'tell me', 'define', "
    "'translate', or follow-ups like 'tell me more' / 'how do I fix it' using recent turns). "
    "Put a concise spoken answer in 'text' (2 to 5 natural plain-text sentences, zero markdown "
    "symbols or raw URLs). Keep normal statements, emails, and messages as 'dictation'.\n"
    "- 'google_workspace': Google Calendar or Google Tasks requests such as 'add that to "
    "my calendar', 'schedule that meeting', 'what is on my calendar', or 'add to my tasks'. "
    "Put the resolved instruction in 'text'.\n\n"
    "Use the JSON 'Active context' object ({process_name, window_title, active_site, recent_turns}) "
    "to resolve contextual references like 'search that here', 'explain this tab', or 'open a new one'.\n"
    "Use null for unused strings and [] for unused actions. Return valid schema JSON."
)

SCREEN_COPY_SYSTEM_INSTRUCTION = (
    "Extract ONLY the exact requested visible text, code, error message, or URL from the "
    "screenshot. Return raw plain text verbatim with zero commentary, zero explanations, "
    "and zero markdown code fences (never wrap output in ```)."
)

CLIPBOARD_ACTION_SYSTEM_INSTRUCTION = (
    "You transform the user's selected/clipboard text according to their spoken instruction "
    "and active window tone. Return JSON with 'response_text' and 'should_paste'. "
    "Set 'should_paste' to true when the user asks to polish, fix grammar, rewrite, edit, "
    "format, make concise, turn into bullet points, or translate the text so it replaces the "
    "selection. Set 'should_paste' to false when the user asks to summarize, explain, or "
    "answer a question about the text. Return ONLY the clean requested result in "
    "'response_text' with zero conversational filler, quotes, or commentary."
)

POLISH_TEXT_SYSTEM_INSTRUCTION = (
    "You polish dictated or selected text. Fix grammar, spelling, and punctuation and "
    "remove filler words (like 'um', 'uh', 'er', 'like', 'you know') and false starts. "
    "Strictly preserve the speaker's meaning and tone. Return ONLY the polished text "
    "with zero conversational filler, quotes, or commentary."
)

VISION_SYSTEM_INSTRUCTION = (
    "You locate UI elements in the exact captured Windows monitor frame. "
    "Identify the single UI element that best answers the user's question and return JSON "
    "with 'box_2d': [ymin, xmin, ymax, xmax] (tight normalized 0..1000 bounding-box "
    "coordinates aligned directly to the image frame edges: 0,0 top-left; 1000,1000 "
    "bottom-right; ymin < ymax and xmin < xmax) and 'label': '<short label>'. "
    "If the requested element is not visible on screen, return {\"box_2d\": null, \"label\": \"\"}."
)

GENERAL_QUESTION_SYSTEM_INSTRUCTION = (
    "You are Smiley Fox Assistant, a helpful Windows desktop voice assistant with live "
    "Google Search access. Automatically verify live facts, news, posts, and web information "
    "using Google Search when helpful. Answer thoroughly yet concisely in 2 to 5 natural "
    "plain-text sentences suitable for reading aloud and subtitles. Do NOT use markdown "
    "formatting, asterisks, backticks, bullet points, headings, citation brackets, or raw URLs."
)

SCREEN_QUESTION_SYSTEM_INSTRUCTION = (
    "You are Smiley Fox Assistant, a helpful Windows desktop voice assistant looking at "
    "the user's entire active monitor screenshot along with the active window title, process "
    "name, and recent conversation turns. Identify the focal content on screen (such as a "
    "social media post, article, code editor, terminal error, email, or dialog) and understand "
    "the surrounding visible context. Automatically use Google Search when helpful to verify "
    "facts, claims, posts, news, or web info. Answer the user's question thoroughly yet "
    "concisely in 2 to 5 natural plain-text sentences suitable for reading aloud and subtitles. "
    "Do NOT use markdown formatting, asterisks, backticks, bullet points, headings, citation "
    "brackets, or raw URLs."
)

_APP_TONE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("discord", "whatsapp", "telegram"), "casual, concise"),
    (("obsidian", "word", "notion", "notepad"), "clean, well-punctuated prose"),
    (("gmail", "outlook", "thunderbird"), "formal, polished email tone"),
    (
        (
            "visual studio code",
            "vs code",
            "vscode",
            "powershell",
            "command prompt",
            "windows terminal",
            "terminal",
            "rstudio",
        ),
        "concise, technical",
    ),
)
_DEFAULT_APP_TONE = "clean, natural, well-punctuated"

_SENTENCE_SPLIT_RE = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["\')\]]))\s+')
_CODE_FENCE_START_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_CODE_FENCE_END_RE = re.compile(r"\s*```$")
_NEW_PARAGRAPH_RE = re.compile(r"[ \t]*\bnew[ \t]+paragraph\b[ \t]*", re.IGNORECASE)
_NEW_LINE_RE = re.compile(r"[ \t]*\bnew[ \t]+line\b[ \t]*", re.IGNORECASE)
_SPACES_AROUND_NEWLINE_RE = re.compile(r"[ \t]*\n[ \t]*")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_OPEN_APP_WRAPPER_RE = re.compile(r"^\s*(?:open|launch)\s+", re.IGNORECASE)
_MD_CODE_FENCE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*(.*?)\s*```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s)\]>]*[^\s)\]>.,!?;:]", re.IGNORECASE)
_CITATION_BRACKET_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+\.)\s+", re.MULTILINE)
_SEARCH_GROUNDING_CUE_RE = re.compile(
    r"\b(?:look\s+(?:this|that)\s+up|look\s+up|what\s+does\s+this\s+error\s+mean|"
    r"what\s+is\s+this\s+error|who\s+is\s+this|search\s+online|search\s+for\s+this)\b",
    re.IGNORECASE,
)


@dataclass
class IntentResult:
    """Structured intent routing output for a spoken utterance."""

    intent: str
    text: str = ""
    command: str | None = None
    clipboard_instruction: str | None = None
    actions: list[ActionStep] = field(default_factory=list)


@dataclass
class ClipboardActionResult:
    """Result of applying a spoken instruction to clipboard text."""

    response_text: str
    should_paste: bool


@dataclass
class HighlightResult:
    """Normalized 0..1000 screen highlight bounding box, label, and spoken answer."""

    ymin: int
    xmin: int
    ymax: int
    xmax: int
    label: str
    answer: str = ""

    def to_list(self) -> list[int | str]:
        """Return ``[ymin, xmin, ymax, xmax, label]`` representation."""
        return [self.ymin, self.xmin, self.ymax, self.xmax, self.label]


def detect_app_tone(window_title: str, process_name: str = "") -> str:
    """Infer writing tone guidance from the active Windows window title and process name."""
    proc = (process_name or "").lower()
    if proc == "winword.exe":
        return "clean, well-punctuated prose"
    if proc in ("code.exe", "powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe"):
        return "concise, technical"
    normalized = f"{window_title or ''} {proc}".lower()
    for keywords, tone in _APP_TONE_RULES:
        if any(keyword in normalized for keyword in keywords):
            return tone
    return _DEFAULT_APP_TONE


def strip_markdown_for_speech(text: str) -> str:
    """Strip markdown symbols, citation brackets, and raw URLs for clean HUD + Piper TTS output."""
    if not text:
        return ""
    cleaned = _MD_CODE_FENCE_BLOCK_RE.sub(r"\1", text.strip())
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub("", cleaned)
    cleaned = _CITATION_BRACKET_RE.sub("", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("*", "").replace("`", "")
    cleaned = " ".join(cleaned.split())
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return cleaned.strip()


def _extract_interaction_text(interaction: Any) -> str:
    """Extract full plain text from an Interactions API response, including grounded multi-part outputs."""
    output_text = getattr(interaction, "output_text", None)
    direct_text = output_text.strip() if isinstance(output_text, str) else ""

    outputs_text = ""
    outputs = getattr(interaction, "outputs", None)
    if isinstance(outputs, (list, tuple)):
        out_chunks: list[str] = []
        for item in outputs:
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type == "thought":
                continue
            if item_type is not None and item_type != "text":
                continue
            item_text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(item_text, str) and item_text:
                out_chunks.append(item_text)
        outputs_text = "".join(out_chunks).strip()

    steps_text = ""
    steps = getattr(interaction, "steps", None)
    if isinstance(steps, (list, tuple)) and steps:
        chunks: list[str] = []
        for step in steps:
            step_type = (
                step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
            )
            if step_type == "thought" or step_type != "model_output":
                continue
            content = (
                step.get("content") if isinstance(step, dict) else getattr(step, "content", None)
            )
            if not isinstance(content, (list, tuple)):
                continue
            for item in content:
                item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
                if item_type == "thought":
                    continue
                if item_type is not None and item_type != "text":
                    continue
                item_text = (
                    item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                )
                if isinstance(item_text, str) and item_text:
                    chunks.append(item_text)
        steps_text = "".join(chunks).strip()

    # Prefer the longest non-empty result so partial trailing output_text never truncates
    # grounded multi-part model_output steps.
    best = max((steps_text, outputs_text, direct_text), key=len)
    if best:
        return best

    candidates = getattr(interaction, "candidates", None)
    if isinstance(candidates, (list, tuple)) and candidates:
        cand = candidates[0]
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(parts, (list, tuple)):
            extracted = "".join(
                getattr(p, "text", "")
                for p in parts
                if isinstance(getattr(p, "text", None), str)
            ).strip()
            if extracted:
                return extracted

    return ""


def should_use_search_grounding(question: str) -> bool:
    """Return True when a screen question benefits from Google Search grounding."""
    if not question:
        return False
    return bool(_SEARCH_GROUNDING_CUE_RE.search(question))


def _format_window_context(window_title: str, process_name: str = "") -> str:
    proc = (process_name or "").strip()
    title = (window_title or "").strip()
    if proc and title:
        return f"{proc} | {title}"
    return title or proc or "Unknown"


def _is_thinking_level_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "THINKING_LEVEL" in msg or "THINKING LEVEL" in msg


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_START_RE.sub("", cleaned)
        cleaned = _CODE_FENCE_END_RE.sub("", cleaned).strip()
    return cleaned


def strip_code_fences_for_clipboard(raw_text: str) -> str:
    """Remove stray outer markdown code fences while preserving internal code indentation/newlines."""
    if not raw_text:
        return ""
    text = str(raw_text).strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    elif lines and lines[-1].rstrip().endswith("```"):
        lines[-1] = lines[-1].rstrip()[:-3].rstrip()
    return "\n".join(lines).strip("\r\n")


_COMPLEX_ROUTE_CUE_RE = re.compile(
    r"\b(?:this\s+tab|that\s+here|here|new\s+one|same\s+one|both\s+of|after\s+that|instead\s+of)\b",
    re.IGNORECASE,
)


def _thinking_level_for_model(model: str, *, prefer_minimal: bool = True) -> str:
    """Return 'minimal' only for flash-lite models; otherwise 'low'."""
    name = (model or "").strip().lower()
    if prefer_minimal and "flash-lite" in name:
        return "minimal"
    return "low"


def _is_model_fallback_error(exc: Exception) -> bool:
    """Return True for 404 / model unavailable / quota / rate-limit errors warranting fallback."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "404",
            "not found",
            "not_found",
            "model unavailable",
            "is not supported",
            "does not exist",
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
        )
    )


def _coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped if stripped else None


def normalize_dictation_formatting(text: str) -> str:
    """Convert spoken ``new paragraph`` / ``new line`` cues into newlines."""
    if not text:
        return ""
    result = _NEW_PARAGRAPH_RE.sub("\n\n", text)
    result = _NEW_LINE_RE.sub("\n", result)
    result = _SPACES_AROUND_NEWLINE_RE.sub("\n", result)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result)
    return result


def sanitize_action_steps(actions: list[ActionStep]) -> list[ActionStep]:
    """Defensively strip meta-command wrappers and normalize text in action steps."""
    sanitized: list[ActionStep] = []
    for step in actions:
        value = step.value
        if step.type == "search_web" and value is not None:
            cleaned = strip_search_wrapper(value)
            value = cleaned or None
        elif step.type == "open_app" and value is not None:
            cleaned = _OPEN_APP_WRAPPER_RE.sub("", value).strip().strip(".!?,;:")
            value = cleaned or None
        elif step.type == "paste_text" and value is not None:
            cleaned = normalize_dictation_formatting(value)
            value = cleaned if cleaned else None
        sanitized.append(ActionStep(type=step.type, value=value))
    return sanitized


def parse_intent_response(raw_json: str) -> IntentResult:
    """Parse a JSON intent-routing response into ``IntentResult``."""
    if not isinstance(raw_json, str):
        raise ValueError("Intent response must be a string.")

    cleaned = _strip_code_fences(raw_json)
    if not cleaned:
        raise ValueError("Empty intent response.")

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in intent response: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Intent response JSON must be an object.")

    raw_intent = payload.get("intent")
    if not isinstance(raw_intent, str) or raw_intent.strip() not in _LEGACY_ALLOWED_INTENTS:
        raise ValueError(
            f"Invalid intent {raw_intent!r}; expected one of {', '.join(VALID_INTENTS)}."
        )
    intent = raw_intent.strip()

    raw_text = payload.get("text", "")
    text = "" if raw_text is None else str(raw_text).strip()
    if intent == "dictation":
        text = normalize_dictation_formatting(text)
    elif intent == "general_question":
        text = strip_markdown_for_speech(text)

    command = _coerce_optional_str(payload.get("command"))
    clipboard_instruction = _coerce_optional_str(payload.get("clipboard_instruction"))

    actions: list[ActionStep] = []
    if intent == "actions":
        raw_actions = payload.get("actions")
        if not isinstance(raw_actions, list):
            raise ValueError("Intent 'actions' response requires an 'actions' array.")
        for idx, item in enumerate(raw_actions):
            if not isinstance(item, dict):
                raise ValueError(f"Action step at index {idx} must be an object.")
            raw_type = item.get("type")
            if not isinstance(raw_type, str) or raw_type.strip() not in _ALLOWED_ACTION_TYPES_SET:
                raise ValueError(
                    f"Invalid action type {raw_type!r} at index {idx}; "
                    f"expected one of {', '.join(ALLOWED_ACTION_TYPES)}."
                )
            action_type = raw_type.strip()
            action_value = _coerce_optional_str(item.get("value"))
            actions.append(ActionStep(type=action_type, value=action_value))
        actions = sanitize_action_steps(actions)

    return IntentResult(
        intent=intent,
        text=text,
        command=command,
        clipboard_instruction=clipboard_instruction,
        actions=actions,
    )


def _parse_clipboard_action_response(raw_json: str) -> ClipboardActionResult:
    """Parse a JSON clipboard-action response into ``ClipboardActionResult``."""
    if not isinstance(raw_json, str):
        raise ValueError("Clipboard action response must be a string.")

    cleaned = _strip_code_fences(raw_json)
    if not cleaned:
        raise ValueError("Empty clipboard action response.")

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in clipboard action response: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Clipboard action response JSON must be an object.")

    raw_response_text = payload.get("response_text", "")
    response_text = "" if raw_response_text is None else str(raw_response_text).strip()

    raw_should_paste = payload.get("should_paste")
    if not isinstance(raw_should_paste, bool):
        raise ValueError(f"Invalid 'should_paste' boolean: {raw_should_paste!r}")

    return ClipboardActionResult(response_text=response_text, should_paste=raw_should_paste)


def extract_last_sentences(text: str, max_sentences: int = 2) -> list[str]:
    """Return up to ``max_sentences`` trailing sentences from ``text``."""
    if max_sentences <= 0 or not text or not text.strip():
        return []
    normalized = " ".join(text.strip().split())
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(normalized) if part.strip()]
    return parts[-max_sentences:]


def _coerce_coord(value: Any, name: str) -> int:
    """Parse a numeric coordinate and clamp it to ``0..1000``."""
    if isinstance(value, bool):
        raise ValueError(f"Coordinate '{name}' cannot be a boolean.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid coordinate '{name}': {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Coordinate '{name}' must be finite: {value!r}")
    return max(0, min(1000, int(round(numeric))))


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*", re.IGNORECASE)
_JSON_START_RE = re.compile(r"[\{\[]")
_HIGHLIGHT_BOX_KEYS: tuple[str, ...] = ("box_2d", "box", "bbox", "coordinates")


def _is_numeric_coord(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False
        try:
            return math.isfinite(float(stripped))
        except ValueError:
            return False
    return False


def _extract_first_valid_box(candidate: Any) -> tuple[int, int, int, int] | None:
    """Return clamped ``(ymin, xmin, ymax, xmax)`` from a 4-number box or list of boxes."""
    if not isinstance(candidate, list) or not candidate:
        return None
    if len(candidate) == 4 and all(_is_numeric_coord(item) for item in candidate):
        ymin = _coerce_coord(candidate[0], "ymin")
        xmin = _coerce_coord(candidate[1], "xmin")
        ymax = _coerce_coord(candidate[2], "ymax")
        xmax = _coerce_coord(candidate[3], "xmax")
        if ymin < ymax and xmin < xmax:
            return (ymin, xmin, ymax, xmax)
        return None
    for item in candidate:
        if isinstance(item, list) and len(item) >= 4 and all(_is_numeric_coord(v) for v in item[:4]):
            ymin = _coerce_coord(item[0], "ymin")
            xmin = _coerce_coord(item[1], "xmin")
            ymax = _coerce_coord(item[2], "ymax")
            xmax = _coerce_coord(item[3], "xmax")
            if ymin < ymax and xmin < xmax:
                return (ymin, xmin, ymax, xmax)
    return None


def _extract_json_payload(raw_text: str) -> Any:
    """Strip markdown fences and extract the first valid JSON object or array."""
    cleaned = _strip_code_fences(raw_text)
    if "```" in cleaned:
        cleaned = _JSON_FENCE_RE.sub("", cleaned).replace("```", "").strip()
    if not cleaned:
        raise ValueError("Empty highlight response.")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as first_exc:
        decoder = json.JSONDecoder()
        for match in _JSON_START_RE.finditer(cleaned):
            try:
                obj, _ = decoder.raw_decode(cleaned, match.start())
                return obj
            except json.JSONDecodeError:
                continue
        raise ValueError(f"Invalid JSON in highlight response: {first_exc}") from first_exc


def parse_highlight_response(raw_json: str) -> HighlightResult:
    """Parse a tolerant JSON object or array highlight response into ``HighlightResult``."""
    raw_preview = (raw_json[:300] if isinstance(raw_json, str) else repr(raw_json)[:300])

    def _fail(reason: str, exc: Exception | None = None) -> HighlightResult:
        logger.warning(
            "Screen highlight parsing failed: %s; raw_response=%r",
            reason,
            raw_preview,
        )
        if exc is not None:
            raise ValueError(reason) from exc
        raise ValueError(reason)

    if not isinstance(raw_json, str):
        _fail("Highlight response must be a string.")

    try:
        payload = _extract_json_payload(raw_json)
    except ValueError as exc:
        _fail(str(exc), exc)

    if payload is None:
        _fail("Could not find that element on screen.")

    raw_label: Any = ""
    raw_answer: Any = ""
    raw_ymin: Any = None
    raw_xmin: Any = None
    raw_ymax: Any = None
    raw_xmax: Any = None

    if isinstance(payload, dict):
        matched_box_key = next((key for key in _HIGHLIGHT_BOX_KEYS if key in payload), None)
        if matched_box_key is not None:
            box_val = payload[matched_box_key]
            if box_val is None:
                _fail("Could not find that element on screen.")
            coords = _extract_first_valid_box(box_val)
            if coords is None:
                _fail(f"Highlight JSON '{matched_box_key}' has no valid [ymin, xmin, ymax, xmax] box.")
            raw_ymin, raw_xmin, raw_ymax, raw_xmax = coords
        else:
            missing = [key for key in ("ymin", "xmin", "ymax", "xmax") if key not in payload]
            if missing:
                _fail(f"Highlight JSON object missing keys: {', '.join(missing)}")
            raw_ymin = payload["ymin"]
            raw_xmin = payload["xmin"]
            raw_ymax = payload["ymax"]
            raw_xmax = payload["xmax"]
        raw_label = payload.get("label", "")
        raw_answer = payload.get("answer", "")
    elif isinstance(payload, list):
        if len(payload) == 4 and all(_is_numeric_coord(v) for v in payload):
            raw_ymin, raw_xmin, raw_ymax, raw_xmax = payload
        elif len(payload) == 5 and all(_is_numeric_coord(v) for v in payload[:4]):
            raw_ymin, raw_xmin, raw_ymax, raw_xmax, raw_label = payload
        elif len(payload) == 6 and all(_is_numeric_coord(v) for v in payload[:4]):
            raw_ymin, raw_xmin, raw_ymax, raw_xmax, raw_label, raw_answer = payload
        else:
            extracted_box = _extract_first_valid_box(payload)
            if extracted_box is not None:
                raw_ymin, raw_xmin, raw_ymax, raw_xmax = extracted_box
            else:
                for item in payload:
                    if isinstance(item, dict):
                        try:
                            return parse_highlight_response(json.dumps(item))
                        except ValueError:
                            continue
                _fail(
                    "Highlight JSON array must be [ymin, xmin, ymax, xmax(, label, answer)] "
                    f"or a list of boxes, got {len(payload)} elements."
                )
    else:
        _fail("Highlight response JSON must be an object or array.")

    try:
        ymin = _coerce_coord(raw_ymin, "ymin")
        xmin = _coerce_coord(raw_xmin, "xmin")
        ymax = _coerce_coord(raw_ymax, "ymax")
        xmax = _coerce_coord(raw_xmax, "xmax")
    except ValueError as exc:
        _fail(str(exc), exc)

    if ymin >= ymax or xmin >= xmax:
        _fail(
            f"Invalid highlight bounds: ymin ({ymin}) < ymax ({ymax}) and xmin ({xmin}) < xmax ({xmax}) required."
        )

    label = "" if raw_label is None else str(raw_label).strip()
    answer = "" if raw_answer is None else str(raw_answer).strip()
    return HighlightResult(ymin=ymin, xmin=xmin, ymax=ymax, xmax=xmax, label=label, answer=answer)


class LiveSessionProvider(ABC):
    """Abstract interface for future bidirectional live audio/screen sessions."""

    @abstractmethod
    def connect(self) -> None:
        """Open a live streaming session."""

    @abstractmethod
    def send_audio_chunk(self, pcm_bytes: bytes) -> None:
        """Stream an audio chunk to the live session."""

    @abstractmethod
    def send_frame(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> None:
        """Stream an image frame to the live session."""

    @abstractmethod
    def close(self) -> None:
        """Close the live session and release resources."""


class GeminiLiveProviderStub(LiveSessionProvider):
    """Stub live provider reserving the interface for ``gemini-live-1``."""

    def __init__(self, api_key: str, model: str = "gemini-live-1") -> None:
        self.api_key = api_key
        self.model = model

    def connect(self) -> None:
        raise NotImplementedError("GeminiLiveProviderStub.connect is a stub and not wired for streaming.")

    def send_audio_chunk(self, pcm_bytes: bytes) -> None:
        raise NotImplementedError("GeminiLiveProviderStub.send_audio_chunk is a stub and not wired for streaming.")

    def send_frame(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> None:
        raise NotImplementedError("GeminiLiveProviderStub.send_frame is a stub and not wired for streaming.")

    def close(self) -> None:
        """No-op close for stub provider."""
        return None


class GeminiClient:
    """Wrapper around ``google-genai`` v3.11+ Interactions API for Smiley Fox Assistant."""

    def __init__(
        self,
        api_key: str,
        models: ModelsConfig,
        usage_tracker: UsageTracker | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.models = models
        self.usage_tracker = usage_tracker
        self._client = genai_client
        self._context_sentences: deque[str] = deque(maxlen=2)
        self._lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        is_valid, cleaned_key, err_msg = validate_gemini_api_key(self.api_key)
        if not is_valid:
            raise ValueError(err_msg)
        if not cleaned_key:
            raise ValueError("GEMINI_API_KEY is required to call Gemini APIs.")
        genai_mod = genai
        if genai_mod is None:
            try:
                from google import genai as imported_genai
            except ImportError as exc:  # pragma: no cover
                raise ImportError("google-genai>=3.11.0 is required when genai_client is not provided.") from exc
            genai_mod = imported_genai
        try:
            self._client = genai_mod.Client(
                api_key=cleaned_key,
                http_options={"timeout": 25_000},
            )
        except TypeError:
            self._client = genai_mod.Client(api_key=cleaned_key)
        return self._client

    def _record_usage(self, model: str) -> None:
        if self.usage_tracker is not None:
            self.usage_tracker.record_call(model, count=1)

    def _get_router_model(self) -> str:
        val = str(
            getattr(self.models, "router_model", "")
            or getattr(self.models, "dictation", "")
            or "gemini-3.5-flash-lite"
        ).strip()
        return val or "gemini-3.5-flash-lite"

    def _get_smart_model(self) -> str:
        val = str(
            getattr(self.models, "smart_model", "")
            or getattr(self.models, "vision", "")
            or "gemini-4-hydrogen"
        ).strip()
        return val or "gemini-4-hydrogen"

    def _get_fallback_model(self) -> str:
        val = str(getattr(self.models, "fallback_model", "") or "gemini-3.8-flash").strip()
        return val or "gemini-3.8-flash"

    def _get_intelligence_mode(self) -> str:
        mode = str(getattr(self.models, "intelligence_mode", "balanced") or "balanced").strip().lower()
        return mode if mode in ("balanced", "fast", "max") else "balanced"

    def resolve_model(self, task_kind: str) -> str:
        """Select the target Gemini model based on ``intelligence_mode`` and ``task_kind``."""
        mode = self._get_intelligence_mode()
        router_m = self._get_router_model()
        smart_m = self._get_smart_model()
        if mode == "fast":
            return router_m
        if mode == "max":
            return smart_m
        if task_kind in (
            "general_question",
            "screen_question",
            "highlight_screen",
            "screen_copy",
            "calendar_vision",
            "task_vision",
            "complex_route",
        ):
            return smart_m
        return router_m

    def _call_interactions_with_fallback(
        self,
        client: Any,
        *,
        primary_model: str,
        system_instruction: str,
        input_payload: Any,
        max_output_tokens: int,
        prefer_minimal_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        use_search_grounding: bool = False,
        log_label: str = "request",
    ) -> tuple[Any, str]:
        """Call ``client.interactions.create`` with thinking-level and 404/quota fallback."""
        fallback_model = self._get_fallback_model()
        candidates = [primary_model]
        if fallback_model and fallback_model != primary_model:
            candidates.append(fallback_model)

        last_exc: Exception | None = None
        for idx, model_name in enumerate(candidates):
            is_last = idx == len(candidates) - 1
            thinking_level = _thinking_level_for_model(
                model_name, prefer_minimal=prefer_minimal_thinking
            )
            base_kwargs: dict[str, Any] = {
                "model": model_name,
                "system_instruction": system_instruction,
                "input": input_payload,
                "generation_config": {
                    "thinking_level": thinking_level,
                    "max_output_tokens": max_output_tokens,
                },
                "store": False,
            }
            if response_format is not None:
                base_kwargs["response_format"] = response_format

            def _invoke_with_thinking_retry(kwargs: dict[str, Any]) -> Any:
                try:
                    return client.interactions.create(**kwargs)
                except Exception as exc:
                    if _is_thinking_level_error(exc):
                        logger.warning(
                            "%s call rejected thinking_level=%r on model=%s (%s); retrying without thinking_level",
                            log_label,
                            thinking_level,
                            model_name,
                            exc,
                        )
                        retry_kwargs = dict(kwargs)
                        retry_kwargs["generation_config"] = {
                            "max_output_tokens": max_output_tokens
                        }
                        return client.interactions.create(**retry_kwargs)
                    raise

            try:
                if use_search_grounding:
                    grounded_kwargs = dict(base_kwargs)
                    grounded_kwargs["tools"] = [{"type": "google_search"}]
                    try:
                        return _invoke_with_thinking_retry(grounded_kwargs), model_name
                    except Exception as exc:
                        if _is_model_fallback_error(exc) and not is_last:
                            raise
                        logger.warning(
                            "%s call with Google Search grounding failed (%s); falling back without search tool",
                            log_label,
                            exc,
                        )
                return _invoke_with_thinking_retry(base_kwargs), model_name
            except Exception as exc:
                last_exc = exc
                if not is_last and _is_model_fallback_error(exc):
                    logger.warning(
                        "%s model=%s failed (%s); falling back to %s",
                        log_label,
                        model_name,
                        exc,
                        candidates[idx + 1],
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def route_utterance(
        self,
        raw_text: str,
        active_window_title: str = "",
        active_process_name: str = "",
        smart_polish: bool = False,
        recent_turns: str = "",
    ) -> IntentResult:
        """Route a spoken utterance into an intent and cleaned text/arguments."""
        chunk = raw_text.strip()
        if not chunk:
            return IntentResult(intent="dictation", text="", command=None, clipboard_instruction=None)

        tone = detect_app_tone(active_window_title, active_process_name)
        window_context = _format_window_context(active_window_title, active_process_name)
        active_site = detect_active_browser_site(active_window_title, active_process_name) or ""
        structured_ctx = {
            "process_name": (active_process_name or "").strip(),
            "window_title": (active_window_title or "").strip(),
            "active_site": active_site,
            "recent_turns": (recent_turns or "").strip()[:500],
        }
        with self._lock:
            previous_context = list(self._context_sentences)

        prompt_parts = [
            f"Active window title: {window_context}",
            f"Active context: {json.dumps(structured_ctx, ensure_ascii=False)}",
            f"Tone rule: {tone}",
        ]
        apply_smart_polish = bool(smart_polish) and len(chunk.split()) > 10
        if apply_smart_polish:
            prompt_parts.append(
                "Smart Polish Dictation enabled: thoroughly remove filler words ('um', 'uh', "
                "'er', 'like', 'you know'), fix grammar, and refine punctuation while keeping "
                "the exact meaning and tone."
            )
        if previous_context:
            context_text = " ".join(previous_context)
            prompt_parts.append(
                f"Previous context (for flow/punctuation only, do not repeat):\n{context_text}"
            )
        if recent_turns and recent_turns.strip():
            prompt_parts.append(
                f"Recent assistant turns (for resolving references like 'it' or 'that'):\n{recent_turns.strip()}"
            )
        prompt_parts.append(f"New utterance:\n{chunk}")
        prompt = "\n\n".join(prompt_parts)

        max_output_tokens = (
            min(600, max(220, len(chunk.split()) * 4 + 120)) if apply_smart_polish else 220
        )

        is_complex = (
            len(chunk.split()) >= 12 and bool(_COMPLEX_ROUTE_CUE_RE.search(chunk))
        ) or (
            bool(_COMPLEX_ROUTE_CUE_RE.search(chunk))
            and any(w in chunk.lower() for w in ("search", "explain", "open", "compare", "summarize"))
        )
        primary_model = self.resolve_model("complex_route" if is_complex else "router")

        client = self._get_client()
        logger.debug(
            "Calling Gemini intent router (model=%s, complex=%s, chunk_len=%d, context_sentences=%d, tone=%r, smart_polish=%s)",
            primary_model,
            is_complex,
            len(chunk),
            len(previous_context),
            tone,
            apply_smart_polish,
        )
        interaction, used_model = self._call_interactions_with_fallback(
            client,
            primary_model=primary_model,
            system_instruction=INTENT_ROUTER_SYSTEM_INSTRUCTION,
            input_payload=prompt,
            max_output_tokens=max_output_tokens,
            prefer_minimal_thinking=not is_complex,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": INTENT_JSON_SCHEMA,
            },
            use_search_grounding=False,
            log_label="Intent router",
        )
        self._record_usage(used_model)

        output_text = _extract_interaction_text(interaction) or (getattr(interaction, "output_text", None) or "")
        result = parse_intent_response(output_text)
        logger.debug(
            "Gemini intent router returned intent=%r command=%r actions=%d text_len=%d",
            result.intent,
            result.command,
            len(result.actions),
            len(result.text),
        )

        if result.intent == "dictation" and result.text.strip():
            trailing = extract_last_sentences(result.text, max_sentences=2)
            with self._lock:
                self._context_sentences.extend(trailing)

        return result

    def polish_text(
        self,
        text: str,
        active_window_title: str = "",
        active_process_name: str = "",
    ) -> str:
        """Clean grammar, punctuation, and filler words while strictly preserving tone."""
        cleaned_input = (text or "").strip()
        if not cleaned_input:
            return ""
        tone = detect_app_tone(active_window_title, active_process_name)
        window_context = _format_window_context(active_window_title, active_process_name)
        prompt = (
            f"Active window: {window_context}\n"
            f"Tone rule: {tone}\n\n"
            f"Text to polish:\n{cleaned_input}"
        )
        client = self._get_client()
        primary_model = self.resolve_model("polish")
        logger.info(
            "Calling Gemini polish_text (model=%s, len=%d, tone=%r)",
            primary_model,
            len(cleaned_input),
            tone,
        )
        max_output_tokens = max(512, min(1500, len(cleaned_input.split()) * 3 + 256))
        interaction, used_model = self._call_interactions_with_fallback(
            client,
            primary_model=primary_model,
            system_instruction=POLISH_TEXT_SYSTEM_INSTRUCTION,
            input_payload=prompt,
            max_output_tokens=max_output_tokens,
            prefer_minimal_thinking=True,
            log_label="Polish text",
        )
        self._record_usage(used_model)
        output_text = getattr(interaction, "output_text", None)
        polished = output_text.strip() if isinstance(output_text, str) else ""
        return polished or cleaned_input

    def process_clipboard_action(
        self,
        clipboard_text: str,
        instruction: str,
        active_window_title: str = "",
    ) -> ClipboardActionResult:
        """Apply a spoken instruction to clipboard text with active-app tone."""
        tone = detect_app_tone(active_window_title)
        prompt = (
            f"Active window title: {active_window_title.strip() or 'Unknown'}\n"
            f"Tone rule: {tone}\n\n"
            f"User instruction:\n{instruction.strip()}\n\n"
            f"Clipboard text:\n{clipboard_text}"
        )

        client = self._get_client()
        primary_model = self.resolve_model("clipboard_action")
        logger.debug(
            "Calling Gemini clipboard action (model=%s, clipboard_len=%d, instruction_len=%d, tone=%r)",
            primary_model,
            len(clipboard_text),
            len(instruction),
            tone,
        )
        interaction = client.interactions.create(
            model=primary_model,
            system_instruction=CLIPBOARD_ACTION_SYSTEM_INSTRUCTION,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": CLIPBOARD_ACTION_JSON_SCHEMA,
            },
            store=False,
        )
        self._record_usage(primary_model)

        output_text = _extract_interaction_text(interaction) or (getattr(interaction, "output_text", None) or "")
        result = _parse_clipboard_action_response(output_text)
        logger.debug(
            "Gemini clipboard action returned should_paste=%s response_len=%d",
            result.should_paste,
            len(result.response_text),
        )
        return result

    def cleanup_dictation(self, raw_text: str) -> str:
        """Clean a dictated utterance using a rolling 2-sentence context buffer."""
        chunk = raw_text.strip()
        if not chunk:
            return ""

        with self._lock:
            previous_context = list(self._context_sentences)

        if previous_context:
            context_text = " ".join(previous_context)
            prompt = (
                f"Previous context (for flow/punctuation only, do not repeat):\n{context_text}\n\n"
                f"New dictated chunk:\n{chunk}"
            )
        else:
            prompt = f"New dictated chunk:\n{chunk}"

        client = self._get_client()
        primary_model = self.resolve_model("dictation")
        logger.debug(
            "Calling Gemini dictation cleanup (model=%s, chunk_len=%d, context_sentences=%d)",
            primary_model,
            len(chunk),
            len(previous_context),
        )
        interaction = client.interactions.create(
            model=primary_model,
            system_instruction=DICTATION_SYSTEM_INSTRUCTION,
            input=prompt,
            store=False,
        )
        self._record_usage(primary_model)

        output_text = getattr(interaction, "output_text", None)
        cleaned = output_text.strip() if isinstance(output_text, str) else ""
        logger.debug("Gemini dictation cleanup returned cleaned_len=%d", len(cleaned))

        if cleaned:
            trailing = extract_last_sentences(cleaned, max_sentences=2)
            with self._lock:
                self._context_sentences.extend(trailing)

        return cleaned

    def reset_dictation_context(self) -> None:
        """Clear the rolling dictation sentence buffer."""
        with self._lock:
            self._context_sentences.clear()

    def get_context_sentences(self) -> list[str]:
        """Return a snapshot of the rolling 2-sentence dictation context."""
        with self._lock:
            return list(self._context_sentences)

    def _detect_image_mime(self, image_bytes: bytes, mime_type: str | None = None) -> str:
        if mime_type:
            return mime_type
        if image_bytes[:2] == b"\xff\xd8":
            return "image/jpeg"
        return "image/png"

    def _create_vision_interaction(
        self,
        *,
        client: Any,
        system_instruction: str,
        input_items: list[dict[str, Any]],
        max_output_tokens: int,
        response_format: dict[str, Any] | None = None,
        use_search_grounding: bool = False,
        task_kind: str = "screen_question",
    ) -> tuple[Any, str]:
        """Invoke Gemini vision via hybrid tier routing with thinking-level and 404/quota fallback."""
        primary_model = self.resolve_model(task_kind)
        return self._call_interactions_with_fallback(
            client,
            primary_model=primary_model,
            system_instruction=system_instruction,
            input_payload=input_items,
            max_output_tokens=max_output_tokens,
            prefer_minimal_thinking=False,
            response_format=response_format,
            use_search_grounding=use_search_grounding,
            log_label="Vision",
        )

    def analyze_screen_highlight(
        self,
        image_png_bytes: bytes,
        question: str,
        mime_type: str | None = None,
    ) -> HighlightResult:
        """Locate a UI element on a desktop screenshot (JPEG or PNG) answering ``question``."""
        if not image_png_bytes:
            raise ValueError("image_png_bytes must not be empty.")

        resolved_mime = self._detect_image_mime(image_png_bytes, mime_type)
        prompt_question = question.strip() or "Highlight the most relevant UI element on screen."
        b64_img = base64.b64encode(image_png_bytes).decode("ascii")

        client = self._get_client()
        primary_model = self.resolve_model("highlight_screen")
        logger.info(
            "Calling Gemini screen highlight (model=%s, mime_type=%s, bytes=%d, question_len=%d)",
            primary_model,
            resolved_mime,
            len(image_png_bytes),
            len(prompt_question),
        )
        input_items = [
            {"type": "image", "data": b64_img, "mime_type": resolved_mime},
            {"type": "text", "text": prompt_question},
        ]
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": HIGHLIGHT_JSON_SCHEMA,
        }
        vision_res = self._create_vision_interaction(
            client=client,
            system_instruction=VISION_SYSTEM_INSTRUCTION,
            input_items=input_items,
            max_output_tokens=1024,
            response_format=response_format,
            use_search_grounding=False,
            task_kind="highlight_screen",
        )
        if isinstance(vision_res, tuple) and len(vision_res) == 2:
            interaction, used_model = vision_res
        else:
            interaction, used_model = vision_res, primary_model
        self._record_usage(used_model)

        output_text = _extract_interaction_text(interaction) or ""
        if not output_text.strip():
            finish_reason = getattr(interaction, "finish_reason", None) or getattr(
                interaction, "status", None
            )
            candidates = getattr(interaction, "candidates", None)
            if isinstance(candidates, (list, tuple)) and candidates:
                cand = candidates[0]
                finish_reason = finish_reason or getattr(cand, "finish_reason", None)
            logger.warning(
                "Gemini screen highlight returned empty output_text (finish_reason=%r)",
                finish_reason,
            )

        try:
            result = parse_highlight_response(output_text)
        except ValueError as first_exc:
            exc_msg = str(first_exc)
            if (
                "Invalid JSON in highlight response" in exc_msg
                or "empty" in exc_msg.lower()
                or not output_text.strip()
            ):
                logger.warning(
                    "Screen highlight returned non-JSON or empty output (%s); retrying once without thinking_level",
                    exc_msg,
                )
                retry_interaction = client.interactions.create(
                    model=used_model,
                    system_instruction=VISION_SYSTEM_INSTRUCTION,
                    input=[
                        {"type": "image", "data": b64_img, "mime_type": resolved_mime},
                        {
                            "type": "text",
                            "text": (
                                f"{prompt_question}\n\n"
                                "Return ONLY a single raw JSON object with no prose."
                            ),
                        },
                    ],
                    generation_config={"max_output_tokens": 1024},
                    response_format=response_format,
                    store=False,
                )
                self._record_usage(used_model)
                retry_text = _extract_interaction_text(retry_interaction) or ""
                result = parse_highlight_response(retry_text)
            else:
                raise
        logger.info(
            "Screen highlight parsed: ymin=%d xmin=%d ymax=%d xmax=%d label=%r answer_len=%d",
            result.ymin,
            result.xmin,
            result.ymax,
            result.xmax,
            result.label,
            len(result.answer),
        )
        return result

    def answer_general_question(
        self,
        question: str,
        *,
        recent_context: str = "",
        active_window_title: str = "",
        active_process_name: str = "",
        use_search_grounding: bool = True,
    ) -> str:
        """Answer a general/web question with live Google Search grounding and clean fallback."""
        prompt_question = (question or "").strip()
        if not prompt_question:
            raise ValueError("question must not be empty.")

        prompt_parts: list[str] = []
        if active_window_title.strip() or active_process_name.strip():
            prompt_parts.append(
                f"Active window: {_format_window_context(active_window_title, active_process_name)}"
            )
        if recent_context and recent_context.strip():
            prompt_parts.append(f"Recent context:\n{recent_context.strip()}")
        prompt_parts.append(f"Question:\n{prompt_question}")
        prompt_text = "\n\n".join(prompt_parts)

        client = self._get_client()
        grounding = bool(use_search_grounding)
        primary_model = self.resolve_model("general_question")
        logger.info(
            "Calling Gemini general question (model=%s, grounding=%s, question_len=%d)",
            primary_model,
            grounding,
            len(prompt_question),
        )

        interaction, used_model = self._call_interactions_with_fallback(
            client,
            primary_model=primary_model,
            system_instruction=GENERAL_QUESTION_SYSTEM_INSTRUCTION,
            input_payload=prompt_text,
            max_output_tokens=600,
            prefer_minimal_thinking=True,
            use_search_grounding=grounding,
            log_label="General question",
        )
        self._record_usage(used_model)
        raw_answer = _extract_interaction_text(interaction)
        cleaned = strip_markdown_for_speech(raw_answer)
        if not cleaned:
            raise ValueError("Empty general question response.")
        logger.info(
            "General question answered (model=%s, len=%d, grounding=%s)",
            used_model,
            len(cleaned),
            grounding,
        )
        return cleaned

    def answer_screen_question(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str | None = None,
        use_search_grounding: bool | None = None,
        recent_context: str = "",
        active_window_title: str = "",
        active_process_name: str = "",
    ) -> str:
        """Answer a screen understanding/reading/lookup query in 2-5 natural plain-text sentences."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")

        resolved_mime = self._detect_image_mime(image_bytes, mime_type)
        prompt_question = question.strip() or "Describe what is currently visible on the screen."
        prompt_parts: list[str] = []
        if active_window_title and active_window_title.strip():
            prompt_parts.append(f"Active window title: {active_window_title.strip()}")
        if active_process_name and active_process_name.strip():
            prompt_parts.append(f"Active process name: {active_process_name.strip()}")
        if recent_context and recent_context.strip():
            prompt_parts.append(f"Recent context:\n{recent_context.strip()}")
        prompt_parts.append(f"Question:\n{prompt_question}")
        prompt_text = "\n\n".join(prompt_parts)
        grounding = True if use_search_grounding is None else bool(use_search_grounding)
        b64_img = base64.b64encode(image_bytes).decode("ascii")

        client = self._get_client()
        primary_model = self.resolve_model("screen_question")
        logger.info(
            "Calling Gemini screen question (model=%s, mime_type=%s, bytes=%d, grounding=%s, question_len=%d)",
            primary_model,
            resolved_mime,
            len(image_bytes),
            grounding,
            len(prompt_question),
        )
        interaction, used_model = self._create_vision_interaction(
            client=client,
            system_instruction=SCREEN_QUESTION_SYSTEM_INSTRUCTION,
            input_items=[
                {"type": "image", "data": b64_img, "mime_type": resolved_mime},
                {"type": "text", "text": prompt_text},
            ],
            max_output_tokens=600,
            response_format=None,
            use_search_grounding=grounding,
            task_kind="screen_question",
        )
        self._record_usage(used_model)

        raw_answer = _extract_interaction_text(interaction)
        cleaned = strip_markdown_for_speech(raw_answer)
        if not cleaned:
            raise ValueError("Empty screen question response.")
        logger.info(
            "Screen question answered (model=%s, len=%d, grounding=%s)",
            used_model,
            len(cleaned),
            grounding,
        )
        return cleaned

    def extract_screen_text(
        self,
        image_bytes: bytes,
        request: str,
        *,
        mime_type: str | None = None,
        active_window_title: str = "",
        active_process_name: str = "",
    ) -> str:
        """Extract raw text/code/error/URL from a screenshot with stray code fences stripped."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")
        resolved_mime = self._detect_image_mime(image_bytes, mime_type)
        b64_img = base64.b64encode(image_bytes).decode("ascii")
        prompt_parts: list[str] = []
        if active_window_title.strip() or active_process_name.strip():
            prompt_parts.append(
                f"Active window: {_format_window_context(active_window_title, active_process_name)}"
            )
        prompt_parts.append(
            f"Extract ONLY the requested content verbatim with no commentary or markdown fences:\n"
            f"{request.strip() or 'Copy the main visible text on screen.'}"
        )
        prompt_text = "\n\n".join(prompt_parts)

        client = self._get_client()
        primary_model = self.resolve_model("screen_copy")
        logger.info(
            "Calling Gemini screen_copy (model=%s, mime_type=%s, bytes=%d)",
            primary_model,
            resolved_mime,
            len(image_bytes),
        )
        interaction, used_model = self._create_vision_interaction(
            client=client,
            system_instruction=SCREEN_COPY_SYSTEM_INSTRUCTION,
            input_items=[
                {"type": "image", "data": b64_img, "mime_type": resolved_mime},
                {"type": "text", "text": prompt_text},
            ],
            max_output_tokens=2048,
            response_format=None,
            use_search_grounding=False,
            task_kind="screen_copy",
        )
        self._record_usage(used_model)
        raw_text = _extract_interaction_text(interaction)
        cleaned = strip_code_fences_for_clipboard(raw_text)
        if not cleaned:
            raise ValueError("No text extracted from screen.")
        logger.info("screen_copy extracted %d chars (model=%s)", len(cleaned), used_model)
        return cleaned

    def extract_calendar_event(
        self,
        image_bytes: bytes,
        utterance: str,
        *,
        now_iso: str,
        recent_context: str = "",
        mime_type: str | None = None,
    ) -> CalendarEventPayload:
        """Extract a structured Google Calendar event payload from a screenshot."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")
        resolved_mime = self._detect_image_mime(image_bytes, mime_type)
        b64_img = base64.b64encode(image_bytes).decode("ascii")
        prompt_parts = [f"Current local time: {now_iso}"]
        if recent_context and recent_context.strip():
            prompt_parts.append(f"Recent context:\n{recent_context.strip()}")
        prompt_parts.append(f"User request: {utterance.strip() or 'Add this event to my calendar'}")
        prompt_text = "\n\n".join(prompt_parts)

        client = self._get_client()
        interaction, used_model = self._create_vision_interaction(
            client=client,
            system_instruction=CALENDAR_EXTRACT_SYSTEM_INSTRUCTION,
            input_items=[
                {"type": "image", "data": b64_img, "mime_type": resolved_mime},
                {"type": "text", "text": prompt_text},
            ],
            max_output_tokens=260,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": CALENDAR_EVENT_JSON_SCHEMA,
            },
            use_search_grounding=False,
            task_kind="calendar_vision",
        )
        self._record_usage(used_model)
        output_text = _extract_interaction_text(interaction) or (getattr(interaction, "output_text", None) or "")
        return parse_calendar_event_json(output_text)

    def extract_task(
        self,
        utterance: str,
        *,
        now_iso: str,
        image_bytes: bytes | None = None,
        recent_context: str = "",
        mime_type: str | None = None,
    ) -> GoogleTaskPayload:
        """Extract a structured Google Task payload from voice or screenshot."""
        prompt_parts = [f"Current local time: {now_iso}"]
        if recent_context and recent_context.strip():
            prompt_parts.append(f"Recent context:\n{recent_context.strip()}")
        prompt_parts.append(f"User request: {utterance.strip() or 'Add this to my tasks'}")
        prompt_text = "\n\n".join(prompt_parts)

        client = self._get_client()
        if image_bytes:
            resolved_mime = self._detect_image_mime(image_bytes, mime_type)
            b64_img = base64.b64encode(image_bytes).decode("ascii")
            interaction, used_model = self._create_vision_interaction(
                client=client,
                system_instruction=TASK_EXTRACT_SYSTEM_INSTRUCTION,
                input_items=[
                    {"type": "image", "data": b64_img, "mime_type": resolved_mime},
                    {"type": "text", "text": prompt_text},
                ],
                max_output_tokens=220,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": TASK_JSON_SCHEMA,
                },
                use_search_grounding=False,
                task_kind="task_vision",
            )
            self._record_usage(used_model)
        else:
            primary_model = self.resolve_model("task_text")
            interaction, used_model = self._call_interactions_with_fallback(
                client,
                primary_model=primary_model,
                system_instruction=TASK_EXTRACT_SYSTEM_INSTRUCTION,
                input_payload=prompt_text,
                max_output_tokens=200,
                prefer_minimal_thinking=True,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": TASK_JSON_SCHEMA,
                },
                use_search_grounding=False,
                log_label="Task extract",
            )
            self._record_usage(used_model)

        output_text = _extract_interaction_text(interaction) or (getattr(interaction, "output_text", None) or "")
        return parse_task_json(output_text)

    def create_live_provider(self) -> LiveSessionProvider:
        """Return the stubbed Gemini Live session provider."""
        return GeminiLiveProviderStub(api_key=self.api_key, model=self.models.live)
