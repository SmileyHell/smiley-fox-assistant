"""Local zero-API voice command matching, fast pre-routing, and multi-step action execution."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
from datetime import datetime
import difflib
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse
import webbrowser

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows environments
    winreg = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_WHATSAPP_APPS_FOLDER_ID = r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002

_MEDIA_VK_FALLBACK_KEYS: dict[int, str] = {
    VK_MEDIA_PLAY_PAUSE: "media_play_pause",
    VK_MEDIA_NEXT_TRACK: "media_next",
    VK_MEDIA_PREV_TRACK: "media_previous",
}

ALLOWED_ACTION_TYPES: tuple[str, ...] = (
    "open_app",
    "open_browser",
    "new_tab",
    "close_tab",
    "reopen_tab",
    "next_tab",
    "prev_tab",
    "refresh_page",
    "focus_address_bar",
    "search_web",
    "paste_text",
    "press_enter",
    "press_escape",
    "press_backspace",
    "press_tab",
    "copy_url",
    "select_all_copy",
    "copy_selection",
    "undo",
    "redo",
    "scroll_down",
    "scroll_up",
    "minimize_window",
    "maximize_window",
    "switch_window",
    "volume_up",
    "volume_down",
    "mute_toggle",
    "new_blank_document",
    "new_folder",
    "snap_left",
    "snap_right",
    "clipboard_history",
    "take_screenshot",
    "polish_text",
    "media_play_pause",
    "media_next_track",
    "media_prev_track",
    "minimize_all",
    "read_aloud",
    "open_folder",
    "open_latest_screenshot",
    "open_url",
    "repeat_last",
    "clipboard_transform",
    "search_google",
    "find_on_page",
    "focus_window",
    "go_back",
    "go_forward",
    "zoom_in",
    "zoom_out",
    "close_window",
    "yt_toggle_play",
    "yt_seek_forward",
    "yt_seek_backward",
    "yt_fullscreen",
    "yt_mute",
    "scratch_that",
    "new_line",
    "new_paragraph",
    "select_all",
    "open_latest_file",
    "save_selection_to_notes",
    "lock_screen",
    "brightness_up",
    "brightness_down",
)

VOICE_COMMANDS_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("Apps & Browser", "Open browser", "Launch your default web browser"),
    ("Apps & Browser", "Open WhatsApp", "Launch WhatsApp (4-stage fallback)"),
    ("Apps & Browser", "Open Word / New blank document", "Open Microsoft Word or press Ctrl+N in Word"),
    ("Apps & Browser", "Open Excel", "Launch Microsoft Excel"),
    ("Apps & Browser", "Switch to <app/site> / Focus <app>", "Bring an already-running window to the front"),
    ("Apps & Browser", "Open <site> / Go to <site>", "Open popular websites or spoken domains directly"),
    ("Apps & Browser", "Search for <query> / Look up <query>", "Context-aware in-site, in-app, or web search"),
    ("Apps & Browser", "Search <site> for <query>", "Search YouTube, GitHub, Reddit, Scholar, Maps, etc."),
    ("Apps & Browser", "Search Google for <query> / Find on page <query>", "Force Google Search or Ctrl+F in-page find"),
    ("Apps & Browser", "Open youtube and search <query>", "Two-step compound command chaining at 0 tokens"),
    ("Apps & Browser", "Search YouTube for <query>", "Open YouTube search results"),
    ("Apps & Browser", "Search Scholar for <query>", "Open Google Scholar search results"),
    ("Apps & Browser", "Open Maps for <place>", "Open Google Maps for a location"),
    ("Tabs & Windows", "New tab / Close tab / Reopen tab", "Manage browser tabs (Ctrl+T / W / Shift+T)"),
    ("Tabs & Windows", "Next tab / Previous tab / Go back / Go forward", "Navigate browser tabs and history"),
    ("Tabs & Windows", "Zoom in / Zoom out / Close window", "Zoom page or close active window (Alt+F4)"),
    ("Tabs & Windows", "Maximize / Minimize", "Maximize or minimize the active window"),
    ("Tabs & Windows", "Refresh page / Copy URL", "Reload page (F5) or copy address bar link"),
    ("Tabs & Windows", "New folder", "Create new folder in Explorer (Ctrl+Shift+N)"),
    ("Tabs & Windows", "Snap left / Snap right", "Snap active window left or right (Win+Left/Right)"),
    ("Tabs & Windows", "Minimize all / Show desktop", "Minimize all windows (Win+D)"),
    ("Tabs & Windows", "Clipboard history", "Open Windows clipboard history (Win+V)"),
    ("Tabs & Windows", "Take a screenshot", "Launch Snipping Tool (Win+Shift+S)"),
    ("Tabs & Windows", "Lock computer / Brightness up / down", "Safe Windows lock & laptop brightness controls"),
    ("Media & Audio", "Play music / Pause music", "Toggle media play/pause key"),
    ("Media & Audio", "Pause video / Skip ahead / Rewind / Mute video / Full screen", "YouTube controls when YouTube tab is active"),
    ("Media & Audio", "Next song / Previous song", "Skip to next or previous track"),
    ("Media & Audio", "Mute / Volume up / Volume down", "Control system audio volume"),
    ("Dictation Flow", "Scratch that / Delete last sentence", "Undo the most recent dictation entry (120s same window)"),
    ("Dictation Flow", "New line / New paragraph / Send it / Select all", "Insert lines, press Enter, or select all"),
    ("Folders & Files", "Open downloads / desktop / documents", "Open your user folder immediately"),
    ("Folders & Files", "Open latest download / pdf / image / word doc", "Open the newest matching file in Downloads/Desktop"),
    ("Folders & Files", "Open latest screenshot", "Open the newest image from Screenshots/Desktop/Downloads"),
    ("Utilities", "Set a timer for <duration>", "Start a non-blocking timer with Piper voice alert"),
    ("Utilities", "Capture note <text> / Save this to notes", "Append timestamped note or selection to notes.md"),
    ("Utilities", "What is 20 percent of 150 / Time in Tokyo", "Instant local math, unit conversions & timezones (0 tokens)"),
    ("Utilities", "Read this / Read selection", "Read selected text aloud via local Piper TTS (0 tokens)"),
    ("Utilities", "Repeat that / Undo that", "Repeat last spoken reply or undo (Ctrl+Z)"),
    ("Clipboard AI", "Polish that / Polish paragraph", "Polish selection or recent dictation paragraph cleanly"),
    ("Clipboard AI", "Summarize this / Make this concise", "Transform selected/clipboard text"),
    ("Clipboard AI", "Turn into bullet points", "Convert selected/clipboard text into bullets"),
    ("Clipboard AI", "Translate to <language>", "Translate selected/clipboard text"),
    ("Screen & Q&A", "Copy the text on screen / Copy that code / error / link", "Extract visible screen text directly to clipboard"),
    ("Screen & Q&A", "Where is <element> / Highlight <element>", "Locate & glow a UI element on screen"),
    ("Screen & Q&A", "What is on my screen / Read this error", "Explain or look up screen content"),
    ("Workspace Macros", "Custom Alias (comma-separated)", "e.g. 'work mode' -> 'https://github.com, code'"),
)

_NAV_SETTLE_DELAY_S = 0.11
_PASTE_TO_ENTER_DELAY_S = 0.04
_CLIPBOARD_RESTORE_SETTLE_S = 0.08
_OFFICE_CLIPBOARD_RESTORE_SETTLE_S = 0.30
_APP_FOCUS_SETTLE_DELAY_S = 0.50

_OFFICE_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "winword.exe",
        "excel.exe",
        "powerpnt.exe",
        "outlook.exe",
        "onenote.exe",
        "msaccess.exe",
        "mspub.exe",
        "visio.exe",
    }
)

_CHAT_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "whatsapp.exe",
        "discord.exe",
        "slack.exe",
        "teams.exe",
        "ms-teams.exe",
    }
)


@dataclass(slots=True)
class ActionStep:
    """A single canonical desktop action step returned by routing."""

    type: str
    value: str | None = None


@dataclass(slots=True)
class CommandResult:
    """Outcome of attempting to match and execute a local voice command."""

    matched: bool
    command_name: str | None = None
    description: str = ""


_KEY_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "ctrl": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "win": "cmd",
    "cmd": "cmd",
    "super": "cmd",
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "space": "space",
    "esc": "esc",
    "escape": "esc",
    "backspace": "backspace",
    "delete": "delete",
    "f5": "f5",
    "page_down": "page_down",
    "page_up": "page_up",
    "down": "down",
    "up": "up",
    "left": "left",
    "right": "right",
    "volume_up": "media_volume_up",
    "volume_down": "media_volume_down",
    "mute_toggle": "media_volume_mute",
    "media_volume_up": "media_volume_up",
    "media_volume_down": "media_volume_down",
    "media_volume_mute": "media_volume_mute",
    "media_play_pause": "media_play_pause",
    "media_next_track": "media_next",
    "media_prev_track": "media_previous",
}

_APP_ALIASES: dict[str, str] = {
    "whatsapp": "whatsapp:",
    "word": "winword",
    "microsoft word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
    "notepad": "notepad.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "obsidian": "obsidian:",
    "spotify": "spotify:",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "discord": "discord:",
    "settings": "ms-settings:",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
}

_SINGLE_INSTANCE_APPS: frozenset[str] = frozenset(
    {"whatsapp", "spotify", "obsidian", "discord", "settings"}
)

_WINDOW_PROCESS_ALIASES: dict[str, str] = {
    "whatsapp": "whatsapp.exe",
    "spotify": "spotify.exe",
    "obsidian": "obsidian.exe",
    "discord": "discord.exe",
    "settings": "systemsettings.exe",
    "vs code": "code.exe",
    "vscode": "code.exe",
    "visual studio code": "code.exe",
    "code": "code.exe",
    "word": "winword.exe",
    "microsoft word": "winword.exe",
    "excel": "excel.exe",
    "microsoft excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "vivaldi": "vivaldi.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "firefox": "firefox.exe",
    "brave": "brave.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "notepad": "notepad.exe",
    "calculator": "calculatorapp.exe",
    "calc": "calculatorapp.exe",
    "terminal": "windowsterminal.exe",
    "powershell": "powershell.exe",
}

SITE_SEARCH_URLS: dict[str, tuple[str, str]] = {
    "youtube": ("YouTube", "https://www.youtube.com/results?search_query={q}"),
    "github": ("GitHub", "https://github.com/search?q={q}"),
    "reddit": ("Reddit", "https://www.reddit.com/search/?q={q}"),
    "wikipedia": ("Wikipedia", "https://en.wikipedia.org/w/index.php?search={q}"),
    "amazon": ("Amazon", "https://www.amazon.com/s?k={q}"),
    "scholar": ("Google Scholar", "https://scholar.google.com/scholar?q={q}"),
    "x": ("X", "https://x.com/search?q={q}"),
    "maps": ("Google Maps", "https://www.google.com/maps/search/{q_path}"),
    "drive": ("Google Drive", "https://drive.google.com/drive/search?q={q}"),
    "spotify": ("Spotify", "https://open.spotify.com/search/{q_path}"),
    "google": ("Google", "https://www.google.com/search?q={q}"),
}

_SITE_NAME_ALIASES: dict[str, str] = {
    "youtube": "youtube",
    "you tube": "youtube",
    "github": "github",
    "git hub": "github",
    "reddit": "reddit",
    "wikipedia": "wikipedia",
    "wiki": "wikipedia",
    "amazon": "amazon",
    "scholar": "scholar",
    "google scholar": "scholar",
    "x": "x",
    "twitter": "x",
    "maps": "maps",
    "google maps": "maps",
    "drive": "drive",
    "google drive": "drive",
    "spotify": "spotify",
    "spotify web": "spotify",
    "google": "google",
}

_KNOWN_WEBSITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google calendar": "https://calendar.google.com",
    "calendar": "https://calendar.google.com",
    "scholar": "https://scholar.google.com",
    "google scholar": "https://scholar.google.com",
    "github": "https://github.com",
    "git hub": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "gemini": "https://gemini.google.com",
    "reddit": "https://www.reddit.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "linkedin": "https://www.linkedin.com",
    "netflix": "https://www.netflix.com",
    "maps": "https://www.google.com/maps",
    "google maps": "https://www.google.com/maps",
    "amazon": "https://www.amazon.com",
    "wikipedia": "https://en.wikipedia.org",
    "wiki": "https://en.wikipedia.org",
    "spotify web": "https://open.spotify.com",
}

_SPOKEN_DOMAIN_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?([a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?(?:\.[a-z0-9\-]+)*\.(?:com|org|io|net|ai|dev|edu|gov|app|co|tv|gg)(?:/[^\s]*)?)$",
    re.IGNORECASE,
)

DESKTOP_APP_SEARCH_HOTKEYS: dict[str, tuple[list[str], bool, str]] = {
    "explorer.exe": (["ctrl", "e"], True, "File Explorer"),
    "spotify.exe": (["ctrl", "k"], False, "Spotify"),
    "code.exe": (["ctrl", "shift", "f"], True, "VS Code"),
    "obsidian.exe": (["ctrl", "shift", "f"], True, "Obsidian"),
    "whatsapp.exe": (["ctrl", "f"], False, "WhatsApp"),
}

_DESKTOP_APP_TITLE_HINTS: tuple[tuple[str, str], ...] = (
    ("file explorer", "explorer.exe"),
    ("spotify", "spotify.exe"),
    ("visual studio code", "code.exe"),
    ("obsidian", "obsidian.exe"),
    ("whatsapp", "whatsapp.exe"),
)

_YOUTUBE_ONLY_ACTIONS: frozenset[str] = frozenset(
    {
        "yt_toggle_play",
        "yt_seek_forward",
        "yt_seek_backward",
        "yt_fullscreen",
        "yt_mute",
    }
)

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:$")
_WHATS_APP_SPLIT_RE = re.compile(r"\bwhat'?s\s+app\b|\bwhat\s+s\s+app\b", re.IGNORECASE)

_BROWSER_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "arc.exe",
        "zen.exe",
        "chromium.exe",
    }
)

_BROWSER_APP_TARGETS: frozenset[str] = frozenset(
    {
        "browser",
        "my browser",
        "the browser",
        "web browser",
        "default browser",
    }
)

_FAST_SCREEN_COPY_RAW_PHRASES: tuple[str, ...] = (
    "copy the text on screen",
    "copy text on screen",
    "copy text from screen",
    "copy the text from screen",
    "copy that code",
    "copy the code",
    "copy this code",
    "copy that error",
    "copy the error",
    "copy this error",
    "copy that link",
    "copy the link on screen",
    "copy that url",
    "copy that text",
    "copy what's on screen",
    "copy whats on screen",
    "copy on screen text",
)

_FAST_HIGHLIGHT_SCREEN_RAW_PHRASES: tuple[str, ...] = (
    "where is",
    "where's",
    "wheres",
    "highlight",
    "point to",
    "find the button",
    "find the",
    "show me",
    "click",
)

_FAST_SCREEN_QUESTION_RAW_PHRASES: tuple[str, ...] = (
    "what is on my screen",
    "what's on my screen",
    "whats on my screen",
    "what is on the screen",
    "what's on the screen",
    "whats on the screen",
    "what is this",
    "what's this",
    "whats this",
    "what do you think about this",
    "what do you think of this",
    "what do you think about that",
    "what do you think of that",
    "is this true",
    "is that true",
    "fact check this",
    "fact-check this",
    "verify this",
    "explain this post",
    "explain this page",
    "explain this article",
    "explain this email",
    "explain this code",
    "explain this chart",
    "explain this image",
    "explain this",
    "summarize this page",
    "summarize this post",
    "summarize this article",
    "summarize this email",
    "summarize this thread",
    "summarize what's on",
    "summarize whats on",
    "read this",
    "what am i looking at",
    "what are we looking at",
    "react to this",
    "give me your take on this",
    "your take on this",
    "thoughts on this",
    "opinion on this",
    "who posted this",
    "who wrote this",
    "who is this",
    "who's this",
    "whos this",
    "what is happening here",
    "what's happening here",
    "whats happening here",
    "check this out",
    "take a look at this",
    "look at this",
    "what does this error mean",
    "what does this mean",
    "look this up",
    "look that up",
    "look on the screen",
)

_EXTRA_SCREEN_VISUAL_PHRASES: tuple[str, ...] = (
    "on my screen",
    "on the screen",
)

_SEARCH_WRAPPER_RE = re.compile(
    r"^\s*(?:please\s+)?(?:search\s+(?:google\s+)?for|search\s+for|search|google|look\s+up|find)\b[:,\-\s]*",
    re.IGNORECASE,
)
_TRAILING_SEARCH_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")
_TRAILING_SENTENCE_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")

_BROWSER_TITLE_RE = re.compile(
    r"\b(?:chrome|edge|firefox|brave|opera|vivaldi|arc|chromium|browser)\b",
    re.IGNORECASE,
)
_X_TITLE_SITE_RE = re.compile(r"(?:\btwitter\b|(?:^|[\s\-|–—/])x(?:\s*[\-|–—/]|$)|\bon\s+x\b)", re.IGNORECASE)

_COMPOUND_CONNECTOR_RE = re.compile(r"\b(?:and|then)\b", re.IGNORECASE)
_MULTI_STEP_AFTER_SEARCH_RE = re.compile(
    r"\b(?:and|then)\s+(?:press|hit|click|open|close|type|paste|scroll|copy)\b",
    re.IGNORECASE,
)
_FAST_FIND_ON_PAGE_RE = re.compile(
    r"^(?:find\s+(?:on|in)\s+(?:this\s+|the\s+)?page|search\s+(?:on|in)\s+(?:this\s+|the\s+)?page\s+(?:for\s+)?)(.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_GOOGLE_RE = re.compile(
    r"^(?:search\s+(?:on\s+)?google\s+(?:for\s+)?)(.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_GOOGLE_SUFFIX_RE = re.compile(
    r"^(?:search\s+(?:for\s+)?|look\s+up\s+|find\s+)(.+?)\s+on\s+google$",
    re.IGNORECASE,
)
_SITE_ALT = "|".join(
    re.escape(k) for k in sorted(_SITE_NAME_ALIASES.keys(), key=len, reverse=True)
)
_FAST_SEARCH_SITE_PREFIX_RE = re.compile(
    rf"^search\s+(?P<site>{_SITE_ALT})\s+(?:for\s+)?(?P<q>.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_ON_SITE_SUFFIX_RE = re.compile(
    rf"^(?:search\s+(?:for\s+)?|look\s+up\s+|find\s+)(?P<q>.+?)\s+on\s+(?P<site>{_SITE_ALT})$",
    re.IGNORECASE,
)
_FAST_GENERIC_SEARCH_RE = re.compile(
    r"^(?:search\s+for|search|google|look\s+up)\s+(.+)$",
    re.IGNORECASE,
)
_FAST_GENERIC_FIND_RE = re.compile(
    r"^find\s+(.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_WEB_RE = re.compile(
    r"^(?:search\s+for|google)\s+(.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_YOUTUBE_RE = re.compile(
    r"^search\s+youtube\s+(?:for\s+)?(.+)$",
    re.IGNORECASE,
)
_FAST_SEARCH_SCHOLAR_RE = re.compile(
    r"^search\s+(?:google\s+)?scholar\s+(?:for\s+)?(.+)$",
    re.IGNORECASE,
)
_FAST_OPEN_MAPS_RE = re.compile(
    r"^(?:open|search)\s+(?:google\s+)?maps\s+(?:for\s+)?(.+)$",
    re.IGNORECASE,
)
_FAST_FOCUS_WINDOW_RE = re.compile(
    r"^(?:switch\s+to|focus(?:\s+on)?|bring\s+up)\s+(.+)$",
    re.IGNORECASE,
)
_FAST_GO_TO_SITE_RE = re.compile(
    r"^(?:go\s+to|visit|navigate\s+to)\s+(.+)$",
    re.IGNORECASE,
)
_FAST_TRANSLATE_RE = re.compile(
    r"^translate(?:\s+(?:this|that|it|selection))?\s+(?:in)?to\s+([a-zA-Z][a-zA-Z\s\-]{1,30})$",
    re.IGNORECASE,
)
_FAST_OPEN_APP_RE = re.compile(
    r"^(?:open|launch)\s+([^\s]+(?:\s+[^\s]+){0,2})$",
    re.IGNORECASE,
)
_FIND_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "the ",
    "out ",
    "my notes",
    "a way ",
    "me ",
)
_LOOK_UP_EXCLUDED_TARGETS: frozenset[str] = frozenset({"this", "that", "it"})
_COMPOUND_CLAUSE1_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "i ",
    "we ",
    "he ",
    "she ",
    "they ",
    "you ",
    "please ",
    "it ",
    "this ",
    "that ",
)
_SCREENSHOT_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
_WORD_EXTENSIONS: frozenset[str] = frozenset({".doc", ".docx", ".rtf", ".odt"})
_IGNORED_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset({".tmp", ".crdownload", ".part", ".opdownload"})

_FAST_EXACT_COMMANDS: dict[str, tuple[ActionStep, ...]] = {
    "select all and copy": (ActionStep("select_all_copy"),),
    "close tab": (ActionStep("close_tab"),),
    "close this tab": (ActionStep("close_tab"),),
    "close the tab": (ActionStep("close_tab"),),
    "reopen tab": (ActionStep("reopen_tab"),),
    "reopen that tab": (ActionStep("reopen_tab"),),
    "new tab": (ActionStep("new_tab"),),
    "next tab": (ActionStep("next_tab"),),
    "previous tab": (ActionStep("prev_tab"),),
    "prev tab": (ActionStep("prev_tab"),),
    "go back": (ActionStep("go_back"),),
    "go forward": (ActionStep("go_forward"),),
    "scroll down": (ActionStep("scroll_down"),),
    "scroll up": (ActionStep("scroll_up"),),
    "zoom in": (ActionStep("zoom_in"),),
    "zoom out": (ActionStep("zoom_out"),),
    "close window": (ActionStep("close_window"),),
    "close this window": (ActionStep("close_window"),),
    "maximize": (ActionStep("maximize_window"),),
    "maximize window": (ActionStep("maximize_window"),),
    "minimize": (ActionStep("minimize_window"),),
    "minimize window": (ActionStep("minimize_window"),),
    "pause video": (ActionStep("yt_toggle_play"),),
    "resume video": (ActionStep("yt_toggle_play"),),
    "play video": (ActionStep("yt_toggle_play"),),
    "skip ahead": (ActionStep("yt_seek_forward"),),
    "rewind": (ActionStep("yt_seek_backward"),),
    "rewind video": (ActionStep("yt_seek_backward"),),
    "full screen": (ActionStep("yt_fullscreen"),),
    "fullscreen": (ActionStep("yt_fullscreen"),),
    "mute video": (ActionStep("yt_mute"),),
    "unmute video": (ActionStep("yt_mute"),),
    "scratch that": (ActionStep("scratch_that"),),
    "delete last sentence": (ActionStep("scratch_that"),),
    "delete that last sentence": (ActionStep("scratch_that"),),
    "new line": (ActionStep("new_line"),),
    "newline": (ActionStep("new_line"),),
    "new paragraph": (ActionStep("new_paragraph"),),
    "select all": (ActionStep("select_all"),),
    "send it": (ActionStep("press_enter"),),
    "press enter": (ActionStep("press_enter"),),
    "hit enter": (ActionStep("press_enter"),),
    "hit send": (ActionStep("press_enter"),),
    "press escape": (ActionStep("press_escape"),),
    "hit escape": (ActionStep("press_escape"),),
    "undo": (ActionStep("undo"),),
    "undo that": (ActionStep("undo"),),
    "refresh": (ActionStep("refresh_page"),),
    "reload page": (ActionStep("refresh_page"),),
    "refresh page": (ActionStep("refresh_page"),),
    "copy link": (ActionStep("copy_url"),),
    "copy url": (ActionStep("copy_url"),),
    "open browser": (ActionStep("open_browser"),),
    "open my browser": (ActionStep("open_browser"),),
    "open the browser": (ActionStep("open_browser"),),
    "open web browser": (ActionStep("open_browser"),),
    "open default browser": (ActionStep("open_browser"),),
    "launch browser": (ActionStep("open_browser"),),
    "launch my browser": (ActionStep("open_browser"),),
    "new blank document": (ActionStep("new_blank_document"),),
    "open a new blank document": (ActionStep("new_blank_document"),),
    "create a new blank document": (ActionStep("new_blank_document"),),
    "new word document": (ActionStep("new_blank_document"),),
    "new folder": (ActionStep("new_folder"),),
    "create new folder": (ActionStep("new_folder"),),
    "create a new folder": (ActionStep("new_folder"),),
    "make a new folder": (ActionStep("new_folder"),),
    "snap left": (ActionStep("snap_left"),),
    "snap window left": (ActionStep("snap_left"),),
    "snap to the left": (ActionStep("snap_left"),),
    "snap right": (ActionStep("snap_right"),),
    "snap window right": (ActionStep("snap_right"),),
    "snap to the right": (ActionStep("snap_right"),),
    "clipboard history": (ActionStep("clipboard_history"),),
    "open clipboard history": (ActionStep("clipboard_history"),),
    "show clipboard history": (ActionStep("clipboard_history"),),
    "take a screenshot": (ActionStep("take_screenshot"),),
    "take screenshot": (ActionStep("take_screenshot"),),
    "screenshot": (ActionStep("take_screenshot"),),
    "snip screen": (ActionStep("take_screenshot"),),
    "polish that": (ActionStep("polish_text"),),
    "polish this": (ActionStep("polish_text"),),
    "polish the text": (ActionStep("polish_text"),),
    "polish text": (ActionStep("polish_text"),),
    "polish my text": (ActionStep("polish_text"),),
    "polish dictation": (ActionStep("polish_text"),),
    "polish the dictation": (ActionStep("polish_text"),),
    "polish my dictation": (ActionStep("polish_text"),),
    "polish paragraph": (ActionStep("polish_text"),),
    "polish the paragraph": (ActionStep("polish_text"),),
    "polish my paragraph": (ActionStep("polish_text"),),
    "polish whole paragraph": (ActionStep("polish_text"),),
    "polish the whole paragraph": (ActionStep("polish_text"),),
    "polish all": (ActionStep("polish_text"),),
    "polish all of that": (ActionStep("polish_text"),),
    "polish the whole thing": (ActionStep("polish_text"),),
    "polish everything": (ActionStep("polish_text"),),
    "fix grammar": (ActionStep("polish_text"),),
    "fix the grammar": (ActionStep("polish_text"),),
    "fix my grammar": (ActionStep("polish_text"),),
    "clean up grammar": (ActionStep("polish_text"),),
    "minimize all": (ActionStep("minimize_all"),),
    "minimize all windows": (ActionStep("minimize_all"),),
    "show desktop": (ActionStep("minimize_all"),),
    "mute": (ActionStep("mute_toggle"),),
    "unmute": (ActionStep("mute_toggle"),),
    "mute audio": (ActionStep("mute_toggle"),),
    "mute toggle": (ActionStep("mute_toggle"),),
    "toggle mute": (ActionStep("mute_toggle"),),
    "volume up": (ActionStep("volume_up"),),
    "turn up volume": (ActionStep("volume_up"),),
    "turn volume up": (ActionStep("volume_up"),),
    "increase volume": (ActionStep("volume_up"),),
    "louder": (ActionStep("volume_up"),),
    "volume down": (ActionStep("volume_down"),),
    "turn down volume": (ActionStep("volume_down"),),
    "turn volume down": (ActionStep("volume_down"),),
    "decrease volume": (ActionStep("volume_down"),),
    "quieter": (ActionStep("volume_down"),),
    "read this": (ActionStep("read_aloud"),),
    "read selection": (ActionStep("read_aloud"),),
    "read selected text": (ActionStep("read_aloud"),),
    "read this aloud": (ActionStep("read_aloud"),),
    "read that aloud": (ActionStep("read_aloud"),),
    "open downloads": (ActionStep("open_folder", "downloads"),),
    "downloads folder": (ActionStep("open_folder", "downloads"),),
    "open desktop": (ActionStep("open_folder", "desktop"),),
    "desktop folder": (ActionStep("open_folder", "desktop"),),
    "open documents": (ActionStep("open_folder", "documents"),),
    "documents folder": (ActionStep("open_folder", "documents"),),
    "open latest screenshot": (ActionStep("open_latest_screenshot"),),
    "open last screenshot": (ActionStep("open_latest_screenshot"),),
    "show latest screenshot": (ActionStep("open_latest_screenshot"),),
    "open latest download": (ActionStep("open_latest_file", "download"),),
    "open last download": (ActionStep("open_latest_file", "download"),),
    "open latest pdf": (ActionStep("open_latest_file", "pdf"),),
    "open last pdf": (ActionStep("open_latest_file", "pdf"),),
    "open latest image": (ActionStep("open_latest_file", "image"),),
    "open last image": (ActionStep("open_latest_file", "image"),),
    "open latest picture": (ActionStep("open_latest_file", "image"),),
    "open latest word doc": (ActionStep("open_latest_file", "word"),),
    "open latest word document": (ActionStep("open_latest_file", "word"),),
    "open latest doc": (ActionStep("open_latest_file", "word"),),
    "save this to notes": (ActionStep("save_selection_to_notes"),),
    "save selection to notes": (ActionStep("save_selection_to_notes"),),
    "save that to notes": (ActionStep("save_selection_to_notes"),),
    "add this to notes": (ActionStep("save_selection_to_notes"),),
    "lock computer": (ActionStep("lock_screen"),),
    "lock screen": (ActionStep("lock_screen"),),
    "lock my computer": (ActionStep("lock_screen"),),
    "brightness up": (ActionStep("brightness_up"),),
    "increase brightness": (ActionStep("brightness_up"),),
    "turn up brightness": (ActionStep("brightness_up"),),
    "brightness down": (ActionStep("brightness_down"),),
    "decrease brightness": (ActionStep("brightness_down"),),
    "turn down brightness": (ActionStep("brightness_down"),),
    "repeat that": (ActionStep("repeat_last"),),
    "say that again": (ActionStep("repeat_last"),),
    "repeat last": (ActionStep("repeat_last"),),
    "summarize this": (ActionStep("clipboard_transform", "Summarize this"),),
    "summarize that": (ActionStep("clipboard_transform", "Summarize this"),),
    "make this concise": (ActionStep("clipboard_transform", "Make this concise"),),
    "make that concise": (ActionStep("clipboard_transform", "Make this concise"),),
    "make it concise": (ActionStep("clipboard_transform", "Make this concise"),),
    "turn into bullet points": (ActionStep("clipboard_transform", "Turn into bullet points"),),
    "turn this into bullet points": (ActionStep("clipboard_transform", "Turn into bullet points"),),
    "turn that into bullet points": (ActionStep("clipboard_transform", "Turn into bullet points"),),
    "convert to bullet points": (ActionStep("clipboard_transform", "Turn into bullet points"),),
    "make bullet points": (ActionStep("clipboard_transform", "Turn into bullet points"),),
}

_EXCLUDED_OPEN_APP_TARGETS: frozenset[str] = frozenset(
    {
        "browser",
        "my browser",
        "the browser",
        "web browser",
        "default browser",
        "new tab",
        "a new tab",
        "another tab",
    }
)

_FILLER_PHRASES_RE = re.compile(
    r"\b(?:can\s+you|could\s+you|would\s+you|for\s+me|please)\b",
    re.IGNORECASE,
)
# Do NOT strip "that" — "polish that" / "fix that" uses "that" as a target word.
_FILLER_WORDS: frozenset[str] = frozenset(
    {"my", "the", "a", "an", "this", "just", "to", "current"}
)
_ALLOWED_PREFIX_BEFORE_VERB: frozenset[str] = frozenset(
    {"open", "make", "create", "go", "skip", "put", "switch", "window"}
)

_KEYWORD_PAIR_RULES: tuple[tuple[frozenset[str], frozenset[str], ActionStep], ...] = (
    (frozenset({"new", "blank"}), frozenset({"doc", "document"}), ActionStep("new_blank_document")),
    (frozenset({"new"}), frozenset({"folder"}), ActionStep("new_folder")),
    (frozenset({"close", "shut"}), frozenset({"tab"}), ActionStep("close_tab")),
    (frozenset({"reopen", "restore"}), frozenset({"tab"}), ActionStep("reopen_tab")),
    (frozenset({"new", "open"}), frozenset({"tab"}), ActionStep("new_tab")),
    (frozenset({"open", "launch", "start"}), frozenset({"browser", "web", "internet"}), ActionStep("open_browser")),
    (frozenset({"open", "launch", "start"}), frozenset({"whatsapp"}), ActionStep("open_app", "whatsapp")),
    (frozenset({"open", "launch", "start"}), frozenset({"word", "doc", "document"}), ActionStep("open_app", "word")),
    (frozenset({"open", "launch", "start"}), frozenset({"excel", "spreadsheet"}), ActionStep("open_app", "excel")),
    (frozenset({"snap", "move"}), frozenset({"left"}), ActionStep("snap_left")),
    (frozenset({"snap", "move"}), frozenset({"right"}), ActionStep("snap_right")),
    (frozenset({"polish", "fix", "improve"}), frozenset({"grammar", "that", "text", "paragraph", "all", "everything"}), ActionStep("polish_text")),
    (frozenset({"pause", "play", "resume", "stop"}), frozenset({"music", "song", "track", "audio", "spotify", "playback"}), ActionStep("media_play_pause")),
    (frozenset({"next", "skip"}), frozenset({"song", "track", "music"}), ActionStep("media_next_track")),
    (frozenset({"previous", "prev", "last", "back"}), frozenset({"song", "track", "music"}), ActionStep("media_prev_track")),
    (frozenset({"minimize", "hide"}), frozenset({"all", "everything", "desktop"}), ActionStep("minimize_all")),
    (frozenset({"volume", "turn", "increase", "raise"}), frozenset({"up", "louder"}), ActionStep("volume_up")),
    (frozenset({"volume", "turn", "decrease", "lower"}), frozenset({"down", "quieter"}), ActionStep("volume_down")),
    (frozenset({"mute", "unmute"}), frozenset({"audio", "sound", "volume", "mic", "computer"}), ActionStep("mute_toggle")),
    (frozenset({"open", "show"}), frozenset({"downloads"}), ActionStep("open_folder", "downloads")),
    (frozenset({"open", "show"}), frozenset({"desktop"}), ActionStep("open_folder", "desktop")),
    (frozenset({"open", "show"}), frozenset({"documents"}), ActionStep("open_folder", "documents")),
    (frozenset({"open", "show"}), frozenset({"screenshot"}), ActionStep("open_latest_screenshot")),
)


def _match_keyword_pair_fast_route(normalized: str) -> list[ActionStep] | None:
    """Match verb + target keyword pairs with strict dictation false-positive guards."""
    raw_words = normalized.split()
    if not raw_words or len(raw_words) > 9:
        return None
    if " and " in f" {normalized} ":
        return None

    stripped = _FILLER_PHRASES_RE.sub(" ", normalized)
    core_words = stripped.split()
    filtered_words = [w for w in core_words if w not in _FILLER_WORDS]
    if len(filtered_words) < 2 or len(filtered_words) > 4:
        return None

    for verbs, targets, step in _KEYWORD_PAIR_RULES:
        verb_idx: int | None = None
        for idx, word in enumerate(filtered_words):
            if word in verbs:
                verb_idx = idx
                break
        if verb_idx is None:
            continue

        # Block short dictation sentences like "this is a new folder" or "I bought a new tab".
        if verb_idx == 1 and filtered_words[0] not in _ALLOWED_PREFIX_BEFORE_VERB:
            continue
        if verb_idx > 1:
            continue

        has_target_after = any(w in targets for w in filtered_words[verb_idx + 1 :])
        if not has_target_after:
            continue

        matched_verb = filtered_words[verb_idx]
        try:
            core_verb_idx = core_words.index(matched_verb)
        except ValueError:
            core_verb_idx = verb_idx

        if len(core_words) <= 6 or core_verb_idx < 2:
            return [ActionStep(step.type, step.value)]

    return None


def _normalize_app_name_raw(text: str) -> str:
    """Normalize common speech-split app names while preserving user casing otherwise."""
    return _WHATS_APP_SPLIT_RE.sub("whatsapp", text.strip())


def _normalize_text(text: str) -> str:
    """Lowercase, normalize app aliases like 'whats app', and strip punctuation."""
    replaced = _WHATS_APP_SPLIT_RE.sub("whatsapp", text.lower())
    cleaned = re.sub(r"[^\w\s]", " ", replaced)
    return " ".join(cleaned.split())


def _clean_raw_utterance(text: str) -> str:
    """Collapse whitespace and strip trailing punctuation while preserving case."""
    collapsed = " ".join(text.strip().split())
    return _TRAILING_SENTENCE_PUNCT_RE.sub("", collapsed).strip()


def strip_search_wrapper(query: str) -> str:
    """Strip leading search wrapper verbs and trailing punctuation from a query."""
    if not isinstance(query, str):
        return ""
    stripped = _SEARCH_WRAPPER_RE.sub("", query.strip(), count=1)
    stripped = _TRAILING_SEARCH_PUNCT_RE.sub("", stripped)
    return " ".join(stripped.split())


def get_foreground_window_info() -> tuple[str, str]:
    """Return ``(process_name, window_title)`` for the active foreground window (<1ms)."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return "", ""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "", ""

        title = ""
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length > 0:
            title_buf = ctypes.create_unicode_buffer(length + 1)
            copied = int(user32.GetWindowTextW(hwnd, title_buf, length + 1))
            if copied > 0:
                title = title_buf.value

        process_name = ""
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value:
            proc_handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if proc_handle:
                try:
                    buf_size = ctypes.c_ulong(512)
                    path_buf = ctypes.create_unicode_buffer(buf_size.value)
                    if kernel32.QueryFullProcessImageNameW(
                        proc_handle, 0, path_buf, ctypes.byref(buf_size)
                    ):
                        process_name = os.path.basename(path_buf.value)
                finally:
                    kernel32.CloseHandle(proc_handle)

        return process_name, title
    except Exception:
        logger.debug("get_foreground_window_info lookup failed.", exc_info=True)
        return "", ""


def is_browser_window_title(window_title: str) -> bool:
    """Return True if window_title appears to belong to a web browser."""
    if not window_title or not isinstance(window_title, str):
        return False
    return bool(_BROWSER_TITLE_RE.search(window_title))


def is_browser_context(window_title: str, process_name: str = "") -> bool:
    """Return True if either the foreground process name or title identifies a browser."""
    proc = (process_name or "").strip().lower()
    if proc in _BROWSER_PROCESS_NAMES:
        return True
    return is_browser_window_title(window_title)


def is_word_context(window_title: str, process_name: str = "") -> bool:
    """Return True if Microsoft Word is the active foreground window."""
    proc = (process_name or "").strip().lower()
    if proc:
        return proc == "winword.exe"
    return bool(re.search(r"\bword\b", (window_title or "").lower()))


def is_office_context(window_title: str, process_name: str = "") -> bool:
    """Return True if a Microsoft Office application is the active foreground window."""
    proc = (process_name or "").strip().lower()
    if proc in _OFFICE_PROCESS_NAMES:
        return True
    return is_word_context(window_title, process_name)


def detect_active_browser_site(window_title: str, process_name: str = "") -> str | None:
    """Detect the active website key from a browser window title, or return None."""
    if not is_browser_context(window_title, process_name):
        return None
    title_l = (window_title or "").strip().lower()
    if not title_l:
        return None
    if "google scholar" in title_l or "scholar.google" in title_l:
        return "scholar"
    if "google maps" in title_l or "maps.google" in title_l:
        return "maps"
    if "google drive" in title_l or "drive.google" in title_l:
        return "drive"
    for keyword, site_key in (
        ("youtube", "youtube"),
        ("github", "github"),
        ("reddit", "reddit"),
        ("wikipedia", "wikipedia"),
        ("amazon", "amazon"),
    ):
        if keyword in title_l:
            return site_key
    if _X_TITLE_SITE_RE.search(title_l):
        return "x"
    return None


def build_site_search_url(site_key: str, query: str) -> str:
    """Construct the canonical search URL for a supported site key and query."""
    key = _SITE_NAME_ALIASES.get((site_key or "").strip().lower(), (site_key or "").strip().lower())
    entry = SITE_SEARCH_URLS.get(key) or SITE_SEARCH_URLS["google"]
    _label, template = entry
    cleaned = (query or "").strip()
    return template.format(
        q=urllib.parse.quote_plus(cleaned),
        q_path=urllib.parse.quote(cleaned, safe=""),
    )


def detect_desktop_search_app(
    process_name: str,
    window_title: str = "",
) -> tuple[list[str], bool, str] | None:
    """Return ``(hotkey, press_enter, label)`` for supported desktop apps, else None."""
    proc = (process_name or "").strip().lower()
    if proc in DESKTOP_APP_SEARCH_HOTKEYS:
        hotkey, press_enter, label = DESKTOP_APP_SEARCH_HOTKEYS[proc]
        return (list(hotkey), press_enter, label)
    if not proc and window_title:
        title_l = window_title.lower()
        for hint, mapped_proc in _DESKTOP_APP_TITLE_HINTS:
            if hint in title_l:
                hotkey, press_enter, label = DESKTOP_APP_SEARCH_HOTKEYS[mapped_proc]
                return (list(hotkey), press_enter, label)
    return None


def _normalize_spoken_url_or_domain(raw_target: str) -> str | None:
    """Convert a known site name or spoken domain (e.g. 'example dot com') into an https URL."""
    cleaned = (raw_target or "").strip().strip(".!?,;:")
    if not cleaned:
        return None
    norm = _normalize_text(cleaned)
    if norm in _KNOWN_WEBSITES:
        return _KNOWN_WEBSITES[norm]
    if re.search(r"\bdot\b", cleaned, re.IGNORECASE):
        collapsed = re.sub(r"\s+\bdot\b\s+", ".", cleaned, flags=re.IGNORECASE)
        collapsed = collapsed.replace(" ", "")
        if _SPOKEN_DOMAIN_RE.match(collapsed):
            return collapsed if collapsed.lower().startswith(("http://", "https://")) else f"https://{collapsed}"
    if " " not in cleaned and _SPOKEN_DOMAIN_RE.match(cleaned):
        return cleaned if cleaned.lower().startswith(("http://", "https://")) else f"https://{cleaned}"
    return None


def _parse_windows_browser_command(raw_command: str, url: str) -> list[str] | None:
    """Parse a Windows shell open command string into an argv list for ``url``."""
    cmd_str = (raw_command or "").strip()
    if not cmd_str:
        return None
    try:
        tokens = shlex.split(cmd_str, posix=False)
    except ValueError:
        tokens = []
    if not tokens:
        return None

    exe = tokens[0].strip().strip('"')
    if not exe:
        return None
    if not Path(exe).is_file():
        return None

    replaced = False
    argv: list[str] = [exe]
    for tok in tokens[1:]:
        cleaned = tok.strip()
        if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
            cleaned = cleaned[1:-1]
        if "%1" in cleaned:
            argv.append(cleaned.replace("%1", url))
            replaced = True
        elif cleaned in ("%*", "%L", "%l"):
            argv.append(url)
            replaced = True
        else:
            argv.append(cleaned)
    if not replaced:
        argv.append(url)
    return argv


def resolve_windows_default_browser_command(url: str) -> list[str] | None:
    """Resolve the Windows default browser executable + args from UserChoice ProgId."""
    if sys.platform != "win32" or winreg is None:
        return None
    for scheme in ("https", "http"):
        subkey = rf"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\{scheme}\UserChoice"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                prog_id, _ = winreg.QueryValueEx(key, "ProgId")
            prog_id_str = str(prog_id or "").strip()
            if not prog_id_str:
                continue
            cmd_key = rf"{prog_id_str}\shell\open\command"
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, cmd_key) as ckey:
                raw_cmd, _ = winreg.QueryValueEx(ckey, "")
            argv = _parse_windows_browser_command(str(raw_cmd or ""), url)
            if argv:
                logger.info(
                    "Resolved Windows default browser via %s UserChoice ProgId=%r -> %s",
                    scheme,
                    prog_id_str,
                    argv[0],
                )
                return argv
        except OSError:
            continue
        except Exception:
            logger.debug("Failed resolving default browser for scheme=%s", scheme, exc_info=True)
    return None


def _default_browser_opener(url: str) -> None:
    """Open ``url`` using the Windows default browser UserChoice, falling back to webbrowser."""
    if sys.platform == "win32":
        argv = resolve_windows_default_browser_command(url)
        if argv:
            try:
                subprocess.Popen(argv)
                return
            except OSError as exc:
                logger.warning("Default browser Popen %r failed (%s); falling back to webbrowser.open", argv, exc)
    webbrowser.open(url)


def resolve_windows_app_path(exe_name: str) -> str | None:
    """Look up an executable path from Windows ``App Paths`` registry keys."""
    if sys.platform != "win32" or winreg is None:
        return None
    key_name = exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"
    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{key_name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "")
            candidate = str(value or "").strip().strip('"')
            if candidate and Path(candidate).is_file():
                return candidate
        except OSError:
            continue
        except Exception:
            logger.debug("App Paths lookup failed for %s", key_name, exc_info=True)
    return None


def _default_process_launcher(args: list[str], *, creationflags: int = 0) -> Any:
    """Spawn a subprocess cleanly on Windows with optional creation flags."""
    if sys.platform == "win32" and creationflags:
        return subprocess.Popen(args, creationflags=creationflags)
    return subprocess.Popen(args)


_FAST_SCREEN_COPY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(normalized_phrase)}\b"))
    for phrase in _FAST_SCREEN_COPY_RAW_PHRASES
    if (normalized_phrase := _normalize_text(phrase))
)

_FAST_HIGHLIGHT_SCREEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(normalized_phrase)}\b"))
    for phrase in _FAST_HIGHLIGHT_SCREEN_RAW_PHRASES
    if (normalized_phrase := _normalize_text(phrase))
)

_FAST_SCREEN_QUESTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(normalized_phrase)}\b"))
    for phrase in _FAST_SCREEN_QUESTION_RAW_PHRASES
    if (normalized_phrase := _normalize_text(phrase))
)

_EXTRA_SCREEN_VISUAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(normalized_phrase)}\b"))
    for phrase in _EXTRA_SCREEN_VISUAL_PHRASES
    if (normalized_phrase := _normalize_text(phrase))
)

_BARGE_IN_STOP_PATTERN = re.compile(r"\bstop talking\b")


def is_barge_in_stop(transcript: str) -> bool:
    """Return True if transcript asks the assistant to stop speaking."""
    normalized = _normalize_text(transcript)
    if not normalized:
        return False
    return bool(_BARGE_IN_STOP_PATTERN.search(normalized))


def classify_fast_visual_intent(transcript: str) -> str | None:
    """Zero-API pre-check splitting visual queries into ``screen_copy``, ``screen_question``, or ``highlight_screen``."""
    normalized = _normalize_text(transcript)
    if not normalized:
        return None
    for phrase, pattern in _FAST_SCREEN_COPY_PATTERNS:
        if pattern.search(normalized):
            logger.info(
                "Fast visual pre-check matched screen_copy phrase=%r for transcript=%r",
                phrase,
                transcript,
            )
            return "screen_copy"
    for phrase, pattern in _FAST_SCREEN_QUESTION_PATTERNS:
        if pattern.search(normalized):
            logger.info(
                "Fast visual pre-check matched screen_question phrase=%r for transcript=%r",
                phrase,
                transcript,
            )
            return "screen_question"
    for phrase, pattern in _FAST_HIGHLIGHT_SCREEN_PATTERNS:
        if pattern.search(normalized):
            logger.info(
                "Fast visual pre-check matched highlight_screen phrase=%r for transcript=%r",
                phrase,
                transcript,
            )
            return "highlight_screen"
    return None


def is_fast_highlight_screen(transcript: str) -> bool:
    """Return True if transcript is an obvious UI locate/highlight request."""
    return classify_fast_visual_intent(transcript) == "highlight_screen"


def is_fast_screen_question(transcript: str) -> bool:
    """Return True if transcript is an obvious screen reading/explanation/lookup query."""
    return classify_fast_visual_intent(transcript) == "screen_question"


def is_highlight_intent(transcript: str) -> bool:
    """Return True if transcript expresses any visual screen request (highlight or question)."""
    if classify_fast_visual_intent(transcript) is not None:
        return True
    normalized = _normalize_text(transcript)
    if not normalized:
        return False
    for phrase, pattern in _EXTRA_SCREEN_VISUAL_PATTERNS:
        if pattern.search(normalized):
            logger.info("Highlight intent matched phrase=%r for transcript=%r", phrase, transcript)
            return True
    logger.debug("Highlight intent did not match transcript=%r", transcript)
    return False


def _default_start_menu_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    for env_key in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(env_key, "").strip()
        if base:
            dirs.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return tuple(dirs)


class StartMenuAppIndex:
    """Thread-safe, scan-once index of Windows Start Menu .lnk shortcuts."""

    def __init__(self, search_dirs: tuple[Path, ...] | None = None) -> None:
        self._search_dirs: tuple[Path, ...] = (
            search_dirs if search_dirs is not None else _default_start_menu_dirs()
        )
        self._lock = threading.Lock()
        self._built = False
        self._warming = False
        self._exact: dict[str, Path] = {}
        self._entries: list[tuple[str, frozenset[str], Path]] = []
        self._query_cache: dict[str, Path | None] = {}

    def build_index(self) -> int:
        """Scan configured Start Menu directories once and cache shortcut mappings."""
        exact: dict[str, Path] = {}
        entries: list[tuple[str, frozenset[str], Path]] = []
        for directory in self._search_dirs:
            try:
                if not directory.exists() or not directory.is_dir():
                    continue
                for lnk_path in directory.rglob("*.lnk"):
                    norm = _normalize_text(lnk_path.stem)
                    if not norm:
                        continue
                    exact.setdefault(norm, lnk_path)
                    entries.append((norm, frozenset(norm.split()), lnk_path))
            except OSError as exc:
                logger.warning("StartMenuAppIndex: failed scanning %s: %s", directory, exc)

        # Prefer shorter names for prefix/word fallback ties.
        entries.sort(key=lambda item: (item[0].startswith("uninstall"), len(item[0]), item[0]))

        with self._lock:
            self._exact = exact
            self._entries = entries
            self._query_cache.clear()
            self._built = True
            self._warming = False

        logger.info("StartMenuAppIndex: indexed %d Start Menu shortcuts", len(exact))
        return len(exact)

    @property
    def count(self) -> int:
        """Return the number of indexed Start Menu shortcuts."""
        with self._lock:
            return len(self._exact)

    def start_warmup(self) -> None:
        """Trigger a single background daemon scan if the index has not been built yet."""
        with self._lock:
            if self._built or self._warming:
                return
            self._warming = True

        def _worker() -> None:
            try:
                self.build_index()
            except Exception:
                logger.exception("StartMenuAppIndex background warm-up failed")
                with self._lock:
                    self._warming = False

        thread = threading.Thread(target=_worker, name="start-menu-index-warmup", daemon=True)
        thread.start()

    def _ensure_built(self) -> None:
        if self._built:
            return
        with self._lock:
            if self._built:
                return
        self.build_index()

    def lookup(self, app_name: str) -> Path | None:
        """Look up a shortcut by app name using O(1) exact dict + cached prefix/word match."""
        norm = _normalize_text(app_name)
        if not norm:
            return None

        self._ensure_built()

        exact_hit = self._exact.get(norm)
        if exact_hit is not None:
            return exact_hit

        with self._lock:
            if norm in self._query_cache:
                return self._query_cache[norm]

            match: Path | None = None
            query_tokens = frozenset(norm.split())
            prefix_word_match: Path | None = None
            prefix_match: Path | None = None
            word_match: Path | None = None

            for entry_norm, entry_tokens, path in self._entries:
                if entry_norm.startswith("uninstall"):
                    continue
                if prefix_word_match is None and entry_norm.startswith(f"{norm} "):
                    prefix_word_match = path
                    break
                if prefix_match is None and entry_norm.startswith(norm):
                    prefix_match = path
                if word_match is None and query_tokens.issubset(entry_tokens):
                    word_match = path

            match = prefix_word_match or prefix_match or word_match
            if match is None:
                candidates = [
                    entry_norm
                    for entry_norm, _tokens, _path in self._entries
                    if not entry_norm.startswith("uninstall")
                ]
                close = difflib.get_close_matches(norm, candidates, n=1, cutoff=0.72)
                if close:
                    match = self._exact.get(close[0])
            self._query_cache[norm] = match
            return match


def _resolve_pynput_key(key_name: str, key_enum: object) -> object:
    """Map a normalized key name to a pynput Key enum member or character."""
    normalized = _KEY_ALIASES.get(key_name.strip().lower(), key_name.strip().lower())
    if hasattr(key_enum, normalized):
        return getattr(key_enum, normalized)
    return normalized


def _default_key_sender(keys: list[str]) -> None:
    """Press and release a key combination using pynput after modifiers are released."""
    if not keys:
        return
    from pynput.keyboard import Controller, Key
    from smartflow.typer import _release_stuck_modifiers, wait_for_modifiers_released

    wait_for_modifiers_released()
    controller = Controller()
    _release_stuck_modifiers(controller, Key)
    resolved = [_resolve_pynput_key(k, Key) for k in keys]
    pressed: list[object] = []
    try:
        for key in resolved:
            controller.press(key)
            pressed.append(key)
    finally:
        for key in reversed(pressed):
            controller.release(key)


def _default_media_key_sender(vk_code: int) -> None:
    """Send a Windows virtual media key event, falling back to pynput on non-Windows."""
    if sys.platform == "win32" and hasattr(ctypes, "windll"):
        user32 = ctypes.windll.user32
        user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY, 0)
        user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP, 0)
        return
    fallback = _MEDIA_VK_FALLBACK_KEYS.get(vk_code)
    if fallback:
        _default_key_sender([fallback])


def _default_scroll_sender(delta: int) -> None:
    """Scroll vertically using pynput mouse, falling back to Page Up/Down."""
    try:
        from pynput.mouse import Controller

        Controller().scroll(0, delta)
    except Exception as exc:
        fallback_key = "page_down" if delta < 0 else "page_up"
        logger.warning("Mouse scroll failed (%s); falling back to %s", exc, fallback_key)
        _default_key_sender([fallback_key])


def _default_window_minimizer() -> None:
    """Minimize the foreground window via Win32, falling back to Win+Down."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
            user32.ShowWindow.restype = wintypes.BOOL
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
                return
            logger.warning("GetForegroundWindow returned null; falling back to Win+Down")
        except Exception as exc:
            logger.warning("Win32 ShowWindow minimize failed (%s); falling back to Win+Down", exc)
    _default_key_sender(["cmd", "down"])


def _default_window_maximizer() -> None:
    """Maximize the foreground window via Win32, falling back to Win+Up."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
            user32.ShowWindow.restype = wintypes.BOOL
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
                return
            logger.warning("GetForegroundWindow returned null; falling back to Win+Up")
        except Exception as exc:
            logger.warning("Win32 ShowWindow maximize failed (%s); falling back to Win+Up", exc)
    _default_key_sender(["cmd", "up"])


def _default_app_launcher(target: str) -> None:
    """Launch an executable, shortcut path, or URI scheme via the OS shell."""
    if sys.platform == "win32":
        os.startfile(target)  # type: ignore[attr-defined]
        return
    if _URI_SCHEME_RE.match(target):
        webbrowser.open(target)
        return
    subprocess.Popen([target])


def enumerate_visible_windows() -> list[tuple[int, str, str]]:
    """Enumerate visible top-level Windows windows returning ``(hwnd, process_name, title)``."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return []
    from ctypes import wintypes

    results: list[tuple[int, str, str]] = []
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _callback(hwnd: int, _lparam: int) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = int(user32.GetWindowTextLengthW(hwnd))
                if length <= 0:
                    return True
                title_buf = ctypes.create_unicode_buffer(length + 1)
                copied = int(user32.GetWindowTextW(hwnd, title_buf, length + 1))
                if copied <= 0:
                    return True
                title = title_buf.value.strip()
                if not title:
                    return True
                proc_name = ""
                pid = ctypes.c_ulong(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value:
                    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
                    if handle:
                        try:
                            buf_size = ctypes.c_ulong(512)
                            path_buf = ctypes.create_unicode_buffer(buf_size.value)
                            if kernel32.QueryFullProcessImageNameW(
                                handle, 0, path_buf, ctypes.byref(buf_size)
                            ):
                                proc_name = os.path.basename(path_buf.value)
                        finally:
                            kernel32.CloseHandle(handle)
                results.append((int(hwnd), proc_name, title))
            except Exception:
                pass
            return True

        callback = enum_proc_type(_callback)
        user32.EnumWindows(callback, 0)
    except Exception:
        logger.debug("enumerate_visible_windows failed", exc_info=True)
    return results


def find_matching_window(
    target: str,
    windows: Sequence[tuple[int, str, str]] | None = None,
) -> tuple[int, str, str] | None:
    """Find the best matching visible window ``(hwnd, process_name, title)`` for ``target``."""
    norm_target = _normalize_text(target)
    if not norm_target:
        return None
    window_list = list(windows) if windows is not None else enumerate_visible_windows()
    if not window_list:
        return None

    wants_self = "smiley fox" in norm_target
    expected_proc = _WINDOW_PROCESS_ALIASES.get(norm_target, "")
    target_no_ext = expected_proc.removesuffix(".exe") if expected_proc else norm_target

    filtered = [
        win for win in window_list
        if wants_self or "smiley fox assistant" not in win[2].lower()
    ]
    if not filtered:
        return None

    # 1. Exact process name match
    if expected_proc:
        for win in filtered:
            if (win[1] or "").strip().lower() == expected_proc:
                return win

    # 2. Process stem exact or substring match
    for win in filtered:
        proc_stem = os.path.splitext((win[1] or "").strip().lower())[0]
        if proc_stem and (proc_stem == norm_target or proc_stem == target_no_ext):
            return win

    # 3. Window title substring match
    for win in filtered:
        title_norm = _normalize_text(win[2] or "")
        if norm_target in title_norm:
            return win

    # 4. Process stem substring match
    for win in filtered:
        proc_stem = os.path.splitext((win[1] or "").strip().lower())[0]
        if proc_stem and norm_target in proc_stem:
            return win

    # 5. Fuzzy match against process stems and window titles
    candidates: dict[str, tuple[int, str, str]] = {}
    for win in filtered:
        proc_stem = os.path.splitext((win[1] or "").strip().lower())[0]
        if proc_stem:
            candidates.setdefault(proc_stem, win)
        title_norm = _normalize_text(win[2] or "")
        if title_norm:
            candidates.setdefault(title_norm, win)
    close = difflib.get_close_matches(norm_target, list(candidates.keys()), n=1, cutoff=0.72)
    if close:
        return candidates[close[0]]
    return None


def focus_window_by_hwnd(hwnd: int) -> bool:
    """Restore a minimized Win32 window and bring it to the foreground."""
    if not hwnd or sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return False
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        h = wintypes.HWND(int(hwnd))
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)  # SW_RESTORE
        else:
            user32.ShowWindow(h, 5)  # SW_SHOW
        user32.BringWindowToTop(h)
        if user32.SetForegroundWindow(h):
            return True
        # Fallback: attach thread input briefly so Windows permits foreground handoff.
        fg = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            user32.BringWindowToTop(h)
            user32.SetForegroundWindow(h)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return True
    except Exception:
        logger.debug("focus_window_by_hwnd failed for hwnd=%s", hwnd, exc_info=True)
        return False


def _default_window_focuser(target: str) -> tuple[bool, str]:
    """Locate an existing window matching ``target`` and bring it to the foreground."""
    match = find_matching_window(target)
    if match is None:
        return False, ""
    hwnd, _proc, title = match
    if focus_window_by_hwnd(hwnd):
        return True, title
    return False, ""


def _default_screen_locker() -> bool:
    """Lock the Windows workstation safely via user32.LockWorkStation."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return False
    try:
        return bool(ctypes.windll.user32.LockWorkStation())
    except Exception:
        logger.warning("LockWorkStation failed", exc_info=True)
        return False


def _default_brightness_adjuster(delta: int) -> bool:
    """Adjust laptop display brightness via WMI; silently returns False on desktop displays."""
    if sys.platform != "win32":
        return False
    script = (
        "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction Stop | Select-Object -First 1; "
        "$c = [Math]::Max(0, [Math]::Min(100, [int]$m.CurrentBrightness + (" + str(int(delta)) + "))); "
        "$s = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop | Select-Object -First 1; "
        "Invoke-CimMethod -InputObject $s -MethodName WmiSetBrightness -Arguments @{Timeout=1; Brightness=$c} | Out-Null"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script],
            creationflags=_CREATE_NO_WINDOW,
            timeout=3,
            capture_output=True,
        )
        return proc.returncode == 0
    except Exception:
        logger.debug("WMI brightness adjustment unavailable (delta=%d)", delta)
        return False


def format_unmapped_command_hint(command_id: str | None, transcript: str = "") -> str:
    """Return a concise, user-friendly hint when a command cannot be executed."""
    cleaned_cmd = (command_id or "").strip()
    cleaned_transcript = (transcript or "").strip()
    if cleaned_cmd:
        return (
            f"Unsupported command '{cleaned_cmd}'. "
            "Try tab, refresh, scroll, window, or volume commands."
        )
    if cleaned_transcript:
        return (
            f"Couldn't map '{cleaned_transcript}' to a desktop command. "
            "Try tab, refresh, scroll, window, or volume commands."
        )
    return "That command isn't supported yet. Try tab, refresh, scroll, window, or volume commands."


class CommandRouter:
    """Matches spoken transcripts to local zero-API desktop actions."""

    _KEY_COMMANDS: dict[str, tuple[tuple[list[str], ...], str]] = {
        "select all and copy": (
            (["ctrl", "a"], ["ctrl", "c"]),
            "Selected all and copied",
        ),
        "copy link": (
            (["ctrl", "l"], ["ctrl", "c"]),
            "Copied current link",
        ),
        "copy url": (
            (["ctrl", "l"], ["ctrl", "c"]),
            "Copied current URL",
        ),
        "undo that": (
            (["ctrl", "z"],),
            "Undid last action",
        ),
        "new tab": (
            (["ctrl", "t"],),
            "Opened new tab",
        ),
        "close tab": (
            (["ctrl", "w"],),
            "Closed current tab",
        ),
        "reopen tab": (
            (["ctrl", "shift", "t"],),
            "Reopened closed tab",
        ),
        "next tab": (
            (["ctrl", "tab"],),
            "Switched to next tab",
        ),
        "previous tab": (
            (["ctrl", "shift", "tab"],),
            "Switched to previous tab",
        ),
        "prev tab": (
            (["ctrl", "shift", "tab"],),
            "Switched to previous tab",
        ),
        "refresh page": (
            (["f5"],),
            "Refreshed page",
        ),
        "reload page": (
            (["f5"],),
            "Refreshed page",
        ),
        "switch window": (
            (["alt", "tab"],),
            "Switched window",
        ),
        "volume up": (
            (["media_volume_up"],),
            "Increased volume",
        ),
        "volume down": (
            (["media_volume_down"],),
            "Decreased volume",
        ),
        "mute toggle": (
            (["media_volume_mute"],),
            "Toggled audio mute",
        ),
        "toggle mute": (
            (["media_volume_mute"],),
            "Toggled audio mute",
        ),
    }

    _CANONICAL_KEY_COMMANDS: dict[str, tuple[tuple[list[str], ...], str]] = {
        "copy_url": (
            (["ctrl", "l"], ["ctrl", "c"]),
            "Copied current URL",
        ),
        "select_all_copy": (
            (["ctrl", "a"], ["ctrl", "c"]),
            "Selected all and copied",
        ),
        "undo": (
            (["ctrl", "z"],),
            "Undid last action",
        ),
        "new_tab": (
            (["ctrl", "t"],),
            "Opened new tab",
        ),
        "close_tab": (
            (["ctrl", "w"],),
            "Closed current tab",
        ),
        "reopen_tab": (
            (["ctrl", "shift", "t"],),
            "Reopened closed tab",
        ),
        "next_tab": (
            (["ctrl", "tab"],),
            "Switched to next tab",
        ),
        "prev_tab": (
            (["ctrl", "shift", "tab"],),
            "Switched to previous tab",
        ),
        "refresh_page": (
            (["f5"],),
            "Refreshed page",
        ),
        "switch_window": (
            (["alt", "tab"],),
            "Switched window",
        ),
        "volume_up": (
            (["media_volume_up"],),
            "Increased volume",
        ),
        "volume_down": (
            (["media_volume_down"],),
            "Decreased volume",
        ),
        "mute_toggle": (
            (["media_volume_mute"],),
            "Toggled audio mute",
        ),
    }

    _EXTRA_ACTION_KEY_COMMANDS: dict[str, tuple[tuple[list[str], ...], str]] = {
        "focus_address_bar": (
            (["ctrl", "l"],),
            "Focused address bar",
        ),
        "press_enter": (
            (["enter"],),
            "Pressed Enter",
        ),
        "press_escape": (
            (["esc"],),
            "Pressed Escape",
        ),
        "press_backspace": (
            (["backspace"],),
            "Pressed Backspace",
        ),
        "press_tab": (
            (["tab"],),
            "Pressed Tab",
        ),
        "copy_selection": (
            (["ctrl", "c"],),
            "Copied selection",
        ),
        "redo": (
            (["ctrl", "y"],),
            "Redid last action",
        ),
        "new_folder": (
            (["ctrl", "shift", "n"],),
            "Created new folder",
        ),
        "snap_left": (
            (["cmd", "left"],),
            "Snapped window left",
        ),
        "snap_right": (
            (["cmd", "right"],),
            "Snapped window right",
        ),
        "clipboard_history": (
            (["cmd", "v"],),
            "Opened clipboard history",
        ),
        "take_screenshot": (
            (["cmd", "shift", "s"],),
            "Opened Snipping Tool",
        ),
        "minimize_all": (
            (["cmd", "d"],),
            "Minimized all windows",
        ),
        "go_back": (
            (["alt", "left"],),
            "Went back",
        ),
        "go_forward": (
            (["alt", "right"],),
            "Went forward",
        ),
        "zoom_in": (
            (["ctrl", "="],),
            "Zoomed in",
        ),
        "zoom_out": (
            (["ctrl", "-"],),
            "Zoomed out",
        ),
        "close_window": (
            (["alt", "f4"],),
            "Closed window",
        ),
        "select_all": (
            (["ctrl", "a"],),
            "Selected all",
        ),
        "yt_toggle_play": (
            (["k"],),
            "Toggled video playback",
        ),
        "yt_seek_forward": (
            (["l"],),
            "Skipped ahead",
        ),
        "yt_seek_backward": (
            (["j"],),
            "Rewound video",
        ),
        "yt_fullscreen": (
            (["f"],),
            "Toggled full screen",
        ),
        "yt_mute": (
            (["m"],),
            "Toggled video mute",
        ),
    }

    _SCROLL_DELTAS: dict[str, tuple[int, str]] = {
        "scroll_down": (-5, "Scrolled down"),
        "scroll_up": (5, "Scrolled up"),
    }

    _SPOKEN_SCROLL_DELTAS: dict[str, tuple[int, str]] = {
        "scroll down": (-5, "Scrolled down"),
        "scroll up": (5, "Scrolled up"),
    }

    _MEDIA_KEY_ACTIONS: dict[str, tuple[int, str]] = {
        "media_play_pause": (VK_MEDIA_PLAY_PAUSE, "Toggled media playback"),
        "media_next_track": (VK_MEDIA_NEXT_TRACK, "Skipped to next track"),
        "media_prev_track": (VK_MEDIA_PREV_TRACK, "Skipped to previous track"),
    }

    def __init__(
        self,
        default_browser_url: str = "https://www.google.com",
        key_sender: Callable[[list[str]], None] | None = None,
        url_opener: Callable[[str], None] | None = None,
        scroll_sender: Callable[[int], None] | None = None,
        window_minimizer: Callable[[], None] | None = None,
        window_maximizer: Callable[[], None] | None = None,
        window_focuser: Callable[[str], tuple[bool, str]] | None = None,
        screen_locker: Callable[[], bool] | None = None,
        brightness_adjuster: Callable[[int], bool] | None = None,
        app_launcher: Callable[[str], None] | None = None,
        process_launcher: Callable[..., Any] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        start_menu_index: StartMenuAppIndex | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        media_key_sender: Callable[[int], None] | None = None,
        custom_aliases: dict[str, str] | None = None,
        home_dir: Path | None = None,
    ) -> None:
        self.default_browser_url = default_browser_url
        self._key_sender = key_sender or _default_key_sender
        self._media_key_sender = media_key_sender or _default_media_key_sender
        self._url_opener = url_opener or _default_browser_opener
        self._scroll_sender = scroll_sender or _default_scroll_sender
        self._window_minimizer = window_minimizer or _default_window_minimizer
        self._window_maximizer = window_maximizer or _default_window_maximizer
        self._custom_window_focuser = window_focuser is not None
        self._window_focuser = window_focuser or _default_window_focuser
        self._screen_locker = screen_locker or _default_screen_locker
        self._brightness_adjuster = brightness_adjuster or _default_brightness_adjuster
        self._custom_app_launcher = app_launcher is not None
        self._custom_process_launcher = process_launcher is not None
        self._app_launcher = app_launcher or _default_app_launcher
        self._process_launcher = process_launcher or _default_process_launcher
        self._which_fn = which_fn or shutil.which
        self.start_menu_index = (
            start_menu_index if start_menu_index is not None else StartMenuAppIndex()
        )
        self._sleep_fn = sleep_fn or time.sleep
        self._home_dir = Path(home_dir) if home_dir is not None else Path.home()
        self._aliases_lock = threading.Lock()
        self._custom_aliases: dict[str, str] = {}
        if custom_aliases:
            self.set_custom_aliases(custom_aliases)

        all_phrases = [
            "open browser",
            "minimize window",
            *self._SPOKEN_SCROLL_DELTAS.keys(),
            *self._KEY_COMMANDS.keys(),
        ]
        # Sort longest-first so more specific phrases match before shorter substrings.
        self._phrases_by_specificity = sorted(all_phrases, key=len, reverse=True)
        self._phrase_patterns = {
            phrase: re.compile(rf"\b{re.escape(phrase)}\b")
            for phrase in self._phrases_by_specificity
        }

    def warm_up(self) -> None:
        """Warm up the cached Start Menu app index in a background daemon thread."""
        if hasattr(self.start_menu_index, "start_warmup"):
            self.start_menu_index.start_warmup()

    def set_custom_aliases(self, aliases: dict[str, str]) -> None:
        """Replace custom spoken-phrase -> app/URL/folder mappings safely."""
        normalized_map: dict[str, str] = {}
        for phrase, target in (aliases or {}).items():
            if not isinstance(phrase, str) or not isinstance(target, str):
                continue
            norm_phrase = _normalize_text(phrase)
            clean_target = target.strip()
            if norm_phrase and clean_target:
                normalized_map[norm_phrase] = clean_target
        with self._aliases_lock:
            self._custom_aliases = normalized_map

    def _lookup_custom_alias(self, normalized: str) -> str | None:
        aliases_lock = getattr(self, "_aliases_lock", None)
        if aliases_lock is None:
            return None
        with aliases_lock:
            aliases = self._custom_aliases
            if normalized in aliases:
                return aliases[normalized]
            for prefix in ("open ", "launch ", "start "):
                if normalized.startswith(prefix):
                    tail = normalized[len(prefix) :].strip()
                    if tail in aliases:
                        return aliases[tail]
        return None

    def _expand_alias_targets(self, alias_target: str) -> list[ActionStep]:
        """Expand a single or comma-separated custom alias target into ActionSteps."""
        parts = [p.strip() for p in alias_target.split(",") if p.strip()]
        steps: list[ActionStep] = []
        for part in parts:
            lower = part.lower()
            if lower.startswith("http://") or lower.startswith("https://"):
                steps.append(ActionStep("open_url", part))
            else:
                steps.append(ActionStep("open_app", part))
        return steps

    def _parse_compound_clause1(self, clause: str) -> tuple[ActionStep | None, str | None]:
        """Parse clause 1 of a two-step compound command; returns ``(step, site_key_if_site)``."""
        raw_c = _clean_raw_utterance(clause)
        norm_c = _normalize_text(raw_c)
        if not raw_c or not norm_c:
            return None, None
        if any(norm_c.startswith(prefix) for prefix in _COMPOUND_CLAUSE1_EXCLUDED_PREFIXES):
            return None, None
        if norm_c in ("open browser", "open my browser", "open the browser", "open web browser", "launch browser"):
            return ActionStep("open_browser"), None

        focus_m = _FAST_FOCUS_WINDOW_RE.match(raw_c)
        if focus_m:
            target = focus_m.group(1).strip()
            if target:
                return ActionStep("focus_window", target), None

        goto_m = _FAST_GO_TO_SITE_RE.match(raw_c)
        if goto_m:
            target = goto_m.group(1).strip()
            url = _normalize_spoken_url_or_domain(target)
            if url:
                site_key = _SITE_NAME_ALIASES.get(_normalize_text(target))
                return ActionStep("open_url", url), site_key
            return None, None

        open_m = _FAST_OPEN_APP_RE.match(raw_c)
        if open_m:
            raw_target = _normalize_app_name_raw(open_m.group(1))
            norm_target = _normalize_text(raw_target)
            if norm_target in _BROWSER_APP_TARGETS:
                return ActionStep("open_browser"), None
            if norm_target in _EXCLUDED_OPEN_APP_TARGETS:
                return None, None
            if norm_target != "spotify":
                site_url = _normalize_spoken_url_or_domain(raw_target)
                if site_url is not None:
                    site_key = _SITE_NAME_ALIASES.get(norm_target)
                    return ActionStep("open_url", site_url), site_key
            return ActionStep("open_app", raw_target), (_SITE_NAME_ALIASES.get(norm_target) if norm_target == "spotify" else None)
        return None, None

    def _parse_compound_clause2(self, clause: str) -> tuple[ActionStep | None, str | None]:
        """Parse clause 2 of a two-step compound command; returns ``(step, search_query_if_search)``."""
        raw_c = _clean_raw_utterance(clause)
        norm_c = _normalize_text(raw_c)
        if not raw_c or not norm_c:
            return None, None
        short_actions: dict[str, ActionStep] = {
            "blank document": ActionStep("new_blank_document"),
            "new blank document": ActionStep("new_blank_document"),
            "new document": ActionStep("new_blank_document"),
            "new tab": ActionStep("new_tab"),
            "new folder": ActionStep("new_folder"),
            "maximize": ActionStep("maximize_window"),
            "maximize window": ActionStep("maximize_window"),
            "minimize": ActionStep("minimize_window"),
            "minimize window": ActionStep("minimize_window"),
            "snap left": ActionStep("snap_left"),
            "snap right": ActionStep("snap_right"),
        }
        if norm_c in short_actions:
            return short_actions[norm_c], None

        goto_m = _FAST_GO_TO_SITE_RE.match(raw_c)
        if goto_m:
            target = goto_m.group(1).strip()
            url = _normalize_spoken_url_or_domain(target)
            if url:
                return ActionStep("open_url", url), None
            return None, None

        open_m = _FAST_OPEN_APP_RE.match(raw_c)
        if open_m:
            raw_target = _normalize_app_name_raw(open_m.group(1))
            norm_target = _normalize_text(raw_target)
            if norm_target != "spotify":
                url = _normalize_spoken_url_or_domain(raw_target)
                if url:
                    return ActionStep("open_url", url), None
            return None, None

        search_m = _FAST_GENERIC_SEARCH_RE.match(raw_c)
        if search_m:
            q = search_m.group(1).strip().strip(".!?,;:")
            if q and len(q.split()) <= 10:
                return ActionStep("search_web", q), q
        find_m = _FAST_GENERIC_FIND_RE.match(raw_c)
        if find_m:
            q = find_m.group(1).strip().strip(".!?,;:")
            q_low = q.lower()
            if q and len(q.split()) <= 8 and not any(q_low.startswith(p) for p in _FIND_EXCLUDED_PREFIXES):
                return ActionStep("search_web", q), q
        return None, None

    def _try_fast_compound_chain(self, raw_cleaned: str) -> list[ActionStep] | None:
        """Chain safe zero-token two-step commands separated by `` and ``."""
        parts = re.split(r"\s+and\s+", raw_cleaned, flags=re.IGNORECASE)
        if len(parts) != 2:
            return None
        step1, site_key = self._parse_compound_clause1(parts[0])
        if step1 is None:
            return None
        step2, search_query = self._parse_compound_clause2(parts[1])
        if step2 is None:
            return None
        # Collapse "open <site> and search <query>" into a direct site search URL.
        if site_key is not None and search_query:
            return [ActionStep("open_url", build_site_search_url(site_key, search_query))]
        return [step1, step2]

    def fast_route(
        self,
        transcript: str,
        *,
        active_window_title: str = "",
        active_process_name: str = "",
    ) -> list[ActionStep] | None:
        """Zero-API local pre-router for unambiguous desktop, browser, and compound commands."""
        if not transcript or not isinstance(transcript, str):
            return None

        raw_cleaned = _clean_raw_utterance(transcript)
        normalized = _normalize_text(transcript)
        if not normalized or not raw_cleaned:
            return None

        # User-defined custom aliases take priority (0 API tokens), supporting comma-separated macros.
        alias_target = self._lookup_custom_alias(normalized)
        if alias_target is not None:
            expanded = self._expand_alias_targets(alias_target)
            if expanded:
                return expanded

        exact_steps = _FAST_EXACT_COMMANDS.get(normalized)
        if exact_steps is not None:
            # YouTube-only video controls require YouTube to be the active browser tab when context is known.
            if (
                (active_window_title or active_process_name)
                and any(step.type in _YOUTUBE_ONLY_ACTIONS for step in exact_steps)
                and detect_active_browser_site(active_window_title, active_process_name) != "youtube"
            ):
                return None
            return [ActionStep(step.type, step.value) for step in exact_steps]

        translate_match = _FAST_TRANSLATE_RE.match(raw_cleaned)
        if translate_match:
            lang = translate_match.group(1).strip()
            if lang:
                return [ActionStep("clipboard_transform", f"Translate to {lang}")]

        # In-page Ctrl+F find vs explicit Google Search
        find_page_match = _FAST_FIND_ON_PAGE_RE.match(raw_cleaned)
        if find_page_match:
            q = find_page_match.group(1).strip().strip(".!?,;:")
            if q:
                return [ActionStep("find_on_page", q)]

        google_explicit = _FAST_SEARCH_GOOGLE_RE.match(raw_cleaned) or _FAST_SEARCH_GOOGLE_SUFFIX_RE.match(raw_cleaned)
        if google_explicit and not _MULTI_STEP_AFTER_SEARCH_RE.search(google_explicit.group(1)):
            q = google_explicit.group(1).strip().strip(".!?,;:")
            if q:
                return [ActionStep("search_google", q)]

        # Preserve existing "open maps for <place>" URL format
        maps_match = _FAST_OPEN_MAPS_RE.match(raw_cleaned)
        if maps_match and not _MULTI_STEP_AFTER_SEARCH_RE.search(maps_match.group(1)):
            q = maps_match.group(1).strip()
            if q:
                return [
                    ActionStep(
                        "open_url",
                        f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote_plus(q)}",
                    )
                ]

        # Explicit cross-app site search: "search <site> for <q>" / "search <q> on <site>"
        site_match = _FAST_SEARCH_SITE_PREFIX_RE.match(raw_cleaned) or _FAST_SEARCH_ON_SITE_SUFFIX_RE.match(raw_cleaned)
        if site_match:
            site_raw = site_match.group("site").strip().lower()
            q = site_match.group("q").strip().strip(".!?,;:")
            if q and not _MULTI_STEP_AFTER_SEARCH_RE.search(q):
                site_key = _SITE_NAME_ALIASES.get(site_raw, site_raw)
                return [ActionStep("open_url", build_site_search_url(site_key, q))]

        # Window switcher: "switch to <app/site>" / "focus <app/site>"
        focus_match = _FAST_FOCUS_WINDOW_RE.match(raw_cleaned)
        if focus_match and not _COMPOUND_CONNECTOR_RE.search(normalized):
            target = focus_match.group(1).strip().strip(".!?,;:")
            target_low = target.lower()
            if (
                target
                and len(target.split()) <= 4
                and not target_low.startswith(("a ", "an ", "another ", "different "))
            ):
                return [ActionStep("focus_window", target)]

        # Zero-token website opener: "go to <site>" / "visit <site>"
        goto_match = _FAST_GO_TO_SITE_RE.match(raw_cleaned)
        if goto_match and not _COMPOUND_CONNECTOR_RE.search(normalized):
            target = goto_match.group(1).strip()
            url = _normalize_spoken_url_or_domain(target)
            if url is not None:
                return [ActionStep("open_url", url)]

        # Generic context-aware search: "search [for] <q>", "google <q>", "look up <q>", "find <q>"
        generic_search_match = _FAST_GENERIC_SEARCH_RE.match(raw_cleaned)
        if generic_search_match:
            tail = generic_search_match.group(1).strip()
            if not _MULTI_STEP_AFTER_SEARCH_RE.search(tail) and not _COMPOUND_CONNECTOR_RE.search(_normalize_text(tail)):
                query = strip_search_wrapper(raw_cleaned)
                if query and query.lower() not in _LOOK_UP_EXCLUDED_TARGETS:
                    return [ActionStep("search_web", query)]
            return None

        generic_find_match = _FAST_GENERIC_FIND_RE.match(raw_cleaned)
        if generic_find_match:
            tail = generic_find_match.group(1).strip()
            tail_low = tail.lower()
            if (
                tail
                and not _MULTI_STEP_AFTER_SEARCH_RE.search(tail)
                and not _COMPOUND_CONNECTOR_RE.search(_normalize_text(tail))
                and not any(tail_low.startswith(prefix) for prefix in _FIND_EXCLUDED_PREFIXES)
            ):
                query = strip_search_wrapper(raw_cleaned)
                if query:
                    return [ActionStep("search_web", query)]
            return None

        # Two-step zero-token compound command chaining before falling through to LLM router.
        if _COMPOUND_CONNECTOR_RE.search(normalized):
            chained = self._try_fast_compound_chain(raw_cleaned)
            if chained is not None:
                return chained
            return None

        pair_steps = _match_keyword_pair_fast_route(normalized)
        if pair_steps is not None:
            return pair_steps

        open_match = _FAST_OPEN_APP_RE.match(raw_cleaned)
        if open_match:
            raw_app = _normalize_app_name_raw(open_match.group(1))
            norm_app = _normalize_text(raw_app)
            if norm_app in _BROWSER_APP_TARGETS:
                return [ActionStep("open_browser")]
            if norm_app and norm_app not in _EXCLUDED_OPEN_APP_TARGETS:
                # Keep "open spotify" launching the desktop app; known web sites & spoken domains open in browser.
                if norm_app != "spotify":
                    site_url = _normalize_spoken_url_or_domain(raw_app)
                    if site_url is not None:
                        return [ActionStep("open_url", site_url)]
                return [ActionStep("open_app", raw_app)]

        return None

    def _open_whatsapp(self, display_name: str) -> CommandResult:
        """Launch WhatsApp on Windows 11 with a 4-stage resilient fallback chain."""
        # 1. os.startfile("whatsapp:")
        try:
            self._app_launcher("whatsapp:")
            logger.info("open_app('whatsapp') succeeded via method=startfile_uri")
            return CommandResult(
                matched=True,
                command_name="open_app",
                description=f"Opened {display_name}",
            )
        except OSError as exc:
            logger.warning("open_app('whatsapp') method=startfile_uri failed: %s", exc)

        # Avoid spawning real OS processes when a unit test injected only app_launcher
        allow_subprocess = self._custom_process_launcher or not self._custom_app_launcher

        # 2. cmd /c start "" whatsapp: (CREATE_NO_WINDOW)
        if allow_subprocess:
            try:
                self._process_launcher(
                    ["cmd", "/c", "start", "", "whatsapp:"],
                    creationflags=_CREATE_NO_WINDOW,
                )
                logger.info("open_app('whatsapp') succeeded via method=cmd_start_uri")
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name}",
                )
            except OSError as exc:
                logger.warning("open_app('whatsapp') method=cmd_start_uri failed: %s", exc)

        # 3. Cached Start Menu .lnk match
        shortcut = self.start_menu_index.lookup("whatsapp")
        if shortcut is not None:
            try:
                self._app_launcher(str(shortcut))
                logger.info(
                    "open_app('whatsapp') succeeded via method=start_menu_lnk (%s)", shortcut
                )
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name}",
                )
            except OSError as exc:
                logger.warning(
                    "open_app('whatsapp') method=start_menu_lnk (%s) failed: %s", shortcut, exc
                )
        else:
            logger.warning("open_app('whatsapp') method=start_menu_lnk found no shortcut")

        # 4. explorer.exe shell:AppsFolder\...
        if allow_subprocess:
            try:
                self._process_launcher(["explorer.exe", _WHATSAPP_APPS_FOLDER_ID])
                logger.info("open_app('whatsapp') succeeded via method=apps_folder_explorer")
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name}",
                )
            except OSError as exc:
                logger.warning("open_app('whatsapp') method=apps_folder_explorer failed: %s", exc)

        return CommandResult(
            matched=False,
            command_name="open_app",
            description="Could not open WhatsApp (all launch methods failed)",
        )

    def _open_word_blank(self, display_name: str) -> CommandResult:
        """Launch Microsoft Word directly into a blank document (``winword.exe /w``)."""
        resolved = (
            self._which_fn("winword.exe")
            or self._which_fn("winword")
            or resolve_windows_app_path("winword.exe")
            or "winword.exe"
        )
        allow_subprocess = self._custom_process_launcher or not self._custom_app_launcher

        if allow_subprocess:
            try:
                self._process_launcher([resolved, "/w"])
                logger.info("open_app('word') succeeded via method=winword_w (%s /w)", resolved)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name} (blank document)",
                )
            except OSError as exc:
                logger.warning("open_app('word') method=winword_w (%s) failed: %s", resolved, exc)
            try:
                self._process_launcher(
                    ["cmd", "/c", "start", "", "winword.exe", "/w"],
                    creationflags=_CREATE_NO_WINDOW,
                )
                logger.info("open_app('word') succeeded via method=cmd_start_winword_w")
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name} (blank document)",
                )
            except OSError as exc:
                logger.warning("open_app('word') method=cmd_start_winword_w failed: %s", exc)
        else:
            try:
                self._app_launcher(f"{resolved} /w")
                logger.info("open_app('word') succeeded via method=app_launcher_w (%s /w)", resolved)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name} (blank document)",
                )
            except OSError as exc:
                logger.warning("open_app('word') method=app_launcher_w failed: %s", exc)

        shortcut = self.start_menu_index.lookup(display_name) or self.start_menu_index.lookup("word")
        if shortcut is not None:
            try:
                self._app_launcher(str(shortcut))
                logger.info("open_app('word') succeeded via method=start_menu_lnk (%s)", shortcut)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {display_name}",
                )
            except OSError as exc:
                logger.warning("open_app('word') method=start_menu_lnk failed: %s", exc)

        return CommandResult(
            matched=False,
            command_name="open_app",
            description=f"Could not open '{display_name}'",
        )

    def open_app(self, app_name: str) -> CommandResult:
        """Resolve and launch a desktop app via alias, cached Start Menu index, or PATH."""
        cleaned = _normalize_app_name_raw(app_name or "")
        normalized = _normalize_text(cleaned)
        if not normalized:
            return CommandResult(
                matched=False,
                command_name="open_app",
                description="No application name provided",
            )

        if normalized in _BROWSER_APP_TARGETS:
            self._url_opener(self.default_browser_url)
            logger.info("open_app(%r) delegated to default browser opener", cleaned)
            return CommandResult(
                matched=True,
                command_name="open_browser",
                description=f"Opened browser ({self.default_browser_url})",
            )

        if _URI_SCHEME_RE.match(cleaned) or Path(cleaned).exists():
            try:
                self._app_launcher(cleaned)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {cleaned}",
                )
            except OSError as exc:
                logger.warning("Failed launching direct path/URI %r: %s", cleaned, exc)
                return CommandResult(
                    matched=False,
                    command_name="open_app",
                    description=f"Could not open '{cleaned}': {exc}",
                )

        # Focus existing window first for single-instance apps when running live or with injected focuser.
        if normalized in _SINGLE_INSTANCE_APPS and (
            getattr(self, "_custom_window_focuser", False) or not self._custom_app_launcher
        ):
            try:
                focused, focused_title = self._window_focuser(normalized)
                if focused:
                    logger.info(
                        "open_app(%r) focused existing window title=%r",
                        cleaned,
                        focused_title,
                    )
                    return CommandResult(
                        matched=True,
                        command_name="focus_window",
                        description=f"Switched to {focused_title or cleaned}",
                    )
            except Exception:
                logger.debug("Single-instance window focus check failed for %r", cleaned, exc_info=True)

        if normalized == "whatsapp":
            return self._open_whatsapp(cleaned)

        if normalized in ("word", "microsoft word"):
            return self._open_word_blank(cleaned)

        alias = _APP_ALIASES.get(normalized)
        if alias is not None:
            if _URI_SCHEME_RE.match(alias):
                try:
                    logger.info("Launching app alias URI %r for %r", alias, cleaned)
                    self._app_launcher(alias)
                    return CommandResult(
                        matched=True,
                        command_name="open_app",
                        description=f"Opened {cleaned}",
                    )
                except OSError as exc:
                    logger.warning("Failed launching URI alias %r: %s", alias, exc)
                    return CommandResult(
                        matched=False,
                        command_name="open_app",
                        description=f"Could not open '{cleaned}': {exc}",
                    )

            resolved_alias = self._which_fn(alias)
            if resolved_alias:
                try:
                    logger.info("Launching alias executable %r for %r", resolved_alias, cleaned)
                    self._app_launcher(resolved_alias)
                    return CommandResult(
                        matched=True,
                        command_name="open_app",
                        description=f"Opened {cleaned}",
                    )
                except OSError as exc:
                    logger.warning("Failed launching %r: %s", resolved_alias, exc)

            shortcut = self.start_menu_index.lookup(cleaned) or self.start_menu_index.lookup(
                alias.removesuffix(".exe")
            )
            if shortcut is not None:
                try:
                    logger.info("Launching Start Menu shortcut %s for %r", shortcut, cleaned)
                    self._app_launcher(str(shortcut))
                    return CommandResult(
                        matched=True,
                        command_name="open_app",
                        description=f"Opened {cleaned}",
                    )
                except OSError as exc:
                    logger.warning("Failed launching shortcut %s: %s", shortcut, exc)

            try:
                logger.info("Launching alias via OS App Paths %r for %r", alias, cleaned)
                self._app_launcher(alias)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {cleaned}",
                )
            except OSError as exc:
                logger.warning("Failed launching alias %r: %s", alias, exc)
                return CommandResult(
                    matched=False,
                    command_name="open_app",
                    description=f"Could not find app '{cleaned}'",
                )

        shortcut = self.start_menu_index.lookup(cleaned)
        if shortcut is not None:
            try:
                logger.info("Launching Start Menu shortcut %s for %r", shortcut, cleaned)
                self._app_launcher(str(shortcut))
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {cleaned}",
                )
            except OSError as exc:
                logger.warning("Failed launching shortcut %s: %s", shortcut, exc)
                return CommandResult(
                    matched=False,
                    command_name="open_app",
                    description=f"Could not open '{cleaned}': {exc}",
                )

        resolved = self._which_fn(cleaned)
        if not resolved and cleaned.lower() != cleaned:
            resolved = self._which_fn(cleaned.lower())
        if resolved:
            try:
                logger.info("Launching executable %r for %r", resolved, cleaned)
                self._app_launcher(resolved)
                return CommandResult(
                    matched=True,
                    command_name="open_app",
                    description=f"Opened {cleaned}",
                )
            except OSError as exc:
                logger.warning("Failed launching %r: %s", resolved, exc)
                return CommandResult(
                    matched=False,
                    command_name="open_app",
                    description=f"Could not open '{cleaned}': {exc}",
                )

        return CommandResult(
            matched=False,
            command_name="open_app",
            description=f"Could not find app '{cleaned}'",
        )

    def open_folder(self, folder_name: str) -> CommandResult:
        """Open a standard user folder (Downloads, Desktop, Documents) or direct path."""
        raw = (folder_name or "").strip()
        if not raw:
            return CommandResult(matched=False, command_name="open_folder", description="No folder specified")
        mapping = {
            "downloads": "Downloads",
            "desktop": "Desktop",
            "documents": "Documents",
            "pictures": "Pictures",
        }
        canonical = mapping.get(raw.lower())
        home = getattr(self, "_home_dir", Path.home())
        candidates: list[Path] = []
        if canonical is not None:
            candidates.extend([home / canonical, home / "OneDrive" / canonical])
        else:
            candidates.append(Path(raw))

        for candidate in candidates:
            if candidate.exists():
                try:
                    self._app_launcher(str(candidate))
                    return CommandResult(
                        matched=True,
                        command_name="open_folder",
                        description=f"Opened {canonical or candidate.name}",
                    )
                except OSError as exc:
                    logger.warning("Failed opening folder %s: %s", candidate, exc)
                    return CommandResult(
                        matched=False,
                        command_name="open_folder",
                        description=f"Could not open folder '{raw}': {exc}",
                    )
        return CommandResult(
            matched=False,
            command_name="open_folder",
            description=f"Could not find folder '{raw}'",
        )

    def open_latest_file(self, category: str = "download") -> CommandResult:
        """Scan Downloads and Desktop by mtime and open the newest file matching ``category``."""
        cat = (category or "download").strip().lower()
        home = getattr(self, "_home_dir", Path.home())
        search_dirs = [
            home / "Downloads",
            home / "OneDrive" / "Downloads",
            home / "Desktop",
            home / "OneDrive" / "Desktop",
        ]
        if cat == "image":
            search_dirs.extend([home / "Pictures", home / "OneDrive" / "Pictures"])

        allowed_exts: frozenset[str] | None = None
        if cat == "pdf":
            allowed_exts = _PDF_EXTENSIONS
        elif cat == "image":
            allowed_exts = _SCREENSHOT_EXTENSIONS
        elif cat == "word":
            allowed_exts = _WORD_EXTENSIONS

        newest_path: Path | None = None
        newest_mtime = -1.0
        for directory in search_dirs:
            try:
                if not directory.is_dir():
                    continue
                for entry in directory.iterdir():
                    if not entry.is_file():
                        continue
                    name_low = entry.name.lower()
                    if name_low == "desktop.ini" or name_low.startswith("~$"):
                        continue
                    ext = entry.suffix.lower()
                    if ext in _IGNORED_DOWNLOAD_EXTENSIONS:
                        continue
                    if allowed_exts is not None and ext not in allowed_exts:
                        continue
                    mtime = entry.stat().st_mtime
                    if mtime > newest_mtime:
                        newest_mtime = mtime
                        newest_path = entry
            except OSError:
                continue

        if newest_path is None:
            return CommandResult(
                matched=False,
                command_name="open_latest_file",
                description=f"No recent {cat} file found",
            )
        try:
            self._app_launcher(str(newest_path))
            return CommandResult(
                matched=True,
                command_name="open_latest_file",
                description=f"Opened {newest_path.name}",
            )
        except OSError as exc:
            return CommandResult(
                matched=False,
                command_name="open_latest_file",
                description=f"Could not open {newest_path.name}: {exc}",
            )

    def open_latest_screenshot(self) -> CommandResult:
        """Find and open the most recently modified screenshot image."""
        home = getattr(self, "_home_dir", Path.home())
        search_dirs = (
            home / "Pictures" / "Screenshots",
            home / "OneDrive" / "Pictures" / "Screenshots",
            home / "Desktop",
            home / "Downloads",
        )
        newest_path: Path | None = None
        newest_mtime = -1.0
        for directory in search_dirs:
            try:
                if not directory.is_dir():
                    continue
                for entry in directory.iterdir():
                    if not entry.is_file():
                        continue
                    if entry.suffix.lower() not in _SCREENSHOT_EXTENSIONS:
                        continue
                    # For Desktop/Downloads, prefer files mentioning "screenshot" or "screen"
                    if directory.name in ("Desktop", "Downloads") and "screen" not in entry.stem.lower():
                        continue
                    mtime = entry.stat().st_mtime
                    if mtime > newest_mtime:
                        newest_mtime = mtime
                        newest_path = entry
            except OSError:
                continue

        if newest_path is None:
            return CommandResult(
                matched=False,
                command_name="open_latest_screenshot",
                description="No recent screenshot found",
            )
        try:
            self._app_launcher(str(newest_path))
            return CommandResult(
                matched=True,
                command_name="open_latest_screenshot",
                description=f"Opened {newest_path.name}",
            )
        except OSError as exc:
            return CommandResult(
                matched=False,
                command_name="open_latest_screenshot",
                description=f"Could not open screenshot: {exc}",
            )

    def match(self, transcript: str) -> str | None:
        """Return the matched command phrase, or None if no local command matches."""
        normalized = _normalize_text(transcript)
        if not normalized:
            logger.debug("CommandRouter.match: empty normalized transcript")
            return None

        for phrase in self._phrases_by_specificity:
            if normalized == phrase:
                logger.info("CommandRouter matched exact command=%r from %r", phrase, transcript)
                return phrase

        for phrase in self._phrases_by_specificity:
            if self._phrase_patterns[phrase].search(normalized):
                logger.info("CommandRouter matched contained command=%r from %r", phrase, transcript)
                return phrase

        logger.debug("CommandRouter found no local command match for %r", transcript)
        return None

    def is_highlight_intent(self, transcript: str) -> bool:
        """Return True if transcript indicates a screen-highlight request."""
        return is_highlight_intent(transcript)

    def is_fast_screen_question(self, transcript: str) -> bool:
        """Return True if transcript is an obvious screen question bypassing the router."""
        return is_fast_screen_question(transcript)

    def _coerce_action_steps(self, actions: Sequence[ActionStep | dict[str, Any]]) -> list[ActionStep]:
        steps: list[ActionStep] = []
        for item in actions:
            if isinstance(item, ActionStep):
                action_type = (item.type or "").strip()
                value = item.value
            elif isinstance(item, dict):
                action_type = str(item.get("type") or "").strip()
                raw_val = item.get("value")
                value = None if raw_val is None else str(raw_val)
            else:
                logger.warning("Ignoring invalid action item: %r", item)
                continue
            if action_type:
                steps.append(ActionStep(type=action_type, value=value))
        return steps

    def execute_actions(
        self,
        actions: Sequence[ActionStep | dict[str, Any]],
        *,
        typer: Any | None = None,
        active_window_title: str = "",
        active_process_name: str = "",
        sleep_fn: Callable[[float], None] | None = None,
    ) -> CommandResult:
        """Execute a sequence of canonical ActionStep items with deferred clipboard restoration."""
        steps = self._coerce_action_steps(actions)
        if not steps:
            return CommandResult(
                matched=False,
                command_name=None,
                description="No actions to execute",
            )

        sleep = sleep_fn or self._sleep_fn
        is_browser = is_browser_context(active_window_title, active_process_name)
        is_word = is_word_context(active_window_title, active_process_name)
        is_office = is_office_context(active_window_title, active_process_name)
        active_proc_lower = (active_process_name or "").strip().lower()
        active_site = detect_active_browser_site(active_window_title, active_process_name)
        opened_word_in_batch = False
        supports_deferred_clipboard = (
            typer is not None
            and callable(getattr(typer, "save_clipboard", None))
            and callable(getattr(typer, "paste_without_restore", None))
            and callable(getattr(typer, "restore_clipboard", None))
        )

        clipboard_saved = False
        has_previous = False
        previous_clipboard: str | None = None
        did_deferred_paste = False

        executed_names: list[str] = []
        descriptions: list[str] = []
        last_failed_name: str | None = None
        last_failed_desc = ""

        def _paste_deferred(text: str) -> bool:
            nonlocal clipboard_saved, has_previous, previous_clipboard, did_deferred_paste
            if typer is None or not text or not text.strip():
                return False
            if supports_deferred_clipboard:
                if not clipboard_saved:
                    has_previous, previous_clipboard = typer.save_clipboard()
                    clipboard_saved = True
                ok = bool(
                    typer.paste_without_restore(
                        text,
                        record_history=False,
                        append_trailing_space=False,
                    )
                )
                if ok:
                    did_deferred_paste = True
                return ok
            return bool(typer.type_text(text, record_history=False))

        try:
            for idx, step in enumerate(steps):
                action_type = step.type
                action_value = step.value
                has_next = idx < len(steps) - 1
                next_type = steps[idx + 1].type if has_next else None

                if action_type == "open_app":
                    app_val = action_value or ""
                    res = self.open_app(app_val)
                    if res.matched:
                        if _normalize_text(app_val) in ("word", "microsoft word"):
                            opened_word_in_batch = True
                        executed_names.append(action_type)
                        descriptions.append(res.description)
                    else:
                        last_failed_name = action_type
                        last_failed_desc = res.description
                elif action_type == "focus_window":
                    target = (action_value or "").strip()
                    focused, title = self._window_focuser(target)
                    if focused:
                        executed_names.append(action_type)
                        descriptions.append(f"Switched to {title or target}")
                    else:
                        last_failed_name = action_type
                        last_failed_desc = f"No open window matching '{target}'"
                elif action_type == "open_browser":
                    self._url_opener(self.default_browser_url)
                    executed_names.append(action_type)
                    descriptions.append(f"Opened browser ({self.default_browser_url})")
                elif action_type == "open_url":
                    target_url = (action_value or "").strip()
                    if target_url:
                        self._url_opener(target_url)
                        executed_names.append(action_type)
                        descriptions.append(f"Opened {target_url}")
                    else:
                        last_failed_name = action_type
                        last_failed_desc = "Empty URL"
                elif action_type == "open_folder":
                    res = self.open_folder(action_value or "")
                    if res.matched:
                        executed_names.append(action_type)
                        descriptions.append(res.description)
                    else:
                        last_failed_name = action_type
                        last_failed_desc = res.description
                elif action_type == "open_latest_file":
                    res = self.open_latest_file(action_value or "download")
                    if res.matched:
                        executed_names.append(action_type)
                        descriptions.append(res.description)
                    else:
                        last_failed_name = action_type
                        last_failed_desc = res.description
                elif action_type == "open_latest_screenshot":
                    res = self.open_latest_screenshot()
                    if res.matched:
                        executed_names.append(action_type)
                        descriptions.append(res.description)
                    else:
                        last_failed_name = action_type
                        last_failed_desc = res.description
                elif action_type == "new_blank_document":
                    if is_word or opened_word_in_batch:
                        self._key_sender(["ctrl", "n"])
                        executed_names.append(action_type)
                        descriptions.append("Created new blank document")
                    else:
                        res = self.open_app("word")
                        if res.matched:
                            opened_word_in_batch = True
                            executed_names.append(action_type)
                            descriptions.append(res.description)
                        else:
                            last_failed_name = action_type
                            last_failed_desc = res.description
                elif action_type == "new_line":
                    combo = ["shift", "enter"] if active_proc_lower in _CHAT_PROCESS_NAMES else ["enter"]
                    self._key_sender(combo)
                    executed_names.append(action_type)
                    descriptions.append("Inserted new line")
                elif action_type == "new_paragraph":
                    self._key_sender(["enter"])
                    self._key_sender(["enter"])
                    executed_names.append(action_type)
                    descriptions.append("Inserted new paragraph")
                elif action_type == "lock_screen":
                    if self._screen_locker():
                        executed_names.append(action_type)
                        descriptions.append("Locked computer")
                    else:
                        last_failed_name = action_type
                        last_failed_desc = "Could not lock computer"
                elif action_type == "brightness_up":
                    self._brightness_adjuster(10)
                    executed_names.append(action_type)
                    descriptions.append("Increased brightness")
                elif action_type == "brightness_down":
                    self._brightness_adjuster(-10)
                    executed_names.append(action_type)
                    descriptions.append("Decreased brightness")
                elif action_type == "maximize_window":
                    self._window_maximizer()
                    executed_names.append(action_type)
                    descriptions.append("Maximized active window")
                elif action_type == "minimize_window":
                    self._window_minimizer()
                    executed_names.append(action_type)
                    descriptions.append("Minimized active window")
                elif action_type in self._MEDIA_KEY_ACTIONS:
                    vk_code, desc = self._MEDIA_KEY_ACTIONS[action_type]
                    self._media_key_sender(vk_code)
                    executed_names.append(action_type)
                    descriptions.append(desc)
                elif action_type == "scroll_down":
                    self._key_sender(["page_down"])
                    executed_names.append(action_type)
                    descriptions.append("Scrolled down")
                elif action_type == "scroll_up":
                    self._key_sender(["page_up"])
                    executed_names.append(action_type)
                    descriptions.append("Scrolled up")
                elif action_type == "paste_text":
                    if _paste_deferred(action_value or ""):
                        executed_names.append(action_type)
                        descriptions.append("Pasted text")
                    else:
                        last_failed_name = action_type
                        last_failed_desc = "Unable to paste text"
                elif action_type == "find_on_page":
                    query = (action_value or "").strip()
                    if not query:
                        last_failed_name = action_type
                        last_failed_desc = "Empty find query"
                    elif typer is not None:
                        self._key_sender(["ctrl", "f"])
                        sleep(_NAV_SETTLE_DELAY_S)
                        if _paste_deferred(query):
                            executed_names.append(action_type)
                            descriptions.append(f"Finding '{query}' on page")
                        else:
                            last_failed_name = action_type
                            last_failed_desc = f"Failed finding '{query}'"
                    else:
                        self._key_sender(["ctrl", "f"])
                        executed_names.append(action_type)
                        descriptions.append("Opened Find bar")
                elif action_type == "search_google":
                    query = strip_search_wrapper(action_value or "")
                    if not query:
                        last_failed_name = action_type
                        last_failed_desc = "Empty search query"
                    else:
                        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
                        self._url_opener(url)
                        executed_names.append(action_type)
                        descriptions.append(f"Searched Google for '{query}'")
                elif action_type == "search_web":
                    raw_val = (action_value or "").strip()
                    force_google = raw_val.lower().startswith("google ")
                    query = strip_search_wrapper(raw_val)
                    if not query:
                        last_failed_name = action_type
                        last_failed_desc = "Empty search query"
                    elif force_google:
                        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
                        self._url_opener(url)
                        executed_names.append(action_type)
                        descriptions.append(f"Searched Google for '{query}'")
                    elif is_browser and active_site is not None:
                        site_url = build_site_search_url(active_site, query)
                        site_label = SITE_SEARCH_URLS.get(active_site, (active_site.title(), ""))[0]
                        if typer is not None:
                            # Navigate the CURRENT active tab (NO Ctrl+T)
                            self._key_sender(["ctrl", "l"])
                            sleep(_NAV_SETTLE_DELAY_S)
                            pasted = _paste_deferred(site_url)
                            if pasted:
                                sleep(_PASTE_TO_ENTER_DELAY_S)
                                self._key_sender(["enter"])
                                executed_names.append(action_type)
                                descriptions.append(f"Searched {site_label} for '{query}'")
                            else:
                                last_failed_name = action_type
                                last_failed_desc = f"Failed searching {site_label} for '{query}'"
                        else:
                            self._url_opener(site_url)
                            executed_names.append(action_type)
                            descriptions.append(f"Searched {site_label} for '{query}'")
                    elif is_browser and typer is not None:
                        self._key_sender(["ctrl", "t"])
                        sleep(_NAV_SETTLE_DELAY_S)
                        self._key_sender(["ctrl", "l"])
                        pasted = _paste_deferred(query)
                        if pasted:
                            sleep(_PASTE_TO_ENTER_DELAY_S)
                            self._key_sender(["enter"])
                            executed_names.append(action_type)
                            descriptions.append(f"Searched for '{query}'")
                        else:
                            last_failed_name = action_type
                            last_failed_desc = f"Failed searching for '{query}'"
                    elif (desktop_spec := detect_desktop_search_app(active_process_name, active_window_title)) is not None and typer is not None:
                        hotkey, press_enter, app_label = desktop_spec
                        self._key_sender(hotkey)
                        sleep(_NAV_SETTLE_DELAY_S)
                        pasted = _paste_deferred(query)
                        if pasted:
                            if press_enter:
                                sleep(_PASTE_TO_ENTER_DELAY_S)
                                self._key_sender(["enter"])
                            executed_names.append(action_type)
                            descriptions.append(f"Searched {app_label} for '{query}'")
                        else:
                            last_failed_name = action_type
                            last_failed_desc = f"Failed searching {app_label} for '{query}'"
                    else:
                        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
                        self._url_opener(url)
                        executed_names.append(action_type)
                        descriptions.append(f"Searched for '{query}'")
                elif action_type in _YOUTUBE_ONLY_ACTIONS:
                    if active_site != "youtube":
                        last_failed_name = action_type
                        last_failed_desc = "YouTube is not the active tab"
                    else:
                        combos, desc = self._EXTRA_ACTION_KEY_COMMANDS[action_type]
                        for combo in combos:
                            self._key_sender(list(combo))
                        executed_names.append(action_type)
                        descriptions.append(desc)
                elif (
                    spec := self._CANONICAL_KEY_COMMANDS.get(action_type)
                    or self._EXTRA_ACTION_KEY_COMMANDS.get(action_type)
                ) is not None:
                    combos, desc = spec
                    for combo in combos:
                        self._key_sender(list(combo))
                    executed_names.append(action_type)
                    descriptions.append(desc)
                else:
                    logger.warning("CommandRouter.execute_actions: unknown action type %r", action_type)
                    last_failed_name = action_type
                    last_failed_desc = format_unmapped_command_hint(action_type)

                if has_next:
                    if action_type == "open_app":
                        sleep(_APP_FOCUS_SETTLE_DELAY_S)
                    elif action_type in ("new_tab", "open_browser", "focus_address_bar"):
                        sleep(_NAV_SETTLE_DELAY_S)
                    elif action_type == "paste_text" and next_type == "press_enter":
                        sleep(_PASTE_TO_ENTER_DELAY_S)
        finally:
            if clipboard_saved:
                if did_deferred_paste:
                    settle = _OFFICE_CLIPBOARD_RESTORE_SETTLE_S if is_office else _CLIPBOARD_RESTORE_SETTLE_S
                    sleep(settle)
                typer.restore_clipboard(has_previous, previous_clipboard)

        if not executed_names:
            return CommandResult(
                matched=False,
                command_name=last_failed_name,
                description=last_failed_desc or "No valid actions executed",
            )

        return CommandResult(
            matched=True,
            command_name=",".join(executed_names),
            description="; ".join(descriptions),
        )

    def execute_command(self, command_id: str | None) -> CommandResult:
        """Execute a canonical AI-routed command ID."""
        normalized_id = command_id.strip() if isinstance(command_id, str) else ""
        if not normalized_id:
            return CommandResult(
                matched=False,
                command_name=None,
                description=format_unmapped_command_hint(command_id),
            )

        if normalized_id == "open_browser":
            logger.info("Executing canonical command %r: opening URL %s", normalized_id, self.default_browser_url)
            self._url_opener(self.default_browser_url)
            return CommandResult(
                matched=True,
                command_name=normalized_id,
                description=f"Opened browser ({self.default_browser_url})",
            )

        if normalized_id == "minimize_window":
            logger.info("Executing canonical command %r: minimizing active window", normalized_id)
            self._window_minimizer()
            return CommandResult(
                matched=True,
                command_name=normalized_id,
                description="Minimized active window",
            )

        scroll_spec = self._SCROLL_DELTAS.get(normalized_id)
        if scroll_spec is not None:
            delta, description = scroll_spec
            logger.info("Executing canonical command %r: scroll delta=%d", normalized_id, delta)
            self._scroll_sender(delta)
            return CommandResult(
                matched=True,
                command_name=normalized_id,
                description=description,
            )

        spec = self._CANONICAL_KEY_COMMANDS.get(normalized_id)
        if spec is None:
            logger.debug("CommandRouter.execute_command: unknown command_id=%r", command_id)
            return CommandResult(
                matched=False,
                command_name=normalized_id or None,
                description=format_unmapped_command_hint(command_id),
            )

        combos, description = spec
        combo_list = [list(combo) for combo in combos]
        logger.info("Executing canonical command %r: key_sequences=%s", normalized_id, combo_list)
        for combo in combo_list:
            self._key_sender(combo)
        return CommandResult(
            matched=True,
            command_name=normalized_id,
            description=description,
        )

    def try_execute(self, transcript: str) -> CommandResult:
        """Match and execute a local command if present in the transcript."""
        command_name = self.match(transcript)
        if command_name is None:
            return CommandResult(matched=False)

        if command_name == "open browser":
            logger.info("Executing local command %r: opening URL %s", command_name, self.default_browser_url)
            self._url_opener(self.default_browser_url)
            return CommandResult(
                matched=True,
                command_name=command_name,
                description=f"Opened browser ({self.default_browser_url})",
            )

        if command_name == "minimize window":
            logger.info("Executing local command %r: minimizing active window", command_name)
            self._window_minimizer()
            return CommandResult(
                matched=True,
                command_name=command_name,
                description="Minimized active window",
            )

        scroll_spec = self._SPOKEN_SCROLL_DELTAS.get(command_name)
        if scroll_spec is not None:
            delta, description = scroll_spec
            logger.info("Executing local command %r: scroll delta=%d", command_name, delta)
            self._scroll_sender(delta)
            return CommandResult(
                matched=True,
                command_name=command_name,
                description=description,
            )

        combos, description = self._KEY_COMMANDS[command_name]
        combo_list = [list(combo) for combo in combos]
        logger.info("Executing local command %r: key_sequences=%s", command_name, combo_list)
        for combo in combo_list:
            self._key_sender(combo)
        return CommandResult(
            matched=True,
            command_name=command_name,
            description=description,
        )


_SECRET_KV_RE = re.compile(
    r'("?(?:gemini_api_key|api_key|access_token|refresh_token|id_token|client_secret|token|authorization)"?\s*[:=]\s*)'
    r'("[^"]*"|\'[^\']*\'|[^\s,}\]]+)',
    re.IGNORECASE,
)
_SECRET_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"\bAQ\.[0-9A-Za-z_\-\.]{10,}"),
    re.compile(r"\bya29\.[0-9A-Za-z_\-\.]+"),
    re.compile(r"\bBearer\s+[0-9A-Za-z_\-\.=+/]+", re.IGNORECASE),
)


def redact_sensitive_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, OAuth tokens, bearer headers, and explicit literal secrets from text."""
    if not text:
        return ""
    result = str(text)
    for secret in extra_secrets:
        cleaned = str(secret or "").strip()
        if cleaned and len(cleaned) >= 6:
            result = result.replace(cleaned, "[REDACTED]")

    def _mask_kv(match: re.Match[str]) -> str:
        prefix, value = match.group(1), match.group(2)
        stripped = value.strip().strip('"').strip("'")
        if not stripped or stripped == "[REDACTED]":
            return match.group(0)
        if value.startswith('"') and value.endswith('"'):
            return f'{prefix}"[REDACTED]"'
        if value.startswith("'") and value.endswith("'"):
            return f"{prefix}'[REDACTED]'"
        return f"{prefix}[REDACTED]"

    result = _SECRET_KV_RE.sub(_mask_kv, result)
    for pat in _SECRET_PREFIX_PATTERNS:
        result = pat.sub("[REDACTED]", result)
    return result


def build_commands_debug_export(
    *,
    config: Any = None,
    custom_aliases: dict[str, str] | None = None,
    log_path: str | Path | None = None,
    max_log_lines: int = 80,
    timeouts: dict[str, Any] | None = None,
) -> str:
    """Build a copy-ready redacted Markdown/JSON dump for AI debugging and support."""
    from smartflow.paths import get_app_dir

    raw_api_key = str(getattr(config, "gemini_api_key", "") or "").strip() if config is not None else ""
    extra_secrets: list[str] = [raw_api_key] if raw_api_key else []

    # 1. Built-in zero-token keyword-pair rules
    keyword_rules = [
        {
            "verbs": sorted(verbs),
            "targets": sorted(targets),
            "action_type": step.type,
            "action_value": step.value,
        }
        for verbs, targets, step in _KEYWORD_PAIR_RULES
    ]

    catalog_items = [
        {"category": cat, "phrase": phrase, "description": desc}
        for cat, phrase, desc in VOICE_COMMANDS_CATALOG
    ]

    # 2. Custom aliases
    if custom_aliases is not None:
        aliases_map = {str(k): str(v) for k, v in sorted(custom_aliases.items())}
    elif config is not None:
        cfg_aliases = getattr(getattr(config, "commands", None), "custom_aliases", None) or {}
        aliases_map = {str(k): str(v) for k, v in sorted(cfg_aliases.items())}
    else:
        aliases_map = {}

    # 3. Redacted model / timeout / runtime config
    models_cfg = getattr(config, "models", None) if config is not None else None
    whisper_cfg = getattr(config, "whisper", None) if config is not None else None
    audio_cfg = getattr(config, "audio", None) if config is not None else None
    tts_cfg = getattr(config, "tts", None) if config is not None else None
    conv_cfg = getattr(config, "conversation", None) if config is not None else None
    typer_cfg = getattr(config, "typer", None) if config is not None else None
    hotkeys_cfg = getattr(config, "hotkeys", None) if config is not None else None
    logging_cfg = getattr(config, "logging", None) if config is not None else None

    timeout_info = dict(timeouts) if isinstance(timeouts, dict) else {
        "llm_timeout_seconds": 20.0,
        "vision_timeout_seconds": 20.0,
        "follow_up_echo_cooldown_ms": 400,
    }

    config_dump: dict[str, Any] = {
        "gemini_api_key": "[REDACTED]" if raw_api_key else "",
        "google_oauth_tokens": "[REDACTED]",
        "models": {
            "router_model": getattr(models_cfg, "router_model", None),
            "smart_model": getattr(models_cfg, "smart_model", None),
            "fallback_model": getattr(models_cfg, "fallback_model", None),
            "intelligence_mode": getattr(models_cfg, "intelligence_mode", None),
            "dictation": getattr(models_cfg, "dictation", None),
            "vision": getattr(models_cfg, "vision", None),
            "live": getattr(models_cfg, "live", None),
        } if models_cfg is not None else {},
        "whisper": {
            "model_size": getattr(whisper_cfg, "model_size", None),
            "device": getattr(whisper_cfg, "device", None),
            "compute_type": getattr(whisper_cfg, "compute_type", None),
            "cpu_compute_type": getattr(whisper_cfg, "cpu_compute_type", None),
            "beam_size": getattr(whisper_cfg, "beam_size", None),
            "vad_filter": getattr(whisper_cfg, "vad_filter", None),
            "vad_min_silence_ms": getattr(whisper_cfg, "vad_min_silence_ms", None),
        } if whisper_cfg is not None else {},
        "audio": {
            "sample_rate": getattr(audio_cfg, "sample_rate", None),
            "channels": getattr(audio_cfg, "channels", None),
            "block_duration_ms": getattr(audio_cfg, "block_duration_ms", None),
            "energy_threshold": getattr(audio_cfg, "energy_threshold", None),
            "silence_duration_s": getattr(audio_cfg, "silence_duration_s", None),
            "min_speech_duration_s": getattr(audio_cfg, "min_speech_duration_s", None),
            "max_utterance_duration_s": getattr(audio_cfg, "max_utterance_duration_s", None),
        } if audio_cfg is not None else {},
        "tts": {
            "voice_mode": getattr(tts_cfg, "voice_mode", None),
            "model_name": getattr(tts_cfg, "model_name", None),
            "length_scale": getattr(tts_cfg, "length_scale", None),
            "chimes_enabled": getattr(tts_cfg, "chimes_enabled", None),
        } if tts_cfg is not None else {},
        "conversation": {
            "follow_up_mode": getattr(conv_cfg, "follow_up_mode", None),
            "follow_up_window_seconds": getattr(conv_cfg, "follow_up_window_seconds", None),
            "memory_max_turns": getattr(conv_cfg, "memory_max_turns", None),
            "memory_ttl_seconds": getattr(conv_cfg, "memory_ttl_seconds", None),
        } if conv_cfg is not None else {},
        "typer": {
            "paste_delay_ms": getattr(typer_cfg, "paste_delay_ms", None),
            "restore_delay_ms": getattr(typer_cfg, "restore_delay_ms", None),
            "append_trailing_space": getattr(typer_cfg, "append_trailing_space", None),
            "smart_polish_dictation": getattr(typer_cfg, "smart_polish_dictation", None),
        } if typer_cfg is not None else {},
        "hotkeys": {
            "toggle_listening": getattr(hotkeys_cfg, "toggle_listening", None),
            "screen_highlight": getattr(hotkeys_cfg, "screen_highlight", None),
        } if hotkeys_cfg is not None else {},
        "timeouts": timeout_info,
    }

    # 4. Resolve and tail smartflow.log
    resolved_log: Path | None = None
    if log_path is not None:
        candidate = Path(log_path)
        resolved_log = candidate if candidate.is_file() else None
    else:
        log_name = str(getattr(logging_cfg, "log_file", "smartflow.log") or "smartflow.log")
        cfg_path = getattr(config, "config_path", None) if config is not None else None
        search_roots: list[Path] = []
        if cfg_path is not None:
            search_roots.append(Path(cfg_path).resolve().parent)
        search_roots.append(get_app_dir())
        search_roots.append(Path.cwd())
        for root in search_roots:
            cand = Path(log_name) if Path(log_name).is_absolute() else (root / log_name)
            if cand.is_file():
                resolved_log = cand
                break

    line_limit = max(1, int(max_log_lines))
    if resolved_log is not None:
        try:
            all_lines = resolved_log.read_text(encoding="utf-8", errors="replace").splitlines()
            tail_lines = all_lines[-line_limit:]
            log_text = "\n".join(tail_lines) if tail_lines else "(log file is empty)"
        except OSError as exc:
            log_text = f"(failed to read log file {resolved_log}: {exc})"
    else:
        log_text = "(smartflow.log not found)"

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    sections = [
        "# Smiley Fox Assistant — Commands & Debug Export",
        f"Generated: `{generated_at}`",
        "",
        "## Model & Runtime Config (Redacted)",
        "```json",
        json.dumps(config_dump, indent=2),
        "```",
        "",
        f"## Custom Aliases ({len(aliases_map)})",
        "```json",
        json.dumps(aliases_map, indent=2),
        "```",
        "",
        f"## Built-in Zero-Token Keyword-Pair Rules ({len(keyword_rules)})",
        "```json",
        json.dumps(keyword_rules, indent=2),
        "```",
        "",
        f"## Built-in Command Catalog ({len(catalog_items)})",
        "```json",
        json.dumps(catalog_items, indent=2),
        "```",
        "",
        f"## Recent Log Tail (last {line_limit} lines)",
        "```text",
        log_text,
        "```",
        "",
    ]
    return redact_sensitive_text("\n".join(sections), extra_secrets=extra_secrets)
