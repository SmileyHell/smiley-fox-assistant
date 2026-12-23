"""Smiley Fox Assistant system tray application, global hotkeys, and orchestration."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
import io
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable
import uuid

from smartflow.audio_engine import AudioEngine, is_hallucination_or_empty_transcript
from smartflow.commands import (
    ActionStep,
    CommandRouter,
    classify_fast_visual_intent,
    format_unmapped_command_hint,
    get_foreground_window_info,
    is_barge_in_stop,
    is_fast_screen_question,
)
from smartflow.config import (
    AppConfig,
    is_autostart_enabled,
    load_config,
    save_config_updates,
    set_autostart,
    validate_gemini_api_key,
)
from smartflow.google_workspace import (
    GoogleTaskPayload,
    GoogleWorkspaceClient,
    classify_google_workspace_intent,
    format_events_summary,
)
from smartflow.gui import SmartFlowWindow
from smartflow.llm_client import (
    GeminiClient,
    strip_code_fences_for_clipboard,
    strip_markdown_for_speech,
)
from smartflow.overlay import (
    HighlightOverlay,
    ScreenGlowOverlay,
    SubtitleHUD,
    compute_dpi_scaled_highlight_rect,
)
from smartflow.paths import get_app_dir, get_resource_path
from smartflow.tts import PiperTTS
from smartflow.typer import ClipboardTyper
from smartflow.usage_tracker import UsageTracker
from smartflow.utilities import (
    ConversationContext,
    NotesStore,
    append_markdown_note,
    format_notes_recall_reply,
    parse_note_recall_command,
    parse_note_save_command,
    parse_timer_command,
    try_evaluate_local_query,
)

try:
    import pyperclip
except ImportError:  # pragma: no cover - optional fallback for headless tests
    pyperclip = None  # type: ignore[assignment]

try:
    from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QAction,
        QActionGroup,
        QColor,
        QGuiApplication,
        QIcon,
        QPainter,
        QPen,
        QPixmap,
    )
    from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

    _PYQT6_AVAILABLE = True
except ImportError:  # pragma: no cover - allows headless unit testing of pure helpers
    _PYQT6_AVAILABLE = False
    QObject = object  # type: ignore[assignment,misc]
    QThread = object  # type: ignore[assignment,misc]
    Qt = None  # type: ignore[assignment]
    QTimer = None  # type: ignore[assignment]
    QAction = None  # type: ignore[assignment]
    QActionGroup = None  # type: ignore[assignment]
    QColor = None  # type: ignore[assignment]
    QGuiApplication = None  # type: ignore[assignment]
    QIcon = None  # type: ignore[assignment]
    QPainter = None  # type: ignore[assignment]
    QPen = None  # type: ignore[assignment]
    QPixmap = None  # type: ignore[assignment]
    QApplication = Any  # type: ignore[assignment,misc]
    QMenu = None  # type: ignore[assignment]
    QSystemTrayIcon = None  # type: ignore[assignment]

    def pyqtSignal(*_args: Any, **_kwargs: Any) -> Any:  # type: ignore[no-redef]
        return None


if TYPE_CHECKING:
    from PyQt6.QtGui import QScreen


logger = logging.getLogger(__name__)
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def configure_logging(
    log_file: str | Path = "smartflow.log",
    level: str = "INFO",
    base_dir: Path | None = None,
) -> Path:
    """Configure root logging with timestamps to console and a rotating UTF-8 file."""
    root_dir = base_dir if base_dir is not None else get_app_dir()
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = root_dir / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, str(level).upper(), logging.INFO)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    formatter = logging.Formatter(_LOG_FORMAT)
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    handlers: list[logging.Handler] = [file_handler]
    if sys.stderr is not None:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True,
    )
    return log_path


class _POINT(ctypes.Structure):
    """Win32 POINT struct for cursor lookup."""

    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _get_cursor_pos() -> tuple[int, int] | None:
    """Return cursor (x, y) on Windows via user32.GetCursorPos, or None."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    point = _POINT()
    try:
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            return int(point.x), int(point.y)
    except Exception:
        logger.debug("GetCursorPos lookup failed.", exc_info=True)
    return None


def _get_foreground_hwnd() -> int:
    """Return the active Win32 foreground window handle, or 0."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _restore_foreground_hwnd(hwnd: int) -> None:
    """Best-effort restore focus to a previously active external window handle."""
    if not hwnd or sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return
    try:
        ctypes.windll.user32.SetForegroundWindow(int(hwnd))
    except Exception:
        logger.debug("SetForegroundWindow failed for hwnd=%s", hwnd, exc_info=True)


def get_foreground_process_name() -> str:
    """Return the executable name of the active foreground window on Windows, or ''."""
    return get_foreground_window_info()[0]


def get_foreground_window_title() -> str:
    """Return the title of the active foreground window on Windows, or ''."""
    return get_foreground_window_info()[1]


def _encode_jpeg_from_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    max_edge: int = 1280,
    quality: int = 80,
) -> tuple[bytes, str]:
    """Resize RGB24 frame so longest edge <= ``max_edge`` and encode as JPEG bytes."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    expected_len = width * height * 3
    if len(rgb_bytes) < expected_len:
        raise ValueError(
            f"RGB buffer too small for {width}x{height}: got {len(rgb_bytes)}, need {expected_len}"
        )

    # Prefer Pillow for fast, GUI-thread-free resize & JPEG encoding
    try:
        from PIL import Image

        img = Image.frombytes("RGB", (width, height), rgb_bytes[:expected_len])
        if max(width, height) > max_edge:
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            img.thumbnail((max_edge, max_edge), resample)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=int(quality), optimize=False)
        return out.getvalue(), "image/jpeg"
    except ImportError:
        logger.debug("Pillow unavailable; falling back to QImage JPEG encoder")

    from PyQt6.QtCore import QBuffer, QIODevice
    from PyQt6.QtGui import QImage

    image = QImage(rgb_bytes, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    if max(width, height) > max_edge:
        image = image.scaled(
            max_edge,
            max_edge,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    buf = QBuffer()
    if not buf.open(QIODevice.OpenModeFlag.WriteOnly):
        raise RuntimeError("Failed to open QBuffer for JPEG encoding.")
    try:
        if not image.save(buf, "JPEG", int(quality)):
            raise RuntimeError("QImage.save JPEG encoding returned False.")
        return bytes(buf.data()), "image/jpeg"
    finally:
        buf.close()


def _format_perf_ms(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "n/a"


def _infer_hud_badge(route: str) -> str:
    key = (route or "").strip().lower()
    if key in ("screen_question", "screen_copy", "highlight_screen", "highlight"):
        return "VISION"
    if key in ("calendar", "tasks", "google_workspace"):
        return "GOOGLE"
    if key in ("general_question", "clipboard_action", "polish", "dictation"):
        return "AI"
    return "LOCAL"


def _log_perf_metrics(route: str, perf: dict[str, Any]) -> float:
    """Emit a structured single-line ``[PERF]`` timing log and return total_ms."""
    keys = (
        "vad_wait_ms",
        "whisper_ms",
        "intent_ms",
        "capture_ms",
        "vision_ms",
        "action_ms",
        "paste_ms",
        "tts_start_ms",
    )
    vals = [perf.get(k) for k in keys]
    total_ms = sum(float(v) for v in vals if v is not None)
    fast_path_raw = perf.get("fast_path")
    fast_path_str = "n/a" if fast_path_raw is None else str(bool(fast_path_raw))
    logger.info(
        "[PERF] route=%s fast_path=%s vad_wait_ms=%s whisper_ms=%s intent_ms=%s "
        "capture_ms=%s vision_ms=%s action_ms=%s paste_ms=%s tts_start_ms=%s total_ms=%.1f",
        route,
        fast_path_str,
        _format_perf_ms(perf.get("vad_wait_ms")),
        _format_perf_ms(perf.get("whisper_ms")),
        _format_perf_ms(perf.get("intent_ms")),
        _format_perf_ms(perf.get("capture_ms")),
        _format_perf_ms(perf.get("vision_ms")),
        _format_perf_ms(perf.get("action_ms")),
        _format_perf_ms(perf.get("paste_ms")),
        _format_perf_ms(perf.get("tts_start_ms")),
        total_ms,
    )
    return total_ms


def capture_active_monitor(
    max_edge: int = 1280,
    jpeg_quality: int = 80,
) -> tuple[bytes, dict[str, int]]:
    """Capture one static frame of the active monitor as resized JPEG (PNG fallback)."""
    import mss
    import mss.tools

    cursor = _get_cursor_pos()
    with mss.mss() as sct:
        monitors = sct.monitors[1:] if len(sct.monitors) > 1 else sct.monitors
        if not monitors:
            raise RuntimeError("No display monitors detected by mss.")

        selected = monitors[0]
        if cursor is not None:
            cx, cy = cursor
            for monitor in monitors:
                left = int(monitor["left"])
                top = int(monitor["top"])
                width = int(monitor["width"])
                height = int(monitor["height"])
                if left <= cx < left + width and top <= cy < top + height:
                    selected = monitor
                    break

        shot = sct.grab(selected)
        monitor_rect = {
            "left": int(selected["left"]),
            "top": int(selected["top"]),
            "width": int(selected["width"]),
            "height": int(selected["height"]),
        }
        try:
            width, height = int(shot.size[0]), int(shot.size[1])
            if len(shot.rgb) >= width * height * 3:
                jpeg_bytes, _mime = _encode_jpeg_from_rgb(
                    shot.rgb,
                    width,
                    height,
                    max_edge=max_edge,
                    quality=jpeg_quality,
                )
                return jpeg_bytes, monitor_rect
        except Exception:
            logger.debug(
                "JPEG screenshot encoding failed; falling back to PNG",
                exc_info=True,
            )

        png_bytes = mss.tools.to_png(shot.rgb, shot.size)
        return png_bytes, monitor_rect


def match_qscreen_for_monitor(
    monitor_rect: dict[str, int],
    screens: list[QScreen],
) -> QScreen | None:
    """Match a physical mss monitor rect against Qt QScreen objects across DPI scales."""
    if not screens:
        return None

    m_left = int(monitor_rect["left"])
    m_top = int(monitor_rect["top"])
    m_width = int(monitor_rect["width"])
    m_height = int(monitor_rect["height"])
    m_right = m_left + m_width
    m_bottom = m_top + m_height
    m_cx = m_left + m_width / 2.0
    m_cy = m_top + m_height / 2.0

    best_screen: QScreen | None = None
    best_score: tuple[int, int, float] | None = None

    for screen in screens:
        geom = screen.geometry()
        dpr = float(screen.devicePixelRatio()) if hasattr(screen, "devicePixelRatio") else 1.0
        if dpr <= 0:
            dpr = 1.0

        s_left = round(geom.x() * dpr)
        s_top = round(geom.y() * dpr)
        s_width = round(geom.width() * dpr)
        s_height = round(geom.height() * dpr)

        if (
            abs(s_left - m_left) <= 4
            and abs(s_top - m_top) <= 4
            and abs(s_width - m_width) <= 4
            and abs(s_height - m_height) <= 4
        ):
            return screen

        overlap_w = max(0, min(m_right, s_left + s_width) - max(m_left, s_left))
        overlap_h = max(0, min(m_bottom, s_top + s_height) - max(m_top, s_top))
        overlap_area = overlap_w * overlap_h

        size_diff = abs(s_width - m_width) + abs(s_height - m_height)
        s_cx = s_left + s_width / 2.0
        s_cy = s_top + s_height / 2.0
        center_dist = abs(s_cx - m_cx) + abs(s_cy - m_cy)

        score = (-overlap_area, size_diff, center_dist)
        if best_score is None or score < best_score:
            best_score = score
            best_screen = screen

    return best_screen


def _create_tray_icon(active: bool = False) -> QIcon:
    """Load Smiley Fox Assistant icon (PNG -> ICO -> programmatic fox fallback)."""
    pixmap = QPixmap()
    for candidate in (
        get_resource_path("assets/smiley_fox_icon.png"),
        get_resource_path("assets/smiley_fox_icon.ico"),
    ):
        if candidate.is_file():
            loaded = QPixmap(str(candidate))
            if not loaded.isNull():
                pixmap = loaded.scaled(
                    64,
                    64,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                break

    if pixmap.isNull():
        pixmap = QPixmap(64, 64)
        pixmap.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        from PyQt6.QtCore import QPoint
        from PyQt6.QtGui import QPolygon

        # Dark rounded badge
        painter.setBrush(QColor("#14151A"))
        painter.setPen(QPen(QColor("#FF9A3C") if active else QColor("#E86A2C"), 3))
        painter.drawEllipse(4, 4, 56, 56)

        # Minimal programmatic orange fox ears + head
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#E86A2C"))
        painter.drawPolygon(QPolygon([QPoint(16, 30), QPoint(20, 12), QPoint(30, 24)]))
        painter.drawPolygon(QPolygon([QPoint(48, 30), QPoint(44, 12), QPoint(34, 24)]))
        painter.drawPolygon(QPolygon([QPoint(14, 30), QPoint(32, 22), QPoint(50, 30), QPoint(32, 50)]))
        painter.setBrush(QColor("#F5F6FA"))
        painter.drawPolygon(QPolygon([QPoint(18, 34), QPoint(32, 49), QPoint(26, 35)]))
        painter.drawPolygon(QPolygon([QPoint(46, 34), QPoint(32, 49), QPoint(38, 35)]))
        painter.setBrush(QColor("#14151A"))
        painter.drawEllipse(29, 44, 6, 5)
        painter.drawEllipse(23, 30, 4, 4)
        painter.drawEllipse(37, 30, 4, 4)
        painter.end()

    if active:
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#FF9A3C"))
        painter.setPen(QPen(QColor("#14151A"), 2))
        painter.drawEllipse(44, 44, 15, 15)
        painter.end()

    return QIcon(pixmap)


_VOICE_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("hybrid_piper", "Hybrid + Piper TTS"),
    ("silent", "Silent / Subtitles Only"),
    ("gemini_live_stub", "Gemini Live (stub)"),
)
_VALID_VOICE_MODES: frozenset[str] = frozenset(mode for mode, _label in _VOICE_MODE_OPTIONS)
_MAX_DICTATION_LABEL_CHARS = 60
VISION_TIMEOUT_SECONDS = 20.0
LLM_TIMEOUT_SECONDS = 20.0
_FOLLOW_UP_ECHO_COOLDOWN_MS = 400
_SCREEN_QUESTION_MAX_EDGE = 1024
_SCREEN_QUESTION_JPEG_QUALITY = 72
_HIGHLIGHT_SCREEN_MAX_EDGE = 1280
_HIGHLIGHT_SCREEN_JPEG_QUALITY = 80
_DICTATION_BUFFER_TTL_S = 120.0
_DICTATION_BUFFER_MAX_ENTRIES = 20
_MULTI_UNDO_GAP_S = 0.045
_SINGLE_UNDO_GAP_S = 0.06
_PARAGRAPH_POLISH_CUE_RE = re.compile(r"\b(?:paragraph|whole|all|everything)\b", re.IGNORECASE)


def _call_with_timeout(fn: Callable[[], Any], timeout_seconds: float = VISION_TIMEOUT_SECONDS) -> Any:
    """Execute ``fn`` on a bounded background thread and raise ``TimeoutError`` if slow."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SmileyFoxVisionTimeout")
    future = executor.submit(fn)
    try:
        return future.result(timeout=max(0.1, float(timeout_seconds)))
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"Vision request timed out after {timeout_seconds:.0f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _format_concise_vision_error(exc: Exception, mode: str) -> str:
    label = "Screen highlight" if mode == "highlight_screen" else "Screen question"
    if isinstance(exc, TimeoutError):
        return f"{label} timed out. Please try again."
    if isinstance(exc, ValueError):
        return f"{label} response could not be parsed."
    msg = str(exc).strip()
    if len(msg) > 90:
        msg = f"{msg[:87]}..."
    return f"{label} failed: {msg}" if msg else f"{label} failed."


class VisionWorker(QThread):
    """Background QThread handling mss capture, Pillow JPEG encode, Gemini vision, and DPI scaling."""

    highlight_rect_ready = pyqtSignal(int, int, int, int, str, object)
    answer_ready = pyqtSignal(str, object, object)
    vision_failed = pyqtSignal(str, str, str, str)
    activity_ready = pyqtSignal(dict)

    def __init__(
        self,
        *,
        mode: str,
        utterance: str,
        window_title: str,
        llm_client: Any,
        screen_snapshots: list[tuple[int, int, int, int, float]],
        process_name: str = "",
        perf: dict[str, Any] | None = None,
        audio_engine: Any | None = None,
        typer: Any | None = None,
        recent_context: str = "",
        timeout_seconds: float = VISION_TIMEOUT_SECONDS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._utterance = utterance
        self._window_title = window_title
        self._process_name = process_name
        self._llm_client = llm_client
        self._screen_snapshots = screen_snapshots
        self._perf = perf
        self._audio_engine = audio_engine
        self._typer = typer
        self._recent_context = recent_context
        self._timeout_seconds = timeout_seconds

    def run(self) -> None:
        capture_t0 = time.perf_counter()
        vision_t0: float | None = None
        perf = self._perf
        try:
            if self._mode == "screen_question":
                cap_max_edge = _SCREEN_QUESTION_MAX_EDGE
                cap_quality = _SCREEN_QUESTION_JPEG_QUALITY
            else:
                cap_max_edge = _HIGHLIGHT_SCREEN_MAX_EDGE
                cap_quality = _HIGHLIGHT_SCREEN_JPEG_QUALITY
            img_bytes, monitor_rect = capture_active_monitor(
                max_edge=cap_max_edge, jpeg_quality=cap_quality
            )
            if perf is not None:
                perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
            logger.info(
                "VisionWorker(%s) captured frame bytes=%d monitor=%s",
                self._mode,
                len(img_bytes),
                monitor_rect,
            )

            question = self._utterance
            if not question and self._audio_engine is not None:
                question = self._audio_engine.capture_single_utterance(timeout_seconds=8.0).strip()
                if not question:
                    self.vision_failed.emit(
                        self._mode,
                        "",
                        self._window_title,
                        "No question detected. Speak clearly after triggering highlight.",
                    )
                    return

            vision_t0 = time.perf_counter()
            if self._mode == "screen_copy":
                extracted_raw = _call_with_timeout(
                    lambda: self._llm_client.extract_screen_text(
                        img_bytes,
                        question,
                        active_window_title=self._window_title,
                        active_process_name=self._process_name,
                    ),
                    self._timeout_seconds,
                )
                if perf is not None:
                    perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
                cleaned = strip_code_fences_for_clipboard(str(extracted_raw or ""))
                if not cleaned:
                    raise ValueError("No text detected on screen.")
                copied = False
                if self._typer is not None and callable(getattr(self._typer, "copy_verified", None)):
                    copied = bool(self._typer.copy_verified(cleaned))
                elif pyperclip is not None:
                    pyperclip.copy(cleaned)
                    copied = True
                if not copied:
                    raise RuntimeError("Failed writing extracted text to clipboard.")
                spoken = "Copied to clipboard."
                self.answer_ready.emit(spoken, monitor_rect, perf)
                self.activity_ready.emit(
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "intent": "screen_copy",
                        "window_title": self._window_title,
                        "raw_transcript": question,
                        "output": cleaned,
                        "error": "",
                    }
                )
            elif self._mode == "screen_question":
                def _ask_screen() -> Any:
                    if self._process_name or self._recent_context or self._window_title:
                        try:
                            return self._llm_client.answer_screen_question(
                                img_bytes,
                                question,
                                recent_context=self._recent_context,
                                active_window_title=self._window_title,
                                active_process_name=self._process_name,
                            )
                        except TypeError:
                            pass
                    if self._recent_context or self._window_title:
                        try:
                            return self._llm_client.answer_screen_question(
                                img_bytes,
                                question,
                                recent_context=self._recent_context,
                                active_window_title=self._window_title,
                            )
                        except TypeError:
                            pass
                    if self._recent_context:
                        try:
                            return self._llm_client.answer_screen_question(
                                img_bytes, question, recent_context=self._recent_context
                            )
                        except TypeError:
                            pass
                    return self._llm_client.answer_screen_question(img_bytes, question)

                answer = _call_with_timeout(_ask_screen, self._timeout_seconds)
                if perf is not None:
                    perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
                spoken = str(answer or "").strip()
                if not spoken:
                    raise ValueError("Empty screen question answer.")
                self.answer_ready.emit(spoken, monitor_rect, perf)
                self.activity_ready.emit(
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "intent": "screen_question",
                        "window_title": self._window_title,
                        "raw_transcript": question,
                        "output": spoken,
                        "error": "",
                    }
                )
            else:
                result = _call_with_timeout(
                    lambda: self._llm_client.analyze_screen_highlight(img_bytes, question),
                    self._timeout_seconds,
                )
                if perf is not None:
                    perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
                (hx, hy, hw, hh), mon_geom = compute_dpi_scaled_highlight_rect(
                    int(result.ymin),
                    int(result.xmin),
                    int(result.ymax),
                    int(result.xmax),
                    monitor_rect,
                    self._screen_snapshots,
                )
                self.highlight_rect_ready.emit(hx, hy, hw, hh, str(result.label), mon_geom)
                spoken = (getattr(result, "answer", "") or result.label or "").strip()
                if spoken:
                    self.answer_ready.emit(spoken, monitor_rect, perf)
                elif perf is not None:
                    _log_perf_metrics("highlight_screen", perf)
                self.activity_ready.emit(
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "intent": "highlight_screen",
                        "window_title": self._window_title,
                        "raw_transcript": question,
                        "output": spoken,
                        "error": "",
                    }
                )
        except Exception as exc:
            if perf is not None:
                now = time.perf_counter()
                if vision_t0 is not None:
                    perf["vision_ms"] = (now - vision_t0) * 1000.0
                elif perf.get("capture_ms") is None:
                    perf["capture_ms"] = (now - capture_t0) * 1000.0
                perf["route"] = self._mode
                _log_perf_metrics(self._mode, perf)
            logger.exception("VisionWorker(%s) failed", self._mode)
            concise = _format_concise_vision_error(exc, self._mode)
            self.vision_failed.emit(self._mode, self._utterance, self._window_title, concise)


class SmartFlowApp(QObject):
    """Main Smiley Fox Assistant system tray application wiring audio, commands, LLM, TTS, avatar, and overlay."""

    toggle_listening_requested = pyqtSignal()
    highlight_requested = pyqtSignal()
    status_changed = pyqtSignal(str)
    notification_requested = pyqtSignal(str, str)
    listening_state_changed = pyqtSignal(bool)
    highlight_ready = pyqtSignal(int, int, int, int, str, object)
    highlight_rect_ready = pyqtSignal(int, int, int, int, str, object)
    highlight_clear_requested = pyqtSignal()
    vision_task_requested = pyqtSignal(str, str, str, object)
    subtitle_ready = pyqtSignal(str, object, object)
    subtitle_fade_requested = pyqtSignal(int)
    barge_in_stop_requested = pyqtSignal()
    audio_level_updated = pyqtSignal(float, float)
    tts_rms_updated = pyqtSignal(float)
    filter_saved_updated = pyqtSignal(int)
    assistant_state_changed = pyqtSignal(str)
    activity_logged = pyqtSignal(dict)
    usage_updated = pyqtSignal()
    recent_dictations_updated = pyqtSignal()
    error_occurred = pyqtSignal(str)
    timer_start_requested = pyqtSignal(int, str)
    google_status_updated = pyqtSignal(bool, str)
    follow_up_start_requested = pyqtSignal()
    follow_up_cooldown_requested = pyqtSignal(int)
    follow_up_cancel_requested = pyqtSignal()
    follow_up_activity_detected = pyqtSignal()
    hud_badge_changed = pyqtSignal(str)
    latency_updated = pyqtSignal(float, str)

    def __init__(
        self,
        config: AppConfig,
        app: QApplication,
        parent: QObject | None = None,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to run SmartFlowApp.")

        super().__init__(parent)
        self.config = config
        self.app = app
        self.app.setQuitOnLastWindowClosed(False)

        self._shutdown_lock = threading.Lock()
        self._is_shutting_down = False
        self._highlight_in_progress = threading.Lock()
        self._request_in_progress = threading.Lock()
        self._active_vision_worker: VisionWorker | None = None
        self._use_qt_vision_worker = True
        self._dictation_buffer: list[dict[str, Any]] = []
        self._dictation_paste_count: int = 0
        self._last_dictated_text: str = ""
        self.last_dictation_text: str = ""
        self.last_dictation_hwnd: int = 0
        self.last_dictation_time: float = 0.0
        self._filter_lock = threading.Lock()
        self._api_calls_saved = 0
        self._model_ready = threading.Event()
        self._model_load_error: str | None = None
        self._hotkeys: Any | None = None
        self._esc_listener: Any | None = None
        self._esc_key: Any | None = None
        self._speak_lock = threading.Lock()
        self._speak_seq = 0
        self._last_toggle_monotonic: float = 0.0
        self._last_external_hwnd: int = 0
        self._whisper_status_text = "Loading..."
        self._piper_status_text = "Piper Loading..."
        self._active_timers: list[Any] = []
        self._google_connect_lock = threading.Lock()
        self._google_connect_seq: int = 0
        self._google_connect_in_progress = threading.Lock()
        self._pending_vision_utterance: str = ""
        self._pending_vision_intent: str = ""
        self._pending_vision_window: str = ""
        self._pending_vision_process: str = ""
        self._last_spoken_reply: str = ""
        self._in_follow_up = False
        self._follow_up_started_mic = False
        self._follow_up_echo_cooldown_ms = _FOLLOW_UP_ECHO_COOLDOWN_MS
        self._pending_follow_up_token = 0
        self._follow_up_cooldown_timer = QTimer(self)
        self._follow_up_cooldown_timer.setSingleShot(True)
        self._follow_up_cooldown_timer.timeout.connect(self._on_follow_up_cooldown_timeout)
        self._follow_up_timer = QTimer(self)
        self._follow_up_timer.setSingleShot(True)
        self._follow_up_timer.timeout.connect(self._on_follow_up_timeout)

        base_dir = (
            get_app_dir()
            if getattr(sys, "frozen", False)
            else (config.config_path.parent if config.config_path is not None else get_app_dir())
        )
        self._base_dir = base_dir
        configured_mode = (getattr(config.tts, "voice_mode", None) or "hybrid_piper").strip()
        if configured_mode not in _VALID_VOICE_MODES:
            logger.warning("Unknown voice_mode %r; defaulting to 'hybrid_piper'", configured_mode)
            configured_mode = "hybrid_piper"
        self._voice_mode: str = configured_mode

        # Core sibling components
        self.usage_tracker = UsageTracker(
            db_path=config.usage.db_path,
            timezone_name=config.usage.reset_timezone,
        )
        self.command_router = CommandRouter(
            default_browser_url=config.commands.default_browser_url,
            custom_aliases=dict(getattr(config.commands, "custom_aliases", None) or {}),
        )
        self.typer = ClipboardTyper(config=config.typer)
        self.tts = PiperTTS(config=config.tts, base_dir=base_dir)
        self.notes_store = NotesStore(db_path=base_dir / "notes.db")
        conv_cfg = getattr(config, "conversation", None)
        self.conversation_context = ConversationContext(
            max_turns=int(getattr(conv_cfg, "memory_max_turns", 5)),
            ttl_seconds=float(getattr(conv_cfg, "memory_ttl_seconds", 90.0)),
        )
        self.google_workspace = GoogleWorkspaceClient(app_dir=base_dir)

        self.llm_client: GeminiClient | None = None
        if config.gemini_api_key.strip():
            self.llm_client = GeminiClient(
                api_key=config.gemini_api_key,
                models=config.models,
                usage_tracker=self.usage_tracker,
            )
            logger.info(
                "GeminiClient initialized (mode=%s, router_model=%s, smart_model=%s, fallback_model=%s)",
                getattr(config.models, "intelligence_mode", "balanced"),
                getattr(config.models, "router_model", config.models.dictation),
                getattr(config.models, "smart_model", config.models.vision),
                getattr(config.models, "fallback_model", "gemini-3.8-flash"),
            )
        else:
            logger.warning(
                "GEMINI_API_KEY is missing. Running in local mode: local Whisper and "
                "zero-API local commands remain active; Gemini dictation cleanup and "
                "screen highlight are disabled."
            )

        self.audio_engine = AudioEngine(
            whisper_config=config.whisper,
            audio_config=config.audio,
            on_transcript=self._on_transcript,
            on_status=self._on_audio_status,
            on_error=self._on_audio_error,
            on_level=self._on_audio_level,
            on_filtered=self._on_audio_filtered,
        )
        self.overlay = HighlightOverlay(config=config.overlay)
        self.subtitle_hud = SubtitleHUD(config=config.overlay)
        self.edge_glow = ScreenGlowOverlay(config=config.overlay)
        self.fox_avatar = None

        # System tray icons (shared with control window and QApplication)
        self._idle_icon = _create_tray_icon(active=False)
        self._active_icon = _create_tray_icon(active=True)
        self.app.setWindowIcon(self._idle_icon)

        self.window = SmartFlowWindow(config=config, icon=self._idle_icon)
        autostart_state = is_autostart_enabled("Smiley Fox Assistant")
        self.window.set_autostart_checked(autostart_state)
        self.window.set_edge_glow_checked(bool(getattr(config.overlay, "edge_glow_enabled", True)))
        self.window.set_smart_polish_checked(
            bool(getattr(getattr(config, "typer", None), "smart_polish_dictation", False))
        )
        self.window.set_follow_up_checked(
            bool(getattr(conv_cfg, "follow_up_mode", True))
        )
        self.window.set_custom_aliases(
            dict(getattr(config.commands, "custom_aliases", None) or {})
        )
        self.window.set_voice_mode(self._voice_mode)
        google_connected, google_msg = self.google_workspace.get_status_message()
        logger.info("Google Workspace OAuth status: connected=%s (%s)", google_connected, google_msg)
        self.window.set_google_status(google_connected, google_msg)

        # Bridge signals safely onto the Qt main thread
        self.toggle_listening_requested.connect(self.toggle_listening)
        self.highlight_requested.connect(self.trigger_screen_highlight)
        self.status_changed.connect(self._apply_status_text)
        self.notification_requested.connect(self._show_tray_message)
        self.listening_state_changed.connect(self._on_listening_state_changed)
        self.highlight_ready.connect(self._show_highlight_on_main_thread)
        self.highlight_rect_ready.connect(self._show_highlight_rect_on_main_thread)
        self.highlight_clear_requested.connect(self.overlay.clear)
        self.vision_task_requested.connect(self._start_vision_worker_on_main_thread)
        self.subtitle_ready.connect(self._show_subtitle_on_main_thread)
        self.subtitle_fade_requested.connect(self._fade_subtitle_on_main_thread)
        self.barge_in_stop_requested.connect(self.stop_speaking)
        self.audio_level_updated.connect(self.window.update_mic_level)
        self.audio_level_updated.connect(
            lambda rms, _peak: self.subtitle_hud.set_audio_level(min(1.0, max(0.0, float(rms) * 14.0)))
        )
        self.tts_rms_updated.connect(self.subtitle_hud.set_audio_level)
        self.filter_saved_updated.connect(self.window.set_api_calls_saved)
        self.assistant_state_changed.connect(self._apply_assistant_state)
        self.activity_logged.connect(self.window.append_activity)
        self.usage_updated.connect(self._refresh_usage_views)
        self.recent_dictations_updated.connect(self._refresh_recent_dictations_view)
        self.error_occurred.connect(self._handle_error_on_main_thread)
        self.timer_start_requested.connect(self._start_qt_timer_on_main_thread)
        self.google_status_updated.connect(self.window.set_google_status)
        self.follow_up_start_requested.connect(self._enter_follow_up_window)
        self.follow_up_cooldown_requested.connect(self._schedule_follow_up_after_cooldown)
        self.follow_up_cancel_requested.connect(self.cancel_follow_up)
        self.follow_up_activity_detected.connect(self._reset_follow_up_timer)
        self.hud_badge_changed.connect(self.subtitle_hud.set_route_badge)
        self.latency_updated.connect(self.window.set_last_latency)

        # Wire control window user actions
        self.window.toggle_listening_clicked.connect(self.toggle_listening)
        self.window.voice_mode_changed.connect(self.set_voice_mode)
        self.window.energy_threshold_changed.connect(
            lambda val: self.set_energy_threshold(val, persist=False)
        )
        self.window.energy_threshold_committed.connect(
            lambda val: self.set_energy_threshold(val, persist=True)
        )
        self.window.autostart_toggled.connect(self._on_autostart_toggled)
        self.window.edge_glow_toggled.connect(
            lambda enabled: self.set_edge_glow_enabled(enabled, persist=True)
        )
        self.window.smart_polish_toggled.connect(
            lambda enabled: self.set_smart_polish_enabled(enabled, persist=True)
        )
        self.window.follow_up_mode_toggled.connect(
            lambda enabled: self.set_follow_up_mode_enabled(enabled, persist=True)
        )
        self.window.custom_alias_added.connect(self.add_custom_alias)
        self.window.custom_alias_removed.connect(self.remove_custom_alias)
        self.window.gemini_api_key_saved.connect(self.set_gemini_api_key)
        self.window.intelligence_mode_changed.connect(self.set_intelligence_mode)
        self.window.models_override_saved.connect(self.set_model_overrides)
        self.window.connect_google_clicked.connect(self.connect_google_account)
        self.window.recent_dictation_clicked.connect(self._retype_history_from_window)
        self.window.quit_clicked.connect(self.shutdown)

        # System tray setup
        self._tray = QSystemTrayIcon(self._idle_icon, self)
        self._tray.setToolTip("Smiley Fox Assistant - Loading Whisper model...")
        self._tray.activated.connect(self._on_tray_activated)

        self._menu = QMenu()
        self._open_window_action = QAction("Open Smiley Fox Assistant", self)
        self._open_window_action.triggered.connect(self.show_window)
        self._menu.addAction(self._open_window_action)

        self._toggle_action = QAction("Activate Listening (Ctrl+Alt+Space)", self)
        self._toggle_action.triggered.connect(self._on_tray_toggle_triggered)
        self._menu.addAction(self._toggle_action)

        self._highlight_action: QAction | None = None
        highlight_hotkey = (config.hotkeys.screen_highlight or "").strip()
        if highlight_hotkey:
            self._highlight_action = QAction("Highlight Screen", self)
            self._highlight_action.triggered.connect(self.trigger_screen_highlight)
            self._menu.addAction(self._highlight_action)

        self._menu.addSeparator()

        self._voice_mode_menu = self._menu.addMenu("Voice Mode")
        self._voice_mode_group = QActionGroup(self)
        self._voice_mode_group.setExclusive(True)
        self._voice_mode_actions: dict[str, QAction] = {}
        for mode_id, mode_label in _VOICE_MODE_OPTIONS:
            action = QAction(mode_label, self)
            action.setCheckable(True)
            action.setChecked(mode_id == self._voice_mode)
            action.triggered.connect(
                lambda _checked=False, m=mode_id: self.set_voice_mode(m)
            )
            self._voice_mode_group.addAction(action)
            self._voice_mode_menu.addAction(action)
            self._voice_mode_actions[mode_id] = action

        self._recent_dictations_menu = self._menu.addMenu("Recent Dictations")
        self._recent_dictations_menu.aboutToShow.connect(
            self._populate_recent_dictations_menu
        )

        self._menu.addSeparator()

        self._edge_glow_action = QAction("Screen Glow & Status Badge", self)
        self._edge_glow_action.setCheckable(True)
        self._edge_glow_action.setChecked(bool(getattr(config.overlay, "edge_glow_enabled", True)))
        self._edge_glow_action.triggered.connect(
            lambda checked=False: self.set_edge_glow_enabled(checked, persist=True)
        )
        self._menu.addAction(self._edge_glow_action)

        self._autostart_action = QAction("Start with Windows", self)
        self._autostart_action.setCheckable(True)
        self._autostart_action.setChecked(autostart_state)
        self._autostart_action.triggered.connect(self._on_autostart_toggled)
        self._menu.addAction(self._autostart_action)

        self._usage_menu = self._menu.addMenu("Daily Usage (PT)")
        self._usage_menu.aboutToShow.connect(self._populate_usage_menu)
        self._menu.aboutToShow.connect(self._populate_usage_menu)
        self._populate_usage_menu()
        self._refresh_usage_views()
        self._refresh_recent_dictations_view()

        self._clear_context_action = QAction("Clear Dictation Context", self)
        self._clear_context_action.triggered.connect(self.clear_dictation_context)
        self._menu.addAction(self._clear_context_action)

        self._menu.addSeparator()

        self._quit_action = QAction("Quit Smiley Fox Assistant", self)
        self._quit_action.triggered.connect(self.shutdown)
        self._menu.addAction(self._quit_action)

        self._tray.setContextMenu(self._menu)
        self._tray.show()

        if self.llm_client is None:
            self._show_tray_message(
                "Smiley Fox Assistant (Local Mode)",
                "GEMINI_API_KEY not found. Local Whisper & local commands are active; "
                "set GEMINI_API_KEY in .env to enable Gemini cleanup & screen highlight.",
            )

        self._start_global_hotkeys()

    def _start_global_hotkeys(self) -> None:
        """Register configured global hotkeys and the Esc barge-in listener via pynput."""
        hotkey_map: dict[str, Callable[[], None]] = {}
        toggle_hk = (self.config.hotkeys.toggle_listening or "").strip()
        highlight_hk = (self.config.hotkeys.screen_highlight or "").strip()

        if toggle_hk:
            hotkey_map[toggle_hk] = self._on_hotkey_toggle_listening
        if highlight_hk:
            hotkey_map[highlight_hk] = self._on_hotkey_screen_highlight

        if not hotkey_map:
            logger.warning("No global hotkeys configured; skipping GlobalHotKeys setup.")
        else:
            try:
                from pynput import keyboard as pynput_keyboard

                self._hotkeys = pynput_keyboard.GlobalHotKeys(hotkey_map)
                self._hotkeys.start()
                logger.info("Registered global hotkeys: %s", list(hotkey_map.keys()))
            except Exception as exc:
                logger.exception("Failed to register global hotkeys")
                self._hotkeys = None
                self._show_tray_message(
                    "Hotkey Warning",
                    f"Could not register global hotkeys: {exc}",
                )

        self._start_esc_listener()

    def _start_esc_listener(self) -> None:
        """Register a lightweight non-blocking Esc listener for TTS barge-in."""
        try:
            from pynput import keyboard as pynput_keyboard

            self._esc_key = pynput_keyboard.Key.esc
            self._esc_listener = pynput_keyboard.Listener(on_press=self._on_key_press)
            self._esc_listener.start()
            logger.info("Registered non-blocking Esc barge-in listener")
        except Exception:
            logger.exception("Failed to register Esc barge-in listener")
            self._esc_listener = None
            self._esc_key = None

    def _on_key_press(self, key: Any) -> None:
        try:
            if self._esc_key is not None and key == self._esc_key:
                if getattr(self, "_in_follow_up", False):
                    logger.info("Esc pressed during follow-up window; returning to idle")
                    cancel_sig = getattr(self, "follow_up_cancel_requested", None)
                    if cancel_sig is not None and hasattr(cancel_sig, "emit"):
                        cancel_sig.emit()
                    else:
                        SmartFlowApp.cancel_follow_up(self)
                if self.tts.is_speaking:
                    logger.info("Esc pressed during TTS playback; stopping speech")
                    self.stop_speaking()
        except Exception:
            logger.debug("Error handling key press in Esc listener", exc_info=True)

    def _on_hotkey_toggle_listening(self) -> None:
        logger.info(
            "Hotkey triggered: toggle_listening (%s)",
            self.config.hotkeys.toggle_listening,
        )
        self.toggle_listening_requested.emit()

    def _on_hotkey_screen_highlight(self) -> None:
        logger.info(
            "Hotkey triggered: screen_highlight (%s)",
            self.config.hotkeys.screen_highlight,
        )
        self.highlight_requested.emit()

    def _on_tray_toggle_triggered(self) -> None:
        logger.info("Tray menu triggered: toggle_listening")
        self.toggle_listening()

    def start_background_model_load(self) -> None:
        """Load local Whisper, Piper TTS, and cached Start Menu app index off the UI thread."""
        loader = threading.Thread(
            target=self._load_model_worker,
            name="SmileyFoxModelLoader",
            daemon=True,
        )
        loader.start()

        piper_loader = threading.Thread(
            target=self._load_piper_worker,
            name="SmileyFoxPiperLoader",
            daemon=True,
        )
        piper_loader.start()

        if hasattr(self.command_router, "warm_up") and callable(self.command_router.warm_up):
            try:
                self.command_router.warm_up()
            except Exception:
                logger.debug("StartMenuAppIndex warm_up failed", exc_info=True)
        else:
            app_index = getattr(self.command_router, "start_menu_index", None)
            if app_index is not None and hasattr(app_index, "start_warmup"):
                try:
                    app_index.start_warmup()
                except Exception:
                    logger.debug("StartMenuAppIndex start_warmup failed", exc_info=True)
            elif app_index is not None and hasattr(app_index, "build_index"):
                idx_loader = threading.Thread(
                    target=app_index.build_index,
                    name="SmileyFoxStartMenuIndexer",
                    daemon=True,
                )
                idx_loader.start()

    def _load_model_worker(self) -> None:
        try:
            logger.info("Loading Whisper model in background thread...")
            self.audio_engine.load_model()
            self._model_ready.set()
            device = self.audio_engine.active_device
            self._whisper_status_text = f"Whisper ({device.upper()})"
            logger.info("Whisper model loaded successfully (device=%s)", device)
            self.status_changed.emit(f"Ready ({device}) - Ctrl+Alt+Space to listen")
        except Exception as exc:
            self._model_load_error = str(exc)
            self._whisper_status_text = "Whisper Error"
            logger.exception("Failed to load Whisper model")
            self.error_occurred.emit(f"Failed to load Whisper model: {exc}")

    def _load_piper_worker(self) -> None:
        try:
            logger.info("Loading Piper TTS model in background thread...")
            self.tts.load_model()
            self._piper_status_text = "Piper Ready"
            logger.info("Piper TTS model loaded successfully")
            self.status_changed.emit(f"{self._whisper_status_text} • {self._piper_status_text}")
        except Exception:
            self._piper_status_text = "Subtitles Only"
            logger.exception("Failed to load Piper TTS model; continuing in subtitle-only mode")
            self.status_changed.emit(f"{self._whisper_status_text} • {self._piper_status_text}")

    def _restore_idle_or_listening_state(self) -> str:
        if self.tts.is_speaking:
            return "speaking"
        if self.audio_engine.is_listening:
            return "listening"
        return "off"

    def _apply_assistant_state(self, state: str) -> None:
        if self._is_shutting_down:
            return
        normalized = (state or "off").strip().lower()
        self.window.set_assistant_state(normalized)
        try:
            self.edge_glow.set_state(normalized)
        except ValueError:
            self.edge_glow.set_state("processing")
        self.subtitle_hud.set_follow_up_active(normalized == "follow_up")

    def show_window(self) -> None:
        """Show and raise the standalone Smiley Fox Assistant control window."""
        if self._is_shutting_down:
            return
        self._refresh_usage_views()
        self._refresh_recent_dictations_view()
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def set_energy_threshold(self, threshold: float, persist: bool = False) -> None:
        """Update the live audio energy threshold and optionally save to config.json."""
        clamped = max(0.0005, round(float(threshold), 4))
        self.audio_engine.set_energy_threshold(clamped)
        self.window.set_energy_threshold(clamped)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"audio": {"energy_threshold": clamped}},
            )
            logger.info("Energy threshold saved to config.json: %.4f (ok=%s)", clamped, saved)

    def set_edge_glow_enabled(self, enabled: bool, persist: bool = False) -> None:
        """Toggle the screen perimeter glow contour and top-center status badge."""
        flag = bool(enabled)
        self.config.overlay.edge_glow_enabled = flag
        self.edge_glow.set_enabled(flag)
        edge_action = getattr(self, "_edge_glow_action", None)
        if edge_action is not None:
            edge_action.blockSignals(True)
            edge_action.setChecked(flag)
            edge_action.blockSignals(False)
        self.window.set_edge_glow_checked(flag)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"overlay": {"edge_glow_enabled": flag}},
            )
            logger.info("Screen glow & status badge updated: enabled=%s (saved=%s)", flag, saved)

    def set_smart_polish_enabled(self, enabled: bool, persist: bool = False) -> None:
        """Toggle automatic filler removal & grammar polish on dictations >10 words."""
        flag = bool(enabled)
        typer_cfg = getattr(self.config, "typer", None)
        if typer_cfg is not None:
            typer_cfg.smart_polish_dictation = flag
        self.window.set_smart_polish_checked(flag)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"typer": {"smart_polish_dictation": flag}},
            )
            logger.info("Smart Polish Dictation updated: enabled=%s (saved=%s)", flag, saved)

    def _is_follow_up_enabled(self) -> bool:
        conv_cfg = getattr(getattr(self, "config", None), "conversation", None)
        if conv_cfg is None:
            return True
        return bool(getattr(conv_cfg, "follow_up_mode", True))

    def _get_follow_up_window_ms(self) -> int:
        conv_cfg = getattr(getattr(self, "config", None), "conversation", None)
        secs = float(getattr(conv_cfg, "follow_up_window_seconds", 5.0)) if conv_cfg else 5.0
        return max(500, int(round(secs * 1000.0)))

    def set_follow_up_mode_enabled(self, enabled: bool, persist: bool = False) -> None:
        """Toggle automatic 5-second conversational follow-up window after Q&A answers."""
        flag = bool(enabled)
        conv_cfg = getattr(self.config, "conversation", None)
        if conv_cfg is not None:
            conv_cfg.follow_up_mode = flag
        if not flag and getattr(self, "_in_follow_up", False):
            self.cancel_follow_up()
        if hasattr(self, "window") and hasattr(self.window, "set_follow_up_checked"):
            self.window.set_follow_up_checked(flag)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"conversation": {"follow_up_mode": flag}},
            )
            logger.info("Follow-Up Conversation Mode updated: enabled=%s (saved=%s)", flag, saved)

    def _enter_follow_up_window(self) -> None:
        """Open the mic for 5s after a Q&A answer with pulsing amber ring."""
        if getattr(self, "_is_shutting_down", False):
            return
        if not self._is_follow_up_enabled():
            return
        model_ready = getattr(self, "_model_ready", None)
        if model_ready is not None and hasattr(model_ready, "is_set") and not model_ready.is_set():
            return

        self._in_follow_up = True
        started_mic = False
        try:
            if not self.audio_engine.is_listening:
                self.audio_engine.start_listening()
                started_mic = True
            self.audio_engine.set_muted(False)
        except Exception as exc:
            logger.warning("Failed starting mic for follow-up window: %s", exc)
            self._in_follow_up = False
            self._follow_up_started_mic = False
            return

        self._follow_up_started_mic = started_mic
        self.assistant_state_changed.emit("follow_up")
        timer = getattr(self, "_follow_up_timer", None)
        if timer is not None:
            timer.start(self._get_follow_up_window_ms())
        logger.info("Entered conversational follow-up window (started_mic=%s)", started_mic)

    def _reset_follow_up_timer(self) -> None:
        if getattr(self, "_in_follow_up", False):
            timer = getattr(self, "_follow_up_timer", None)
            if timer is not None:
                timer.start(self._get_follow_up_window_ms())

    def _on_follow_up_timeout(self) -> None:
        logger.info("Follow-up silence timeout reached; returning to idle")
        self.cancel_follow_up()

    def _schedule_follow_up_after_cooldown(self, speak_token: int) -> None:
        """Delay mic reopening after Piper TTS finishes so speaker echo cannot self-trigger."""
        if getattr(self, "_is_shutting_down", False):
            return
        with self._speak_lock:
            if speak_token != self._speak_seq:
                return
        self._pending_follow_up_token = speak_token
        cooldown_timer = getattr(self, "_follow_up_cooldown_timer", None)
        cooldown_ms = int(getattr(self, "_follow_up_echo_cooldown_ms", _FOLLOW_UP_ECHO_COOLDOWN_MS))
        if cooldown_timer is not None and cooldown_ms > 0:
            cooldown_timer.start(cooldown_ms)
        else:
            self._enter_follow_up_window()

    def _on_follow_up_cooldown_timeout(self) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        token = int(getattr(self, "_pending_follow_up_token", 0))
        with self._speak_lock:
            if token != self._speak_seq:
                return
        self._enter_follow_up_window()

    def cancel_follow_up(self) -> None:
        """Exit follow-up mode cleanly and stop the mic if follow-up opened it."""
        cooldown_timer = getattr(self, "_follow_up_cooldown_timer", None)
        if cooldown_timer is not None:
            cooldown_timer.stop()
        timer = getattr(self, "_follow_up_timer", None)
        if timer is not None:
            timer.stop()
        was_in_follow_up = bool(getattr(self, "_in_follow_up", False))
        started_mic = bool(getattr(self, "_follow_up_started_mic", False))
        self._in_follow_up = False
        self._follow_up_started_mic = False

        stopped_own_mic = False
        if started_mic and getattr(self.audio_engine, "is_listening", False):
            try:
                self.audio_engine.stop_listening()
                stopped_own_mic = True
            except Exception:
                logger.debug("Error stopping follow-up mic", exc_info=True)
            listen_sig = getattr(self, "listening_state_changed", None)
            if listen_sig is not None and hasattr(listen_sig, "emit"):
                listen_sig.emit(False)

        if was_in_follow_up:
            fade_sig = getattr(self, "subtitle_fade_requested", None)
            if fade_sig is not None and hasattr(fade_sig, "emit"):
                fade_sig.emit(0)
            state_sig = getattr(self, "assistant_state_changed", None)
            if state_sig is not None and hasattr(state_sig, "emit"):
                next_state = (
                    "off"
                    if stopped_own_mic
                    else ("listening" if getattr(self.audio_engine, "is_listening", False) else "off")
                )
                state_sig.emit(next_state)

    def add_custom_alias(self, phrase: str, target: str) -> None:
        """Persist a new spoken-phrase -> app/URL/folder alias and hot-reload CommandRouter."""
        norm_phrase = " ".join(str(phrase or "").strip().lower().split())
        clean_target = str(target or "").strip()
        if not norm_phrase or not clean_target:
            return
        aliases = dict(getattr(self.config.commands, "custom_aliases", None) or {})
        aliases[norm_phrase] = clean_target
        self.config.commands.custom_aliases = aliases
        if hasattr(self.command_router, "set_custom_aliases"):
            self.command_router.set_custom_aliases(aliases)
        save_config_updates(self.config.config_path, {"commands": {"custom_aliases": aliases}})
        if hasattr(self, "window") and hasattr(self.window, "set_custom_aliases"):
            self.window.set_custom_aliases(aliases)
        logger.info("Added custom alias %r -> %r", norm_phrase, clean_target)

    def remove_custom_alias(self, phrase: str) -> None:
        """Remove a custom alias from config.json and hot-reload CommandRouter."""
        norm_phrase = " ".join(str(phrase or "").strip().lower().split())
        aliases = dict(getattr(self.config.commands, "custom_aliases", None) or {})
        if norm_phrase in aliases:
            aliases.pop(norm_phrase, None)
            self.config.commands.custom_aliases = aliases
            if hasattr(self.command_router, "set_custom_aliases"):
                self.command_router.set_custom_aliases(aliases)
            save_config_updates(self.config.config_path, {"commands": {"custom_aliases": aliases}})
            if hasattr(self, "window") and hasattr(self.window, "set_custom_aliases"):
                self.window.set_custom_aliases(aliases)
            logger.info("Removed custom alias %r", norm_phrase)

    def set_gemini_api_key(self, api_key: str) -> None:
        """Validate and persist ``GEMINI_API_KEY`` to ``config.json`` and refresh ``GeminiClient``."""
        is_valid, cleaned, err_msg = validate_gemini_api_key(api_key)
        if not is_valid:
            logger.warning("Rejected invalid GEMINI_API_KEY: %s", err_msg)
            set_warn = getattr(self.window, "set_api_key_warning", None)
            if callable(set_warn):
                set_warn(err_msg)
            self.window.append_activity(
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "intent": "error",
                    "error": err_msg,
                }
            )
            return

        set_warn = getattr(self.window, "set_api_key_warning", None)
        if callable(set_warn):
            set_warn("")

        saved = False
        try:
            saved = save_config_updates(
                self.config.config_path,
                {"api": {"gemini_api_key": cleaned}},
            )
        except Exception as exc:
            logger.exception("Failed writing GEMINI_API_KEY to config.json")
            if callable(set_warn):
                set_warn(f"Failed to save API key to config.json: {exc}")
            self.window.append_activity(
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "intent": "error",
                    "error": f"Failed to save Gemini API key to config.json: {exc}",
                }
            )
            return

        try:
            self.config.gemini_api_key = cleaned
            if cleaned:
                os.environ["GEMINI_API_KEY"] = cleaned
                self.llm_client = GeminiClient(
                    api_key=cleaned,
                    models=self.config.models,
                    usage_tracker=self.usage_tracker,
                )
                msg = "Gemini API key saved. Gemini cleanup & screen highlight enabled."
            else:
                os.environ.pop("GEMINI_API_KEY", None)
                self.llm_client = None
                msg = "Gemini API key cleared. Running in local-only mode."
        except Exception as exc:
            logger.exception("Failed re-initializing GeminiClient with updated GEMINI_API_KEY")
            if callable(set_warn):
                set_warn(f"Failed to initialize Gemini client: {exc}")
            self.window.append_activity(
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "intent": "error",
                    "error": f"Failed to initialize Gemini client: {exc}",
                }
            )
            return

        logger.info("GEMINI_API_KEY updated (configured=%s, saved=%s)", bool(cleaned), saved)
        self.window.append_activity(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "intent": "system",
                "output": msg,
            }
        )

    def set_intelligence_mode(self, mode: str, persist: bool = True) -> None:
        """Switch hybrid intelligence mode ('balanced', 'fast', 'max') and persist to config.json."""
        norm = str(mode or "balanced").strip().lower()
        if norm not in ("balanced", "fast", "max"):
            norm = "balanced"
        models_cfg = getattr(self.config, "models", None)
        if models_cfg is not None:
            models_cfg.intelligence_mode = norm
        if hasattr(self, "window") and hasattr(self.window, "set_intelligence_mode"):
            self.window.set_intelligence_mode(norm)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"models": {"intelligence_mode": norm}},
            )
            logger.info("Intelligence mode updated: %s (saved=%s)", norm, saved)
        self._emit_activity(
            intent="system",
            raw_transcript="Intelligence Mode",
            output=f"Switched intelligence mode to {norm}.",
        )

    def set_model_overrides(self, router_model: str, smart_model: str, persist: bool = True) -> None:
        """Persist custom router/smart model overrides to config.json and apply live."""
        r_clean = str(router_model or "").strip()
        s_clean = str(smart_model or "").strip()
        if not r_clean or not s_clean:
            return
        models_cfg = getattr(self.config, "models", None)
        if models_cfg is not None:
            models_cfg.router_model = r_clean
            models_cfg.dictation = r_clean
            models_cfg.smart_model = s_clean
        if hasattr(self, "window") and hasattr(self.window, "set_model_overrides"):
            self.window.set_model_overrides(r_clean, s_clean)
        if persist:
            saved = save_config_updates(
                self.config.config_path,
                {"models": {"router_model": r_clean, "smart_model": s_clean, "dictation": r_clean}},
            )
            logger.info(
                "Model overrides updated (router_model=%s, smart_model=%s, saved=%s)",
                r_clean,
                s_clean,
                saved,
            )
        self._emit_activity(
            intent="system",
            raw_transcript="Model Overrides",
            output=f"Router: {r_clean} • Smart: {s_clean}",
        )

    def connect_google_account(self) -> None:
        """Initiate Google OAuth 2.0 desktop sign-in off the Qt main thread.

        A fresh click cancels/supersedes any stale OAuth attempt instead of deadlocking,
        and a ``try/finally`` guard guarantees the UI always resets from 'Connecting...'.
        """
        if self._is_shutting_down:
            return

        seq_lock = getattr(self, "_google_connect_lock", None)
        if seq_lock is not None:
            with seq_lock:
                self._google_connect_seq = int(getattr(self, "_google_connect_seq", 0)) + 1
                my_seq = self._google_connect_seq
        else:
            self._google_connect_seq = int(getattr(self, "_google_connect_seq", 0)) + 1
            my_seq = self._google_connect_seq

        cancel_fn = getattr(self.google_workspace, "cancel_pending_connect", None)
        if callable(cancel_fn):
            try:
                cancel_fn()
            except Exception:
                logger.debug("cancel_pending_connect failed", exc_info=True)

        self.google_status_updated.emit(False, "Connecting to Google...")

        def _is_current() -> bool:
            return my_seq == int(getattr(self, "_google_connect_seq", my_seq))

        def _worker() -> None:
            emitted_final = False
            try:
                ok, msg = self.google_workspace.connect(interactive=True)
                if not _is_current():
                    emitted_final = True
                    return
                emitted_final = True
                self.google_status_updated.emit(ok, msg)
                self._emit_activity(
                    intent="system",
                    raw_transcript="Connect Google Account",
                    output=msg if ok else "",
                    error="" if ok else msg,
                )
                if not ok:
                    self.subtitle_ready.emit(msg, None, 5.0)
            except Exception as exc:
                logger.exception("Unexpected error during Google sign-in")
                if _is_current():
                    err = f"Google sign-in failed: {exc}"
                    emitted_final = True
                    self.google_status_updated.emit(False, err)
                    self._emit_activity(
                        intent="system",
                        raw_transcript="Connect Google Account",
                        error=err,
                    )
            finally:
                if not emitted_final and _is_current():
                    fallback = "Google sign-in interrupted. Click Connect Google Account to retry."
                    logger.warning("%s", fallback)
                    self.google_status_updated.emit(False, fallback)

        thread = threading.Thread(
            target=_worker,
            name="SmileyFoxGoogleOAuth",
            daemon=True,
        )
        thread.start()

    def _start_qt_timer_on_main_thread(self, duration_ms: int, label: str) -> None:
        """Schedule a non-blocking single-shot QTimer that alerts via SubtitleHUD + Piper TTS."""
        if self._is_shutting_down or not _PYQT6_AVAILABLE or QTimer is None:
            return
        timer = QTimer(self)
        timer.setSingleShot(True)
        safe_ms = max(100, int(duration_ms))

        def _on_timeout() -> None:
            timers = getattr(self, "_active_timers", None)
            if isinstance(timers, list) and timer in timers:
                timers.remove(timer)
            timer.deleteLater()
            if self._is_shutting_down:
                return
            self._play_chime("command")
            self._speak_reply("Timer done", hold_when_silent_s=6.0)
            self._emit_activity(
                intent="timer",
                raw_transcript=f"Timer ({label})",
                output="Timer done",
            )

        timer.timeout.connect(_on_timeout)
        self._active_timers.append(timer)
        timer.start(safe_ms)
        logger.info("Started non-blocking timer duration_ms=%d label=%r", safe_ms, label)

    def _record_conversation_turn(
        self,
        user_text: str,
        assistant_text: str,
        intent: str = "",
        window_title: str = "",
    ) -> None:
        ctx = getattr(self, "conversation_context", None)
        if ctx is not None and hasattr(ctx, "add_turn"):
            try:
                try:
                    ctx.add_turn(
                        user_text,
                        assistant_text,
                        intent=intent,
                        window_title=window_title,
                    )
                except TypeError:
                    ctx.add_turn(user_text, assistant_text, intent=intent)
            except Exception:
                logger.debug("Failed recording conversation turn", exc_info=True)

    def _record_screen_summary(self, summary: str, window_title: str = "") -> None:
        ctx = getattr(self, "conversation_context", None)
        if ctx is not None and hasattr(ctx, "set_last_screen_summary"):
            try:
                ctx.set_last_screen_summary(summary, window_title=window_title)
            except Exception:
                logger.debug("Failed recording screen summary", exc_info=True)

    def _get_recent_context_text(self) -> str:
        ctx = getattr(self, "conversation_context", None)
        if ctx is not None and hasattr(ctx, "format_for_prompt"):
            try:
                return str(ctx.format_for_prompt() or "").strip()
            except Exception:
                return ""
        return ""

    def _run_google_workspace_flow(
        self,
        kind: str,
        payload_text: str,
        *,
        raw_transcript: str,
        window_title: str,
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Execute Google Calendar or Tasks voice flows with graceful error handling."""
        route_name = "tasks" if kind.startswith("task_") else "calendar"
        state_sig = getattr(self, "assistant_state_changed", None)
        if state_sig is not None and hasattr(state_sig, "emit"):
            state_sig.emit("google_workspace")
        gw = getattr(self, "google_workspace", None)
        if gw is None or not gw.is_connected():
            msg = (
                "Google Account is not connected yet. Place credentials.json in the app "
                "folder and click Connect Google Account."
            )
            self._speak_reply(msg, perf=perf)
            self._emit_activity(
                intent=route_name,
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=msg,
            )
            return route_name

        now_iso = datetime.now().astimezone().isoformat()
        recent_ctx = SmartFlowApp._get_recent_context_text(self)
        if perf is not None:
            perf["route"] = route_name

        try:
            if kind == "calendar_add_screen":
                if self.llm_client is None:
                    msg = "GEMINI_API_KEY is required to extract calendar events from the screen."
                    self._speak_reply(msg, perf=perf)
                    self._emit_activity(
                        intent="calendar",
                        raw_transcript=raw_transcript,
                        window_title=window_title,
                        error=msg,
                    )
                    return "calendar"
                capture_t0 = time.perf_counter()
                img_bytes, monitor_rect = capture_active_monitor(max_edge=1280, jpeg_quality=80)
                if perf is not None:
                    perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
                vision_t0 = time.perf_counter()
                event_payload = _call_with_timeout(
                    lambda: self.llm_client.extract_calendar_event(
                        img_bytes,
                        raw_transcript,
                        now_iso=now_iso,
                        recent_context=recent_ctx,
                    ),
                    VISION_TIMEOUT_SECONDS,
                )
                if perf is not None:
                    perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
                gw.create_calendar_event(event_payload)
                reply = f"Added {event_payload.title} to your calendar."
                self._play_chime("command")
                self._speak_reply(reply, monitor_rect=monitor_rect, perf=perf)
                SmartFlowApp._record_conversation_turn(self, raw_transcript, reply, "calendar")
                self._emit_activity(
                    intent="calendar",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=f"{reply} ({event_payload.start_iso})",
                )
                return "calendar"

            if kind == "task_add_screen":
                if self.llm_client is None:
                    msg = "GEMINI_API_KEY is required to extract tasks from the screen."
                    self._speak_reply(msg, perf=perf)
                    self._emit_activity(
                        intent="tasks",
                        raw_transcript=raw_transcript,
                        window_title=window_title,
                        error=msg,
                    )
                    return "tasks"
                capture_t0 = time.perf_counter()
                img_bytes, monitor_rect = capture_active_monitor(max_edge=1280, jpeg_quality=80)
                if perf is not None:
                    perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
                vision_t0 = time.perf_counter()
                task_payload = _call_with_timeout(
                    lambda: self.llm_client.extract_task(
                        raw_transcript,
                        now_iso=now_iso,
                        image_bytes=img_bytes,
                        recent_context=recent_ctx,
                    ),
                    VISION_TIMEOUT_SECONDS,
                )
                if perf is not None:
                    perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
                gw.create_task(task_payload)
                reply = f"Added {task_payload.title} to your tasks."
                self._play_chime("command")
                self._speak_reply(reply, monitor_rect=monitor_rect, perf=perf)
                SmartFlowApp._record_conversation_turn(self, raw_transcript, reply, "tasks")
                self._emit_activity(
                    intent="tasks",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=reply,
                )
                return "tasks"

            if kind == "task_add_voice":
                resolved_task = payload_text
                ctx = getattr(self, "conversation_context", None)
                if ctx is not None and hasattr(ctx, "resolve_pronoun_reference"):
                    resolved_ref = ctx.resolve_pronoun_reference(payload_text)
                    if resolved_ref:
                        resolved_task = resolved_ref
                if self.llm_client is not None:
                    task_payload = _call_with_timeout(
                        lambda: self.llm_client.extract_task(
                            resolved_task,
                            now_iso=now_iso,
                            image_bytes=None,
                            recent_context=recent_ctx,
                        ),
                        LLM_TIMEOUT_SECONDS,
                    )
                else:
                    task_payload = GoogleTaskPayload(title=resolved_task)
                gw.create_task(task_payload)
                reply = f"Added {task_payload.title} to your tasks."
                self._play_chime("command")
                self._speak_reply(reply, perf=perf)
                SmartFlowApp._record_conversation_turn(self, raw_transcript, reply, "tasks")
                self._emit_activity(
                    intent="tasks",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=reply,
                )
                return "tasks"

            # calendar_today / calendar_next
            events = gw.get_today_events()
            mode = "next" if kind == "calendar_next" else "today"
            reply = format_events_summary(events, mode=mode)
            self._play_chime("command")
            self._speak_reply(reply, perf=perf)
            SmartFlowApp._record_conversation_turn(self, raw_transcript, reply, "calendar")
            self._emit_activity(
                intent="calendar",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=reply,
            )
            return "calendar"
        except Exception as exc:
            logger.exception("Google Workspace flow %r failed", kind)
            exc_lower = str(exc).lower()
            if any(tok in exc_lower for tok in ("session expired", "invalid_grant", "revoked", "expired")):
                status_sig = getattr(self, "google_status_updated", None)
                if status_sig is not None and hasattr(status_sig, "emit"):
                    status_sig.emit(False, str(exc))
            err = f"Google {route_name} request failed: {exc}"
            concise = err if len(err) <= 120 else f"{err[:117]}..."
            self._speak_reply(concise, perf=perf)
            self._emit_activity(
                intent=route_name,
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=err,
            )
            return route_name

    def _on_audio_level(self, rms: float, peak: float) -> None:
        if not self._is_shutting_down:
            self.audio_level_updated.emit(rms, peak)
            if getattr(self, "_in_follow_up", False):
                thr = float(
                    getattr(getattr(self.audio_engine, "audio_config", None), "energy_threshold", 0.012)
                )
                if rms >= thr:
                    sig = getattr(self, "follow_up_activity_detected", None)
                    if sig is not None and hasattr(sig, "emit"):
                        sig.emit()

    def _on_tts_audio_chunk(self, rms: float) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        try:
            value = float(rms)
        except (TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value):
            value = 0.0
        scaled = min(1.0, max(0.0, value * 4.5))
        sig = getattr(self, "tts_rms_updated", None)
        if sig is not None:
            sig.emit(scaled)

    def _record_api_call_saved(self, reason: str) -> int:
        lock = getattr(self, "_filter_lock", None)
        if lock is not None:
            with lock:
                count = int(getattr(self, "_api_calls_saved", 0)) + 1
                self._api_calls_saved = count
        else:
            count = int(getattr(self, "_api_calls_saved", 0)) + 1
            self._api_calls_saved = count
        logger.info("[FILTER] reason=%s total_saved=%d", reason, count)
        sig = getattr(self, "filter_saved_updated", None)
        if sig is not None:
            sig.emit(count)
        return count

    def _on_audio_filtered(self, reason: str) -> None:
        if not getattr(self, "_is_shutting_down", False):
            self._record_api_call_saved(reason)

    def _refresh_usage_views(self) -> None:
        try:
            counts = self.usage_tracker.get_today_counts()
            total = self.usage_tracker.get_total_today()
            self.window.update_usage(counts, total)
        except Exception:
            logger.debug("Failed to refresh GUI usage view", exc_info=True)

    def _refresh_recent_dictations_view(self) -> None:
        try:
            history = self.typer.get_history()
            self.window.update_recent_dictations(history)
        except Exception:
            logger.debug("Failed to refresh GUI recent dictations", exc_info=True)

    def _capture_external_hwnd(self) -> None:
        hwnd = _get_foreground_hwnd()
        if not hwnd:
            return
        try:
            own_hwnd = int(self.window.winId())
        except Exception:
            own_hwnd = 0
        if hwnd != own_hwnd:
            self._last_external_hwnd = hwnd

    def _retype_history_from_window(self, index: int) -> None:
        """Restore focus to the last external window and re-paste a recent dictation."""
        target_hwnd = self._last_external_hwnd
        if target_hwnd:
            _restore_foreground_hwnd(target_hwnd)
        else:
            self.window.lower()

        def _run() -> None:
            try:
                ok = self.typer.retype_history_item(index)
                logger.info("Window recent dictation re-paste index=%d ok=%s", index, ok)
            except Exception:
                logger.exception("Failed to re-paste recent dictation index=%d", index)

        timer = threading.Timer(0.18, _run)
        timer.daemon = True
        timer.start()

    @property
    def voice_mode(self) -> str:
        """Return the active voice output mode."""
        return self._voice_mode

    def set_voice_mode(self, mode: str) -> None:
        """Switch the active voice output mode and update tray state."""
        normalized = (mode or "").strip()
        if normalized not in _VALID_VOICE_MODES:
            logger.warning("Ignoring invalid voice mode: %r", mode)
            return

        previous = self._voice_mode
        self._voice_mode = normalized

        target_action = self._voice_mode_actions.get(normalized)
        if target_action is not None:
            target_action.blockSignals(True)
            target_action.setChecked(True)
            target_action.blockSignals(False)
        self.window.set_voice_mode(normalized)

        if normalized != "hybrid_piper" and self.tts.is_speaking:
            self.stop_speaking()

        if previous != normalized:
            logger.info("Voice mode changed: %s -> %s", previous, normalized)

        if normalized == "gemini_live_stub":
            note = "Gemini Live streaming is a stub — using local routing"
            self.subtitle_ready.emit(note, None, 4.0)
            self._show_tray_message("Voice Mode", note)

    def _populate_recent_dictations_menu(self) -> None:
        self._recent_dictations_menu.clear()
        try:
            history = self.typer.get_history()
        except Exception as exc:
            logger.exception("Failed to read dictation history")
            err_action = QAction(f"Error loading history: {exc}", self._recent_dictations_menu)
            err_action.setEnabled(False)
            self._recent_dictations_menu.addAction(err_action)
            return

        if not history:
            empty_action = QAction("No recent dictations", self._recent_dictations_menu)
            empty_action.setEnabled(False)
            self._recent_dictations_menu.addAction(empty_action)
            return

        for idx, item in enumerate(history):
            display = " ".join(item.split())
            if len(display) > _MAX_DICTATION_LABEL_CHARS:
                display = f"{display[: _MAX_DICTATION_LABEL_CHARS - 3]}..."
            # Escape '&' so Qt does not interpret it as a menu mnemonic.
            action = QAction(display.replace("&", "&&"), self._recent_dictations_menu)
            action.triggered.connect(
                lambda _checked=False, i=idx: self._retype_history_async(i)
            )
            self._recent_dictations_menu.addAction(action)

    def _retype_history_async(self, index: int) -> None:
        """Wait briefly for the tray menu to close, then re-paste history item off the UI thread."""
        def _run() -> None:
            try:
                ok = self.typer.retype_history_item(index)
                logger.info("Recent dictation re-paste index=%d ok=%s", index, ok)
            except Exception:
                logger.exception("Failed to re-paste recent dictation index=%d", index)

        timer = threading.Timer(0.15, _run)
        timer.daemon = True
        timer.start()

    def _play_chime(self, kind: str) -> None:
        if getattr(self.config.tts, "chimes_enabled", True):
            self.audio_engine.play_chime(kind)

    def stop_speaking(self) -> None:
        """Immediately halt Piper TTS playback, unmute mic, and fade out subtitle HUD."""
        with self._speak_lock:
            self._speak_seq += 1
        cooldown_timer = getattr(self, "_follow_up_cooldown_timer", None)
        if cooldown_timer is not None:
            try:
                cooldown_timer.stop()
            except Exception:
                logger.debug("Error stopping follow-up cooldown timer", exc_info=True)
        try:
            self.tts.stop()
        except Exception:
            logger.debug("Error stopping PiperTTS", exc_info=True)
        try:
            self.audio_engine.set_muted(False)
        except Exception:
            logger.debug("Error unmuting AudioEngine", exc_info=True)
        tts_rms_sig = getattr(self, "tts_rms_updated", None)
        if tts_rms_sig is not None:
            tts_rms_sig.emit(0.0)
        self.subtitle_fade_requested.emit(0)
        self.assistant_state_changed.emit(
            "listening" if self.audio_engine.is_listening else "off"
        )

    def _emit_latency_metric(self, route: str, perf: dict[str, Any] | None) -> None:
        if perf is None:
            return
        total_ms = _log_perf_metrics(route, perf)
        lat_sig = getattr(self, "latency_updated", None)
        if lat_sig is not None and hasattr(lat_sig, "emit"):
            lat_sig.emit(float(total_ms), str(route))

    def _speak_reply(
        self,
        text: str,
        monitor_rect: dict[str, int] | None = None,
        hold_when_silent_s: float = 6.0,
        perf: dict[str, Any] | None = None,
        enable_follow_up: bool = False,
        route_badge: str = "",
    ) -> None:
        """Show reply text in SubtitleHUD and speak it via Piper when active."""
        reply = (text or "").strip()
        if not reply or getattr(self, "_is_shutting_down", False):
            return
        self._last_spoken_reply = reply
        if route_badge:
            badge_sig = getattr(self, "hud_badge_changed", None)
            if badge_sig is not None and hasattr(badge_sig, "emit"):
                badge_sig.emit(route_badge)

        should_speak = self._voice_mode == "hybrid_piper" and self.tts.is_loaded
        if should_speak:
            with self._speak_lock:
                self._speak_seq += 1
                speak_token = self._speak_seq

            tts_t0 = time.perf_counter()
            if perf is not None:
                perf["_deferred_log"] = True
            perf_logged = False
            perf_log_lock = threading.Lock()

            def _flush_perf_once(route_override: str | None = None) -> None:
                nonlocal perf_logged
                if perf is None:
                    return
                with perf_log_lock:
                    if perf_logged:
                        return
                    perf_logged = True
                SmartFlowApp._emit_latency_metric(
                    self, route_override or str(perf.get("route", "unknown")), perf
                )

            self.subtitle_ready.emit(reply, monitor_rect, None)

            def _on_start() -> None:
                if getattr(self, "_is_shutting_down", False):
                    return
                with self._speak_lock:
                    if speak_token != self._speak_seq:
                        return
                try:
                    self.audio_engine.set_muted(True)
                except Exception:
                    logger.debug("Error muting AudioEngine on TTS start", exc_info=True)
                self.assistant_state_changed.emit("speaking")

            def _on_audio_start() -> None:
                if perf is not None:
                    perf["tts_start_ms"] = (time.perf_counter() - tts_t0) * 1000.0
                    _flush_perf_once()

            def _on_finish() -> None:
                _flush_perf_once()
                with self._speak_lock:
                    if speak_token != self._speak_seq:
                        return
                if not getattr(self, "_is_shutting_down", False):
                    tts_rms_sig = getattr(self, "tts_rms_updated", None)
                    if tts_rms_sig is not None:
                        tts_rms_sig.emit(0.0)
                    if enable_follow_up and SmartFlowApp._is_follow_up_enabled(self):
                        # Keep mic muted during the 400ms speaker echo cooldown before reopening.
                        cd_sig = getattr(self, "follow_up_cooldown_requested", None)
                        if (
                            getattr(self, "_follow_up_cooldown_timer", None) is not None
                            and cd_sig is not None
                            and hasattr(cd_sig, "emit")
                        ):
                            cd_sig.emit(speak_token)
                            return
                        try:
                            self.audio_engine.set_muted(False)
                        except Exception:
                            logger.debug("Error unmuting AudioEngine on TTS finish", exc_info=True)
                        fu_sig = getattr(self, "follow_up_start_requested", None)
                        if fu_sig is not None and hasattr(fu_sig, "emit"):
                            fu_sig.emit()
                            return
                    try:
                        self.audio_engine.set_muted(False)
                    except Exception:
                        logger.debug("Error unmuting AudioEngine on TTS finish", exc_info=True)
                    self.subtitle_fade_requested.emit(0)
                    self.assistant_state_changed.emit(
                        "listening" if self.audio_engine.is_listening else "off"
                    )
                else:
                    try:
                        self.audio_engine.set_muted(False)
                    except Exception:
                        logger.debug("Error unmuting AudioEngine on TTS finish", exc_info=True)

            on_audio_chunk = getattr(self, "_on_tts_audio_chunk", None)
            try:
                self.tts.speak(
                    reply,
                    on_start=_on_start,
                    on_finish=_on_finish,
                    on_audio_start=_on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                )
            except TypeError:
                try:
                    self.tts.speak(
                        reply,
                        on_start=_on_start,
                        on_finish=_on_finish,
                        on_audio_start=_on_audio_start,
                    )
                except TypeError:
                    # Backward compat with test fakes that omit on_audio_start / on_audio_chunk
                    self.tts.speak(reply, on_start=_on_start, on_finish=_on_finish)
        else:
            self.subtitle_ready.emit(reply, monitor_rect, hold_when_silent_s)
            if enable_follow_up and SmartFlowApp._is_follow_up_enabled(self):
                fu_sig = getattr(self, "follow_up_start_requested", None)
                if fu_sig is not None and hasattr(fu_sig, "emit"):
                    fu_sig.emit()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            logger.info("Tray icon double-clicked: show_window")
            self.show_window()

    def _on_autostart_toggled(self, checked: bool) -> None:
        logger.info("Autostart toggled: requested=%s", checked)
        ok = set_autostart(checked, app_name="Smiley Fox Assistant")
        if not ok:
            logger.warning("Failed to update Windows startup registry entry (checked=%s)", checked)
            actual = is_autostart_enabled("Smiley Fox Assistant")
            self._autostart_action.blockSignals(True)
            self._autostart_action.setChecked(actual)
            self._autostart_action.blockSignals(False)
            self.window.set_autostart_checked(actual)
            self._show_tray_message(
                "Autostart Error",
                "Unable to update Windows startup registry entry.",
            )
            return

        self._autostart_action.blockSignals(True)
        self._autostart_action.setChecked(checked)
        self._autostart_action.blockSignals(False)
        self.window.set_autostart_checked(checked)

    def _populate_usage_menu(self) -> None:
        self._usage_menu.clear()
        try:
            counts = self.usage_tracker.get_today_counts()
            total = self.usage_tracker.get_total_today()
        except Exception as exc:
            logger.exception("Failed to query daily usage counts")
            err_action = QAction(f"Error loading usage: {exc}", self._usage_menu)
            err_action.setEnabled(False)
            self._usage_menu.addAction(err_action)
            return

        if counts:
            for model, count in sorted(counts.items()):
                item = QAction(f"{model}: {count} calls", self._usage_menu)
                item.setEnabled(False)
                self._usage_menu.addAction(item)
        else:
            empty_item = QAction("No API calls today", self._usage_menu)
            empty_item.setEnabled(False)
            self._usage_menu.addAction(empty_item)

        self._usage_menu.addSeparator()
        total_item = QAction(f"Total today: {total} calls", self._usage_menu)
        total_item.setEnabled(False)
        self._usage_menu.addAction(total_item)

        reset_item = QAction("Resets daily at 00:00 America/Los_Angeles", self._usage_menu)
        reset_item.setEnabled(False)
        self._usage_menu.addAction(reset_item)

    def toggle_listening(self) -> None:
        """Toggle continuous Whisper dictation/command/highlight listening on or off."""
        if self._is_shutting_down:
            logger.debug("toggle_listening ignored: app is shutting down")
            return

        now = time.monotonic()
        if now - self._last_toggle_monotonic < 0.4:
            logger.debug("toggle_listening debounced (delta=%.3fs)", now - self._last_toggle_monotonic)
            return
        self._last_toggle_monotonic = now

        currently_listening = self.audio_engine.is_listening
        logger.info("toggle_listening requested (currently_listening=%s)", currently_listening)

        # Manual toggle immediately cancels any pending echo guard, follow-up window, or TTS playback
        fu_cd_timer = getattr(self, "_follow_up_cooldown_timer", None)
        cooldown_was_active = False
        if fu_cd_timer is not None:
            try:
                is_active_fn = getattr(fu_cd_timer, "isActive", None)
                cooldown_was_active = bool(is_active_fn()) if callable(is_active_fn) else False
                fu_cd_timer.stop()
            except Exception:
                logger.debug("Error stopping follow-up cooldown timer", exc_info=True)
        fu_timer = getattr(self, "_follow_up_timer", None)
        if fu_timer is not None:
            try:
                fu_timer.stop()
            except Exception:
                logger.debug("Error stopping follow-up timer", exc_info=True)
        if hasattr(self, "_pending_follow_up_token"):
            self._pending_follow_up_token = 0
        if cooldown_was_active:
            speak_lock = getattr(self, "_speak_lock", None)
            if speak_lock is not None:
                with speak_lock:
                    self._speak_seq = int(getattr(self, "_speak_seq", 0)) + 1
            else:
                self._speak_seq = int(getattr(self, "_speak_seq", 0)) + 1
        tts_obj = getattr(self, "tts", None)
        if tts_obj is not None and getattr(tts_obj, "is_speaking", False):
            try:
                self.stop_speaking()
            except Exception:
                logger.debug("Error stopping TTS on manual hotkey toggle", exc_info=True)
        elif cooldown_was_active or getattr(self, "_in_follow_up", False):
            try:
                self.audio_engine.set_muted(False)
            except Exception:
                logger.debug("Error unmuting AudioEngine on manual hotkey toggle", exc_info=True)
        self._in_follow_up = False
        self._follow_up_started_mic = False

        if currently_listening:
            try:
                self.audio_engine.stop_listening()
            except Exception as exc:
                logger.exception("Failed to stop listening")
                self._show_tray_message("Audio Error", f"Could not stop microphone: {exc}")
                return
            self._play_chime("listen_off")
            self.listening_state_changed.emit(False)
            logger.info("Listening state changed: active=False")
            return

        if self._model_load_error is not None:
            logger.warning("Cannot start listening; Whisper model error: %s", self._model_load_error)
            self._show_tray_message("Whisper Error", self._model_load_error)
            return

        if not self._model_ready.is_set():
            logger.info("Cannot start listening yet; Whisper model still loading")
            self._show_tray_message(
                "Smiley Fox Assistant",
                "Whisper model is still loading. Please try again in a moment.",
            )
            return

        try:
            self.audio_engine.start_listening()
            self._play_chime("listen_on")
            self.listening_state_changed.emit(True)
            logger.info("Listening state changed: active=True (device=%s)", self.audio_engine.active_device)
        except Exception as exc:
            logger.exception("Failed to start listening")
            self._show_tray_message("Audio Error", f"Could not start microphone: {exc}")

    def _on_listening_state_changed(self, active: bool) -> None:
        self.window.set_listening_state(active)
        if active:
            self._tray.setIcon(self._active_icon)
            self._toggle_action.setText("Deactivate Listening (Ctrl+Alt+Space)")
            self._tray.setToolTip(
                f"Smiley Fox Assistant - Listening ({self.audio_engine.active_device})"
            )
            self._apply_assistant_state("listening")
        else:
            self._tray.setIcon(self._idle_icon)
            self._toggle_action.setText("Activate Listening (Ctrl+Alt+Space)")
            device = self.audio_engine.active_device or "idle"
            self._tray.setToolTip(f"Smiley Fox Assistant - Idle ({device})")
            self._apply_assistant_state("speaking" if self.tts.is_speaking else "off")

    def clear_dictation_context(self) -> None:
        """Clear the rolling Gemini dictation context buffer, paragraph memory, and short-term turns."""
        SmartFlowApp._reset_dictation_buffer(self)
        ctx = getattr(self, "conversation_context", None)
        if ctx is not None and hasattr(ctx, "clear"):
            ctx.clear()
        if self.llm_client is None:
            self._show_tray_message(
                "Smiley Fox Assistant",
                "Short-term context cleared (GEMINI_API_KEY not configured).",
            )
            return
        self.llm_client.reset_dictation_context()
        logger.info("Dictation context cleared by user")
        self._show_tray_message("Smiley Fox Assistant", "Dictation context cleared.")

    @property
    def paste_count(self) -> int:
        """Return how many individual paste operations belong to the active dictation buffer."""
        return int(getattr(self, "_dictation_paste_count", 0))

    def _reset_dictation_buffer(self) -> None:
        buf = getattr(self, "_dictation_buffer", None)
        if isinstance(buf, list):
            buf.clear()
        else:
            self._dictation_buffer = []
        self._dictation_paste_count = 0
        self._last_dictated_text = ""
        self.last_dictation_text = ""
        self.last_dictation_hwnd = 0
        self.last_dictation_time = 0.0

    def _record_dictation_entry(self, text: str, hwnd: int, now: float | None = None) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        now_ts = time.monotonic() if now is None else float(now)
        target_hwnd = int(hwnd or 0)
        buf = getattr(self, "_dictation_buffer", None)
        if not isinstance(buf, list):
            buf = []
            self._dictation_buffer = buf
        if buf and (
            target_hwnd == 0
            or int(buf[-1].get("hwnd", 0)) != target_hwnd
            or (now_ts - float(buf[-1].get("timestamp", 0.0))) >= _DICTATION_BUFFER_TTL_S
        ):
            buf.clear()
        buf.append({"text": cleaned, "hwnd": target_hwnd, "timestamp": now_ts})
        if len(buf) > _DICTATION_BUFFER_MAX_ENTRIES:
            del buf[: len(buf) - _DICTATION_BUFFER_MAX_ENTRIES]
        self._dictation_paste_count = len(buf)
        self._last_dictated_text = cleaned
        self.last_dictation_text = cleaned
        self.last_dictation_hwnd = target_hwnd
        self.last_dictation_time = now_ts

    def _prune_dictation_buffer(self, current_hwnd: int, now: float | None = None) -> list[dict[str, Any]]:
        now_ts = time.monotonic() if now is None else float(now)
        hwnd = int(current_hwnd or 0)
        buf = getattr(self, "_dictation_buffer", None)
        if not isinstance(buf, list):
            # Backward compatibility with legacy test doubles that only set last_dictation_*
            last_text = str(
                getattr(self, "last_dictation_text", "")
                or getattr(self, "_last_dictated_text", "")
                or ""
            ).strip()
            last_hwnd = int(getattr(self, "last_dictation_hwnd", 0) or 0)
            last_time = float(getattr(self, "last_dictation_time", 0.0) or 0.0)
            age_s = (now_ts - last_time) if last_time > 0.0 else float("inf")
            if last_text and last_hwnd != 0 and hwnd == last_hwnd and age_s < _DICTATION_BUFFER_TTL_S:
                return [{"text": last_text, "hwnd": last_hwnd, "timestamp": last_time}]
            return []

        if not buf:
            self._dictation_paste_count = 0
            return []

        latest_hwnd = int(buf[-1].get("hwnd", 0) or 0)
        latest_ts = float(buf[-1].get("timestamp", 0.0) or 0.0)
        if (
            hwnd == 0
            or latest_hwnd == 0
            or latest_hwnd != hwnd
            or (now_ts - latest_ts) >= _DICTATION_BUFFER_TTL_S
        ):
            SmartFlowApp._reset_dictation_buffer(self)
            return []

        valid_entries = [
            entry
            for entry in buf
            if str(entry.get("text", "")).strip()
            and int(entry.get("hwnd", 0) or 0) == hwnd
            and (now_ts - float(entry.get("timestamp", 0.0) or 0.0)) < _DICTATION_BUFFER_TTL_S
        ]
        buf[:] = valid_entries
        self._dictation_paste_count = len(buf)
        if buf:
            self._last_dictated_text = str(buf[-1]["text"]).strip()
            self.last_dictation_text = self._last_dictated_text
            self.last_dictation_hwnd = hwnd
            self.last_dictation_time = float(buf[-1]["timestamp"])
        else:
            SmartFlowApp._reset_dictation_buffer(self)
        return list(buf)

    def _on_audio_status(self, message: str) -> None:
        logger.debug("AudioEngine status: %s", message)
        self.status_changed.emit(message)

    def _on_audio_error(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _on_transcript(self, transcript: str) -> None:
        """Handle transcribed speech in AudioEngine's background thread."""
        self.process_transcript(transcript)

    def _emit_activity(
        self,
        *,
        intent: str,
        raw_transcript: str,
        window_title: str = "",
        output: str = "",
        error: str = "",
    ) -> None:
        self.activity_logged.emit(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "intent": intent,
                "window_title": window_title,
                "raw_transcript": raw_transcript,
                "output": output,
                "error": error,
            }
        )

    def _execute_action_steps(
        self,
        actions: list[Any],
        *,
        window_title: str = "",
        process_name: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Execute sequential ActionSteps via CommandRouter, off the Qt main thread."""

        def _run(deferred_log: bool = False) -> str:
            if any(getattr(step, "type", "") == "search_web" for step in (actions or [])):
                state_sig = getattr(self, "assistant_state_changed", None)
                if state_sig is not None and hasattr(state_sig, "emit"):
                    state_sig.emit("searching")
            action_t0 = time.perf_counter()
            try:
                cmd_result = self.command_router.execute_actions(
                    actions,
                    typer=self.typer,
                    active_window_title=window_title,
                    active_process_name=process_name,
                )
                if perf is not None:
                    perf["action_ms"] = (time.perf_counter() - action_t0) * 1000.0
            except Exception as exc:
                if perf is not None:
                    perf["action_ms"] = (time.perf_counter() - action_t0) * 1000.0
                logger.exception("route=actions failed for actions=%r", actions)
                self.error_occurred.emit(f"Action failed: {exc}")
                self._emit_activity(
                    intent="error",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    error=f"Action failed: {exc}",
                )
                if deferred_log and perf is not None:
                    perf["route"] = "error"
                    _log_perf_metrics("error", perf)
                return "error"

            if cmd_result.matched:
                desc = cmd_result.description or cmd_result.command_name or "Action executed"
                logger.info(
                    "route=actions matched=%s description=%r count=%d",
                    cmd_result.command_name,
                    desc,
                    len(actions),
                )
                self._play_chime("command")
                self.subtitle_ready.emit(desc, None, 3.0)
                self.status_changed.emit(f"Action: {desc}")
                self._emit_activity(
                    intent="actions",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=desc,
                )
            else:
                hint = cmd_result.description or "Could not execute action."
                logger.warning("route=actions unmatched actions=%r hint=%r", actions, hint)
                self.subtitle_ready.emit(hint, None, 3.5)
                self.status_changed.emit(hint)
                self._emit_activity(
                    intent="actions",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    error=hint,
                )

            if deferred_log and perf is not None:
                perf["route"] = "actions"
                _log_perf_metrics("actions", perf)
            return "actions"

        on_qt_main = False
        if _PYQT6_AVAILABLE and isinstance(self, SmartFlowApp):
            try:
                from PyQt6.QtCore import QCoreApplication, QThread

                app_inst = QCoreApplication.instance()
                on_qt_main = (
                    app_inst is not None and QThread.currentThread() == app_inst.thread()
                )
            except Exception:
                on_qt_main = False

        if on_qt_main:
            if perf is not None:
                perf["_deferred_log"] = True
            worker = threading.Thread(
                target=_run,
                kwargs={"deferred_log": True},
                name="SmileyFoxActionExecutor",
                daemon=True,
            )
            worker.start()
            return "actions"

        return _run(deferred_log=False)

    def process_transcript(self, transcript: str) -> str:
        """Route one utterance through barge-in, zero-API fast router, Gemini router, or local fallback.

        Executed off the Qt main thread. Overlay/subtitle/GUI updates are bridged onto
        the Qt main thread via signals.
        """
        text = (transcript or "").strip()
        if not text:
            logger.info("route=empty ignoring blank transcript")
            return "empty"

        is_filtered, filter_reason = is_hallucination_or_empty_transcript(text)
        if is_filtered:
            recorder = getattr(self, "_record_api_call_saved", None)
            if callable(recorder):
                recorder(filter_reason)
            else:
                SmartFlowApp._record_api_call_saved(self, filter_reason)
            logger.info(
                "route=filtered reason=%s utterance=%r (0 API calls)",
                filter_reason,
                text,
            )
            return "filtered"

        self._capture_external_hwnd()
        window_title = get_foreground_window_title()
        process_name = get_foreground_process_name()

        consumed_follow_up = bool(getattr(self, "_in_follow_up", False))
        follow_up_owned_mic = bool(getattr(self, "_follow_up_started_mic", False))
        if consumed_follow_up:
            self._in_follow_up = False
            fu_cd_timer = getattr(self, "_follow_up_cooldown_timer", None)
            if fu_cd_timer is not None:
                try:
                    fu_cd_timer.stop()
                except Exception:
                    logger.debug("Error stopping follow-up cooldown timer", exc_info=True)
            fu_timer = getattr(self, "_follow_up_timer", None)
            if fu_timer is not None:
                fu_timer.stop()

        get_perf = getattr(self.audio_engine, "get_last_perf", None)
        audio_perf = get_perf() if callable(get_perf) else {}
        perf: dict[str, Any] = {
            "route": "unknown",
            "fast_path": None,
            "vad_wait_ms": audio_perf.get("vad_wait_ms"),
            "whisper_ms": audio_perf.get("whisper_ms"),
            "intent_ms": None,
            "capture_ms": None,
            "vision_ms": None,
            "action_ms": None,
            "paste_ms": None,
            "tts_start_ms": None,
            "_deferred_log": False,
        }

        # 3. Zero-API barge-in kill-switch first
        if is_barge_in_stop(text):
            logger.info("route=barge_in utterance=%r", text)
            self.stop_speaking()
            self.subtitle_ready.emit("Stopped speaking", None, 2.0)
            self._emit_activity(
                intent="barge_in",
                raw_transcript=text,
                window_title=window_title,
                output="Stopped speaking",
            )
            perf["route"] = "barge_in"
            perf["fast_path"] = True
            _log_perf_metrics("barge_in", perf)
            return "barge_in"

        req_lock = getattr(self, "_request_in_progress", None)
        acquired_req_lock = False
        if req_lock is not None:
            acquired_req_lock = req_lock.acquire(blocking=False)
            if not acquired_req_lock:
                logger.warning("process_transcript skipped (request already in flight): %r", text)
                return "busy"

        self.assistant_state_changed.emit("thinking")

        result_route = "unknown"
        try:
            # 3b. Local zero-API timers
            timer_spec = parse_timer_command(text)
            if timer_spec is not None:
                logger.info(
                    "route=timer duration_s=%.1f label=%r utterance=%r",
                    timer_spec.duration_seconds,
                    timer_spec.label,
                    text,
                )
                duration_ms = int(round(timer_spec.duration_seconds * 1000.0))
                timer_sig = getattr(self, "timer_start_requested", None)
                if timer_sig is not None and hasattr(timer_sig, "emit"):
                    timer_sig.emit(duration_ms, timer_spec.label)
                reply = f"Timer set for {timer_spec.label}."
                self._play_chime("command")
                self._speak_reply(reply, perf=perf)
                SmartFlowApp._record_conversation_turn(self, text, reply, "timer")
                self._emit_activity(
                    intent="timer",
                    raw_transcript=text,
                    window_title=window_title,
                    output=reply,
                )
                perf["fast_path"] = True
                perf["intent_ms"] = 0.0
                result_route = "timer"
                return result_route

            # 3c. Local zero-API SQLite notes (save & recall)
            note_content = parse_note_save_command(text)
            if note_content is not None:
                notes_store = getattr(self, "notes_store", None)
                if notes_store is not None:
                    ctx = getattr(self, "conversation_context", None)
                    if ctx is not None and hasattr(ctx, "resolve_pronoun_reference"):
                        resolved_ref = ctx.resolve_pronoun_reference(note_content)
                        if resolved_ref:
                            note_content = resolved_ref
                    notes_store.add_note(note_content)
                    try:
                        append_markdown_note(
                            note_content,
                            app_dir=getattr(self, "_base_dir", None),
                        )
                    except Exception:
                        logger.debug("Failed appending markdown note to notes.md", exc_info=True)
                    reply = "Noted."
                    self._play_chime("command")
                    self._speak_reply(reply, perf=perf)
                    SmartFlowApp._record_conversation_turn(
                        self, text, note_content, "note", window_title=window_title
                    )
                    self._emit_activity(
                        intent="note",
                        raw_transcript=text,
                        window_title=window_title,
                        output=f"Saved note: {note_content}",
                    )
                    perf["fast_path"] = True
                    perf["intent_ms"] = 0.0
                    result_route = "note"
                    return result_route

            note_query = parse_note_recall_command(text)
            if note_query is not None:
                notes_store = getattr(self, "notes_store", None)
                if notes_store is not None:
                    matches = notes_store.search_notes(note_query, limit=3)
                    reply = format_notes_recall_reply(note_query, matches)
                    self._play_chime("command")
                    self._speak_reply(reply, perf=perf)
                    SmartFlowApp._record_conversation_turn(self, text, reply, "note")
                    self._emit_activity(
                        intent="note",
                        raw_transcript=text,
                        window_title=window_title,
                        output=reply,
                    )
                    perf["fast_path"] = True
                    perf["intent_ms"] = 0.0
                    result_route = "note"
                    return result_route

            # 3d. Google Calendar & Tasks voice flows
            gw_intent = classify_google_workspace_intent(text)
            if gw_intent is not None:
                gw_kind, gw_payload = gw_intent
                logger.info("route=google_workspace kind=%s utterance=%r", gw_kind, text)
                perf["fast_path"] = True
                perf["intent_ms"] = 0.0
                gw_runner = getattr(self, "_run_google_workspace_flow", None)
                if callable(gw_runner):
                    result_route = gw_runner(
                        gw_kind,
                        gw_payload,
                        raw_transcript=text,
                        window_title=window_title,
                        perf=perf,
                    )
                else:
                    result_route = SmartFlowApp._run_google_workspace_flow(
                        self,
                        gw_kind,
                        gw_payload,
                        raw_transcript=text,
                        window_title=window_title,
                        perf=perf,
                    )
                return result_route

            # 3e. Instant local zero-API math, unit conversions, and city timezones (<5ms)
            local_calc = try_evaluate_local_query(text)
            if local_calc is not None:
                calc_kind, calc_reply = local_calc
                intent_name = f"local_{calc_kind}"
                logger.info("route=%s utterance=%r reply=%r", intent_name, text, calc_reply)
                perf["fast_path"] = True
                perf["intent_ms"] = 0.0
                self._play_chime("command")
                try:
                    self._speak_reply(calc_reply, perf=perf, route_badge="LOCAL")
                except TypeError:
                    self._speak_reply(calc_reply, perf=perf)
                SmartFlowApp._record_conversation_turn(self, text, calc_reply, intent_name, window_title=window_title)
                self._emit_activity(
                    intent=intent_name,
                    raw_transcript=text,
                    window_title=window_title,
                    output=calc_reply,
                )
                result_route = intent_name
                return result_route

            # 4. Zero-API fast pre-router (0 Gemini calls)
            fast_router = getattr(self.command_router, "fast_route", None)
            if callable(fast_router):
                try:
                    fast_actions = fast_router(
                        text,
                        active_window_title=window_title,
                        active_process_name=process_name,
                    )
                except TypeError:
                    fast_actions = fast_router(text)
                if fast_actions:
                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") == "scratch_that":
                        logger.info("route=scratch_that (zero-API) utterance=%r", text)
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        scratch_fn = getattr(self, "_run_scratch_that_flow", None)
                        result_route = (
                            scratch_fn(window_title=window_title, raw_transcript=text, perf=perf)
                            if callable(scratch_fn)
                            else SmartFlowApp._run_scratch_that_flow(
                                self, window_title=window_title, raw_transcript=text, perf=perf
                            )
                        )
                        return result_route

                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") == "save_selection_to_notes":
                        logger.info("route=save_selection_to_notes (zero-API) utterance=%r", text)
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        save_fn = getattr(self, "_run_save_selection_to_notes_flow", None)
                        result_route = (
                            save_fn(window_title=window_title, raw_transcript=text, perf=perf)
                            if callable(save_fn)
                            else SmartFlowApp._run_save_selection_to_notes_flow(
                                self, window_title=window_title, raw_transcript=text, perf=perf
                            )
                        )
                        return result_route

                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") == "read_aloud":
                        logger.info("route=read_aloud (zero-API) utterance=%r", text)
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        read_fn = getattr(self, "_run_read_aloud_flow", None)
                        if callable(read_fn):
                            try:
                                result_route = read_fn(
                                    window_title=window_title,
                                    process_name=process_name,
                                    raw_transcript=text,
                                    perf=perf,
                                )
                            except TypeError:
                                result_route = read_fn(
                                    window_title=window_title,
                                    raw_transcript=text,
                                    perf=perf,
                                )
                        else:
                            result_route = SmartFlowApp._run_read_aloud_flow(
                                self,
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        return result_route

                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") == "repeat_last":
                        logger.info("route=repeat_last (zero-API) utterance=%r", text)
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        last_msg = str(getattr(self, "_last_spoken_reply", "") or "").strip()
                        reply = last_msg or "Nothing to repeat yet."
                        self._play_chime("command")
                        self._speak_reply(reply, perf=perf)
                        self._emit_activity(
                            intent="repeat_last",
                            raw_transcript=text,
                            window_title=window_title,
                            output=reply,
                        )
                        result_route = "repeat_last"
                        return result_route

                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") == "clipboard_transform":
                        instruction = str(getattr(fast_actions[0], "value", "") or text).strip()
                        logger.info(
                            "route=clipboard_action (Tier 0 fast) instruction=%r utterance=%r",
                            instruction,
                            text,
                        )
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        tf_fn = getattr(self, "_run_clipboard_transform_flow", None)
                        result_route = (
                            tf_fn(
                                instruction=instruction,
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                            if callable(tf_fn)
                            else SmartFlowApp._run_clipboard_transform_flow(
                                self,
                                instruction=instruction,
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        )
                        return result_route

                    if len(fast_actions) == 1 and getattr(fast_actions[0], "type", "") in (
                        "polish_text",
                        "polish_dictation",
                    ):
                        logger.info("route=polish (zero-API fast pre-router) utterance=%r", text)
                        perf["fast_path"] = True
                        perf["intent_ms"] = 0.0
                        polish_fn = getattr(self, "_run_polish_text_flow", None)
                        if callable(polish_fn):
                            result_route = polish_fn(
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        else:
                            result_route = SmartFlowApp._run_polish_text_flow(
                                self,
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        return result_route

                    logger.info(
                        "route=actions (zero-API fast pre-router) count=%d utterance=%r",
                        len(fast_actions),
                        text,
                    )
                    perf["fast_path"] = True
                    perf["intent_ms"] = 0.0
                    exec_actions = getattr(self, "_execute_action_steps", None)
                    if callable(exec_actions):
                        result_route = exec_actions(
                            fast_actions,
                            window_title=window_title,
                            process_name=process_name,
                            raw_transcript=text,
                            perf=perf,
                        )
                    else:
                        result_route = SmartFlowApp._execute_action_steps(
                            self,
                            fast_actions,
                            window_title=window_title,
                            process_name=process_name,
                            raw_transcript=text,
                            perf=perf,
                        )
                    return result_route

            # 5-6. Gemini unified intent routing when configured
            if self.llm_client is not None:
                # 5. Fast zero-API visual pre-check (split highlight_screen vs screen_question)
                visual_intent = classify_fast_visual_intent(text)
                if visual_intent is not None:
                    logger.info(
                        "route=%s (fast local pre-check; skipped intent router) utterance=%r",
                        visual_intent,
                        text,
                    )
                    perf["fast_path"] = True
                    perf["intent_ms"] = 0.0
                    perf["route"] = visual_intent
                    dispatch_fn = getattr(self, "_dispatch_visual_intent", None)
                    if callable(dispatch_fn):
                        try:
                            result_route = dispatch_fn(
                                visual_intent,
                                text,
                                window_title,
                                perf=perf,
                                process_name=process_name,
                            )
                        except TypeError:
                            result_route = dispatch_fn(
                                visual_intent, text, window_title, perf=perf
                            )
                    else:
                        result_route = SmartFlowApp._dispatch_visual_intent(
                            self,
                            visual_intent,
                            text,
                            window_title,
                            perf=perf,
                            process_name=process_name,
                        )
                    return result_route

                # 6. Single-call Gemini intent router
                perf["fast_path"] = False
                intent_t0 = time.perf_counter()
                smart_polish_enabled = bool(
                    getattr(
                        getattr(getattr(self, "config", None), "typer", None),
                        "smart_polish_dictation",
                        False,
                    )
                )
                try:
                    recent_turns = SmartFlowApp._get_recent_context_text(self)
                    route_kwargs: dict[str, Any] = {
                        "active_window_title": window_title,
                        "active_process_name": process_name,
                        "smart_polish": smart_polish_enabled,
                    }
                    if recent_turns:
                        route_kwargs["recent_turns"] = recent_turns
                    try:
                        route = _call_with_timeout(
                            lambda: self.llm_client.route_utterance(text, **route_kwargs),
                            LLM_TIMEOUT_SECONDS,
                        )
                    except TypeError:
                        # Backward compatibility with test doubles using old signature
                        try:
                            route = _call_with_timeout(
                                lambda: self.llm_client.route_utterance(
                                    text,
                                    active_window_title=window_title,
                                    active_process_name=process_name,
                                    smart_polish=smart_polish_enabled,
                                ),
                                LLM_TIMEOUT_SECONDS,
                            )
                        except TypeError:
                            route = _call_with_timeout(
                                lambda: self.llm_client.route_utterance(
                                    text, active_window_title=window_title
                                ),
                                LLM_TIMEOUT_SECONDS,
                            )
                    perf["intent_ms"] = (time.perf_counter() - intent_t0) * 1000.0
                except Exception as exc:
                    perf["intent_ms"] = (time.perf_counter() - intent_t0) * 1000.0
                    logger.exception(
                        "route_utterance failed for transcript=%r; falling back to raw paste",
                        text,
                    )
                    res = self._paste_dictation_text(text, perf=perf)
                    self._emit_activity(
                        intent="error" if res == "error" else "dictation",
                        raw_transcript=text,
                        window_title=window_title,
                        output=text if res == "dictation" else "",
                        error=f"Gemini router failed (pasted raw): {exc}",
                    )
                    result_route = res
                    return res

                if route.intent == "actions":
                    actions = getattr(route, "actions", None) or []
                    if not actions:
                        logger.info(
                            "route=actions returned empty actions for transcript=%r; resetting cleanly",
                            text,
                        )
                        self.subtitle_ready.emit("No action to execute.", None, 2.5)
                        self._emit_activity(
                            intent="actions",
                            raw_transcript=text,
                            window_title=window_title,
                            output="No action to execute.",
                        )
                        result_route = "actions"
                        return result_route
                    if len(actions) == 1 and getattr(actions[0], "type", "") == "polish_text":
                        polish_fn = getattr(self, "_run_polish_text_flow", None)
                        if callable(polish_fn):
                            result_route = polish_fn(
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        else:
                            result_route = SmartFlowApp._run_polish_text_flow(
                                self,
                                window_title=window_title,
                                process_name=process_name,
                                raw_transcript=text,
                                perf=perf,
                            )
                        return result_route

                    exec_actions = getattr(self, "_execute_action_steps", None)
                    if callable(exec_actions):
                        result_route = exec_actions(
                            actions,
                            window_title=window_title,
                            process_name=process_name,
                            raw_transcript=text,
                            perf=perf,
                        )
                    else:
                        result_route = SmartFlowApp._execute_action_steps(
                            self,
                            actions,
                            window_title=window_title,
                            process_name=process_name,
                            raw_transcript=text,
                            perf=perf,
                        )
                    return result_route

                if route.intent == "command":
                    try:
                        cmd_result = self.command_router.execute_command(route.command)
                    except Exception as exc:
                        logger.exception(
                            "route=command failed for command=%r", route.command
                        )
                        self.error_occurred.emit(f"Command failed: {exc}")
                        self._emit_activity(
                            intent="error",
                            raw_transcript=text,
                            window_title=window_title,
                            error=f"Command failed: {exc}",
                        )
                        result_route = "error"
                        return result_route

                    if cmd_result.matched:
                        desc = cmd_result.description or cmd_result.command_name or "Command executed"
                        logger.info(
                            "route=command command=%s description=%r",
                            cmd_result.command_name,
                            cmd_result.description,
                        )
                        self._play_chime("command")
                        self.subtitle_ready.emit(desc, None, 3.0)
                        self.status_changed.emit(f"Command: {desc}")
                        self._emit_activity(
                            intent="command",
                            raw_transcript=text,
                            window_title=window_title,
                            output=desc,
                        )
                    else:
                        hint = cmd_result.description or format_unmapped_command_hint(
                            route.command, text
                        )
                        logger.warning(
                            "route=command unmapped command=%r hint=%r",
                            route.command,
                            hint,
                        )
                        self.subtitle_ready.emit(hint, None, 3.5)
                        self.status_changed.emit(hint)
                        self._emit_activity(
                            intent="command",
                            raw_transcript=text,
                            window_title=window_title,
                            error=hint,
                        )
                    result_route = "command"
                    return result_route

                if route.intent == "clipboard_action":
                    logger.info("route=clipboard_action utterance=%r", text)
                    state_sig = getattr(self, "assistant_state_changed", None)
                    if state_sig is not None and hasattr(state_sig, "emit"):
                        state_sig.emit("clipboard_action")
                    perf["route"] = "clipboard_action"
                    clip_text = ""
                    try:
                        if pyperclip is None:
                            raise RuntimeError("pyperclip is not installed")
                        clip_text = str(pyperclip.paste() or "")
                    except Exception as exc:
                        logger.exception("route=clipboard_action failed to read clipboard")
                        self._speak_reply("Could not read clipboard.", perf=perf)
                        self._emit_activity(
                            intent="clipboard_action",
                            raw_transcript=text,
                            window_title=window_title,
                            error=f"Clipboard read failed: {exc}",
                        )
                        result_route = "clipboard_action"
                        return result_route

                    if not clip_text.strip():
                        self._speak_reply("Clipboard is empty.", perf=perf)
                        self._emit_activity(
                            intent="clipboard_action",
                            raw_transcript=text,
                            window_title=window_title,
                            output="Clipboard is empty.",
                        )
                        result_route = "clipboard_action"
                        return result_route

                    instruction = route.clipboard_instruction or text
                    try:
                        clip_result = _call_with_timeout(
                            lambda: self.llm_client.process_clipboard_action(
                                clip_text,
                                instruction,
                                active_window_title=window_title,
                            ),
                            LLM_TIMEOUT_SECONDS,
                        )
                    except Exception as exc:
                        logger.exception("route=clipboard_action Gemini call failed")
                        self.error_occurred.emit(f"Clipboard action failed: {exc}")
                        self.subtitle_ready.emit("Clipboard action failed", None, 4.0)
                        self._emit_activity(
                            intent="clipboard_action",
                            raw_transcript=text,
                            window_title=window_title,
                            error=f"Clipboard action failed: {exc}",
                        )
                        result_route = "clipboard_action"
                        return result_route

                    response_text = (clip_result.response_text or "").strip()
                    if clip_result.should_paste and response_text:
                        paste_t0 = time.perf_counter()
                        try:
                            typed = self.typer.type_text(response_text)
                            perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
                            logger.info(
                                "route=clipboard_action pasted=%s chars=%d",
                                typed,
                                len(response_text),
                            )
                        except Exception as exc:
                            perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
                            logger.exception("route=clipboard_action paste failed")
                            self.error_occurred.emit(f"Paste failed: {exc}")
                            self._emit_activity(
                                intent="error",
                                raw_transcript=text,
                                window_title=window_title,
                                error=f"Paste failed: {exc}",
                            )
                            result_route = "error"
                            return result_route

                    if response_text:
                        self._speak_reply(response_text, perf=perf)
                        SmartFlowApp._record_conversation_turn(
                            self, text, response_text, "clipboard_action"
                        )
                    self._emit_activity(
                        intent="clipboard_action",
                        raw_transcript=text,
                        window_title=window_title,
                        output=response_text,
                    )
                    result_route = "clipboard_action"
                    return result_route

                if route.intent == "google_workspace":
                    gw_text = (route.text or text).strip()
                    gw_match = classify_google_workspace_intent(gw_text)
                    if gw_match is not None:
                        gw_kind, gw_payload = gw_match
                    elif "calendar" in gw_text.lower() or "schedule" in gw_text.lower():
                        gw_kind, gw_payload = "calendar_add_screen", gw_text
                    else:
                        gw_kind, gw_payload = "task_add_voice", gw_text
                    logger.info("route=google_workspace (LLM) kind=%s utterance=%r", gw_kind, text)
                    gw_runner = getattr(self, "_run_google_workspace_flow", None)
                    if callable(gw_runner):
                        result_route = gw_runner(
                            gw_kind,
                            gw_payload,
                            raw_transcript=text,
                            window_title=window_title,
                            perf=perf,
                        )
                    else:
                        result_route = SmartFlowApp._run_google_workspace_flow(
                            self,
                            gw_kind,
                            gw_payload,
                            raw_transcript=text,
                            window_title=window_title,
                            perf=perf,
                        )
                    return result_route

                if route.intent in ("highlight_screen", "screen_question", "screen_copy"):
                    visual_intent = route.intent
                    logger.info("route=%s utterance=%r", visual_intent, text)
                    perf["route"] = visual_intent
                    query_text = (route.text or text).strip()
                    dispatch_fn = getattr(self, "_dispatch_visual_intent", None)
                    if callable(dispatch_fn):
                        try:
                            result_route = dispatch_fn(
                                visual_intent,
                                query_text,
                                window_title,
                                perf=perf,
                                process_name=process_name,
                            )
                        except TypeError:
                            result_route = dispatch_fn(
                                visual_intent, query_text, window_title, perf=perf
                            )
                    else:
                        result_route = SmartFlowApp._dispatch_visual_intent(
                            self,
                            visual_intent,
                            query_text,
                            window_title,
                            perf=perf,
                            process_name=process_name,
                        )
                    return result_route

                if route.intent == "general_question":
                    state_sig = getattr(self, "assistant_state_changed", None)
                    if state_sig is not None and hasattr(state_sig, "emit"):
                        state_sig.emit("general_question")
                    answer_text = ""
                    general_fn = getattr(self.llm_client, "answer_general_question", None)
                    if callable(general_fn):
                        try:
                            grounded_resp = _call_with_timeout(
                                lambda: general_fn(
                                    text,
                                    recent_context=recent_turns,
                                    active_window_title=window_title,
                                    active_process_name=process_name,
                                ),
                                LLM_TIMEOUT_SECONDS,
                            )
                            if isinstance(grounded_resp, str) and grounded_resp.strip():
                                answer_text = strip_markdown_for_speech(grounded_resp.strip())
                        except Exception:
                            logger.warning(
                                "answer_general_question failed; falling back to router answer",
                                exc_info=True,
                            )
                    if not answer_text:
                        answer_text = strip_markdown_for_speech((route.text or "").strip())
                    logger.info(
                        "route=general_question utterance=%r answer_len=%d",
                        text,
                        len(answer_text),
                    )
                    perf["route"] = "general_question"
                    if answer_text:
                        try:
                            self._speak_reply(
                                answer_text,
                                perf=perf,
                                enable_follow_up=True,
                                route_badge="AI",
                            )
                        except TypeError:
                            self._speak_reply(answer_text, perf=perf)
                        SmartFlowApp._record_conversation_turn(
                            self,
                            text,
                            answer_text,
                            "general_question",
                            window_title=window_title,
                        )
                    self._emit_activity(
                        intent="general_question",
                        raw_transcript=text,
                        window_title=window_title,
                        output=answer_text,
                    )
                    result_route = "general_question"
                    return result_route

                output_text = (route.text or text).strip()
                logger.info(
                    "route=dictation chars=%d->%d",
                    len(text),
                    len(output_text),
                )
                res = self._paste_dictation_text(output_text, perf=perf)
                self._emit_activity(
                    intent="dictation" if res == "dictation" else "error",
                    raw_transcript=text,
                    window_title=window_title,
                    output=output_text if res == "dictation" else "",
                    error="Paste failed" if res == "error" else "",
                )
                result_route = res
                return res

            # 3. Local fallback when GEMINI_API_KEY is missing
            try:
                cmd_result = self.command_router.try_execute(text)
            except Exception as exc:
                logger.exception("route=command failed for transcript=%r", text)
                self.error_occurred.emit(f"Command failed: {exc}")
                self._emit_activity(
                    intent="error",
                    raw_transcript=text,
                    window_title=window_title,
                    error=f"Command failed: {exc}",
                )
                result_route = "error"
                return result_route

            if cmd_result.matched:
                desc = cmd_result.description or cmd_result.command_name or "Command executed"
                logger.info(
                    "route=command command=%s description=%r",
                    cmd_result.command_name,
                    cmd_result.description,
                )
                self._play_chime("command")
                self.subtitle_ready.emit(desc, None, 3.0)
                self.status_changed.emit(f"Command: {desc}")
                self._emit_activity(
                    intent="command",
                    raw_transcript=text,
                    window_title=window_title,
                    output=desc,
                )
                result_route = "command"
                return result_route

            if self.command_router.is_highlight_intent(text):
                logger.warning("route=highlight skipped: GEMINI_API_KEY not configured")
                self.notification_requested.emit(
                    "Screen Highlight Unavailable",
                    "GEMINI_API_KEY is not configured. Add it to .env to use screen highlight.",
                )
                self._emit_activity(
                    intent="highlight",
                    raw_transcript=text,
                    window_title=window_title,
                    error="GEMINI_API_KEY not configured",
                )
                result_route = "highlight"
                return result_route

            logger.info(
                "route=dictation local fallback (no GEMINI_API_KEY); pasting raw transcript"
            )
            res = self._paste_dictation_text(text, perf=perf)
            self._emit_activity(
                intent="dictation" if res == "dictation" else "error",
                raw_transcript=text,
                window_title=window_title,
                output=text if res == "dictation" else "",
                error="Paste failed" if res == "error" else "",
            )
            result_route = res
            return res
        finally:
            if acquired_req_lock and req_lock is not None:
                try:
                    req_lock.release()
                except RuntimeError:
                    pass
            perf["route"] = result_route
            if not perf.get("_deferred_log"):
                SmartFlowApp._emit_latency_metric(self, result_route, perf)
            badge_sig = getattr(self, "hud_badge_changed", None)
            if badge_sig is not None and hasattr(badge_sig, "emit"):
                badge_sig.emit(_infer_hud_badge(result_route))
            if (
                consumed_follow_up
                and follow_up_owned_mic
                and result_route not in ("general_question", "screen_question")
            ):
                self._follow_up_started_mic = False
                if getattr(self.audio_engine, "is_listening", False):
                    try:
                        self.audio_engine.stop_listening()
                    except Exception:
                        logger.debug("Error stopping follow-up mic after turn", exc_info=True)
                    listen_sig = getattr(self, "listening_state_changed", None)
                    if listen_sig is not None and hasattr(listen_sig, "emit"):
                        listen_sig.emit(False)
            self.usage_updated.emit()
            self.recent_dictations_updated.emit()
            if not (
                perf.get("_deferred_log")
                and result_route in ("screen_question", "highlight_screen")
            ):
                self.assistant_state_changed.emit(self._restore_idle_or_listening_state())

    def _dispatch_visual_intent(
        self,
        visual_intent: str,
        utterance: str,
        window_title: str,
        perf: dict[str, Any] | None = None,
        process_name: str = "",
    ) -> str:
        """Route ``highlight_screen`` or ``screen_question`` to QThread worker (or inline for tests)."""
        hl_lock = getattr(self, "_highlight_in_progress", None)
        if hl_lock is not None and hasattr(hl_lock, "locked") and hl_lock.locked():
            logger.warning("route=%s skipped: vision pipeline already running", visual_intent)
            return "busy"
        self._pending_vision_process = process_name
        state_sig = getattr(self, "assistant_state_changed", None)
        if state_sig is not None and hasattr(state_sig, "emit"):
            state_sig.emit(visual_intent)
        if getattr(self, "_use_qt_vision_worker", False) and getattr(
            self, "vision_task_requested", None
        ) is not None:
            if perf is not None:
                perf["_deferred_log"] = True
            self.vision_task_requested.emit(visual_intent, utterance, window_title, perf)
            return visual_intent

        if visual_intent == "screen_copy":
            copy_runner = getattr(self, "_run_screen_copy_for_utterance", None)
            if callable(copy_runner):
                spoken_or_err, is_err = copy_runner(
                    utterance,
                    perf=perf,
                    window_title=window_title,
                    process_name=process_name,
                )
            else:
                spoken_or_err, is_err = SmartFlowApp._run_screen_copy_for_utterance(
                    self,
                    utterance,
                    perf=perf,
                    window_title=window_title,
                    process_name=process_name,
                )
        elif visual_intent == "screen_question":
            runner = getattr(self, "_run_screen_question_for_utterance", None)
            if callable(runner):
                try:
                    spoken_or_err, is_err = runner(
                        utterance,
                        perf=perf,
                        window_title=window_title,
                        process_name=process_name,
                    )
                except TypeError:
                    try:
                        spoken_or_err, is_err = runner(
                            utterance, perf=perf, window_title=window_title
                        )
                    except TypeError:
                        try:
                            spoken_or_err, is_err = runner(utterance, perf=perf)
                        except TypeError:
                            spoken_or_err, is_err = runner(utterance)
            else:
                spoken_or_err, is_err = SmartFlowApp._run_screen_question_for_utterance(
                    self,
                    utterance,
                    perf=perf,
                    window_title=window_title,
                    process_name=process_name,
                )
        else:
            try:
                spoken_or_err, is_err = self._run_highlight_for_utterance(utterance, perf=perf)
            except TypeError:
                spoken_or_err, is_err = self._run_highlight_for_utterance(utterance)

        self._emit_activity(
            intent=visual_intent,
            raw_transcript=utterance,
            window_title=window_title,
            output="" if is_err else spoken_or_err,
            error=spoken_or_err if is_err else "",
        )
        return visual_intent

    def _send_key_combo(self, keys: list[str]) -> None:
        """Send a hotkey combo via CommandRouter's configured key sender or default fallback."""
        router = getattr(self, "command_router", None)
        key_sender = getattr(router, "_key_sender", None)
        if callable(key_sender):
            key_sender(list(keys))
            return
        from smartflow.commands import _default_key_sender

        _default_key_sender(list(keys))

    def _capture_selected_text(self, wait_seconds: float = 0.08) -> str:
        """Attempt to copy the active selection using a sentinel, restoring the prior clipboard."""
        if pyperclip is None:
            return ""
        has_previous = False
        previous_clip: str | None = None
        sentinel = f"__SMILEY_FOX_SEL_{uuid.uuid4().hex}__"
        try:
            typer = getattr(self, "typer", None)
            if typer is not None and hasattr(typer, "save_clipboard"):
                has_previous, previous_clip = typer.save_clipboard()
            else:
                previous_clip = str(pyperclip.paste() or "")
                has_previous = True
            pyperclip.copy(sentinel)
            key_sender = getattr(getattr(self, "command_router", None), "_key_sender", None)
            if callable(key_sender):
                key_sender(["ctrl", "c"])
            else:
                from smartflow.commands import _default_key_sender

                _default_key_sender(["ctrl", "c"])
            time.sleep(max(0.0, float(wait_seconds)))
            copied = str(pyperclip.paste() or "")
            if copied and copied != sentinel:
                return copied.strip()
            return ""
        except Exception:
            logger.debug("Selection copy probe failed", exc_info=True)
            return ""
        finally:
            if has_previous and previous_clip is not None:
                try:
                    typer = getattr(self, "typer", None)
                    if typer is not None and hasattr(typer, "restore_clipboard"):
                        typer.restore_clipboard(True, previous_clip)
                    else:
                        pyperclip.copy(previous_clip)
                except Exception:
                    logger.debug("Failed restoring clipboard after selection probe", exc_info=True)

    def _run_read_aloud_flow(
        self,
        *,
        window_title: str = "",
        process_name: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Zero-token Read Aloud: read selected text via Piper, or fall back to screen_question."""
        capture_fn = getattr(self, "_capture_selected_text", None)
        selected = (
            capture_fn() if callable(capture_fn) else SmartFlowApp._capture_selected_text(self)
        )
        if not selected:
            lowered = (raw_transcript or "").lower()
            if (
                "selection" not in lowered
                and "selected" not in lowered
                and getattr(self, "llm_client", None) is not None
            ):
                logger.info(
                    "route=read_aloud found no highlighted text; delegating to screen_question"
                )
                dispatch_fn = getattr(self, "_dispatch_visual_intent", None)
                if callable(dispatch_fn):
                    try:
                        return dispatch_fn(
                            "screen_question",
                            raw_transcript or "Read this",
                            window_title,
                            perf=perf,
                            process_name=process_name,
                        )
                    except TypeError:
                        return dispatch_fn(
                            "screen_question",
                            raw_transcript or "Read this",
                            window_title,
                            perf=perf,
                        )
                return SmartFlowApp._dispatch_visual_intent(
                    self,
                    "screen_question",
                    raw_transcript or "Read this",
                    window_title,
                    perf=perf,
                    process_name=process_name,
                )

            msg = "No text selected."
            try:
                self._speak_reply(msg, perf=perf, route_badge="LOCAL")
            except TypeError:
                self._speak_reply(msg, perf=perf)
            self._emit_activity(
                intent="read_aloud",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=msg,
            )
            return "read_aloud"

        self._play_chime("command")
        try:
            self._speak_reply(selected, perf=perf, route_badge="LOCAL")
        except TypeError:
            self._speak_reply(selected, perf=perf)
        self._emit_activity(
            intent="read_aloud",
            raw_transcript=raw_transcript,
            window_title=window_title,
            output=selected,
        )
        return "read_aloud"

    def _run_clipboard_transform_flow(
        self,
        *,
        instruction: str,
        window_title: str = "",
        process_name: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Universal Clipboard Transform via a single gemini-3.5-flash-lite call."""
        state_sig = getattr(self, "assistant_state_changed", None)
        if state_sig is not None and hasattr(state_sig, "emit"):
            state_sig.emit("clipboard_action")
        if self.llm_client is None:
            msg = "GEMINI_API_KEY is not configured. Add it to transform text."
            self.subtitle_ready.emit(msg, None, 3.5)
            self._emit_activity(
                intent="clipboard_action",
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=msg,
            )
            return "clipboard_action"

        capture_fn = getattr(self, "_capture_selected_text", None)
        target_text = (
            capture_fn() if callable(capture_fn) else SmartFlowApp._capture_selected_text(self)
        )
        if not target_text and pyperclip is not None:
            try:
                target_text = str(pyperclip.paste() or "").strip()
            except Exception:
                target_text = ""

        if not target_text:
            msg = "Nothing selected or in clipboard to transform."
            try:
                self._speak_reply(msg, perf=perf, route_badge="LOCAL")
            except TypeError:
                self._speak_reply(msg, perf=perf)
            self._emit_activity(
                intent="clipboard_action",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=msg,
            )
            return "clipboard_action"

        try:
            clip_result = self.llm_client.process_clipboard_action(
                target_text,
                instruction,
                active_window_title=window_title,
            )
            response_text = (clip_result.response_text or "").strip()
            if not response_text:
                raise ValueError("Empty clipboard transform response.")

            if clip_result.should_paste:
                paste_t0 = time.perf_counter()
                self.typer.type_text(response_text)
                if perf is not None:
                    perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
                self._play_chime("command")
                self.subtitle_ready.emit("Updated selection.", None, 2.5)
            else:
                try:
                    self._speak_reply(response_text, perf=perf, route_badge="AI")
                except TypeError:
                    self._speak_reply(response_text, perf=perf)

            SmartFlowApp._record_conversation_turn(
                self, raw_transcript, response_text, "clipboard_action", window_title=window_title
            )
            self._emit_activity(
                intent="clipboard_action",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=response_text,
            )
            return "clipboard_action"
        except Exception as exc:
            logger.exception("route=clipboard_transform failed")
            err = f"Clipboard transform failed: {exc}"
            self.subtitle_ready.emit("Could not transform text.", None, 3.5)
            self._emit_activity(
                intent="clipboard_action",
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=err,
            )
            return "clipboard_action"

    def _run_polish_text_flow(
        self,
        *,
        window_title: str = "",
        process_name: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """On-demand polish: replace selection, whole dictation paragraph, or last dictation."""
        state_sig = getattr(self, "assistant_state_changed", None)
        if state_sig is not None and hasattr(state_sig, "emit"):
            state_sig.emit("clipboard_action")
        if self.llm_client is None:
            msg = "GEMINI_API_KEY is not configured. Add it to polish text."
            self.subtitle_ready.emit(msg, None, 3.5)
            self._emit_activity(
                intent="polish",
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=msg,
            )
            return "polish"

        initial_hwnd = _get_foreground_hwnd()
        # Step (a): Probe selection using unique sentinel + Ctrl+C + 80ms wait, always restoring clipboard
        selected_text = ""
        if pyperclip is not None:
            has_previous = False
            previous_clip: str | None = None
            sentinel = f"__SMILEY_FOX_POLISH_{uuid.uuid4().hex}__"
            try:
                typer = getattr(self, "typer", None)
                if typer is not None and hasattr(typer, "save_clipboard"):
                    has_previous, previous_clip = typer.save_clipboard()
                else:
                    previous_clip = str(pyperclip.paste() or "")
                    has_previous = True
                pyperclip.copy(sentinel)
                SmartFlowApp._send_key_combo(self, ["ctrl", "c"])
                time.sleep(0.08)
                copied = str(pyperclip.paste() or "")
                if copied != sentinel and copied.strip():
                    selected_text = copied.strip()
            except Exception:
                logger.debug("Polish selection copy probe failed", exc_info=True)
            finally:
                if has_previous and previous_clip is not None:
                    try:
                        typer = getattr(self, "typer", None)
                        if typer is not None and hasattr(typer, "restore_clipboard"):
                            typer.restore_clipboard(True, previous_clip)
                        else:
                            pyperclip.copy(previous_clip)
                    except Exception:
                        logger.debug(
                            "Failed restoring clipboard after polish selection probe",
                            exc_info=True,
                        )

        current_hwnd = initial_hwnd or _get_foreground_hwnd()
        undo_count = 0
        if selected_text:
            # Case A: User highlighted text -> polish selection and paste (replaces selection)
            target_text = selected_text
            source = "selection"
        else:
            # Case B: Nothing highlighted -> use rolling _dictation_buffer for same HWND (<=120s)
            entries = SmartFlowApp._prune_dictation_buffer(self, current_hwnd)
            if entries:
                wants_paragraph = bool(_PARAGRAPH_POLISH_CUE_RE.search(raw_transcript or ""))
                if wants_paragraph or len(entries) > 1:
                    target_text = " ".join(
                        str(e["text"]).strip() for e in entries if str(e.get("text", "")).strip()
                    )
                    undo_count = len(entries)
                    source = "dictation_paragraph"
                else:
                    target_text = str(entries[-1]["text"]).strip()
                    undo_count = 1
                    source = "last_dictation"
            else:
                # Case C: No selection and no matching recent dictation -> do NOT paste anything
                msg = "Highlight the text you want to polish first."
                logger.info(
                    "route=polish skipped (Case C: no selection and empty/expired dictation buffer for hwnd=%d)",
                    current_hwnd,
                )
                self.subtitle_ready.emit(msg, None, 3.5)
                self._emit_activity(
                    intent="polish",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=msg,
                )
                return "polish"

        try:
            polished = _call_with_timeout(
                lambda: self.llm_client.polish_text(
                    target_text,
                    active_window_title=window_title,
                    active_process_name=process_name,
                ),
                LLM_TIMEOUT_SECONDS,
            )
            polished = (polished or "").strip()
            if not polished:
                raise ValueError("Empty polish response")
            post_llm_hwnd = _get_foreground_hwnd()
            if initial_hwnd and post_llm_hwnd and post_llm_hwnd != initial_hwnd:
                msg = "Active window changed — skipped pasting polished text."
                logger.warning(
                    "route=polish cancelled: foreground hwnd changed (%d -> %d)",
                    initial_hwnd,
                    post_llm_hwnd,
                )
                self.subtitle_ready.emit(msg, None, 3.5)
                self._emit_activity(
                    intent="polish",
                    raw_transcript=raw_transcript,
                    window_title=window_title,
                    output=msg,
                )
                return "polish"

            paste_t0 = time.perf_counter()
            if undo_count > 0:
                gap_s = _MULTI_UNDO_GAP_S if undo_count > 1 else _SINGLE_UNDO_GAP_S
                for idx in range(undo_count):
                    if idx > 0:
                        step_hwnd = _get_foreground_hwnd()
                        if initial_hwnd and step_hwnd and step_hwnd != initial_hwnd:
                            msg = "Active window changed — aborted paragraph undo."
                            logger.warning(
                                "route=polish aborted during undo %d/%d: hwnd changed (%d -> %d)",
                                idx + 1,
                                undo_count,
                                initial_hwnd,
                                step_hwnd,
                            )
                            self.subtitle_ready.emit(msg, None, 3.5)
                            self._emit_activity(
                                intent="polish",
                                raw_transcript=raw_transcript,
                                window_title=window_title,
                                output=msg,
                            )
                            return "polish"
                    SmartFlowApp._send_key_combo(self, ["ctrl", "z"])
                    time.sleep(gap_s)
                if undo_count > 1:
                    pre_paste_hwnd = _get_foreground_hwnd()
                    if initial_hwnd and pre_paste_hwnd and pre_paste_hwnd != initial_hwnd:
                        msg = "Active window changed — skipped pasting polished paragraph."
                        logger.warning(
                            "route=polish cancelled before paste: hwnd changed (%d -> %d)",
                            initial_hwnd,
                            pre_paste_hwnd,
                        )
                        self.subtitle_ready.emit(msg, None, 3.5)
                        self._emit_activity(
                            intent="polish",
                            raw_transcript=raw_transcript,
                            window_title=window_title,
                            output=msg,
                        )
                        return "polish"

            self.typer.type_text(polished)
            if perf is not None:
                perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
            if undo_count > 0:
                now_ts = time.monotonic()
                self._dictation_buffer = [
                    {"text": polished, "hwnd": current_hwnd, "timestamp": now_ts}
                ]
                self._dictation_paste_count = 1
                self.last_dictation_text = polished
                self._last_dictated_text = polished
                self.last_dictation_hwnd = current_hwnd
                self.last_dictation_time = now_ts
            self._play_chime("command")
            hud_msg = "Polished paragraph." if undo_count > 1 else "Polished text."
            self.subtitle_ready.emit(hud_msg, None, 2.5)
            self._emit_activity(
                intent="polish",
                raw_transcript=f"{raw_transcript} ({source})",
                window_title=window_title,
                output=polished,
            )
            return "polish"
        except Exception as exc:
            logger.exception("route=polish failed")
            err = f"Polish failed: {exc}"
            self.subtitle_ready.emit("Could not polish text.", None, 3.5)
            self._emit_activity(
                intent="polish",
                raw_transcript=raw_transcript,
                window_title=window_title,
                error=err,
            )
            return "polish"

    def _paste_dictation_text(
        self,
        output_text: str,
        perf: dict[str, Any] | None = None,
    ) -> str:
        state_sig = getattr(self, "assistant_state_changed", None)
        if state_sig is not None and hasattr(state_sig, "emit"):
            state_sig.emit("dictating")
        target_hwnd = _get_foreground_hwnd()
        paste_t0 = time.perf_counter()
        try:
            typed = self.typer.type_text(output_text)
            if perf is not None:
                perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
            if typed:
                SmartFlowApp._record_dictation_entry(self, output_text, target_hwnd)
            logger.info("route=dictation ClipboardTyper.type_text=%s", typed)
        except Exception as exc:
            if perf is not None:
                perf["paste_ms"] = (time.perf_counter() - paste_t0) * 1000.0
            logger.exception("route=dictation failed to type text into active window")
            self.error_occurred.emit(f"Paste failed: {exc}")
            return "error"
        return "dictation"

    def _clear_stale_highlight_safe(self) -> None:
        sig = getattr(self, "highlight_clear_requested", None)
        if sig is not None and hasattr(sig, "emit"):
            sig.emit()

    def _run_scratch_that_flow(
        self,
        *,
        window_title: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Pop the latest dictation entry (within 120s & matching HWND) and fire Ctrl+Z."""
        current_hwnd = _get_foreground_hwnd()
        entries = SmartFlowApp._prune_dictation_buffer(self, current_hwnd)
        if not entries:
            msg = "Nothing recent to scratch."
            self.subtitle_ready.emit(msg, None, 2.5)
            self._emit_activity(
                intent="scratch_that",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=msg,
            )
            return "scratch_that"

        buf = getattr(self, "_dictation_buffer", None)
        if isinstance(buf, list) and buf:
            removed = buf.pop()
            self._dictation_paste_count = len(buf)
            if buf:
                self._last_dictated_text = str(buf[-1].get("text", "")).strip()
                self.last_dictation_text = self._last_dictated_text
                self.last_dictation_hwnd = int(buf[-1].get("hwnd", 0) or 0)
                self.last_dictation_time = float(buf[-1].get("timestamp", 0.0) or 0.0)
            else:
                SmartFlowApp._reset_dictation_buffer(self)
        else:
            removed = entries[-1]
            SmartFlowApp._reset_dictation_buffer(self)

        SmartFlowApp._send_key_combo(self, ["ctrl", "z"])
        self._play_chime("command")
        msg = "Scratched last sentence."
        self.subtitle_ready.emit(msg, None, 2.5)
        self._emit_activity(
            intent="scratch_that",
            raw_transcript=raw_transcript,
            window_title=window_title,
            output=f"Undid: {str(removed.get('text', '')).strip()[:80]}",
        )
        return "scratch_that"

    def _run_save_selection_to_notes_flow(
        self,
        *,
        window_title: str = "",
        raw_transcript: str = "",
        perf: dict[str, Any] | None = None,
    ) -> str:
        """Copy current selection (fallback: clipboard) and append timestamped entry to notes.md."""
        capture_fn = getattr(self, "_capture_selected_text", None)
        text = (
            capture_fn() if callable(capture_fn) else SmartFlowApp._capture_selected_text(self)
        )
        if not text and pyperclip is not None:
            try:
                text = str(pyperclip.paste() or "").strip()
            except Exception:
                text = ""
        if not text:
            msg = "Nothing selected or in clipboard to save."
            try:
                self._speak_reply(msg, perf=perf, route_badge="LOCAL")
            except TypeError:
                self._speak_reply(msg, perf=perf)
            self._emit_activity(
                intent="note",
                raw_transcript=raw_transcript,
                window_title=window_title,
                output=msg,
            )
            return "note"

        notes_store = getattr(self, "notes_store", None)
        if notes_store is not None:
            try:
                notes_store.add_note(text)
            except Exception:
                logger.debug("Failed saving selection to NotesStore", exc_info=True)
        try:
            append_markdown_note(
                text,
                app_dir=getattr(self, "_base_dir", None),
                window_title=window_title,
            )
        except Exception:
            logger.debug("Failed appending selection to notes.md", exc_info=True)

        reply = "Saved to notes."
        self._play_chime("command")
        try:
            self._speak_reply(reply, perf=perf, route_badge="LOCAL")
        except TypeError:
            self._speak_reply(reply, perf=perf)
        self._emit_activity(
            intent="note",
            raw_transcript=raw_transcript,
            window_title=window_title,
            output=text,
        )
        return "note"

    def _run_screen_copy_for_utterance(
        self,
        utterance: str,
        perf: dict[str, Any] | None = None,
        window_title: str = "",
        process_name: str = "",
    ) -> tuple[str, bool]:
        """Capture active monitor (1280px JPEG), extract raw text via Gemini vision, copy verified."""
        if self.llm_client is None:
            return ("GEMINI_API_KEY not configured", True)
        if not self._highlight_in_progress.acquire(blocking=False):
            logger.warning("route=screen_copy skipped: vision pipeline already running")
            return ("Vision query already in progress", True)

        capture_t0 = time.perf_counter()
        vision_t0: float | None = None
        try:
            img_bytes, monitor_rect = capture_active_monitor(
                max_edge=_HIGHLIGHT_SCREEN_MAX_EDGE,
                jpeg_quality=_HIGHLIGHT_SCREEN_JPEG_QUALITY,
            )
            if perf is not None:
                perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
            vision_t0 = time.perf_counter()
            raw_extracted = _call_with_timeout(
                lambda: self.llm_client.extract_screen_text(
                    img_bytes,
                    utterance,
                    active_window_title=window_title,
                    active_process_name=process_name,
                ),
                VISION_TIMEOUT_SECONDS,
            )
            if perf is not None:
                perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
            cleaned = strip_code_fences_for_clipboard(str(raw_extracted or ""))
            if not cleaned:
                raise ValueError("No text detected on screen.")
            typer = getattr(self, "typer", None)
            copied = False
            if typer is not None and callable(getattr(typer, "copy_verified", None)):
                copied = bool(typer.copy_verified(cleaned))
            elif pyperclip is not None:
                pyperclip.copy(cleaned)
                copied = True
            if not copied:
                raise RuntimeError("Failed writing extracted text to clipboard.")
            spoken = "Copied to clipboard."
            self._play_chime("command")
            try:
                self._speak_reply(spoken, monitor_rect=monitor_rect, perf=perf, route_badge="VISION")
            except TypeError:
                self._speak_reply(spoken, monitor_rect=monitor_rect)
            return (cleaned, False)
        except Exception as exc:
            if perf is not None:
                now = time.perf_counter()
                if vision_t0 is not None:
                    perf["vision_ms"] = (now - vision_t0) * 1000.0
                elif perf.get("capture_ms") is None:
                    perf["capture_ms"] = (now - capture_t0) * 1000.0
            logger.exception("route=screen_copy failed")
            concise = _format_concise_vision_error(exc, "screen_copy")
            sub_sig = getattr(self, "subtitle_ready", None)
            if sub_sig is not None and hasattr(sub_sig, "emit"):
                sub_sig.emit(concise, None, 4.0)
            self.error_occurred.emit(concise)
            return (concise, True)
        finally:
            self._highlight_in_progress.release()

    def _run_screen_question_for_utterance(
        self,
        utterance: str,
        perf: dict[str, Any] | None = None,
        window_title: str = "",
        process_name: str = "",
    ) -> tuple[str, bool]:
        """Capture active monitor, run Gemini screen question with timeout/parse guard, and speak."""
        if self.llm_client is None:
            return ("GEMINI_API_KEY not configured", True)
        if not self._highlight_in_progress.acquire(blocking=False):
            logger.warning("route=screen_question skipped: vision pipeline already running")
            return ("Vision query already in progress", True)

        capture_t0 = time.perf_counter()
        vision_t0: float | None = None
        try:
            img_bytes, monitor_rect = capture_active_monitor(
                max_edge=_SCREEN_QUESTION_MAX_EDGE,
                jpeg_quality=_SCREEN_QUESTION_JPEG_QUALITY,
            )
            if perf is not None:
                perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
            vision_t0 = time.perf_counter()
            recent_ctx = SmartFlowApp._get_recent_context_text(self)

            def _ask_screen() -> Any:
                if process_name or recent_ctx or window_title:
                    try:
                        return self.llm_client.answer_screen_question(
                            img_bytes,
                            utterance,
                            recent_context=recent_ctx,
                            active_window_title=window_title,
                            active_process_name=process_name,
                        )
                    except TypeError:
                        pass
                if recent_ctx or window_title:
                    try:
                        return self.llm_client.answer_screen_question(
                            img_bytes,
                            utterance,
                            recent_context=recent_ctx,
                            active_window_title=window_title,
                        )
                    except TypeError:
                        pass
                if recent_ctx:
                    try:
                        return self.llm_client.answer_screen_question(
                            img_bytes, utterance, recent_context=recent_ctx
                        )
                    except TypeError:
                        pass
                return self.llm_client.answer_screen_question(img_bytes, utterance)

            answer = _call_with_timeout(_ask_screen, VISION_TIMEOUT_SECONDS)
            if perf is not None:
                perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
            spoken = str(answer or "").strip()
            if not spoken:
                raise ValueError("Empty screen question response.")
            SmartFlowApp._record_screen_summary(self, spoken, window_title=window_title)
            SmartFlowApp._record_conversation_turn(
                self, utterance, spoken, "screen_question", window_title=window_title
            )
            try:
                self._speak_reply(
                    spoken,
                    monitor_rect=monitor_rect,
                    perf=perf,
                    enable_follow_up=True,
                    route_badge="VISION",
                )
            except TypeError:
                try:
                    self._speak_reply(spoken, monitor_rect=monitor_rect, perf=perf)
                except TypeError:
                    self._speak_reply(spoken, monitor_rect=monitor_rect)
            return (spoken, False)
        except Exception as exc:
            if perf is not None:
                now = time.perf_counter()
                if vision_t0 is not None:
                    perf["vision_ms"] = (now - vision_t0) * 1000.0
                elif perf.get("capture_ms") is None:
                    perf["capture_ms"] = (now - capture_t0) * 1000.0
            logger.exception("route=screen_question failed")
            clear_fn = getattr(self, "_clear_stale_highlight_safe", None)
            if callable(clear_fn):
                clear_fn()
            else:
                SmartFlowApp._clear_stale_highlight_safe(self)
            concise = _format_concise_vision_error(exc, "screen_question")
            sub_sig = getattr(self, "subtitle_ready", None)
            if sub_sig is not None and hasattr(sub_sig, "emit"):
                sub_sig.emit(concise, None, 4.0)
            self.error_occurred.emit(concise)
            return (concise, True)
        finally:
            self._highlight_in_progress.release()

    def _run_highlight_for_utterance(
        self,
        utterance: str,
        perf: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        """Capture active monitor on demand, run Gemini Vision with timeout/parse guard, and emit overlay/subtitle."""
        if self.llm_client is None:
            return ("GEMINI_API_KEY not configured", True)
        if not self._highlight_in_progress.acquire(blocking=False):
            logger.warning("route=highlight skipped: highlight pipeline already running")
            return ("Highlight already in progress", True)

        capture_t0 = time.perf_counter()
        vision_t0: float | None = None
        try:
            img_bytes, monitor_rect = capture_active_monitor()
            if perf is not None:
                perf["capture_ms"] = (time.perf_counter() - capture_t0) * 1000.0
            logger.info(
                "route=highlight captured frame bytes=%d monitor=%s",
                len(img_bytes),
                monitor_rect,
            )
            vision_t0 = time.perf_counter()
            result = _call_with_timeout(
                lambda: self.llm_client.analyze_screen_highlight(img_bytes, utterance),
                VISION_TIMEOUT_SECONDS,
            )
            if perf is not None:
                perf["vision_ms"] = (time.perf_counter() - vision_t0) * 1000.0
            logger.info(
                "route=highlight Gemini box=(%s,%s,%s,%s) label=%r",
                result.ymin,
                result.xmin,
                result.ymax,
                result.xmax,
                result.label,
            )
            self.highlight_ready.emit(
                int(result.ymin),
                int(result.xmin),
                int(result.ymax),
                int(result.xmax),
                str(result.label),
                monitor_rect,
            )
            spoken = (getattr(result, "answer", "") or result.label or "").strip()
            if spoken:
                SmartFlowApp._record_conversation_turn(self, utterance, spoken, "highlight_screen")
                try:
                    self._speak_reply(spoken, monitor_rect=monitor_rect, perf=perf)
                except TypeError:
                    self._speak_reply(spoken, monitor_rect=monitor_rect)
            return (spoken, False)
        except Exception as exc:
            if perf is not None:
                now = time.perf_counter()
                if vision_t0 is not None:
                    perf["vision_ms"] = (now - vision_t0) * 1000.0
                elif perf.get("capture_ms") is None:
                    perf["capture_ms"] = (now - capture_t0) * 1000.0
            logger.exception("route=highlight failed")
            clear_fn = getattr(self, "_clear_stale_highlight_safe", None)
            if callable(clear_fn):
                clear_fn()
            else:
                SmartFlowApp._clear_stale_highlight_safe(self)
            concise = _format_concise_vision_error(exc, "highlight_screen")
            sub_sig = getattr(self, "subtitle_ready", None)
            if sub_sig is not None and hasattr(sub_sig, "emit"):
                sub_sig.emit(concise, None, 4.0)
            self.error_occurred.emit(concise)
            return (concise, True)
        finally:
            self._highlight_in_progress.release()

    def _snapshot_qscreens(self) -> list[tuple[int, int, int, int, float]]:
        """Capture lightweight QScreen geometry tuples safely on the Qt main thread."""
        snapshots: list[tuple[int, int, int, int, float]] = []
        if not _PYQT6_AVAILABLE or QGuiApplication is None:
            return snapshots
        try:
            for screen in QGuiApplication.screens():
                geom = screen.geometry()
                dpr = float(screen.devicePixelRatio()) if hasattr(screen, "devicePixelRatio") else 1.0
                snapshots.append(
                    (int(geom.x()), int(geom.y()), int(geom.width()), int(geom.height()), dpr if dpr > 0 else 1.0)
                )
        except Exception:
            logger.debug("Failed snapshotting QScreens", exc_info=True)
        return snapshots

    def _start_vision_worker_on_main_thread(
        self,
        mode: str,
        utterance: str,
        window_title: str,
        perf: object,
        use_audio_capture: bool = False,
    ) -> None:
        if self._is_shutting_down or self.llm_client is None:
            self.assistant_state_changed.emit(self._restore_idle_or_listening_state())
            return
        if not self._highlight_in_progress.acquire(blocking=False):
            logger.warning("vision worker skipped (%s): already running", mode)
            return

        try:
            screen_snapshots = self._snapshot_qscreens()
            self._pending_vision_utterance = utterance
            self._pending_vision_intent = mode
            self._pending_vision_window = window_title
            state_sig = getattr(self, "assistant_state_changed", None)
            if state_sig is not None and hasattr(state_sig, "emit"):
                state_sig.emit(mode)
            worker = VisionWorker(
                mode=mode,
                utterance=utterance,
                window_title=window_title,
                process_name=getattr(self, "_pending_vision_process", ""),
                llm_client=self.llm_client,
                screen_snapshots=screen_snapshots,
                perf=perf if isinstance(perf, dict) else None,
                audio_engine=self.audio_engine if use_audio_capture else None,
                typer=self.typer,
                recent_context=self._get_recent_context_text(),
                parent=self,
            )
            worker.highlight_rect_ready.connect(self._show_highlight_rect_on_main_thread)
            worker.answer_ready.connect(self._on_vision_answer_ready)
            worker.vision_failed.connect(self._on_vision_failed)
            worker.activity_ready.connect(self.window.append_activity)
            worker.finished.connect(self._on_vision_worker_finished)
            self._active_vision_worker = worker
            worker.start()
        except Exception as exc:
            logger.exception("Failed starting VisionWorker (%s)", mode)
            self._active_vision_worker = None
            try:
                self._highlight_in_progress.release()
            except RuntimeError:
                pass
            self._clear_stale_highlight_safe()
            self.subtitle_ready.emit(f"Vision error: {exc}", None, 4.0)
            self.assistant_state_changed.emit(self._restore_idle_or_listening_state())

    def _on_vision_answer_ready(self, spoken: str, monitor_rect: object, perf: object) -> None:
        rect = monitor_rect if isinstance(monitor_rect, dict) else None
        perf_dict = perf if isinstance(perf, dict) else None
        intent_name = getattr(self, "_pending_vision_intent", "screen_question")
        win_title = getattr(self, "_pending_vision_window", "")
        if intent_name == "screen_question":
            self._record_screen_summary(spoken, window_title=win_title)
        self._record_conversation_turn(
            getattr(self, "_pending_vision_utterance", ""),
            spoken,
            intent_name,
            window_title=win_title,
        )
        self._speak_reply(
            spoken,
            monitor_rect=rect,
            perf=perf_dict,
            enable_follow_up=(intent_name == "screen_question"),
            route_badge="VISION",
        )

    def _on_vision_failed(
        self,
        intent_name: str,
        raw_transcript: str,
        window_title: str,
        concise_error: str,
    ) -> None:
        logger.error("Vision pipeline failed (%s): %s", intent_name, concise_error)
        self.overlay.clear()
        self.subtitle_ready.emit(concise_error, None, 4.0)
        self.window.append_activity(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "intent": intent_name or "error",
                "window_title": window_title,
                "raw_transcript": raw_transcript,
                "error": concise_error,
            }
        )
        self.assistant_state_changed.emit(self._restore_idle_or_listening_state())

    def _on_vision_worker_finished(self) -> None:
        worker = self._active_vision_worker
        self._active_vision_worker = None
        try:
            self._highlight_in_progress.release()
        except RuntimeError:
            pass
        if worker is not None:
            worker.deleteLater()
        self.usage_updated.emit()
        self.assistant_state_changed.emit(self._restore_idle_or_listening_state())

    def trigger_screen_highlight(self) -> None:
        """Optional standalone screen-highlight trigger running capture + vision on QThread."""
        if self._is_shutting_down:
            return
        if self._highlight_in_progress.locked():
            return
        if self.llm_client is None:
            self._show_tray_message(
                "Screen Highlight Unavailable",
                "GEMINI_API_KEY is not configured. Add it to .env to use screen highlight.",
            )
            return
        if self._model_load_error is not None:
            self._show_tray_message("Whisper Error", self._model_load_error)
            return
        if not self._model_ready.is_set():
            self._show_tray_message(
                "Smiley Fox Assistant",
                "Whisper model is still loading. Please try again in a moment.",
            )
            return

        self._show_tray_message(
            "Smiley Fox Assistant Screen Highlight",
            "Listening for your question...",
        )
        self._start_vision_worker_on_main_thread(
            mode="highlight_screen",
            utterance="",
            window_title=get_foreground_window_title(),
            perf=None,
            use_audio_capture=True,
        )

    def _show_highlight_rect_on_main_thread(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        label: str,
        monitor_geometry: object,
    ) -> None:
        mon_geom = (
            tuple(int(v) for v in monitor_geometry)
            if isinstance(monitor_geometry, (tuple, list)) and len(monitor_geometry) == 4
            else None
        )
        self.overlay.show_highlight_rect(x, y, width, height, label, monitor_geometry=mon_geom)

    def _show_highlight_on_main_thread(
        self,
        ymin: int,
        xmin: int,
        ymax: int,
        xmax: int,
        label: str,
        monitor_rect: object,
    ) -> None:
        screens = QGuiApplication.screens()
        resolved_rect = monitor_rect if isinstance(monitor_rect, dict) else None
        matched_screen = (
            match_qscreen_for_monitor(resolved_rect, screens)
            if resolved_rect is not None
            else None
        )
        self.overlay.show_highlight(
            ymin,
            xmin,
            ymax,
            xmax,
            label,
            screen=matched_screen,
            monitor_rect=resolved_rect,
        )

    def _show_subtitle_on_main_thread(
        self,
        text: str,
        monitor_rect: object,
        duration_seconds: object,
    ) -> None:
        if self._is_shutting_down:
            return
        screens = QGuiApplication.screens()
        matched_screen = (
            match_qscreen_for_monitor(monitor_rect, screens)
            if isinstance(monitor_rect, dict)
            else None
        )
        duration = float(duration_seconds) if duration_seconds is not None else None
        self.subtitle_hud.show_subtitle(
            text,
            screen=matched_screen,
            duration_seconds=duration,
        )

    def _fade_subtitle_on_main_thread(self, delay_ms: int) -> None:
        self.subtitle_hud.fade_out(delay_ms=int(delay_ms))

    def _apply_status_text(self, message: str) -> None:
        if not self._is_shutting_down:
            self._tray.setToolTip(f"Smiley Fox Assistant - {message}")
            self.window.set_model_status(message)

    def _show_tray_message(self, title: str, message: str) -> None:
        if not self._is_shutting_down and QSystemTrayIcon.supportsMessages():
            self._tray.showMessage(
                title,
                message,
                QSystemTrayIcon.MessageIcon.Information,
                4000,
            )

    def _handle_error_on_main_thread(self, message: str) -> None:
        logger.error("%s", message)
        self._show_tray_message("Smiley Fox Assistant Error", message)

    def shutdown(self) -> None:
        """Stop hotkeys, listeners, TTS, audio engine, avatar, overlays, usage tracker, and quit."""
        with self._shutdown_lock:
            if self._is_shutting_down:
                return
            self._is_shutting_down = True

        logger.info("Shutting down Smiley Fox Assistant...")

        fu_cd_timer = getattr(self, "_follow_up_cooldown_timer", None)
        if fu_cd_timer is not None:
            try:
                fu_cd_timer.stop()
            except Exception:
                logger.debug("Error stopping follow-up cooldown timer", exc_info=True)

        fu_timer = getattr(self, "_follow_up_timer", None)
        if fu_timer is not None:
            try:
                fu_timer.stop()
            except Exception:
                logger.debug("Error stopping follow-up timer", exc_info=True)

        if self._hotkeys is not None:
            try:
                self._hotkeys.stop()
            except Exception:
                logger.debug("Error stopping global hotkeys", exc_info=True)
            self._hotkeys = None

        if self._esc_listener is not None:
            try:
                self._esc_listener.stop()
            except Exception:
                logger.debug("Error stopping Esc barge-in listener", exc_info=True)
            self._esc_listener = None

        active_worker = getattr(self, "_active_vision_worker", None)
        if active_worker is not None:
            try:
                if active_worker.isRunning():
                    active_worker.wait(1500)
            except Exception:
                logger.debug("Error waiting for VisionWorker shutdown", exc_info=True)
            self._active_vision_worker = None

        try:
            self.tts.shutdown()
        except Exception:
            logger.debug("Error shutting down PiperTTS", exc_info=True)

        try:
            self.subtitle_hud.clear()
        except Exception:
            logger.debug("Error clearing SubtitleHUD", exc_info=True)

        try:
            self.overlay.clear()
        except Exception:
            logger.debug("Error clearing HighlightOverlay", exc_info=True)

        try:
            self.edge_glow.clear()
        except Exception:
            logger.debug("Error clearing EdgeGlowOverlay", exc_info=True)

        try:
            self.window.force_close()
        except Exception:
            logger.debug("Error closing SmartFlowWindow", exc_info=True)

        try:
            self.audio_engine.shutdown()
        except Exception:
            logger.debug("Error shutting down AudioEngine", exc_info=True)

        try:
            self.usage_tracker.close()
        except Exception:
            logger.debug("Error closing UsageTracker", exc_info=True)

        notes_store = getattr(self, "notes_store", None)
        if notes_store is not None:
            try:
                notes_store.close()
            except Exception:
                logger.debug("Error closing NotesStore", exc_info=True)

        for timer in list(getattr(self, "_active_timers", ())):
            try:
                timer.stop()
            except Exception:
                logger.debug("Error stopping active timer", exc_info=True)
        if hasattr(self, "_active_timers") and isinstance(self._active_timers, list):
            self._active_timers.clear()

        try:
            self._tray.hide()
        except Exception:
            logger.debug("Error hiding tray icon", exc_info=True)

        try:
            self.app.quit()
        except Exception:
            logger.debug("Error quitting QApplication", exc_info=True)


_SINGLE_INSTANCE_MUTEX_NAME = "Local\\SmileyFoxAssistant_SingleInstance_Mutex"
_ERROR_ALREADY_EXISTS = 183


def acquire_single_instance_lock(
    mutex_name: str = _SINGLE_INSTANCE_MUTEX_NAME,
) -> int | None:
    """Acquire a Windows named mutex; return handle or ``None`` if already running."""
    if sys.platform != "win32":
        return 0
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.GetLastError.restype = ctypes.c_uint32
        handle = kernel32.CreateMutexW(None, False, mutex_name)
        if not handle:
            return 0
        if kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return None
        return int(handle)
    except Exception:
        logger.debug("Single-instance mutex check failed; continuing", exc_info=True)
        return 0


def focus_existing_window(window_title: str = "Smiley Fox Assistant") -> bool:
    """Bring an existing ``SmartFlowWindow`` instance to the foreground on Windows."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, window_title)
        if not hwnd:
            return False
        user32.ShowWindow(hwnd, 5)  # SW_SHOW
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        logger.debug("Failed to focus existing window", exc_info=True)
        return False


def release_single_instance_lock(handle: int | None) -> None:
    """Release a Windows named mutex handle acquired by ``acquire_single_instance_lock``."""
    if sys.platform != "win32" or not handle:
        return
    try:
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass


def main() -> int:
    """Entry point for the Smiley Fox Assistant Windows 11 system tray assistant."""
    if not _PYQT6_AVAILABLE:
        raise ImportError(
            "PyQt6 is required to launch Smiley Fox Assistant. Install dependencies via "
            "'pip install -r requirements.txt'."
        )

    mutex_handle = acquire_single_instance_lock()
    if mutex_handle is None:
        focus_existing_window("Smiley Fox Assistant")
        return 0

    try:
        config = load_config()
        logging_cfg = getattr(config, "logging", None)
        log_file = getattr(logging_cfg, "log_file", "smartflow.log")
        log_level = getattr(logging_cfg, "level", "INFO")
        base_dir = (
            get_app_dir()
            if getattr(sys, "frozen", False)
            else (config.config_path.parent if config.config_path is not None else get_app_dir())
        )
        log_path = configure_logging(log_file=log_file, level=log_level, base_dir=base_dir)
        logger.info(
            "Smiley Fox Assistant starting... (log_file=%s, level=%s, gemini_api_key=%s)",
            log_path,
            log_level,
            "configured" if config.gemini_api_key.strip() else "missing",
        )

        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        assert isinstance(app, QApplication)
        app.setApplicationName("Smiley Fox Assistant")
        app.setQuitOnLastWindowClosed(False)

        smartflow_app = SmartFlowApp(config=config, app=app)
        app.aboutToQuit.connect(smartflow_app.shutdown)

        # Allow Ctrl+C / SIGINT to trigger graceful shutdown cleanly on Windows
        signal.signal(
            signal.SIGINT,
            lambda *_args: QTimer.singleShot(0, smartflow_app.shutdown),
        )
        sigint_pump = QTimer()
        sigint_pump.timeout.connect(lambda: None)
        sigint_pump.start(250)

        smartflow_app.show_window()
        smartflow_app.start_background_model_load()
        return int(app.exec())
    finally:
        release_single_instance_lock(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
