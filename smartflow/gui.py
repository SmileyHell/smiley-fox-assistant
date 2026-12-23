"""Flagship Windows 11 dark-themed PyQt6 control center for Smiley Fox Assistant."""

from __future__ import annotations

import ctypes
import logging
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    from PyQt6.QtCore import (
        QEasingCurve,
        QPoint,
        QPointF,
        QRectF,
        QSize,
        Qt,
        QTimer,
        QVariantAnimation,
        pyqtSignal,
    )
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QIcon,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
    )
    from PyQt6.QtWidgets import (
        QApplication,
        QButtonGroup,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMenu,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )

    _PYQT6_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYQT6_AVAILABLE = False
    QMainWindow = object  # type: ignore[misc, assignment]
    QWidget = object  # type: ignore[misc, assignment]
    QCheckBox = object  # type: ignore[misc, assignment]
    QPushButton = object  # type: ignore[misc, assignment]
    QIcon = Any  # type: ignore[misc, assignment]

    def pyqtSignal(*_args: Any, **_kwargs: Any) -> Any:  # type: ignore[no-redef]
        return None


from smartflow.commands import VOICE_COMMANDS_CATALOG, build_commands_debug_export
from smartflow.config import validate_gemini_api_key
from smartflow.paths import get_resource_path

if TYPE_CHECKING:
    from smartflow.config import AppConfig

_VOICE_MODE_ITEMS: tuple[tuple[str, str], ...] = (
    ("Hybrid + Piper TTS", "hybrid_piper"),
    ("Silent / Subtitles Only", "silent"),
    ("Gemini Live (stub)", "gemini_live_stub"),
)

_INTELLIGENCE_MODE_ITEMS: tuple[tuple[str, str], ...] = (
    ("Balanced (Hybrid)", "balanced"),
    ("Fast (Flash-Lite)", "fast"),
    ("Max Intelligence (Pro/Advanced)", "max"),
)

_STATE_STYLES: dict[str, tuple[str, str, str, str]] = {
    # state: (label, dot/fg color, border color, bg rgba)
    "off": ("Offline", "#94A3B8", "rgba(148, 163, 184, 0.24)", "rgba(148, 163, 184, 0.12)"),
    "listening": ("Listening", "#FF9A3C", "rgba(255, 154, 60, 0.45)", "rgba(240, 116, 39, 0.18)"),
    "follow_up": ("Follow-Up", "#FFB86C", "rgba(240, 116, 39, 0.62)", "rgba(240, 116, 39, 0.24)"),
    "processing": ("Thinking", "#F59E0B", "rgba(245, 158, 11, 0.45)", "rgba(245, 158, 11, 0.16)"),
    "thinking": ("Thinking", "#F59E0B", "rgba(245, 158, 11, 0.45)", "rgba(245, 158, 11, 0.16)"),
    "searching": ("Searching", "#F5B041", "rgba(245, 176, 65, 0.48)", "rgba(245, 176, 65, 0.16)"),
    "screen_question": ("Scanning", "#FFB86C", "rgba(255, 184, 108, 0.48)", "rgba(255, 184, 108, 0.16)"),
    "highlight_screen": ("Highlighting", "#F07427", "rgba(240, 116, 39, 0.52)", "rgba(240, 116, 39, 0.18)"),
    "dictating": ("Dictating", "#22D3EE", "rgba(34, 211, 238, 0.48)", "rgba(34, 211, 238, 0.15)"),
    "clipboard_action": ("Polishing", "#FBBF24", "rgba(251, 191, 36, 0.48)", "rgba(251, 191, 36, 0.16)"),
    "general_question": ("Web Search", "#38BDF8", "rgba(56, 189, 248, 0.48)", "rgba(56, 189, 248, 0.16)"),
    "google_workspace": ("Workspace", "#A78BFA", "rgba(167, 139, 250, 0.48)", "rgba(167, 139, 250, 0.16)"),
    "speaking": ("Speaking", "#FBBF24", "rgba(251, 191, 36, 0.45)", "rgba(251, 191, 36, 0.16)"),
}

_INTENT_BADGE_COLORS: dict[str, str] = {
    "dictation": "#34D399",
    "command": "#FF9A3C",
    "actions": "#FF9A3C",
    "screen_question": "#FFB86C",
    "screen_copy": "#FFB86C",
    "highlight_screen": "#F07427",
    "general_question": "#38BDF8",
    "clipboard_action": "#FBBF24",
    "polish": "#60A5FA",
    "read_aloud": "#34D399",
    "repeat_last": "#34D399",
    "scratch_that": "#F59E0B",
    "local_math": "#34D399",
    "local_unit": "#34D399",
    "local_timezone": "#34D399",
    "barge_in": "#F07427",
    "error": "#F87171",
    "highlight": "#E05A3F",
    "calendar": "#A78BFA",
    "tasks": "#A78BFA",
    "timer": "#F59E0B",
    "note": "#2DD4BF",
    "system": "#94A3B8",
}

_ROUTE_BADGE_META: dict[str, tuple[str, str, str]] = {
    "LOCAL": ("#34D399", "rgba(52, 211, 153, 0.14)", "rgba(52, 211, 153, 0.35)"),
    "AI": ("#38BDF8", "rgba(56, 189, 248, 0.14)", "rgba(56, 189, 248, 0.35)"),
    "VISION": ("#FFB86C", "rgba(255, 184, 108, 0.14)", "rgba(255, 184, 108, 0.38)"),
    "GOOGLE": ("#A78BFA", "rgba(167, 139, 250, 0.14)", "rgba(167, 139, 250, 0.35)"),
}

_MAX_ACTIVITY_ENTRIES = 200
_SLIDER_MIN = 10      # 0.0010
_SLIDER_MAX = 500     # 0.0500
_SLIDER_SCALE = 10000.0
_SLIDER_STEP = 5      # 0.0005

_DARK_STYLESHEET = """
QMainWindow, QWidget#rootFrame, QWidget#centralWidget, QWidget#pageWidget {
    background-color: #0B0D11;
    color: #E5E7EB;
    font-family: "Segoe UI Variable Display", "Segoe UI", sans-serif;
    font-size: 9.5pt;
}
QWidget#windowBorderFrame {
    background-color: #0B0D11;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
}
QWidget#titleBar {
    background-color: #12151C;
    border-top-left-radius: 12px;
    border-top-right-radius: 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
QFrame#navRail {
    background-color: #12151C;
    border-bottom-left-radius: 12px;
    border-right: 1px solid rgba(255, 255, 255, 0.06);
}
QScrollArea#settingsScroll, QScrollArea#timelineScroll, QScrollArea#commandsScroll {
    background-color: transparent;
    border: none;
}
QFrame#card, QFrame#metricCard, QFrame#heroCard {
    background-color: #181C25;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
}
QFrame#metricCard:hover {
    border-color: rgba(240, 116, 39, 0.34);
}
QFrame#activityEntryCard, QFrame#commandRowCard, QFrame#aliasRowCard {
    background-color: #12151C;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 10px;
}
QFrame#activityEntryCard:hover, QFrame#commandRowCard:hover, QFrame#aliasRowCard:hover {
    border-color: rgba(240, 116, 39, 0.28);
}
QLabel#toastBanner {
    background-color: #181C25;
    color: #E5E7EB;
    border: 1px solid rgba(240, 116, 39, 0.55);
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 8.6pt;
    font-weight: 600;
}
QMenu {
    background-color: #181C25;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    padding: 5px;
}
QMenu::item {
    padding: 7px 16px;
    border-radius: 6px;
    font-size: 8.8pt;
}
QMenu::item:selected {
    background-color: rgba(240, 116, 39, 0.24);
    color: #FFFFFF;
}
QFrame#settingRow {
    background-color: transparent;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
QFrame#settingRowLast {
    background-color: transparent;
    border: none;
}
QLabel {
    color: #E5E7EB;
    background: transparent;
    border: none;
}
QLabel#titleBarText {
    font-size: 9.8pt;
    font-weight: 700;
    color: #E5E7EB;
}
QLabel#heroTitle {
    font-size: 14pt;
    font-weight: 700;
    color: #E5E7EB;
}
QLabel#pageTitle {
    font-size: 13pt;
    font-weight: 700;
    color: #E5E7EB;
}
QLabel#subtitleLabel, QLabel#mutedLabel {
    font-size: 8.5pt;
    color: #94A3B8;
}
QLabel#sectionTitle {
    font-size: 10pt;
    font-weight: 600;
    color: #E5E7EB;
}
QLabel#tileTitle {
    font-size: 9.3pt;
    font-weight: 600;
    color: #E5E7EB;
}
QLabel#tileDesc {
    font-size: 8.2pt;
    color: #94A3B8;
}
QLabel#metricTitle {
    font-size: 8.2pt;
    font-weight: 600;
    color: #94A3B8;
}
QLabel#metricValue {
    font-size: 18pt;
    font-weight: 700;
    color: #E5E7EB;
}
QLabel#metricValueAccent {
    font-size: 18pt;
    font-weight: 700;
    color: #F07427;
}
QLabel#metricCaption {
    font-size: 8pt;
    color: #94A3B8;
}
QLabel#rmsBadge {
    background-color: #12151C;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px;
    padding: 3px 8px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 8pt;
    color: #FF9A3C;
}
QLabel#helperNote {
    font-size: 8.3pt;
    color: #94A3B8;
}
QLabel#savedNote {
    font-size: 8.3pt;
    color: #34D399;
    font-weight: 600;
}
QLabel#warningNote {
    font-size: 8.3pt;
    color: #FBBF24;
}
QLabel#categoryLabel {
    font-size: 7.8pt;
    font-weight: 700;
    color: #94A3B8;
    letter-spacing: 0.6px;
}
QPushButton {
    background-color: #202531;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 9px;
    padding: 6px 14px;
    font-weight: 600;
    font-size: 9pt;
}
QPushButton:hover {
    background-color: #282F3E;
    border-color: rgba(240, 116, 39, 0.55);
}
QPushButton:pressed {
    background-color: #1B202B;
}
QPushButton#windowCtrlBtn {
    background-color: transparent;
    border: none;
    border-radius: 7px;
    color: #94A3B8;
    font-size: 11pt;
    font-weight: 500;
    padding: 0;
}
QPushButton#windowCtrlBtn:hover {
    background-color: rgba(255, 255, 255, 0.08);
    color: #E5E7EB;
}
QPushButton#windowCloseBtn {
    background-color: transparent;
    border: none;
    border-radius: 7px;
    color: #94A3B8;
    font-size: 10.5pt;
    font-weight: 500;
    padding: 0;
}
QPushButton#windowCloseBtn:hover {
    background-color: #E05252;
    color: #FFFFFF;
}
QPushButton#filterChip {
    background-color: #12151C;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 13px;
    color: #94A3B8;
    padding: 4px 12px;
    font-size: 8.3pt;
    font-weight: 600;
}
QPushButton#filterChip:hover {
    background-color: rgba(255, 255, 255, 0.06);
    color: #E5E7EB;
}
QPushButton#filterChip:checked {
    background-color: rgba(240, 116, 39, 0.18);
    border: 1px solid rgba(240, 116, 39, 0.52);
    color: #FFB86C;
}
QPushButton#primaryToggleOff {
    background-color: #F07427;
    border: 1px solid #FF9A3C;
    border-radius: 19px;
    color: #FFFFFF;
    padding: 9px 22px;
    font-size: 9.5pt;
    font-weight: 700;
    min-height: 20px;
}
QPushButton#primaryToggleOff:hover {
    background-color: #FF8A3D;
    border-color: #FFB86C;
}
QPushButton#primaryToggleOff:pressed {
    background-color: #D9641E;
}
QPushButton#primaryToggleOn {
    background-color: rgba(240, 116, 39, 0.18);
    border: 1px solid #F07427;
    border-radius: 19px;
    color: #FFB86C;
    padding: 9px 22px;
    font-size: 9.5pt;
    font-weight: 700;
    min-height: 20px;
}
QPushButton#primaryToggleOn:hover {
    background-color: rgba(240, 116, 39, 0.30);
    border-color: #FFB86C;
    color: #FFFFFF;
}
QPushButton#ghostButton {
    background-color: transparent;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 7px;
    color: #94A3B8;
    padding: 4px 10px;
    font-size: 8.1pt;
    font-weight: 600;
}
QPushButton#ghostButton:hover {
    background-color: rgba(255, 255, 255, 0.06);
    border-color: rgba(240, 116, 39, 0.45);
    color: #E5E7EB;
}
QPushButton#smallButton {
    background-color: #202531;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 8px;
    padding: 5px 12px;
    font-size: 8.5pt;
    font-weight: 600;
    color: #E5E7EB;
}
QPushButton#smallButton:hover {
    background-color: #282F3E;
    border-color: rgba(240, 116, 39, 0.55);
}
QPushButton#accentSmallButton {
    background-color: #F07427;
    border: 1px solid #FF9A3C;
    border-radius: 8px;
    padding: 5px 14px;
    font-size: 8.5pt;
    font-weight: 700;
    color: #FFFFFF;
}
QPushButton#accentSmallButton:hover {
    background-color: #FF8A3D;
}
QComboBox {
    background-color: #0B0D11;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 8px;
    padding: 6px 12px;
    min-height: 22px;
    font-size: 9pt;
}
QComboBox:hover, QComboBox:focus {
    border-color: rgba(240, 116, 39, 0.65);
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #181C25;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
    selection-background-color: #F07427;
    selection-color: #FFFFFF;
    outline: none;
    padding: 4px;
}
QLineEdit {
    background-color: #0B0D11;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 8px;
    padding: 6px 10px;
    min-height: 22px;
    font-size: 9pt;
    selection-background-color: #F07427;
    selection-color: #FFFFFF;
}
QLineEdit:focus {
    border-color: #F07427;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #232836;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #F07427;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #E5E7EB;
    border: 2px solid #F07427;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #FFB86C;
}
QListWidget#recentList {
    background-color: #0B0D11;
    color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    padding: 6px;
    outline: none;
    font-size: 8.8pt;
}
QListWidget#recentList::item {
    padding: 7px 10px;
    border-radius: 7px;
    margin-bottom: 2px;
    color: #E5E7EB;
}
QListWidget#recentList::item:hover {
    background-color: rgba(255, 255, 255, 0.05);
}
QListWidget#recentList::item:selected {
    background-color: rgba(240, 116, 39, 0.20);
    border: 1px solid rgba(240, 116, 39, 0.35);
    color: #FFFFFF;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 3px 1px;
}
QScrollBar::handle:vertical {
    background: rgba(148, 163, 184, 0.26);
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: rgba(240, 116, 39, 0.65);
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0px;
    background: none;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 1px 3px;
}
QScrollBar::handle:horizontal {
    background: rgba(148, 163, 184, 0.26);
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background: rgba(240, 116, 39, 0.65);
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0px;
    background: none;
}
"""


def _apply_win11_dwm_attributes(widget: QWidget) -> None:
    """Apply Windows 11 DwmSetWindowAttribute dark mode and rounded corners safely."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
        )
        # DWMWA_WINDOW_CORNER_PREFERENCE = 33, DWMWCP_ROUND = 2
        corner_pref = ctypes.c_int(2)
        dwmapi.DwmSetWindowAttribute(
            hwnd, 33, ctypes.byref(corner_pref), ctypes.sizeof(corner_pref)
        )
    except Exception:
        logger.debug("DwmSetWindowAttribute skipped", exc_info=True)


def _infer_route_badge(intent: str, explicit_badge: str = "") -> str:
    if explicit_badge:
        up = explicit_badge.strip().upper()
        if up in _ROUTE_BADGE_META:
            return up
    key = (intent or "").strip().lower()
    if key in ("screen_question", "screen_copy", "highlight_screen", "highlight"):
        return "VISION"
    if key in ("calendar", "tasks", "google_workspace"):
        return "GOOGLE"
    if key in ("general_question", "clipboard_action", "polish", "dictation"):
        return "AI"
    return "LOCAL"


def _activity_category(intent: str) -> str:
    key = (intent or "").strip().lower()
    if key in ("dictation", "polish", "clipboard_action"):
        return "Dictation"
    if key in ("general_question", "screen_question"):
        return "Q&A"
    if key in ("actions", "command", "timer", "note", "read_aloud", "repeat_last", "scratch_that", "screen_copy", "local_math", "local_unit", "local_timezone", "calendar", "tasks", "highlight_screen", "highlight", "barge_in"):
        return "Commands"
    return "All"


class ToggleSwitch(QCheckBox):
    """Smooth animated pill toggle switch preserving the full QCheckBox API."""

    _PILL_W = 44
    _PILL_H = 24
    _PAD = 3

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate ToggleSwitch.")
        super().__init__(text, parent)
        self._thumb_pos: float = 1.0 if self.isChecked() else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedSize(self._PILL_W, self._PILL_H)

    def _on_anim_value(self, value: Any) -> None:
        try:
            self._thumb_pos = float(value)
        except (TypeError, ValueError):
            return
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self._PILL_W, self._PILL_H)

    def hitButton(self, pos: Any) -> bool:
        return self.rect().contains(pos)

    def checkStateSet(self) -> None:
        super().checkStateSet()
        target = 1.0 if self.isChecked() else 0.0
        self._anim.stop()
        if self.signalsBlocked() or not self.isVisible():
            self._thumb_pos = target
            self.update()
        else:
            self._anim.setStartValue(self._thumb_pos)
            self._anim.setEndValue(target)
            self._anim.start()

    def nextCheckState(self) -> None:
        self.setChecked(not self.isChecked())

    def stop_animation(self) -> None:
        self._anim.stop()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, self._PILL_W - 1.0, self._PILL_H - 1.0)
        radius = rect.height() / 2.0
        t = max(0.0, min(1.0, self._thumb_pos))

        bg = QColor(
            int(round(0x28 + (0xF0 - 0x28) * t)),
            int(round(0x2E + (0x74 - 0x2E) * t)),
            int(round(0x3D + (0x27 - 0x3D) * t)),
        )
        border = QColor(
            int(round(0x3C + (0xFF - 0x3C) * t)),
            int(round(0x45 + (0x9A - 0x45) * t)),
            int(round(0x58 + (0x3C - 0x58) * t)),
            int(round(160 + (220 - 160) * t)),
        )
        if not self.isEnabled():
            bg.setAlpha(110)
            border.setAlpha(90)

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, radius, radius)

        thumb_d = self._PILL_H - 2 * self._PAD
        travel = self._PILL_W - 2 * self._PAD - thumb_d
        tx = self._PAD + travel * t
        ty = self._PAD
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF") if self.isEnabled() else QColor("#94A3B8"))
        painter.drawEllipse(QRectF(tx, ty, thumb_d, thumb_d))


class _StatusDot(QWidget):
    """Crisp anti-aliased status dot supporting pulsing opacity."""

    def __init__(self, size: int = 8, color: str = "#94A3B8", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._opacity = 1.0
        self.setFixedSize(size + 4, size + 4)
        self._dot_size = size

    def set_appearance(self, color: str, opacity: float = 1.0) -> None:
        self._color = QColor(color)
        self._opacity = max(0.15, min(1.0, float(opacity)))
        self.update()

    def set_opacity(self, opacity: float) -> None:
        self._opacity = max(0.15, min(1.0, float(opacity)))
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = QColor(self._color)
        color.setAlphaF(self._opacity)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        x = (self.width() - self._dot_size) / 2.0
        y = (self.height() - self._dot_size) / 2.0
        painter.drawEllipse(QRectF(x, y, self._dot_size, self._dot_size))


class _FoxEmblem(QWidget):
    """Rounded fox icon emblem loaded from ``assets/smiley_fox_icon.png``."""

    def __init__(self, size: int = 36, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self._pixmap: QPixmap | None = None
        icon_path = get_resource_path("assets/smiley_fox_icon.png")
        if icon_path.is_file():
            pm = QPixmap(str(icon_path))
            if not pm.isNull():
                dpr = self.devicePixelRatioF() or 1.0
                px = int(round(size * dpr))
                scaled = pm.scaled(
                    px,
                    px,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                scaled.setDevicePixelRatio(dpr)
                self._pixmap = scaled

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(0.5, 0.5, self._size - 1.0, self._size - 1.0)
        radius = max(7.0, self._size * 0.27)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        painter.save()
        painter.setClipPath(path)
        if self._pixmap is not None:
            painter.drawPixmap(0, 0, self._size, self._size, self._pixmap)
        else:
            grad = QLinearGradient(QPointF(0, 0), QPointF(self._size, self._size))
            grad.setColorAt(0.0, QColor("#F07427"))
            grad.setColorAt(1.0, QColor("#FF9A3C"))
            painter.fillRect(rect, grad)
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("Segoe UI", max(8, self._size // 3), QFont.Weight.Bold))
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), "SF")
        painter.restore()

        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, radius, radius)


class _RailNavButton(QPushButton):
    """Slim 60px navigation rail icon button with monochrome vector icon & amber active pill."""

    def __init__(self, icon_kind: str, tooltip: str, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._icon_kind = icon_kind
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tooltip)
        self.setFixedSize(60, 48)

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        checked = self.isChecked()
        hovered = self.underMouse()

        # Hover / active subtle rounded highlight
        if checked or hovered:
            bg_rect = QRectF(10.0, 5.0, 40.0, 38.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(
                QColor(240, 116, 39, 36) if checked else QColor(255, 255, 255, 14)
            )
            painter.drawRoundedRect(bg_rect, 10.0, 10.0)

        # Active Fox Amber left indicator pill
        if checked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#F07427"))
            painter.drawRoundedRect(QRectF(0.0, 12.0, 3.0, 24.0), 1.5, 1.5)

        stroke_col = QColor("#F07427") if checked else (QColor("#E5E7EB") if hovered else QColor("#94A3B8"))
        pen = QPen(stroke_col, 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        cx, cy = 30.0, 24.0
        if self._icon_kind == "home":
            p = QPainterPath()
            p.moveTo(cx - 8.5, cy + 0.5)
            p.lineTo(cx, cy - 8.0)
            p.lineTo(cx + 8.5, cy + 0.5)
            painter.drawPath(p)
            painter.drawRoundedRect(QRectF(cx - 6.0, cy - 0.5, 12.0, 8.5), 1.5, 1.5)
        elif self._icon_kind == "activity":
            p = QPainterPath()
            p.moveTo(cx - 9.0, cy)
            p.lineTo(cx - 4.5, cy)
            p.lineTo(cx - 2.0, cy - 7.0)
            p.lineTo(cx + 2.0, cy + 7.0)
            p.lineTo(cx + 4.5, cy)
            p.lineTo(cx + 9.0, cy)
            painter.drawPath(p)
        elif self._icon_kind == "commands":
            painter.drawRoundedRect(QRectF(cx - 9.0, cy - 6.5, 18.0, 13.0), 3.0, 3.0)
            p = QPainterPath()
            p.moveTo(cx - 4.5, cy - 2.0)
            p.lineTo(cx - 1.5, cy + 0.5)
            p.lineTo(cx - 4.5, cy + 3.0)
            p.moveTo(cx + 1.0, cy + 3.0)
            p.lineTo(cx + 5.0, cy + 3.0)
            painter.drawPath(p)
        elif self._icon_kind == "settings":
            painter.drawEllipse(QPointF(cx, cy), 3.2, 3.2)
            for i in range(6):
                ang = i * (math.pi / 3.0)
                x1 = cx + math.cos(ang) * 5.2
                y1 = cy + math.sin(ang) * 5.2
                x2 = cx + math.cos(ang) * 8.2
                y2 = cy + math.sin(ang) * 8.2
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        elif self._icon_kind == "quit":
            painter.drawArc(QRectF(cx - 7.5, cy - 7.0, 15.0, 15.0), 130 * 16, 280 * 16)
            painter.drawLine(QPointF(cx, cy - 8.5), QPointF(cx, cy - 1.5))


class LiveWaveformWidget(QWidget):
    """Animated 24-bar Fox Amber audio waveform visualizer for the Home hero card."""

    _BAR_COUNT = 24

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rms = 0.0
        self._display_level = 0.0
        self._state = "off"
        self._phase = 0.0
        self._bars: list[float] = [0.12] * self._BAR_COUNT
        self.setMinimumHeight(46)
        self.setMaximumHeight(54)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)

    def set_level(self, rms: float) -> None:
        self._rms = max(0.0, min(1.0, float(rms) * 14.0))

    def set_state(self, state: str) -> None:
        self._state = (state or "off").strip().lower()
        if self._state in ("listening", "follow_up", "processing", "speaking"):
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
            self._rms = 0.0
            self._display_level = 0.0
            self._bars = [0.12] * self._BAR_COUNT
        self.update()

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.22) % (2.0 * math.pi)
        target = self._rms
        if self._state == "follow_up":
            target = max(target, 0.30 + 0.14 * math.sin(self._phase * 1.3))
        elif self._state == "processing":
            target = max(target, 0.24 + 0.18 * (0.5 + 0.5 * math.sin(self._phase * 1.6)))
        elif self._state == "listening":
            target = max(target, 0.18)
        elif self._state == "speaking":
            target = max(target, 0.42 + 0.26 * (0.5 + 0.5 * math.sin(self._phase * 2.1)))

        factor = 0.35 if target > self._display_level else 0.15
        self._display_level += (target - self._display_level) * factor
        for i in range(self._BAR_COUNT):
            env = 0.35 + 0.65 * math.sin((i / max(1, self._BAR_COUNT - 1)) * math.pi)
            wave = 0.5 + 0.5 * math.sin(self._phase * 1.5 + i * 0.48)
            self._bars[i] = max(0.10, min(1.0, 0.10 + self._display_level * 0.90 * env * wave))
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w <= 10 or h <= 8:
            return

        bar_w = 4.0
        total_w = self._BAR_COUNT * bar_w
        gap = max(2.0, (w - total_w) / max(1, self._BAR_COUNT - 1))
        if gap > 10.0:
            gap = 10.0
        used_w = self._BAR_COUNT * bar_w + (self._BAR_COUNT - 1) * gap
        start_x = (w - used_w) / 2.0
        cy = h / 2.0
        max_h = h - 8.0

        active = self._state != "off"
        for i in range(self._BAR_COUNT):
            frac = self._bars[i]
            bh = max(4.0, max_h * frac)
            bx = start_x + i * (bar_w + gap)
            by = cy - bh / 2.0
            if active:
                color = QColor("#FFB86C" if self._state == "follow_up" and i % 2 == 0 else "#F07427")
                if self._state == "speaking" and i % 3 == 0:
                    color = QColor("#FBBF24")
                elif self._state == "listening" and i % 2 == 1:
                    color = QColor("#FF9A3C")
                color.setAlpha(int(145 + 110 * frac))
            else:
                color = QColor("#2A303F")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), 2.0, 2.0)


class MicLevelMeter(QWidget):
    """Real-time horizontal rounded gradient RMS meter with a threshold marker."""

    _MAX_RMS = 0.10

    def __init__(self, threshold: float = 0.012, parent: QWidget | None = None) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate MicLevelMeter.")
        super().__init__(parent)
        self._rms: float = 0.0
        self._peak: float = 0.0
        self._threshold: float = max(0.0, float(threshold))
        self.setMinimumHeight(24)
        self.setMaximumHeight(28)

    @property
    def rms(self) -> float:
        return self._rms

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_level(self, rms: float, peak: float = 0.0) -> None:
        self._rms = max(0.0, float(rms))
        self._peak = max(0.0, float(peak))
        self.update()

    def set_threshold(self, threshold: float) -> None:
        self._threshold = max(0.0, float(threshold))
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        label_w = 166
        bar_rect = rect.adjusted(0, 6, -label_w - 10, -6)
        if bar_rect.width() < 40:
            bar_rect = rect.adjusted(0, 6, 0, -6)

        track_rect = QRectF(bar_rect)
        radius = track_rect.height() / 2.0

        painter.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        painter.setBrush(QColor("#0B0D11"))
        painter.drawRoundedRect(track_rect, radius, radius)

        ratio = min(1.0, self._rms / self._MAX_RMS)
        fill_w = max(0.0, (track_rect.width() - 2.0) * ratio)
        if fill_w > 1.0:
            fill_rect = QRectF(
                track_rect.x() + 1.0,
                track_rect.y() + 1.0,
                min(fill_w, track_rect.width() - 2.0),
                max(2.0, track_rect.height() - 2.0),
            )
            if self._rms >= self._threshold:
                grad = QLinearGradient(fill_rect.left(), 0.0, track_rect.right(), 0.0)
                grad.setColorAt(0.0, QColor("#F07427"))
                grad.setColorAt(0.55, QColor("#FF9A3C"))
                grad.setColorAt(1.0, QColor("#FBBF24"))
                painter.setBrush(grad)
            else:
                painter.setBrush(QColor("#333B4F"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(fill_rect, fill_rect.height() / 2.0, fill_rect.height() / 2.0)

        thr_ratio = max(0.0, min(1.0, self._threshold / self._MAX_RMS))
        marker_x = track_rect.x() + track_rect.width() * thr_ratio
        painter.setPen(QPen(QColor("#FFB86C"), 2.0))
        painter.drawLine(
            QPointF(marker_x, track_rect.top() - 3.0),
            QPointF(marker_x, track_rect.bottom() + 3.0),
        )

        if bar_rect.right() + 10 < rect.right():
            painter.setFont(QFont("Consolas", 8))
            painter.setPen(QColor("#94A3B8"))
            text = f"RMS {self._rms:.4f} | Thr {self._threshold:.4f}"
            painter.drawText(
                bar_rect.right() + 10,
                rect.y(),
                label_w,
                rect.height(),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                text,
            )


class ActivityTimelineWidget(QScrollArea):
    """Filterable timeline feed of activity cards with one-click copy per entry."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("timelineScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._entries: list[dict[str, Any]] = []
        self._active_filter = "All"

        self._container = QWidget(self)
        self._container.setObjectName("pageWidget")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(0, 0, 6, 0)
        self._layout.setSpacing(8)
        self._placeholder = QLabel(
            "Voice commands, dictations, and Q&A answers will appear here.",
            self._container,
        )
        self._placeholder.setObjectName("mutedLabel")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._placeholder)
        self._layout.addStretch(1)
        self.setWidget(self._container)

    def set_filter(self, filter_name: str) -> None:
        self._active_filter = filter_name or "All"
        self._rebuild()

    def add_entry(self, entry: dict[str, Any]) -> None:
        self._entries.insert(0, dict(entry))
        if len(self._entries) > _MAX_ACTIVITY_ENTRIES:
            self._entries = self._entries[:_MAX_ACTIVITY_ENTRIES]
        self._rebuild()

    def clear(self) -> None:
        self._entries.clear()
        self._rebuild()

    def toPlainText(self) -> str:  # noqa: N802
        parts: list[str] = []
        for entry in self._entries:
            for key in ("raw_transcript", "output", "error"):
                val = str(entry.get(key, "") or "").strip()
                if val:
                    parts.append(val)
        return "\n".join(parts)

    def _copy_text(self, text: str, button: QPushButton) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        button.setText("Copied")
        QTimer.singleShot(1200, lambda b=button: b.setText("Copy") if b is not None else None)

    def _rebuild(self) -> None:
        while self._layout.count() > 0:
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                if w is self._placeholder:
                    w.setParent(None)
                else:
                    w.deleteLater()

        visible = [
            e
            for e in self._entries
            if self._active_filter == "All"
            or _activity_category(str(e.get("intent", ""))) == self._active_filter
        ]
        if not visible:
            self._placeholder.setText(
                "No matching entries yet."
                if self._entries
                else "Voice commands, dictations, and Q&A answers will appear here."
            )
            self._placeholder.setParent(self._container)
            self._layout.addWidget(self._placeholder)
            self._layout.addStretch(1)
            return

        for entry in visible[:60]:
            card = QFrame(self._container)
            card.setObjectName("activityEntryCard")
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            c_layout = QVBoxLayout(card)
            c_layout.setContentsMargins(14, 11, 14, 11)
            c_layout.setSpacing(6)

            top_row = QHBoxLayout()
            top_row.setSpacing(8)
            ts = str(entry.get("timestamp", "")).strip()
            intent = str(entry.get("intent", "dictation")).strip() or "dictation"
            route_badge = _infer_route_badge(intent, str(entry.get("route_badge", "")))
            fg_b, bg_b, brd_b = _ROUTE_BADGE_META[route_badge]
            badge_lbl = QLabel(route_badge, card)
            badge_lbl.setStyleSheet(
                f"color: {fg_b}; background-color: {bg_b}; border: 1px solid {brd_b}; "
                "border-radius: 5px; padding: 1px 6px; font-size: 7.2pt; font-weight: 700;"
            )
            top_row.addWidget(badge_lbl)

            intent_col = _INTENT_BADGE_COLORS.get(intent, "#94A3B8")
            intent_lbl = QLabel(intent.replace("_", " ").upper(), card)
            intent_lbl.setStyleSheet(f"color: {intent_col}; font-size: 7.8pt; font-weight: 700;")
            top_row.addWidget(intent_lbl)

            if ts:
                ts_lbl = QLabel(ts, card)
                ts_lbl.setStyleSheet("color: #64748B; font-size: 7.8pt;")
                top_row.addWidget(ts_lbl)

            win_title = str(entry.get("window_title", "")).strip()
            if win_title:
                wt_lbl = QLabel(win_title[:42], card)
                wt_lbl.setStyleSheet("color: #64748B; font-size: 7.8pt;")
                top_row.addWidget(wt_lbl)

            top_row.addStretch(1)

            raw_text = str(entry.get("raw_transcript", "")).strip()
            output = str(entry.get("output", "")).strip()
            error = str(entry.get("error", "")).strip()

            expand_btn: QPushButton | None = None
            if len(output) > 320:
                expand_btn = QPushButton("Collapse", card)
                expand_btn.setObjectName("ghostButton")
                expand_btn.setCheckable(True)
                expand_btn.setChecked(True)
                expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                expand_btn.setFixedHeight(22)
                top_row.addWidget(expand_btn)

            copy_payload = output or raw_text or error
            if copy_payload:
                copy_btn = QPushButton("Copy", card)
                copy_btn.setObjectName("ghostButton")
                copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                copy_btn.setFixedHeight(22)
                copy_btn.clicked.connect(
                    lambda _checked=False, txt=copy_payload, btn=copy_btn: self._copy_text(txt, btn)
                )
                top_row.addWidget(copy_btn)
            c_layout.addLayout(top_row)

            if raw_text:
                rl = QLabel(raw_text, card)
                rl.setWordWrap(True)
                rl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
                rl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                rl.setStyleSheet("color: #94A3B8; font-size: 8.6pt;")
                c_layout.addWidget(rl)
            if output:
                ol = QLabel(output, card)
                ol.setWordWrap(True)
                ol.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
                ol.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                ol.setStyleSheet("color: #E5E7EB; font-size: 9.1pt;")
                c_layout.addWidget(ol)
                if expand_btn is not None:
                    preview = f"{output[:280].rstrip()}..."

                    def _toggle_output(
                        checked: bool,
                        lbl: QLabel = ol,
                        full_txt: str = output,
                        short_txt: str = preview,
                        btn: QPushButton = expand_btn,
                    ) -> None:
                        lbl.setText(full_txt if checked else short_txt)
                        btn.setText("Collapse" if checked else "Expand")

                    expand_btn.toggled.connect(_toggle_output)
            if error:
                el = QLabel(error, card)
                el.setWordWrap(True)
                el.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
                el.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                el.setStyleSheet("color: #FCA5A5; font-size: 8.4pt;")
                c_layout.addWidget(el)

            self._layout.addWidget(card)
        self._layout.addStretch(1)


class _DraggableTitleBar(QWidget):
    """Custom dark frameless title bar supporting smooth window dragging."""

    def __init__(self, target_window: QMainWindow, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("titleBar")
        self._target_window = target_window
        self._drag_offset: QPoint | None = None
        self.setFixedHeight(48)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = (
                event.globalPosition().toPoint() - self._target_window.frameGeometry().topLeft()
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._target_window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class SmartFlowWindow(QMainWindow):
    """Flagship Windows 11 frameless dark control center for Smiley Fox Assistant."""

    toggle_listening_clicked = pyqtSignal()
    voice_mode_changed = pyqtSignal(str)
    energy_threshold_changed = pyqtSignal(float)
    energy_threshold_committed = pyqtSignal(float)
    autostart_toggled = pyqtSignal(bool)
    edge_glow_toggled = pyqtSignal(bool)
    smart_polish_toggled = pyqtSignal(bool)
    follow_up_mode_toggled = pyqtSignal(bool)
    custom_alias_added = pyqtSignal(str, str)
    custom_alias_removed = pyqtSignal(str)
    gemini_api_key_saved = pyqtSignal(str)
    intelligence_mode_changed = pyqtSignal(str)
    models_override_saved = pyqtSignal(str, str)
    connect_google_clicked = pyqtSignal()
    recent_dictation_clicked = pyqtSignal(int)
    quit_clicked = pyqtSignal()

    def __init__(
        self,
        config: AppConfig,
        icon: QIcon | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate SmartFlowWindow.")

        super().__init__(parent)
        self._config = config
        self._allow_close = False
        self._is_listening = False
        self._assistant_state = "off"
        self._pulse_phase = 0.0
        self._all_toggles: list[ToggleSwitch] = []
        self._custom_aliases: dict[str, str] = dict(
            getattr(getattr(config, "commands", None), "custom_aliases", None) or {}
        )

        self.setWindowTitle("Smiley Fox Assistant")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        if icon is not None:
            self.setWindowIcon(icon)
        self.resize(820, 640)
        self.setMinimumSize(720, 560)
        self.setStyleSheet(_DARK_STYLESHEET)

        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(300)
        self._commit_timer.timeout.connect(self._emit_threshold_committed)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(80)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.setInterval(1400)
        self._copy_feedback_timer.timeout.connect(self._reset_copy_button_text)

        self._saved_note_timer = QTimer(self)
        self._saved_note_timer.setSingleShot(True)
        self._saved_note_timer.setInterval(2600)
        self._saved_note_timer.timeout.connect(self._hide_saved_note)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(2400)
        self._toast_timer.timeout.connect(self._hide_toast)

        self._build_ui(config)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        _apply_win11_dwm_attributes(self)

    # --- UI construction ---

    def _create_setting_row(
        self,
        parent: QWidget,
        title: str,
        description: str,
        control: QWidget,
        *,
        last: bool = False,
    ) -> QFrame:
        row = QFrame(parent)
        row.setObjectName("settingRowLast" if last else "settingRow")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 11, 0, 11)
        layout.setSpacing(16)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        t_lbl = QLabel(title, row)
        t_lbl.setObjectName("tileTitle")
        d_lbl = QLabel(description, row)
        d_lbl.setObjectName("tileDesc")
        d_lbl.setWordWrap(True)
        text_col.addWidget(t_lbl)
        text_col.addWidget(d_lbl)
        layout.addLayout(text_col, 1)
        layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def _create_toggle_row(
        self,
        parent: QWidget,
        title: str,
        description: str,
        *,
        last: bool = False,
    ) -> tuple[QFrame, ToggleSwitch]:
        switch = ToggleSwitch("", parent)
        self._all_toggles.append(switch)
        row = self._create_setting_row(parent, title, description, switch, last=last)
        return row, switch

    def _build_ui(self, config: AppConfig) -> None:
        outer = QWidget(self)
        outer.setObjectName("windowBorderFrame")
        self.setCentralWidget(outer)

        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(1, 1, 1, 1)
        outer_layout.setSpacing(0)

        # 1. Custom Frameless Dark Title Bar
        title_bar = _DraggableTitleBar(self, outer)
        tb_layout = QHBoxLayout(title_bar)
        tb_layout.setContentsMargins(16, 0, 10, 0)
        tb_layout.setSpacing(10)

        tb_emblem = _FoxEmblem(size=26, parent=title_bar)
        tb_layout.addWidget(tb_emblem, 0, Qt.AlignmentFlag.AlignVCenter)

        tb_title = QLabel("Smiley Fox Assistant", title_bar)
        tb_title.setObjectName("titleBarText")
        tb_layout.addWidget(tb_title, 0, Qt.AlignmentFlag.AlignVCenter)
        tb_layout.addStretch(1)

        self._status_pill_frame = QFrame(title_bar)
        pill_layout = QHBoxLayout(self._status_pill_frame)
        pill_layout.setContentsMargins(10, 3, 11, 3)
        pill_layout.setSpacing(6)
        self._status_dot = _StatusDot(size=7, color="#94A3B8", parent=self._status_pill_frame)
        pill_layout.addWidget(self._status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._status_pill = QLabel("Offline", self._status_pill_frame)
        self._status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pill_layout.addWidget(self._status_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        tb_layout.addWidget(self._status_pill_frame, 0, Qt.AlignmentFlag.AlignVCenter)

        tb_layout.addSpacing(8)
        min_btn = QPushButton("─", title_bar)
        min_btn.setObjectName("windowCtrlBtn")
        min_btn.setFixedSize(32, 28)
        min_btn.setToolTip("Minimize")
        min_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        min_btn.clicked.connect(self.showMinimized)
        tb_layout.addWidget(min_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        close_btn = QPushButton("✕", title_bar)
        close_btn.setObjectName("windowCloseBtn")
        close_btn.setFixedSize(32, 28)
        close_btn.setToolTip("Hide to system tray")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.close)
        tb_layout.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        outer_layout.addWidget(title_bar)

        # 2. Body: 60px Left Navigation Rail + Stacked Views
        body = QWidget(outer)
        body.setObjectName("centralWidget")
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        nav_rail = QFrame(body)
        nav_rail.setObjectName("navRail")
        nav_rail.setFixedWidth(60)
        rail_layout = QVBoxLayout(nav_rail)
        rail_layout.setContentsMargins(0, 12, 0, 12)
        rail_layout.setSpacing(6)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[_RailNavButton] = []
        for idx, (kind, tip) in enumerate(
            (
                ("home", "Home"),
                ("activity", "Activity"),
                ("commands", "Commands"),
                ("settings", "Settings"),
            )
        ):
            btn = _RailNavButton(kind, tip, nav_rail)
            self._nav_group.addButton(btn, idx)
            self._nav_buttons.append(btn)
            rail_layout.addWidget(btn)
        self._nav_buttons[0].setChecked(True)
        self._nav_group.idClicked.connect(self._on_nav_tab_selected)

        rail_layout.addStretch(1)
        quit_rail_btn = _RailNavButton("quit", "Quit Smiley Fox Assistant", nav_rail)
        quit_rail_btn.setCheckable(False)
        quit_rail_btn.clicked.connect(self.quit_clicked.emit)
        rail_layout.addWidget(quit_rail_btn)
        body_layout.addWidget(nav_rail)

        # 3. 4 Stacked Pages with generous 20px margins
        content_wrap = QWidget(body)
        content_wrap.setObjectName("centralWidget")
        content_layout = QVBoxLayout(content_wrap)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(0)

        self._stack = QStackedWidget(content_wrap)
        initial_thr = float(getattr(config.audio, "energy_threshold", 0.012))

        self._home_page = self._build_home_page(initial_thr)
        self._activity_page = self._build_activity_page()
        self._commands_page = self._build_commands_page()
        self._settings_page = self._build_settings_page(config)

        self._stack.addWidget(self._home_page)
        self._stack.addWidget(self._activity_page)
        self._stack.addWidget(self._commands_page)
        self._stack.addWidget(self._settings_page)
        content_layout.addWidget(self._stack, 1)

        self._toast_label = QLabel("", content_wrap)
        self._toast_label.setObjectName("toastBanner")
        self._toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast_label.hide()
        content_layout.addSpacing(0)
        content_layout.addWidget(self._toast_label, 0, Qt.AlignmentFlag.AlignHCenter)

        body_layout.addWidget(content_wrap, 1)
        outer_layout.addWidget(body, 1)

        # Initialize widget states without firing signals
        self.set_voice_mode(getattr(config.tts, "voice_mode", "hybrid_piper"))
        self.set_energy_threshold(initial_thr)
        self.set_edge_glow_checked(bool(getattr(config.overlay, "edge_glow_enabled", True)))
        self.set_smart_polish_checked(
            bool(getattr(getattr(config, "typer", None), "smart_polish_dictation", False))
        )
        self.set_follow_up_checked(
            bool(getattr(getattr(config, "conversation", None), "follow_up_mode", True))
        )
        self.set_custom_aliases(self._custom_aliases)
        models_cfg = getattr(config, "models", None)
        self.set_intelligence_mode(getattr(models_cfg, "intelligence_mode", "balanced"))
        self.set_model_overrides(
            getattr(models_cfg, "router_model", "gemini-3.5-flash-lite"),
            getattr(models_cfg, "smart_model", "gemini-4-hydrogen"),
        )
        self.set_google_status(False, "Optional — place credentials.json to enable")
        self.set_listening_state(False)
        self.set_assistant_state("off")

    def _build_home_page(self, initial_thr: float) -> QWidget:
        page = QWidget(self)
        page.setObjectName("pageWidget")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(20)

        # Hero Status Card
        hero_card = QFrame(page)
        hero_card.setObjectName("heroCard")
        hero_layout = QVBoxLayout(hero_card)
        hero_layout.setContentsMargins(24, 24, 24, 22)
        hero_layout.setSpacing(18)

        hero_top = QHBoxLayout()
        hero_top.setSpacing(16)
        emblem = _FoxEmblem(size=52, parent=hero_card)
        hero_top.addWidget(emblem, 0, Qt.AlignmentFlag.AlignVCenter)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        hero_title = QLabel("Smiley Fox Assistant", hero_card)
        hero_title.setObjectName("heroTitle")
        self._model_status_label = QLabel("Ready • Ctrl+Alt+Space to listen", hero_card)
        self._model_status_label.setObjectName("subtitleLabel")
        title_col.addWidget(hero_title)
        title_col.addWidget(self._model_status_label)
        hero_top.addLayout(title_col, 1)

        self._toggle_btn = QPushButton("Start Listening", hero_card)
        self._toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._toggle_btn.setToolTip("Toggle listening (Ctrl+Alt+Space)")
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.clicked.connect(self.toggle_listening_clicked.emit)
        hero_top.addWidget(self._toggle_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        hero_layout.addLayout(hero_top)

        self._waveform = LiveWaveformWidget(hero_card)
        hero_layout.addWidget(self._waveform)

        meter_row = QHBoxLayout()
        meter_row.setSpacing(10)
        self._mic_meter = MicLevelMeter(threshold=initial_thr, parent=hero_card)
        meter_row.addWidget(self._mic_meter, 1)
        self._live_rms_badge = QLabel("RMS 0.0000", hero_card)
        self._live_rms_badge.setObjectName("rmsBadge")
        meter_row.addWidget(self._live_rms_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        hero_layout.addLayout(meter_row)

        layout.addWidget(hero_card)

        # 3 Clean Metric Tiles: Local Filter Saves, API Calls Today, Last Latency ms
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(16)

        # 1. Local Filter Saves
        save_card = QFrame(page)
        save_card.setObjectName("metricCard")
        save_l = QVBoxLayout(save_card)
        save_l.setContentsMargins(18, 16, 18, 16)
        save_l.setSpacing(6)
        s_title = QLabel("Local Filter Saves", save_card)
        s_title.setObjectName("metricTitle")
        self._metric_filter_saved_value = QLabel("0", save_card)
        self._metric_filter_saved_value.setObjectName("metricValueAccent")
        self._filter_saved_badge = QLabel("API calls saved by local filter: 0", save_card)
        self._filter_saved_badge.setObjectName("metricCaption")
        self._filter_saved_badge.setWordWrap(True)
        save_l.addWidget(s_title)
        save_l.addWidget(self._metric_filter_saved_value)
        save_l.addWidget(self._filter_saved_badge, 1)
        metrics_row.addWidget(save_card, 1)

        # 2. API Calls Today
        api_card = QFrame(page)
        api_card.setObjectName("metricCard")
        api_l = QVBoxLayout(api_card)
        api_l.setContentsMargins(18, 16, 18, 16)
        api_l.setSpacing(6)
        a_title = QLabel("API Calls Today", api_card)
        a_title.setObjectName("metricTitle")
        self._metric_api_calls_value = QLabel("0", api_card)
        self._metric_api_calls_value.setObjectName("metricValue")
        self._usage_label = QLabel("No API calls today", api_card)
        self._usage_label.setObjectName("metricCaption")
        self._usage_label.setWordWrap(True)
        api_l.addWidget(a_title)
        api_l.addWidget(self._metric_api_calls_value)
        api_l.addWidget(self._usage_label, 1)
        metrics_row.addWidget(api_card, 1)

        # 3. Last Latency ms
        lat_card = QFrame(page)
        lat_card.setObjectName("metricCard")
        lat_l = QVBoxLayout(lat_card)
        lat_l.setContentsMargins(18, 16, 18, 16)
        lat_l.setSpacing(6)
        l_title = QLabel("Last Latency ms", lat_card)
        l_title.setObjectName("metricTitle")
        self._metric_latency_value = QLabel("—", lat_card)
        self._metric_latency_value.setObjectName("metricValue")
        self._metric_latency_label = QLabel("Waiting for utterance", lat_card)
        self._metric_latency_label.setObjectName("metricCaption")
        self._metric_latency_label.setWordWrap(True)
        lat_l.addWidget(l_title)
        lat_l.addWidget(self._metric_latency_value)
        lat_l.addWidget(self._metric_latency_label, 1)
        metrics_row.addWidget(lat_card, 1)

        layout.addLayout(metrics_row)

        # Compact hotkey hint card
        tip_card = QFrame(page)
        tip_card.setObjectName("card")
        tip_l = QHBoxLayout(tip_card)
        tip_l.setContentsMargins(18, 13, 18, 13)
        tip_lbl = QLabel(
            "Press Ctrl+Alt+Space to start listening • Press Esc to interrupt speech or exit Follow-Up • Zero-token local commands execute in <2 ms",
            tip_card,
        )
        tip_lbl.setObjectName("mutedLabel")
        tip_lbl.setWordWrap(True)
        tip_l.addWidget(tip_lbl)
        layout.addWidget(tip_card)

        layout.addStretch(1)
        return page

    def _build_activity_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("pageWidget")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        header_row = QHBoxLayout()
        title = QLabel("Activity", page)
        title.setObjectName("pageTitle")
        header_row.addWidget(title)
        header_row.addStretch(1)

        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        self._filter_chips: list[QPushButton] = []
        for idx, label in enumerate(("All", "Commands", "Dictation", "Q&A")):
            chip = QPushButton(label, page)
            chip.setObjectName("filterChip")
            chip.setCheckable(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._filter_group.addButton(chip, idx)
            self._filter_chips.append(chip)
            chip.clicked.connect(lambda _c=False, name=label: self._activity_feed.set_filter(name))
            header_row.addWidget(chip)
        self._filter_chips[0].setChecked(True)

        clear_btn = QPushButton("Clear", page)
        clear_btn.setObjectName("ghostButton")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_activity)
        header_row.addWidget(clear_btn)
        layout.addLayout(header_row)

        feed_card = QFrame(page)
        feed_card.setObjectName("card")
        feed_l = QVBoxLayout(feed_card)
        feed_l.setContentsMargins(14, 14, 10, 14)
        self._activity_feed = ActivityTimelineWidget(feed_card)
        feed_l.addWidget(self._activity_feed, 1)
        layout.addWidget(feed_card, 3)

        recent_card = QFrame(page)
        recent_card.setObjectName("card")
        recent_l = QVBoxLayout(recent_card)
        recent_l.setContentsMargins(16, 12, 16, 12)
        recent_l.setSpacing(8)
        rh = QHBoxLayout()
        r_title = QLabel("Recent Dictations", recent_card)
        r_title.setObjectName("sectionTitle")
        rh.addWidget(r_title)
        rh.addStretch(1)
        self._copy_recent_btn = QPushButton("Copy Selected", recent_card)
        self._copy_recent_btn.setObjectName("ghostButton")
        self._copy_recent_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_recent_btn.clicked.connect(self._on_copy_selected_dictation)
        rh.addWidget(self._copy_recent_btn)
        recent_l.addLayout(rh)

        self._recent_list = QListWidget(recent_card)
        self._recent_list.setObjectName("recentList")
        self._recent_list.setMaximumHeight(120)
        self._recent_list.itemClicked.connect(self._on_recent_item_clicked)
        recent_l.addWidget(self._recent_list)
        layout.addWidget(recent_card, 1)

        return page

    def _build_commands_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("pageWidget")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        top = QHBoxLayout()
        top.setSpacing(10)
        title = QLabel("Commands", page)
        title.setObjectName("pageTitle")
        top.addWidget(title)
        top.addStretch(1)
        self._command_search = QLineEdit(page)
        self._command_search.setPlaceholderText("Search commands & custom aliases...")
        self._command_search.setMinimumWidth(240)
        self._command_search.textChanged.connect(self._on_commands_search_changed)
        top.addWidget(self._command_search)

        self._export_debug_btn = QPushButton("Export for AI / Debug", page)
        self._export_debug_btn.setObjectName("smallButton")
        self._export_debug_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_menu = QMenu(self._export_debug_btn)
        copy_action = export_menu.addAction("Copy to Clipboard")
        copy_action.triggered.connect(lambda _checked=False: self.copy_debug_export())
        save_action = export_menu.addAction("Save File...")
        save_action.triggered.connect(lambda _checked=False: self.save_debug_export())
        self._export_debug_btn.setMenu(export_menu)
        top.addWidget(self._export_debug_btn)
        layout.addLayout(top)

        # Quick "+ Add Custom Alias" form card
        alias_card = QFrame(page)
        alias_card.setObjectName("card")
        alias_l = QVBoxLayout(alias_card)
        alias_l.setContentsMargins(16, 14, 16, 14)
        alias_l.setSpacing(10)
        a_title = QLabel("Custom Aliases", alias_card)
        a_title.setObjectName("sectionTitle")
        alias_l.addWidget(a_title)

        form_row = QHBoxLayout()
        form_row.setSpacing(8)
        self._alias_phrase_input = QLineEdit(alias_card)
        self._alias_phrase_input.setPlaceholderText("Spoken phrase (e.g. 'open notes')")
        self._alias_target_input = QLineEdit(alias_card)
        self._alias_target_input.setPlaceholderText("App, URL, folder, or comma-separated macro")
        self._add_alias_btn = QPushButton("+ Add Custom Alias", alias_card)
        self._add_alias_btn.setObjectName("accentSmallButton")
        self._add_alias_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_alias_btn.clicked.connect(self._on_add_alias_clicked)
        form_row.addWidget(self._alias_phrase_input, 2)
        form_row.addWidget(self._alias_target_input, 3)
        form_row.addWidget(self._add_alias_btn)
        alias_l.addLayout(form_row)

        self._aliases_list_layout = QVBoxLayout()
        self._aliases_list_layout.setSpacing(6)
        alias_l.addLayout(self._aliases_list_layout)
        layout.addWidget(alias_card)

        # Scrollable Zero-Token Commands Cheat-Sheet
        scroll = QScrollArea(page)
        scroll.setObjectName("commandsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._catalog_container = QWidget(scroll)
        self._catalog_container.setObjectName("pageWidget")
        self._catalog_layout = QVBoxLayout(self._catalog_container)
        self._catalog_layout.setContentsMargins(0, 0, 6, 0)
        self._catalog_layout.setSpacing(6)
        scroll.setWidget(self._catalog_container)
        layout.addWidget(scroll, 1)

        self._populate_commands_catalog("")
        return page

    def _populate_commands_catalog(self, query: str) -> None:
        while self._catalog_layout.count() > 0:
            item = self._catalog_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        q = (query or "").strip().lower()
        current_cat = ""
        shown = 0
        for category, phrase, desc in VOICE_COMMANDS_CATALOG:
            if q and q not in category.lower() and q not in phrase.lower() and q not in desc.lower():
                continue
            if category != current_cat:
                current_cat = category
                cat_lbl = QLabel(category.upper(), self._catalog_container)
                cat_lbl.setObjectName("categoryLabel")
                cat_lbl.setContentsMargins(2, 8 if shown else 2, 0, 2)
                self._catalog_layout.addWidget(cat_lbl)
            row = QFrame(self._catalog_container)
            row.setObjectName("commandRowCard")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(12)
            p_lbl = QLabel(phrase, row)
            p_lbl.setStyleSheet("color: #FFB86C; font-weight: 600; font-size: 8.9pt;")
            p_lbl.setMinimumWidth(220)
            d_lbl = QLabel(desc, row)
            d_lbl.setObjectName("mutedLabel")
            d_lbl.setWordWrap(True)
            rl.addWidget(p_lbl)
            rl.addWidget(d_lbl, 1)
            self._catalog_layout.addWidget(row)
            shown += 1

        if shown == 0:
            empty = QLabel("No commands match your search.", self._catalog_container)
            empty.setObjectName("mutedLabel")
            self._catalog_layout.addWidget(empty)
        self._catalog_layout.addStretch(1)

    def _on_commands_search_changed(self, query: str) -> None:
        self._populate_commands_catalog(query)
        self._rebuild_aliases_list(query)

    def _hide_toast(self) -> None:
        if hasattr(self, "_toast_label") and self._toast_label is not None:
            self._toast_label.hide()

    def show_toast(self, message: str, duration_ms: int = 2400) -> None:
        """Display a brief non-blocking confirmation toast banner."""
        text = str(message or "").strip()
        if not text:
            return
        self._toast_label.setText(text)
        self._toast_label.show()
        self._toast_timer.start(max(500, int(duration_ms)))

    def build_debug_export(self, log_path: str | Path | None = None) -> str:
        """Generate a redacted Markdown/JSON dump of commands, aliases, config, and logs."""
        return build_commands_debug_export(
            config=self._config,
            custom_aliases=dict(self._custom_aliases),
            log_path=log_path,
            max_log_lines=80,
        )

    def copy_debug_export(self, log_path: str | Path | None = None) -> str:
        """Copy the redacted AI/debug export to the clipboard and show a toast."""
        payload = self.build_debug_export(log_path=log_path)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(payload)
        self.show_toast("Copied AI / Debug export to clipboard")
        return payload

    def save_debug_export(
        self,
        file_path: str | Path | None = None,
        *,
        log_path: str | Path | None = None,
    ) -> Path | None:
        """Save the redacted AI/debug export to disk and show a toast confirmation."""
        target: Path | None = Path(file_path) if file_path is not None else None
        if target is None:
            selected, _filter = QFileDialog.getSaveFileName(
                self,
                "Save AI / Debug Export",
                "smiley_fox_debug_export.md",
                "Markdown (*.md);;Text (*.txt);;All Files (*)",
            )
            if not selected:
                return None
            target = Path(selected)
        payload = self.build_debug_export(log_path=log_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding="utf-8")
            self.show_toast(f"Saved export to {target.name}")
            return target
        except OSError as exc:
            logger.warning("Failed saving debug export to %s: %s", target, exc)
            self.show_toast(f"Export failed: {exc}", duration_ms=3500)
            return None

    def _on_add_alias_clicked(self) -> None:
        phrase = " ".join(self._alias_phrase_input.text().strip().split())
        target = self._alias_target_input.text().strip()
        if not phrase or not target:
            return
        self._alias_phrase_input.clear()
        self._alias_target_input.clear()
        self._custom_aliases[phrase.lower()] = target
        query = self._command_search.text() if hasattr(self, "_command_search") else ""
        self._rebuild_aliases_list(query)
        self.custom_alias_added.emit(phrase, target)

    def _rebuild_aliases_list(self, query: str | None = None) -> None:
        while self._aliases_list_layout.count() > 0:
            item = self._aliases_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if not self._custom_aliases:
            hint = QLabel("No custom aliases yet. Add one above to run it locally with 0 API tokens.", self)
            hint.setObjectName("mutedLabel")
            self._aliases_list_layout.addWidget(hint)
            return
        active_query = (
            (self._command_search.text() if hasattr(self, "_command_search") else "")
            if query is None
            else query
        ).strip().lower()
        shown = 0
        for phrase, target in sorted(self._custom_aliases.items()):
            if active_query and active_query not in phrase.lower() and active_query not in target.lower():
                continue
            row = QFrame(self)
            row.setObjectName("aliasRowCard")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(10, 6, 8, 6)
            rl.setSpacing(10)
            p_lbl = QLabel(f'"{phrase}"', row)
            p_lbl.setStyleSheet("color: #34D399; font-weight: 600; font-size: 8.6pt;")
            arrow_lbl = QLabel("→", row)
            arrow_lbl.setObjectName("mutedLabel")
            t_lbl = QLabel(target, row)
            t_lbl.setStyleSheet("color: #E5E7EB; font-size: 8.6pt;")
            rm_btn = QPushButton("Remove", row)
            rm_btn.setObjectName("ghostButton")
            rm_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            rm_btn.clicked.connect(
                lambda _c=False, ph=phrase: self._on_remove_alias_clicked(ph)
            )
            rl.addWidget(p_lbl)
            rl.addWidget(arrow_lbl)
            rl.addWidget(t_lbl, 1)
            rl.addWidget(rm_btn)
            self._aliases_list_layout.addWidget(row)
            shown += 1
        if shown == 0:
            no_match = QLabel("No custom aliases match your search.", self)
            no_match.setObjectName("mutedLabel")
            self._aliases_list_layout.addWidget(no_match)

    def _on_remove_alias_clicked(self, phrase: str) -> None:
        self._custom_aliases.pop(phrase, None)
        query = self._command_search.text() if hasattr(self, "_command_search") else ""
        self._rebuild_aliases_list(query)
        self.custom_alias_removed.emit(phrase)

    def _build_settings_page(self, config: AppConfig) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setObjectName("settingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget(scroll)
        container.setObjectName("pageWidget")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 8, 12)
        layout.setSpacing(18)

        title = QLabel("Settings", container)
        title.setObjectName("pageTitle")
        layout.addWidget(title)

        # Group 1: Voice & Audio
        audio_card = QFrame(container)
        audio_card.setObjectName("card")
        audio_l = QVBoxLayout(audio_card)
        audio_l.setContentsMargins(20, 12, 20, 12)
        audio_l.setSpacing(0)

        self._voice_mode_combo = QComboBox(audio_card)
        self._voice_mode_combo.setMinimumWidth(200)
        self._voice_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for label, mode_id in _VOICE_MODE_ITEMS:
            self._voice_mode_combo.addItem(label, mode_id)
        self._voice_mode_combo.currentIndexChanged.connect(self._on_voice_mode_index_changed)
        audio_l.addWidget(
            self._create_setting_row(
                audio_card,
                "Voice Mode",
                "Choose how assistant replies are synthesized and played",
                self._voice_mode_combo,
            )
        )

        thr_wrap = QWidget(audio_card)
        thr_row = QHBoxLayout(thr_wrap)
        thr_row.setContentsMargins(0, 0, 0, 0)
        thr_row.setSpacing(10)
        self._threshold_slider = QSlider(Qt.Orientation.Horizontal, thr_wrap)
        self._threshold_slider.setRange(_SLIDER_MIN, _SLIDER_MAX)
        self._threshold_slider.setSingleStep(_SLIDER_STEP)
        self._threshold_slider.setPageStep(20)
        self._threshold_slider.setFixedWidth(160)
        self._threshold_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self._threshold_slider.valueChanged.connect(self._on_threshold_slider_changed)
        self._threshold_slider.sliderReleased.connect(self._on_threshold_slider_released)
        thr_row.addWidget(self._threshold_slider)
        self._threshold_value_label = QLabel("0.0120", thr_wrap)
        self._threshold_value_label.setObjectName("mutedLabel")
        self._threshold_value_label.setMinimumWidth(46)
        self._threshold_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        thr_row.addWidget(self._threshold_value_label)
        audio_l.addWidget(
            self._create_setting_row(
                audio_card,
                "Mic Energy Threshold",
                "Adjust voice activity sensitivity to ignore background noise",
                thr_wrap,
                last=True,
            )
        )
        layout.addWidget(audio_card)

        # Group 2: Behavior & Appearance (clean painted pill toggles)
        beh_card = QFrame(container)
        beh_card.setObjectName("card")
        beh_l = QVBoxLayout(beh_card)
        beh_l.setContentsMargins(20, 10, 20, 10)
        beh_l.setSpacing(0)

        row_polish, self._smart_polish_checkbox = self._create_toggle_row(
            beh_card,
            "Smart Polish Dictation",
            "Automatically remove filler words and fix grammar on dictations > 10 words",
        )
        self._smart_polish_checkbox.toggled.connect(self.smart_polish_toggled.emit)
        beh_l.addWidget(row_polish)

        row_followup, self._follow_up_checkbox = self._create_toggle_row(
            beh_card,
            "Follow-Up Conversation Mode",
            "Reopen mic for 5 seconds after Q&A replies so you can reply naturally",
        )
        self._follow_up_checkbox.toggled.connect(self.follow_up_mode_toggled.emit)
        beh_l.addWidget(row_followup)

        row_glow, self._edge_glow_checkbox = self._create_toggle_row(
            beh_card,
            "Screen Glow & Status Badge",
            "Warm ambient screen glow contour with dynamic top-center status badge",
        )
        self._edge_glow_checkbox.toggled.connect(self.edge_glow_toggled.emit)
        beh_l.addWidget(row_glow)

        row_auto, self._autostart_checkbox = self._create_toggle_row(
            beh_card,
            "Start with Windows",
            "Launch Smiley Fox Assistant quietly in the system tray at sign-in",
            last=True,
        )
        self._autostart_checkbox.toggled.connect(self.autostart_toggled.emit)
        beh_l.addWidget(row_auto)
        layout.addWidget(beh_card)

        # Group 3: AI Intelligence & Models
        ai_card = QFrame(container)
        ai_card.setObjectName("card")
        ai_l = QVBoxLayout(ai_card)
        ai_l.setContentsMargins(20, 12, 20, 14)
        ai_l.setSpacing(10)

        self._intelligence_mode_combo = QComboBox(ai_card)
        self._intelligence_mode_combo.setMinimumWidth(220)
        self._intelligence_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for label, mode_id in _INTELLIGENCE_MODE_ITEMS:
            self._intelligence_mode_combo.addItem(label, mode_id)
        self._intelligence_mode_combo.currentIndexChanged.connect(
            self._on_intelligence_mode_index_changed
        )
        ai_l.addWidget(
            self._create_setting_row(
                ai_card,
                "Intelligence Mode",
                "Hybrid uses Flash-Lite for fast routing and an advanced model for Q&A, vision & complex commands",
                self._intelligence_mode_combo,
            )
        )

        override_row = QHBoxLayout()
        override_row.setSpacing(8)
        self._router_model_input = QLineEdit(ai_card)
        self._router_model_input.setPlaceholderText("Router model (fast)")
        self._smart_model_input = QLineEdit(ai_card)
        self._smart_model_input.setPlaceholderText("Smart model (advanced)")
        self._save_models_btn = QPushButton("Save Models", ai_card)
        self._save_models_btn.setObjectName("smallButton")
        self._save_models_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_models_btn.clicked.connect(self._on_save_models_clicked)
        override_row.addWidget(self._router_model_input, 1)
        override_row.addWidget(self._smart_model_input, 1)
        override_row.addWidget(self._save_models_btn)
        ai_l.addLayout(override_row)
        layout.addWidget(ai_card)

        # Group 4: Gemini API Key
        api_card = QFrame(container)
        api_card.setObjectName("card")
        api_l = QVBoxLayout(api_card)
        api_l.setContentsMargins(20, 16, 20, 16)
        api_l.setSpacing(10)

        api_title = QLabel("Gemini API Key", api_card)
        api_title.setObjectName("sectionTitle")
        api_desc = QLabel("Validated before saving to prevent HTTP header errors", api_card)
        api_desc.setObjectName("mutedLabel")
        api_l.addWidget(api_title)
        api_l.addWidget(api_desc)

        api_row = QHBoxLayout()
        api_row.setSpacing(8)
        self._api_key_input = QLineEdit(api_card)
        self._api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_input.setPlaceholderText("Enter GEMINI_API_KEY (optional for local mode)")
        initial_key = str(getattr(config, "gemini_api_key", "") or "").strip()
        if initial_key:
            self._api_key_input.setText(initial_key)
        self._api_key_input.returnPressed.connect(self._on_save_api_key_clicked)
        api_row.addWidget(self._api_key_input, 1)

        self._api_key_visibility_btn = QPushButton("Show", api_card)
        self._api_key_visibility_btn.setObjectName("ghostButton")
        self._api_key_visibility_btn.setCheckable(True)
        self._api_key_visibility_btn.setMinimumWidth(56)
        self._api_key_visibility_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._api_key_visibility_btn.toggled.connect(self._on_toggle_api_key_visibility)
        api_row.addWidget(self._api_key_visibility_btn)

        self._api_key_save_btn = QPushButton("Save Key", api_card)
        self._api_key_save_btn.setObjectName("accentSmallButton")
        self._api_key_save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._api_key_save_btn.clicked.connect(self._on_save_api_key_clicked)
        api_row.addWidget(self._api_key_save_btn)
        api_l.addLayout(api_row)

        self._api_key_warning_label = QLabel("", api_card)
        self._api_key_warning_label.setObjectName("warningNote")
        self._api_key_warning_label.setWordWrap(True)
        self._api_key_warning_label.hide()
        api_l.addWidget(self._api_key_warning_label)

        self._api_key_saved_label = QLabel("API key saved", api_card)
        self._api_key_saved_label.setObjectName("savedNote")
        self._api_key_saved_label.hide()
        api_l.addWidget(self._api_key_saved_label)
        layout.addWidget(api_card)

        # Group 4: Google Account (muted neutral pill when disconnected)
        google_card = QFrame(container)
        google_card.setObjectName("card")
        g_layout = QHBoxLayout(google_card)
        g_layout.setContentsMargins(20, 16, 20, 16)
        g_layout.setSpacing(12)

        g_text = QVBoxLayout()
        g_text.setSpacing(2)
        g_title = QLabel("Google Account (Calendar & Tasks)", google_card)
        g_title.setObjectName("sectionTitle")
        self._google_status_label = QLabel("Optional — place credentials.json to enable", google_card)
        self._google_status_label.setObjectName("helperNote")
        self._google_status_label.setWordWrap(True)
        g_text.addWidget(g_title)
        g_text.addWidget(self._google_status_label)
        g_layout.addLayout(g_text, 1)

        self._google_pill = QLabel("● Not connected", google_card)
        self._google_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        g_layout.addWidget(self._google_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        self._google_connect_btn = QPushButton("Connect Google Account", google_card)
        self._google_connect_btn.setObjectName("smallButton")
        self._google_connect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._google_connect_btn.clicked.connect(self.connect_google_clicked.emit)
        g_layout.addWidget(self._google_connect_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(google_card)

        layout.addStretch(1)
        scroll.setWidget(container)
        return scroll

    # --- Internal slots ---

    def _on_nav_tab_selected(self, index: int) -> None:
        if 0 <= index < self._stack.count():
            self._stack.setCurrentIndex(index)

    def _on_pulse_tick(self) -> None:
        if self._assistant_state not in ("listening", "follow_up"):
            self._pulse_timer.stop()
            self._status_dot.set_opacity(1.0)
            return
        self._pulse_phase = (self._pulse_phase + 0.24) % (2.0 * math.pi)
        opacity = 0.40 + 0.60 * ((math.sin(self._pulse_phase) + 1.0) * 0.5)
        self._status_dot.set_opacity(opacity)

    def _on_toggle_api_key_visibility(self, visible: bool) -> None:
        if visible:
            self._api_key_input.setEchoMode(QLineEdit.EchoMode.Normal)
            self._api_key_visibility_btn.setText("Hide")
        else:
            self._api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
            self._api_key_visibility_btn.setText("Show")

    def _hide_saved_note(self) -> None:
        self._api_key_saved_label.hide()

    def _reset_copy_button_text(self) -> None:
        self._copy_recent_btn.setText("Copy Selected")

    def _on_copy_selected_dictation(self) -> None:
        item = self._recent_list.currentItem()
        if item is None:
            return
        full_text = item.data(Qt.ItemDataRole.UserRole + 1)
        if not isinstance(full_text, str) or not full_text:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(full_text)
        self._copy_recent_btn.setText("Copied")
        self._copy_feedback_timer.start()

    def _on_voice_mode_index_changed(self, index: int) -> None:
        mode = self._voice_mode_combo.itemData(index)
        if isinstance(mode, str):
            self.voice_mode_changed.emit(mode)

    def _on_intelligence_mode_index_changed(self, index: int) -> None:
        mode = self._intelligence_mode_combo.itemData(index)
        if isinstance(mode, str):
            self.intelligence_mode_changed.emit(mode)

    def _on_save_models_clicked(self) -> None:
        router_model = self._router_model_input.text().strip()
        smart_model = self._smart_model_input.text().strip()
        if not router_model or not smart_model:
            return
        self.models_override_saved.emit(router_model, smart_model)
        self.show_toast("Saved model overrides")

    def _on_save_api_key_clicked(self) -> None:
        is_valid, cleaned, err_msg = validate_gemini_api_key(self._api_key_input.text())
        if not is_valid:
            self._api_key_saved_label.hide()
            self.set_api_key_warning(err_msg)
            return
        self.set_api_key_warning("")
        self._api_key_input.setText(cleaned)
        self._api_key_saved_label.setText(
            "API key saved" if cleaned else "API key cleared (local mode)"
        )
        self._api_key_saved_label.show()
        self._saved_note_timer.start()
        self.gemini_api_key_saved.emit(cleaned)

    def _on_threshold_slider_changed(self, slider_val: int) -> None:
        threshold = slider_val / _SLIDER_SCALE
        self._threshold_value_label.setText(f"{threshold:.4f}")
        self._mic_meter.set_threshold(threshold)
        self.energy_threshold_changed.emit(threshold)
        if not self._threshold_slider.isSliderDown():
            self._commit_timer.start()

    def _on_threshold_slider_released(self) -> None:
        self._commit_timer.stop()
        self._emit_threshold_committed()

    def _emit_threshold_committed(self) -> None:
        threshold = self._threshold_slider.value() / _SLIDER_SCALE
        self.energy_threshold_committed.emit(threshold)

    def _on_recent_item_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(idx, int) and idx >= 0:
            self.recent_dictation_clicked.emit(idx)

    # --- Public state setters (signal-safe) ---

    def set_api_key_warning(self, message: str) -> None:
        text = str(message or "").strip()
        if text:
            self._api_key_saved_label.hide()
            self._api_key_warning_label.setText(text)
            self._api_key_warning_label.show()
        else:
            self._api_key_warning_label.setText("")
            self._api_key_warning_label.hide()

    def set_google_status(self, connected: bool, message: str) -> None:
        text = str(message or "").strip() or (
            "Connected" if connected else "Optional — place credentials.json to enable"
        )
        self._google_status_label.setText(text)
        self._google_connect_btn.setEnabled(True)
        if connected:
            self._google_pill.setText("● Connected")
            self._google_pill.setStyleSheet(
                "background-color: rgba(52, 211, 153, 0.14); color: #34D399; "
                "border: 1px solid rgba(52, 211, 153, 0.35); border-radius: 10px; "
                "padding: 3px 10px; font-size: 8.1pt; font-weight: 600;"
            )
            self._google_status_label.setStyleSheet("color: #34D399; font-size: 8.3pt;")
            self._google_connect_btn.setText("Reconnect Google")
        elif "connecting" in text.lower():
            self._google_pill.setText("● Connecting...")
            self._google_pill.setStyleSheet(
                "background-color: rgba(245, 158, 11, 0.14); color: #FBBF24; "
                "border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 10px; "
                "padding: 3px 10px; font-size: 8.1pt; font-weight: 600;"
            )
            self._google_status_label.setStyleSheet("color: #FBBF24; font-size: 8.3pt;")
            self._google_connect_btn.setText("Connecting...")
        else:
            # Muted neutral pill instead of loud red/amber banner
            self._google_pill.setText("● Not connected")
            self._google_pill.setStyleSheet(
                "background-color: rgba(148, 163, 184, 0.12); color: #94A3B8; "
                "border: 1px solid rgba(148, 163, 184, 0.24); border-radius: 10px; "
                "padding: 3px 10px; font-size: 8.1pt; font-weight: 600;"
            )
            self._google_status_label.setStyleSheet("color: #94A3B8; font-size: 8.3pt;")
            self._google_connect_btn.setText("Connect Google Account")

    def set_listening_state(self, active: bool) -> None:
        self._is_listening = bool(active)
        if self._is_listening:
            self._toggle_btn.setText("Stop Listening")
            self._toggle_btn.setObjectName("primaryToggleOn")
        else:
            self._toggle_btn.setText("Start Listening")
            self._toggle_btn.setObjectName("primaryToggleOff")
        style = self._toggle_btn.style()
        if style is not None:
            style.unpolish(self._toggle_btn)
            style.polish(self._toggle_btn)

    def set_assistant_state(self, state: str) -> None:
        key = (state or "off").strip().lower()
        if key not in _STATE_STYLES:
            key = "off"
        self._assistant_state = key
        label_text, fg, border, bg = _STATE_STYLES[key]
        self._status_pill.setText(label_text)
        self._status_pill.setStyleSheet(
            f"color: {fg}; font-weight: 700; font-size: 8.4pt; background: transparent; border: none;"
        )
        self._status_pill_frame.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 12px; }}"
        )
        self._status_dot.set_appearance(fg, 1.0)
        self._waveform.set_state(key)
        if key in ("listening", "follow_up"):
            if not self._pulse_timer.isActive():
                self._pulse_phase = 0.0
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._status_dot.set_opacity(1.0)

    def set_model_status(self, text: str) -> None:
        raw = str(text or "").strip()
        if raw:
            self._model_status_label.setText(raw)

    def set_last_latency(self, total_ms: float, route: str = "") -> None:
        ms = max(0.0, float(total_ms))
        self._metric_latency_value.setText(f"{ms:.0f} ms")
        if route:
            self._metric_latency_label.setText(f"Last route: {route}")
        else:
            self._metric_latency_label.setText("End-to-end utterance time")

    def set_voice_mode(self, mode: str) -> None:
        idx = self._voice_mode_combo.findData(mode)
        if idx < 0:
            idx = 0
        self._voice_mode_combo.blockSignals(True)
        self._voice_mode_combo.setCurrentIndex(idx)
        self._voice_mode_combo.blockSignals(False)

    def set_intelligence_mode(self, mode: str) -> None:
        idx = self._intelligence_mode_combo.findData(str(mode or "balanced").strip().lower())
        if idx < 0:
            idx = 0
        self._intelligence_mode_combo.blockSignals(True)
        self._intelligence_mode_combo.setCurrentIndex(idx)
        self._intelligence_mode_combo.blockSignals(False)

    def set_model_overrides(self, router_model: str, smart_model: str) -> None:
        self._router_model_input.blockSignals(True)
        self._smart_model_input.blockSignals(True)
        self._router_model_input.setText(str(router_model or "").strip())
        self._smart_model_input.setText(str(smart_model or "").strip())
        self._router_model_input.blockSignals(False)
        self._smart_model_input.blockSignals(False)

    def set_autostart_checked(self, enabled: bool) -> None:
        self._autostart_checkbox.blockSignals(True)
        self._autostart_checkbox.setChecked(bool(enabled))
        self._autostart_checkbox.blockSignals(False)

    def set_edge_glow_checked(self, enabled: bool) -> None:
        self._edge_glow_checkbox.blockSignals(True)
        self._edge_glow_checkbox.setChecked(bool(enabled))
        self._edge_glow_checkbox.blockSignals(False)

    def set_smart_polish_checked(self, enabled: bool) -> None:
        self._smart_polish_checkbox.blockSignals(True)
        self._smart_polish_checkbox.setChecked(bool(enabled))
        self._smart_polish_checkbox.blockSignals(False)

    def set_follow_up_checked(self, enabled: bool) -> None:
        self._follow_up_checkbox.blockSignals(True)
        self._follow_up_checkbox.setChecked(bool(enabled))
        self._follow_up_checkbox.blockSignals(False)

    def set_custom_aliases(self, aliases: dict[str, str]) -> None:
        self._custom_aliases = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (aliases or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self._rebuild_aliases_list()

    def set_api_calls_saved(self, count: int) -> None:
        safe_count = max(0, int(count))
        self._metric_filter_saved_value.setText(str(safe_count))
        self._filter_saved_badge.setText(f"API calls saved by local filter: {safe_count}")

    def set_energy_threshold(self, threshold: float) -> None:
        val = max(0.0005, float(threshold))
        slider_val = max(_SLIDER_MIN, min(_SLIDER_MAX, int(round(val * _SLIDER_SCALE))))
        self._threshold_slider.blockSignals(True)
        self._threshold_slider.setValue(slider_val)
        self._threshold_slider.blockSignals(False)
        self._threshold_value_label.setText(f"{val:.4f}")
        self._mic_meter.set_threshold(val)

    def update_mic_level(self, rms: float, peak: float = 0.0) -> None:
        safe_rms = max(0.0, float(rms))
        self._mic_meter.set_level(safe_rms, peak)
        self._waveform.set_level(safe_rms)
        self._live_rms_badge.setText(f"RMS {safe_rms:.4f}")

    def append_activity(self, entry: dict[str, Any]) -> None:
        self._activity_feed.add_entry(entry)

    def clear_activity(self) -> None:
        self._activity_feed.clear()

    def update_usage(self, counts: dict[str, int], total: int) -> None:
        safe_total = max(0, int(total))
        self._metric_api_calls_value.setText(str(safe_total))
        if counts:
            lines = [f"{model}: {count}" for model, count in sorted(counts.items())]
            lines.append(f"Total today: {safe_total}")
            self._usage_label.setText("\n".join(lines))
        else:
            self._usage_label.setText(f"No API calls today\nTotal today: {safe_total}")

    def update_recent_dictations(self, items: list[str]) -> None:
        self._recent_list.clear()
        if not items:
            placeholder = QListWidgetItem("No recent dictations yet")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self._recent_list.addItem(placeholder)
            return

        for idx, text in enumerate(items):
            display = " ".join(text.split())
            if len(display) > 72:
                display = f"{display[:69]}..."
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            item.setData(Qt.ItemDataRole.UserRole + 1, text)
            item.setToolTip(f"Click to re-paste:\n{text}")
            self._recent_list.addItem(item)

    def force_close(self) -> None:
        self._allow_close = True
        self._commit_timer.stop()
        self._pulse_timer.stop()
        self._copy_feedback_timer.stop()
        self._saved_note_timer.stop()
        self._toast_timer.stop()
        self._waveform.stop()
        for toggle in self._all_toggles:
            toggle.stop_animation()
        self.close()

    def closeEvent(self, event: Any) -> None:
        if self._allow_close:
            super().closeEvent(event)
            return
        event.ignore()
        self.hide()
