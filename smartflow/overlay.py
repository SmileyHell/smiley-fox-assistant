"""Click-through transparent PyQt6 screen highlight overlay and DPI helpers."""

from __future__ import annotations

import ctypes
import logging
import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from smartflow.paths import get_resource_path

logger = logging.getLogger(__name__)

try:
    from PyQt6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRect, QRectF, Qt, QTimer
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QConicalGradient,
        QCursor,
        QFont,
        QFontMetrics,
        QGuiApplication,
        QPainter,
        QPainterPath,
        QPaintEvent,
        QPen,
        QPixmap,
        QScreen,
    )
    from PyQt6.QtWidgets import QApplication, QWidget

    _PYQT6_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYQT6_AVAILABLE = False
    QWidget = object  # type: ignore[misc, assignment]
    QScreen = Any  # type: ignore[misc, assignment]
    QPaintEvent = Any  # type: ignore[misc, assignment]

if TYPE_CHECKING:
    from smartflow.config import OverlayConfig


@dataclass
class LogicalBox:
    """Bounding box in logical screen pixels relative to the target screen."""

    x: int
    y: int
    width: int
    height: int
    label: str


@dataclass
class _DefaultOverlayConfig:
    duration_seconds: float = 6.0
    fade_duration_ms: int = 800
    border_color: str = "#E86A2C"
    glow_color: str = "#FF9A3C"
    border_width: int = 3
    edge_glow_enabled: bool = True


def normalized_to_logical_box(
    ymin: int,
    xmin: int,
    ymax: int,
    xmax: int,
    logical_width: int,
    logical_height: int,
    label: str = "",
) -> LogicalBox:
    """Map normalized ``0..1000`` coordinates to clamped logical pixel bounds."""
    if logical_width <= 0 or logical_height <= 0:
        raise ValueError("logical_width and logical_height must be positive.")

    c_ymin = max(0, min(1000, int(ymin)))
    c_xmin = max(0, min(1000, int(xmin)))
    c_ymax = max(0, min(1000, int(ymax)))
    c_xmax = max(0, min(1000, int(xmax)))

    x = max(0, min(logical_width, round((c_xmin / 1000.0) * logical_width)))
    y = max(0, min(logical_height, round((c_ymin / 1000.0) * logical_height)))
    x2 = max(0, min(logical_width, round((c_xmax / 1000.0) * logical_width)))
    y2 = max(0, min(logical_height, round((c_ymax / 1000.0) * logical_height)))

    return LogicalBox(
        x=x,
        y=y,
        width=max(0, x2 - x),
        height=max(0, y2 - y),
        label=label,
    )


def physical_to_logical_rect(
    left: int,
    top: int,
    width: int,
    height: int,
    dpr: float,
) -> tuple[int, int, int, int]:
    """Convert physical pixel monitor geometry to logical coordinates using ``dpr``."""
    if dpr <= 0:
        raise ValueError("dpr must be positive.")
    return (
        round(left / dpr),
        round(top / dpr),
        round(width / dpr),
        round(height / dpr),
    )


def monitor_rect_to_logical_geometry(
    monitor_rect: dict[str, int] | None,
    screen: QScreen | None,
) -> tuple[int, int, int, int]:
    """Map a captured mss physical ``monitor_rect`` to DPI-adjusted logical ``(x, y, w, h)``.

    When ``screen`` is available and its physical size matches ``monitor_rect`` within
    4px, align to ``screen.geometry()``'s origin with exact DPI-adjusted
    ``(round(width / dpr), round(height / dpr))``. When ``monitor_rect`` differs or
    ``screen`` is ``None``, convert ``(left, top, width, height)`` directly via
    :func:`physical_to_logical_rect`.
    """
    dpr = 1.0
    if screen is not None and hasattr(screen, "devicePixelRatio"):
        try:
            raw_dpr = float(screen.devicePixelRatio())
            if raw_dpr > 0:
                dpr = raw_dpr
        except (TypeError, ValueError):
            dpr = 1.0

    if monitor_rect is None:
        if screen is None:
            return (0, 0, 0, 0)
        geom = screen.geometry()
        return (
            int(geom.x()),
            int(geom.y()),
            max(0, int(geom.width())),
            max(0, int(geom.height())),
        )

    m_left = int(monitor_rect["left"])
    m_top = int(monitor_rect["top"])
    m_width = int(monitor_rect["width"])
    m_height = int(monitor_rect["height"])

    if screen is not None:
        geom = screen.geometry()
        s_width_phys = round(geom.width() * dpr)
        s_height_phys = round(geom.height() * dpr)
        if abs(s_width_phys - m_width) <= 4 and abs(s_height_phys - m_height) <= 4:
            return (
                int(geom.x()),
                int(geom.y()),
                max(1, round(m_width / dpr)),
                max(1, round(m_height / dpr)),
            )

    return physical_to_logical_rect(m_left, m_top, m_width, m_height, dpr)


def compute_dpi_scaled_highlight_rect(
    ymin: int,
    xmin: int,
    ymax: int,
    xmax: int,
    monitor_rect: dict[str, int] | None,
    screen_snapshots: list[tuple[int, int, int, int, float]] | None = None,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Thread-safe computation of final DPI-scaled logical ``(x, y, w, h)`` and monitor geometry.

    ``screen_snapshots`` contains plain ``(geom_x, geom_y, geom_w, geom_h, dpr)`` tuples
    captured safely on the Qt main thread before launching a background vision worker.
    Returns ``((abs_x, abs_y, w, h), (mon_x, mon_y, mon_w, mon_h))``.
    """
    matched_snap: tuple[int, int, int, int, float] | None = None
    if monitor_rect is not None and screen_snapshots:
        m_left = int(monitor_rect["left"])
        m_top = int(monitor_rect["top"])
        m_width = int(monitor_rect["width"])
        m_height = int(monitor_rect["height"])
        m_right = m_left + m_width
        m_bottom = m_top + m_height
        m_cx = m_left + m_width / 2.0
        m_cy = m_top + m_height / 2.0

        best_score: tuple[int, int, float] | None = None
        for snap in screen_snapshots:
            gx, gy, gw, gh, raw_dpr = snap
            dpr = float(raw_dpr) if raw_dpr > 0 else 1.0
            s_left = round(gx * dpr)
            s_top = round(gy * dpr)
            s_width = round(gw * dpr)
            s_height = round(gh * dpr)
            if (
                abs(s_left - m_left) <= 4
                and abs(s_top - m_top) <= 4
                and abs(s_width - m_width) <= 4
                and abs(s_height - m_height) <= 4
            ):
                matched_snap = snap
                break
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
                matched_snap = snap
    elif screen_snapshots:
        matched_snap = screen_snapshots[0]

    class _SnapScreen:
        def __init__(self, snap: tuple[int, int, int, int, float]) -> None:
            self._x, self._y, self._w, self._h, self._dpr = snap

        def geometry(self) -> Any:
            class _Geom:
                def __init__(self, x: int, y: int, w: int, h: int) -> None:
                    self._x, self._y, self._w, self._h = x, y, w, h

                def x(self) -> int:
                    return self._x

                def y(self) -> int:
                    return self._y

                def width(self) -> int:
                    return self._w

                def height(self) -> int:
                    return self._h

            return _Geom(self._x, self._y, self._w, self._h)

        def devicePixelRatio(self) -> float:
            return self._dpr

    snap_screen = _SnapScreen(matched_snap) if matched_snap is not None else None
    mon_x, mon_y, mon_w, mon_h = monitor_rect_to_logical_geometry(
        monitor_rect,
        snap_screen,  # type: ignore[arg-type]
    )
    mon_w = max(1, mon_w)
    mon_h = max(1, mon_h)
    box = normalized_to_logical_box(
        ymin=ymin,
        xmin=xmin,
        ymax=ymax,
        xmax=xmax,
        logical_width=mon_w,
        logical_height=mon_h,
    )
    return (
        (mon_x + box.x, mon_y + box.y, max(1, box.width), max(1, box.height)),
        (mon_x, mon_y, mon_w, mon_h),
    )


def _apply_win32_clickthrough(widget: QWidget) -> None:
    """Apply Win32 extended styles so a widget never steals focus or mouse input."""
    if sys.platform != "win32":
        return
    hwnd = int(widget.winId())
    if not hwnd:
        return

    gwl_exstyle = -20
    ws_ex_transparent = 0x00000020
    ws_ex_toolwindow = 0x00000080
    ws_ex_layered = 0x00080000
    ws_ex_noactivate = 0x08000000
    swp_nosize = 0x0001
    swp_nomove = 0x0002
    swp_nozorder = 0x0004
    swp_noactivate = 0x0010
    swp_framechanged = 0x0020

    user32 = ctypes.windll.user32
    current_style = user32.GetWindowLongW(hwnd, gwl_exstyle)
    user32.SetWindowLongW(
        hwnd,
        gwl_exstyle,
        current_style | ws_ex_layered | ws_ex_transparent | ws_ex_noactivate | ws_ex_toolwindow,
    )
    user32.SetWindowPos(
        hwnd,
        0,
        0,
        0,
        0,
        0,
        swp_nomove | swp_nosize | swp_nozorder | swp_noactivate | swp_framechanged,
    )


class HighlightOverlay(QWidget):
    """Frameless, always-on-top, click-through PyQt6 highlight overlay."""

    def __init__(
        self,
        config: OverlayConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate HighlightOverlay.")

        super().__init__(parent)
        self._config = config if config is not None else _DefaultOverlayConfig()
        self._box: LogicalBox | None = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._fade_timer = QTimer(self)
        self._fade_timer.setSingleShot(True)
        self._fade_timer.timeout.connect(self._start_fade_out)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(max(1, int(self._config.fade_duration_ms)))
        self._fade_anim.setStartValue(1.0)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim.finished.connect(self._on_fade_finished)

    def _apply_win32_clickthrough(self) -> None:
        """Apply Win32 extended styles so the overlay never steals focus or mouse input."""
        _apply_win32_clickthrough(self)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._apply_win32_clickthrough()

    def show_highlight(
        self,
        ymin: int,
        xmin: int,
        ymax: int,
        xmax: int,
        label: str,
        screen: QScreen | None = None,
        monitor_rect: dict[str, int] | None = None,
    ) -> None:
        """Display the glowing bounding box and label pill aligned to the captured monitor."""
        self._fade_timer.stop()
        self._fade_anim.stop()

        target_screen = screen or QApplication.primaryScreen()
        if target_screen is None and monitor_rect is None:
            logger.warning("No target QScreen or monitor_rect available; cannot show highlight overlay.")
            return

        logical_x, logical_y, logical_w, logical_h = monitor_rect_to_logical_geometry(
            monitor_rect,
            target_screen,
        )
        logical_w = max(1, logical_w)
        logical_h = max(1, logical_h)

        self.setGeometry(QRect(logical_x, logical_y, logical_w, logical_h))
        self._box = normalized_to_logical_box(
            ymin=ymin,
            xmin=xmin,
            ymax=ymax,
            xmax=xmax,
            logical_width=logical_w,
            logical_height=logical_h,
            label=label.strip(),
        )
        logger.info(
            "Showing highlight overlay box=(x=%d, y=%d, w=%d, h=%d) label=%r on rect=(%d,%d %dx%d)",
            self._box.x,
            self._box.y,
            self._box.width,
            self._box.height,
            self._box.label,
            logical_x,
            logical_y,
            logical_w,
            logical_h,
        )

        self.setWindowOpacity(1.0)
        self.show()
        self._apply_win32_clickthrough()
        self.update()

        hold_ms = max(0, int(round(float(self._config.duration_seconds) * 1000)))
        self._fade_timer.start(hold_ms)

    def show_highlight_rect(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        label: str,
        monitor_geometry: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Display a pre-computed DPI-scaled logical rect ``(x, y, w, h)`` reusing this widget."""
        self._fade_timer.stop()
        self._fade_anim.stop()

        if monitor_geometry is not None and len(monitor_geometry) == 4:
            mon_x, mon_y, mon_w, mon_h = (int(v) for v in monitor_geometry)
            mon_w = max(1, mon_w)
            mon_h = max(1, mon_h)
        else:
            from PyQt6.QtCore import QPoint

            target_screen = QGuiApplication.screenAt(QPoint(int(x), int(y))) or QApplication.primaryScreen()
            if target_screen is None:
                logger.warning("No target QScreen available; cannot show highlight rect.")
                return
            geom = target_screen.geometry()
            mon_x, mon_y, mon_w, mon_h = (
                int(geom.x()),
                int(geom.y()),
                max(1, int(geom.width())),
                max(1, int(geom.height())),
            )

        rel_x = max(0, min(mon_w, int(x) - mon_x))
        rel_y = max(0, min(mon_h, int(y) - mon_y))
        box_w = max(1, min(mon_w - rel_x, int(width)))
        box_h = max(1, min(mon_h - rel_y, int(height)))

        self.setGeometry(QRect(mon_x, mon_y, mon_w, mon_h))
        self._box = LogicalBox(
            x=rel_x,
            y=rel_y,
            width=box_w,
            height=box_h,
            label=label.strip(),
        )
        logger.info(
            "Showing pre-scaled highlight rect=(x=%d, y=%d, w=%d, h=%d) label=%r on monitor=(%d,%d %dx%d)",
            x,
            y,
            box_w,
            box_h,
            self._box.label,
            mon_x,
            mon_y,
            mon_w,
            mon_h,
        )

        self.setWindowOpacity(1.0)
        self.show()
        self._apply_win32_clickthrough()
        self.update()

        hold_ms = max(0, int(round(float(self._config.duration_seconds) * 1000)))
        self._fade_timer.start(hold_ms)

    def _start_fade_out(self) -> None:
        self._fade_anim.stop()
        self._fade_anim.setDuration(max(1, int(self._config.fade_duration_ms)))
        self._fade_anim.setStartValue(float(self.windowOpacity()))
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        self._box = None
        self.hide()
        self.setWindowOpacity(1.0)

    def clear(self) -> None:
        """Stop active timers/animations and hide the overlay immediately."""
        self._fade_timer.stop()
        self._fade_anim.stop()
        self._box = None
        self.setWindowOpacity(1.0)
        self.hide()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._box is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        box = self._box
        rect = QRectF(
            float(box.x) + 0.5,
            float(box.y) + 0.5,
            float(max(4, box.width)),
            float(max(4, box.height)),
        )
        border_width = max(1, int(self._config.border_width))
        corner_radius = min(6.0, rect.width() * 0.25, rect.height() * 0.25)

        # Subtle warm amber outer glow
        glow_base = QColor(self._config.glow_color)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for extra_width, alpha in ((10.0, 26), (6.0, 52), (2.5, 96)):
            glow_color = QColor(glow_base)
            glow_color.setAlpha(alpha)
            glow_pen = QPen(glow_color, float(border_width) + extra_width)
            glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(glow_pen)
            painter.drawRoundedRect(rect, corner_radius, corner_radius)

        # Crisp inner border with subtle warm interior wash
        border_color = QColor(self._config.border_color)
        fill_color = QColor(glow_base)
        fill_color.setAlpha(18)
        painter.setBrush(fill_color)
        primary_pen = QPen(border_color, max(1.5, float(border_width) - 0.5))
        primary_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(primary_pen)
        painter.drawRoundedRect(rect, corner_radius, corner_radius)

        # Sharp corner L-brackets anchored slightly outside the inner border
        bracket_pad = max(2.0, float(border_width) * 0.8)
        b_rect = rect.adjusted(-bracket_pad, -bracket_pad, bracket_pad, bracket_pad)
        arm = max(6.0, min(18.0, b_rect.width() * 0.32, b_rect.height() * 0.32))
        bracket_color = QColor(glow_base).lighter(118)
        bracket_color.setAlpha(245)
        bracket_pen = QPen(bracket_color, max(2.2, float(border_width)))
        bracket_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        bracket_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(bracket_pen)

        left, top, right, bottom = b_rect.left(), b_rect.top(), b_rect.right(), b_rect.bottom()
        # Top-left
        painter.drawLine(QPointF(left, top + arm), QPointF(left, top))
        painter.drawLine(QPointF(left, top), QPointF(left + arm, top))
        # Top-right
        painter.drawLine(QPointF(right - arm, top), QPointF(right, top))
        painter.drawLine(QPointF(right, top), QPointF(right, top + arm))
        # Bottom-left
        painter.drawLine(QPointF(left, bottom - arm), QPointF(left, bottom))
        painter.drawLine(QPointF(left, bottom), QPointF(left + arm, bottom))
        # Bottom-right
        painter.drawLine(QPointF(right - arm, bottom), QPointF(right, bottom))
        painter.drawLine(QPointF(right, bottom), QPointF(right, bottom - arm))

        if box.label:
            self._draw_label_pill(painter, rect.toAlignedRect(), box.label, border_color)

    def _draw_label_pill(
        self,
        painter: QPainter,
        box_rect: QRect,
        label: str,
        border_color: QColor,
    ) -> None:
        font = QFont()
        font.setFamilies(["Segoe UI Variable Display", "Segoe UI"])
        font.setPointSizeF(9.5)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)

        pad_x = 11
        pad_y = 5
        margin = 6
        avail_w = max(1, self.width() - margin * 2)
        max_pill_width = min(avail_w, max(60, avail_w))
        max_text_width = max(1, max_pill_width - pad_x * 2)
        elided_label = metrics.elidedText(label, Qt.TextElideMode.ElideRight, max_text_width)

        text_w = max(metrics.horizontalAdvance(elided_label), metrics.boundingRect(elided_label).width())
        pill_w = min(max_pill_width, text_w + pad_x * 2 + 2)
        pill_h = min(max(1, self.height() - margin * 2), metrics.height() + pad_y * 2)

        max_x = max(margin, self.width() - pill_w - margin)
        pill_x = max(margin, min(max_x, box_rect.x()))

        pill_y = box_rect.y() - pill_h - margin - 2
        if pill_y < margin:
            below_y = box_rect.bottom() + margin + 2
            if below_y + pill_h <= self.height() - margin:
                pill_y = below_y
            else:
                max_y = max(margin, self.height() - pill_h - margin)
                pill_y = max(margin, min(max_y, box_rect.y() + margin))

        pill_rect = QRectF(float(pill_x) + 0.5, float(pill_y) + 0.5, float(pill_w), float(pill_h))
        glow_outline = QColor(self._config.glow_color)
        glow_outline.setAlpha(60)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(glow_outline, 3.0))
        painter.drawRoundedRect(pill_rect, 7.0, 7.0)

        bg_color = QColor(18, 22, 28, 236)
        painter.setBrush(bg_color)
        painter.setPen(QPen(border_color, 1.4))
        painter.drawRoundedRect(pill_rect, 7.0, 7.0)

        painter.setPen(QColor(248, 250, 255))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, elided_label)


_HUD_ROUTE_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    # badge: (fg, bg, border)
    "LOCAL": ("#34D399", "rgba(52, 211, 153, 0.16)", "rgba(52, 211, 153, 0.42)"),
    "AI": ("#38BDF8", "rgba(56, 189, 248, 0.16)", "rgba(56, 189, 248, 0.42)"),
    "VISION": ("#FFB86C", "rgba(255, 184, 108, 0.16)", "rgba(255, 184, 108, 0.45)"),
    "GOOGLE": ("#A78BFA", "rgba(167, 139, 250, 0.16)", "rgba(167, 139, 250, 0.42)"),
}


def _parse_css_rgba(spec: str) -> QColor:
    if spec.startswith("rgba(") and spec.endswith(")"):
        parts = [p.strip() for p in spec[5:-1].split(",")]
        if len(parts) == 4:
            r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
            a_raw = float(parts[3])
            a = int(round(a_raw * 255)) if a_raw <= 1.0 else int(round(a_raw))
            return QColor(r, g, b, max(0, min(255, a)))
    return QColor(spec)


class SubtitleHUD(QWidget):
    """Ambient frosted dark floating HUD pill with 12-bar waveform, route badge, and 2-line text."""

    _PAD_X = 20
    _PAD_Y = 14
    _WAVE_BARS = 12
    _WAVE_AREA_W = 58
    _BOTTOM_MARGIN = 76
    _CORNER_RADIUS = 18
    _FADE_IN_MS = 180
    _FADE_OUT_MS = 350

    def __init__(
        self,
        config: OverlayConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate SubtitleHUD.")

        super().__init__(parent)
        self._config = config if config is not None else _DefaultOverlayConfig()
        self._text: str = ""
        self._route_badge: str = ""
        self._follow_up_active: bool = False
        self._audio_level: float = 0.0
        self._display_level: float = 0.0
        self._wave_phase: float = 0.0
        self._bar_heights: list[float] = [0.18] * self._WAVE_BARS

        self._font = QFont()
        self._font.setFamilies(["Segoe UI Variable Display", "Segoe UI"])
        self._font.setPointSizeF(11.5)
        self._font.setWeight(QFont.Weight.DemiBold)

        self._badge_font = QFont()
        self._badge_font.setFamilies(["Segoe UI Variable Display", "Segoe UI"])
        self._badge_font.setPointSizeF(7.5)
        self._badge_font.setWeight(QFont.Weight.Bold)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._wave_timer = QTimer(self)
        self._wave_timer.setInterval(33)
        self._wave_timer.timeout.connect(self._on_wave_tick)

        self._fade_timer = QTimer(self)
        self._fade_timer.setSingleShot(True)
        self._fade_timer.timeout.connect(self._start_fade_out)

        self._fade_in_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_in_anim.setDuration(self._FADE_IN_MS)
        self._fade_in_anim.setStartValue(0.0)
        self._fade_in_anim.setEndValue(1.0)
        self._fade_in_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._fade_out_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_out_anim.setDuration(self._FADE_OUT_MS)
        self._fade_out_anim.setStartValue(1.0)
        self._fade_out_anim.setEndValue(0.0)
        self._fade_out_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_out_anim.finished.connect(self._on_fade_finished)

    @property
    def fade_in_duration_ms(self) -> int:
        """Return the fade-in animation duration in milliseconds."""
        return self._FADE_IN_MS

    @property
    def fade_out_duration_ms(self) -> int:
        """Return the fade-out animation duration in milliseconds."""
        return self._FADE_OUT_MS

    @property
    def route_badge(self) -> str:
        """Return the currently displayed route badge ('LOCAL', 'AI', 'VISION', 'GOOGLE', or '')."""
        return self._route_badge

    @property
    def follow_up_active(self) -> bool:
        """Return True when the pulsing amber follow-up ring is active on the HUD."""
        return self._follow_up_active

    @property
    def waveform_bar_count(self) -> int:
        """Return the number of waveform bars rendered inside the HUD pill."""
        return self._WAVE_BARS

    def set_route_badge(self, badge: str) -> None:
        """Set the compact route badge shown inside the HUD pill."""
        cleaned = str(badge or "").strip().upper()
        self._route_badge = cleaned if cleaned in _HUD_ROUTE_BADGE_STYLES else ""
        if self.isVisible():
            self.update()

    def set_audio_level(self, level: float) -> None:
        """Feed live mic or TTS audio level (0..1) into the 12-bar animated waveform."""
        try:
            val = float(level)
        except (TypeError, ValueError):
            val = 0.0
        if not math.isfinite(val):
            val = 0.0
        self._audio_level = max(0.0, min(1.0, val))

    def set_follow_up_active(self, active: bool) -> None:
        """Toggle the subtle pulsing amber ring indicating the 5s follow-up window."""
        self._follow_up_active = bool(active)
        if self._follow_up_active and self.isVisible() and not self._wave_timer.isActive():
            self._wave_timer.start()
        if self.isVisible():
            self.update()

    def _on_wave_tick(self) -> None:
        self._wave_phase = (self._wave_phase + 0.24) % (2.0 * math.pi)
        target = self._audio_level
        if self._follow_up_active and target < 0.28:
            target = 0.24 + 0.14 * (0.5 + 0.5 * math.sin(self._wave_phase * 1.4))
        elif target < 0.06 and self.isVisible():
            target = 0.08
        factor = 0.38 if target > self._display_level else 0.18
        self._display_level += (target - self._display_level) * factor
        for i in range(self._WAVE_BARS):
            envelope = 0.55 + 0.45 * math.sin((i / max(1, self._WAVE_BARS - 1)) * math.pi)
            ripple = 0.55 + 0.45 * math.sin(self._wave_phase * 1.6 + i * 0.65)
            h = max(0.14, min(1.0, (0.14 + self._display_level * 0.92 * envelope * ripple)))
            self._bar_heights[i] = h
        if self.isVisible():
            self.update()

    def _apply_win32_clickthrough(self) -> None:
        """Apply Win32 extended styles so the HUD never steals focus or mouse input."""
        _apply_win32_clickthrough(self)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._apply_win32_clickthrough()

    def _badge_reserved_width(self) -> int:
        if not self._route_badge:
            return 0
        fm = QFontMetrics(self._badge_font)
        return fm.horizontalAdvance(self._route_badge) + 22

    def _compute_geometry(self, text: str, geom: QRect) -> QRect:
        max_pill_width = max(340, min(geom.width() - 80, int(round(geom.width() * 0.65))))
        left_extra = self._WAVE_AREA_W + 12 + self._badge_reserved_width()
        max_text_width = max(120, max_pill_width - self._PAD_X * 2 - left_extra)

        metrics = QFontMetrics(self._font)
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap)
        raw_rect = metrics.boundingRect(QRect(0, 0, max_text_width, 10000), flags, text)
        two_line_h = metrics.lineSpacing() * 4 + 6
        text_h = min(max(metrics.lineSpacing() + 4, raw_rect.height()), max(two_line_h, 44))

        pill_w = min(max_pill_width, max(280, raw_rect.width() + self._PAD_X * 2 + left_extra + 8))
        pill_h = max(54, min(geom.height() - self._BOTTOM_MARGIN - 40, text_h + self._PAD_Y * 2))

        pill_x = geom.x() + (geom.width() - pill_w) // 2
        pill_y = geom.y() + geom.height() - pill_h - self._BOTTOM_MARGIN
        return QRect(pill_x, pill_y, pill_w, pill_h)

    def show_subtitle(
        self,
        text: str,
        screen: QScreen | None = None,
        duration_seconds: float | None = 6.0,
        route_badge: str | None = None,
    ) -> None:
        """Display ``text`` in the ambient bottom-center HUD pill on ``screen``."""
        cleaned = text.strip() if text else ""
        if not cleaned:
            self.clear()
            return

        if route_badge is not None:
            self.set_route_badge(route_badge)

        self._fade_timer.stop()
        self._fade_in_anim.stop()
        self._fade_out_anim.stop()

        target_screen = screen or QApplication.primaryScreen()
        if target_screen is None:
            logger.warning("No target QScreen available; cannot show subtitle HUD.")
            return

        self._text = cleaned
        geom = target_screen.geometry()
        self.setGeometry(self._compute_geometry(cleaned, geom))
        self.setWindowOpacity(0.0)
        if not self._wave_timer.isActive():
            self._wave_timer.start()
        self.show()
        self._apply_win32_clickthrough()
        self.update()
        self._start_fade_in()

        if duration_seconds is not None:
            hold_ms = max(0, int(round(float(duration_seconds) * 1000)))
            self._fade_timer.start(hold_ms)

    def fade_out(self, delay_ms: int = 0) -> None:
        """Fade out and hide the subtitle HUD, optionally after ``delay_ms``."""
        if not self._text and not self.isVisible():
            self._fade_timer.stop()
            self._fade_in_anim.stop()
            self._fade_out_anim.stop()
            self._wave_timer.stop()
            return

        if delay_ms > 0:
            self._fade_out_anim.stop()
            self._fade_timer.stop()
            self._fade_timer.start(int(delay_ms))
        else:
            self._fade_timer.stop()
            self._start_fade_out()

    def _start_fade_in(self) -> None:
        self._fade_out_anim.stop()
        self._fade_in_anim.stop()
        self._fade_in_anim.setDuration(self._FADE_IN_MS)
        self._fade_in_anim.setStartValue(0.0)
        self._fade_in_anim.setEndValue(1.0)
        self._fade_in_anim.start()

    def _start_fade_out(self) -> None:
        if not self._text:
            self.clear()
            return
        self._fade_in_anim.stop()
        self._fade_out_anim.stop()
        self._fade_out_anim.setDuration(self._FADE_OUT_MS)
        self._fade_out_anim.setStartValue(float(self.windowOpacity()))
        self._fade_out_anim.setEndValue(0.0)
        self._fade_out_anim.start()

    def _on_fade_finished(self) -> None:
        self._text = ""
        self._follow_up_active = False
        self._wave_timer.stop()
        self.hide()
        self.setWindowOpacity(1.0)

    def clear(self) -> None:
        """Stop active timers/animations, clear text, and hide the HUD immediately."""
        self._fade_timer.stop()
        self._fade_in_anim.stop()
        self._fade_out_anim.stop()
        self._wave_timer.stop()
        self._text = ""
        self._follow_up_active = False
        self.setWindowOpacity(1.0)
        self.hide()

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self._text:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        pill_rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        if self._follow_up_active:
            pulse = 0.5 + 0.5 * math.sin(self._wave_phase * 1.4)
            ring_color = QColor("#F07427")
            ring_color.setAlpha(int(120 + pulse * 120))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring_color, 3.0))
            painter.drawRoundedRect(pill_rect, self._CORNER_RADIUS, self._CORNER_RADIUS)

        painter.setBrush(QColor(15, 18, 24, 232))
        border_col = (
            QColor(255, 184, 108, 185) if self._follow_up_active else QColor(255, 255, 255, 24)
        )
        painter.setPen(QPen(border_col, 1.1))
        painter.drawRoundedRect(pill_rect, self._CORNER_RADIUS, self._CORNER_RADIUS)

        # 1. Live 12-bar animated waveform on the left
        wave_x = float(self._PAD_X)
        wave_cy = self.height() / 2.0
        max_bar_h = min(28.0, float(self.height()) - 18.0)
        bar_w = 2.6
        gap = 2.3
        for idx in range(self._WAVE_BARS):
            frac = self._bar_heights[idx]
            bh = max(3.5, max_bar_h * frac)
            bx = wave_x + idx * (bar_w + gap)
            by = wave_cy - bh / 2.0
            bar_color = QColor("#F07427" if idx % 3 == 0 else "#FF9A3C")
            if self._follow_up_active:
                bar_color = QColor("#FFB86C" if idx % 2 == 0 else "#F07427")
            bar_color.setAlpha(int(175 + 80 * frac))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bar_color)
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), 1.3, 1.3)

        cursor_x = int(wave_x + self._WAVE_BARS * (bar_w + gap) + 10)

        # 2. Optional compact route badge (LOCAL, AI, VISION, GOOGLE)
        if self._route_badge and self._route_badge in _HUD_ROUTE_BADGE_STYLES:
            fg_hex, bg_rgba, brd_rgba = _HUD_ROUTE_BADGE_STYLES[self._route_badge]
            painter.setFont(self._badge_font)
            fm_b = QFontMetrics(self._badge_font)
            bw = fm_b.horizontalAdvance(self._route_badge) + 14
            bh = 20
            by = (self.height() - bh) // 2
            badge_rect = QRectF(float(cursor_x), float(by), float(bw), float(bh))
            painter.setBrush(_parse_css_rgba(bg_rgba))
            painter.setPen(QPen(_parse_css_rgba(brd_rgba), 1.0))
            painter.drawRoundedRect(badge_rect, 6.0, 6.0)
            painter.setPen(QColor(fg_hex))
            painter.drawText(badge_rect, int(Qt.AlignmentFlag.AlignCenter), self._route_badge)
            cursor_x += bw + 10

        # 3. Crisp multi-line response text (up to 4 lines)
        painter.setFont(self._font)
        painter.setPen(QColor("#E5E7EB"))
        text_rect = QRect(
            cursor_x,
            self._PAD_Y,
            max(10, self.width() - cursor_x - self._PAD_X),
            max(10, self.height() - self._PAD_Y * 2),
        )
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap),
            self._text,
        )


OverlayWindow = HighlightOverlay


_EDGE_GLOW_STATE_ALIASES: dict[str, str] = {
    "off": "off",
    "idle": "off",
    "hidden": "off",
    "listening": "listening",
    "follow_up": "listening",
    "follow-up": "listening",
    "processing": "processing",
    "thinking": "processing",
    "searching": "processing",
    "screen_question": "processing",
    "highlight_screen": "processing",
    "dictating": "processing",
    "dictation": "processing",
    "clipboard_action": "processing",
    "polish": "processing",
    "general_question": "processing",
    "google_workspace": "processing",
    "calendar": "processing",
    "tasks": "processing",
    "speaking": "processing",
}

_BADGE_ICON_BY_STATE: dict[str, str] = {
    "off": "fox",
    "idle": "fox",
    "hidden": "fox",
    "listening": "fox",
    "follow_up": "fox",
    "follow-up": "fox",
    "speaking": "fox",
    "searching": "magnifying_glass",
    "screen_question": "magnifying_glass",
    "highlight_screen": "magnifying_glass",
    "dictating": "keyboard",
    "dictation": "keyboard",
    "clipboard_action": "sparkle",
    "polish": "sparkle",
    "general_question": "globe",
    "thinking": "globe",
    "processing": "globe",
    "google_workspace": "calendar",
    "calendar": "calendar",
    "tasks": "calendar",
}

_BADGE_RING_COLORS: dict[str, str] = {
    "fox": "#FF9A3C",
    "magnifying_glass": "#FFB86C",
    "keyboard": "#22D3EE",
    "sparkle": "#FBBF24",
    "globe": "#38BDF8",
    "calendar": "#A78BFA",
}

_EDGE_GLOW_PALETTES: dict[str, tuple[tuple[float, str], ...]] = {
    "listening": (
        (0.00, "#FF9A3C"),
        (0.33, "#FFB86C"),
        (0.66, "#E86A2C"),
        (1.00, "#FF9A3C"),
    ),
    "processing": (
        (0.00, "#C84B31"),
        (0.33, "#E86A2C"),
        (0.66, "#FF9A3C"),
        (1.00, "#C84B31"),
    ),
}


def _normalize_edge_glow_state(state: str) -> str:
    key = (state or "").strip().lower()
    if key not in _EDGE_GLOW_STATE_ALIASES:
        raise ValueError(
            f"Invalid ScreenGlowOverlay state {state!r}; expected one of "
            f"{', '.join(sorted(_EDGE_GLOW_STATE_ALIASES))}."
        )
    return _EDGE_GLOW_STATE_ALIASES[key]


def get_badge_icon_for_state(state: str) -> str:
    """Return the top-center status badge icon identifier for an assistant state."""
    key = (state or "").strip().lower()
    return _BADGE_ICON_BY_STATE.get(key, "fox")


class ScreenGlowOverlay(QWidget):
    """Gemini-style animated glowing perimeter contour with integrated top-center status badge."""

    _ANIM_INTERVAL_MS = 30
    _CORNER_RADIUS = 14.0
    _BADGE_DIAMETER = 44.0
    _BADGE_TOP_MARGIN = 10.0
    _GLOW_LAYERS: tuple[tuple[float, float, int], ...] = (
        (1.0, 2.2, 220),
        (2.4, 2.4, 155),
        (4.0, 2.6, 105),
        (5.6, 2.8, 66),
        (7.2, 3.0, 38),
        (8.8, 3.0, 18),
    )

    def __init__(
        self,
        config: OverlayConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate ScreenGlowOverlay.")

        super().__init__(parent)
        self._config = config if config is not None else _DefaultOverlayConfig()
        self._state: str = "off"
        self._badge_state: str = "off"
        self._badge_icon: str = "fox"
        self._prev_badge_icon: str | None = None
        self._icon_transition: float = 1.0
        self._enabled: bool = bool(getattr(self._config, "edge_glow_enabled", True))
        self._phase: float = 0.0
        self._angle_deg: float = 0.0
        self._target_screen: QScreen | None = None
        self._fox_pixmap: QPixmap | None = self._load_fox_pixmap()

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(self._ANIM_INTERVAL_MS)
        self._anim_timer.timeout.connect(self._on_anim_tick)

    def _load_fox_pixmap(self) -> QPixmap | None:
        try:
            icon_path = get_resource_path("assets/smiley_fox_icon.png")
            if icon_path.is_file():
                loaded = QPixmap(str(icon_path))
                if not loaded.isNull():
                    px = int(round(self._BADGE_DIAMETER * 2.0))
                    return loaded.scaled(
                        px,
                        px,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
        except Exception:
            logger.debug("Failed loading fox badge pixmap", exc_info=True)
        return None

    @property
    def state(self) -> str:
        """Return the current canonical glow state ('off', 'listening', 'processing')."""
        return self._state

    @property
    def badge_state(self) -> str:
        """Return the latest rich assistant state driving the top-center badge."""
        return self._badge_state

    @property
    def badge_icon(self) -> str:
        """Return the active top-center badge icon name."""
        return self._badge_icon

    @property
    def enabled(self) -> bool:
        """Return whether the screen perimeter glow contour and badge are enabled."""
        return self._enabled

    def _apply_win32_clickthrough(self) -> None:
        _apply_win32_clickthrough(self)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._apply_win32_clickthrough()

    def _resolve_active_screen(self, screen: QScreen | None = None) -> QScreen | None:
        if screen is not None:
            return screen
        try:
            active = QGuiApplication.screenAt(QCursor.pos())
            if active is not None:
                return active
        except Exception:
            pass
        return QApplication.primaryScreen()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the glow contour and top-center badge, hiding immediately when disabled."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self._anim_timer.stop()
            self.hide()
        elif self._state != "off":
            self._show_active_contour(self._target_screen)

    def set_state(self, state: str, screen: QScreen | None = None) -> None:
        """Transition the contour and top-center badge to the given assistant state."""
        canonical = _normalize_edge_glow_state(state)
        raw_state = (state or "").strip().lower()
        new_icon = get_badge_icon_for_state(raw_state)

        self._state = canonical
        self._badge_state = raw_state
        if new_icon != self._badge_icon:
            self._prev_badge_icon = self._badge_icon
            self._badge_icon = new_icon
            self._icon_transition = 0.0

        if screen is not None:
            self._target_screen = screen

        if canonical == "off":
            self._anim_timer.stop()
            self.hide()
            return

        if not self._enabled:
            self._anim_timer.stop()
            self.hide()
            return

        self._show_active_contour(screen)

    def _show_active_contour(self, screen: QScreen | None = None) -> None:
        target_screen = self._resolve_active_screen(screen)
        if target_screen is None:
            logger.warning("No target QScreen available; cannot show ScreenGlowOverlay.")
            return

        self._target_screen = target_screen
        self.setGeometry(target_screen.geometry())
        self.setWindowOpacity(1.0)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.show()
        self._apply_win32_clickthrough()
        self.update()

    def clear(self) -> None:
        """Stop animation and hide the contour and badge immediately."""
        self.set_state("off")

    def _on_anim_tick(self) -> None:
        self._phase = (self._phase + 0.14) % (2.0 * math.pi)
        self._angle_deg = (self._angle_deg + 1.8) % 360.0
        if self._icon_transition < 1.0:
            self._icon_transition = min(1.0, self._icon_transition + 0.18)
            if self._icon_transition >= 1.0:
                self._prev_badge_icon = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._state == "off" or not self._enabled:
            return

        palette = _EDGE_GLOW_PALETTES.get(self._state)
        if palette is None:
            return

        rect = QRectF(self.rect())
        if rect.width() <= 2 or rect.height() <= 2:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        pulse = 0.68 + 0.32 * math.sin(self._phase)
        center = QPointF(rect.center())

        for inset, pen_width, base_alpha in self._GLOW_LAYERS:
            alpha = max(0, min(255, int(round(base_alpha * pulse))))
            gradient = QConicalGradient(center, self._angle_deg)
            for stop, hex_color in palette:
                color = QColor(hex_color)
                color.setAlpha(alpha)
                gradient.setColorAt(stop, color)

            pen = QPen(QBrush(gradient), pen_width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)

            layer_rect = rect.adjusted(inset, inset, -inset, -inset)
            if layer_rect.width() <= 2 or layer_rect.height() <= 2:
                continue
            radius = max(2.0, self._CORNER_RADIUS - inset * 0.6)
            painter.drawRoundedRect(layer_rect, radius, radius)

        self._draw_top_center_badge(painter, rect, pulse)

    def _draw_top_center_badge(self, painter: QPainter, rect: QRectF, pulse: float) -> None:
        """Draw the sleek dark-frosted circular status badge anchored at top-center."""
        d = self._BADGE_DIAMETER
        r = d / 2.0
        cx = rect.center().x()
        cy = self._BADGE_TOP_MARGIN + r
        badge_rect = QRectF(cx - r, cy - r, d, d)

        accent = QColor(_BADGE_RING_COLORS.get(self._badge_icon, "#FF9A3C"))

        # Soft outer glow halo around badge
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for extra, alpha_base in ((10.0, 28), (5.5, 62), (2.2, 118)):
            halo = QColor(accent)
            halo.setAlpha(max(0, min(255, int(round(alpha_base * pulse)))))
            painter.setPen(QPen(halo, extra))
            painter.drawEllipse(badge_rect.adjusted(-1.0, -1.0, 1.0, 1.0))

        # Frosted dark circular badge body
        painter.setBrush(QColor(15, 18, 24, 234))
        ring = QColor(accent)
        ring.setAlpha(int(round(170 + 80 * pulse)))
        painter.setPen(QPen(ring, 1.8))
        painter.drawEllipse(badge_rect)

        # Subtle top inner highlight arc for glass depth
        inner_ring = QColor(255, 255, 255, 24)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(inner_ring, 0.9))
        painter.drawEllipse(badge_rect.adjusted(2.2, 2.2, -2.2, -2.2))

        # Smooth crossfade between previous and current badge icon
        t = max(0.0, min(1.0, self._icon_transition))
        eased = 1.0 - (1.0 - t) * (1.0 - t)
        if self._prev_badge_icon and eased < 0.99:
            self._render_badge_icon(
                painter,
                self._prev_badge_icon,
                badge_rect,
                cx,
                cy,
                opacity=1.0 - eased,
                scale=0.88 + 0.12 * (1.0 - eased),
            )
        self._render_badge_icon(
            painter,
            self._badge_icon,
            badge_rect,
            cx,
            cy,
            opacity=eased,
            scale=0.84 + 0.16 * eased,
        )

    def _render_badge_icon(
        self,
        painter: QPainter,
        icon_name: str,
        badge_rect: QRectF,
        cx: float,
        cy: float,
        *,
        opacity: float,
        scale: float,
    ) -> None:
        if opacity <= 0.01:
            return
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, opacity)))
        painter.translate(cx, cy)
        painter.scale(scale, scale)
        painter.translate(-cx, -cy)

        if icon_name == "fox":
            self._draw_fox_icon(painter, badge_rect, cx, cy)
        elif icon_name == "magnifying_glass":
            self._draw_magnifying_glass_icon(painter, cx, cy)
        elif icon_name == "keyboard":
            self._draw_keyboard_icon(painter, cx, cy)
        elif icon_name == "sparkle":
            self._draw_sparkle_icon(painter, cx, cy)
        elif icon_name == "globe":
            self._draw_globe_icon(painter, cx, cy)
        elif icon_name == "calendar":
            self._draw_calendar_icon(painter, cx, cy)
        else:
            self._draw_fox_icon(painter, badge_rect, cx, cy)

        painter.restore()

    def _draw_fox_icon(
        self,
        painter: QPainter,
        badge_rect: QRectF,
        cx: float,
        cy: float,
    ) -> None:
        inner = badge_rect.adjusted(4.0, 4.0, -4.0, -4.0)
        if self._fox_pixmap is not None and not self._fox_pixmap.isNull():
            clip = QPainterPath()
            clip.addEllipse(inner)
            painter.save()
            painter.setClipPath(clip)
            painter.drawPixmap(inner, self._fox_pixmap, QRectF(self._fox_pixmap.rect()))
            painter.restore()
            return

        # Minimal programmatic fox head fallback
        from PyQt6.QtGui import QPolygonF

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#E86A2C"))
        painter.drawPolygon(
            QPolygonF([QPointF(cx - 10, cy - 1), QPointF(cx - 8, cy - 12), QPointF(cx - 1, cy - 5)])
        )
        painter.drawPolygon(
            QPolygonF([QPointF(cx + 10, cy - 1), QPointF(cx + 8, cy - 12), QPointF(cx + 1, cy - 5)])
        )
        painter.drawPolygon(
            QPolygonF([QPointF(cx - 11, cy - 1), QPointF(cx, cy - 6), QPointF(cx + 11, cy - 1), QPointF(cx, cy + 11)])
        )
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawPolygon(
            QPolygonF([QPointF(cx - 8, cy + 2), QPointF(cx, cy + 11), QPointF(cx - 2, cy + 3)])
        )
        painter.drawPolygon(
            QPolygonF([QPointF(cx + 8, cy + 2), QPointF(cx, cy + 11), QPointF(cx + 2, cy + 3)])
        )
        painter.setBrush(QColor("#0F1218"))
        painter.drawEllipse(QPointF(cx, cy + 9), 2.1, 1.6)
        painter.drawEllipse(QPointF(cx - 4.0, cy - 0.5), 1.6, 1.6)
        painter.drawEllipse(QPointF(cx + 4.0, cy - 0.5), 1.6, 1.6)

    def _draw_magnifying_glass_icon(self, painter: QPainter, cx: float, cy: float) -> None:
        wobble = math.sin(self._phase * 1.1) * 7.0
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(wobble)
        pen = QPen(QColor("#FFB86C"), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(QColor(255, 184, 108, 34))
        painter.drawEllipse(QPointF(-2.2, -2.2), 6.6, 6.6)
        painter.drawLine(QPointF(2.7, 2.7), QPointF(8.2, 8.2))
        glint_pen = QPen(QColor(255, 240, 210, 190), 1.3)
        glint_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(glint_pen)
        painter.drawArc(QRectF(-6.2, -6.2, 8.0, 8.0), 110 * 16, 60 * 16)
        painter.restore()

    def _draw_keyboard_icon(self, painter: QPainter, cx: float, cy: float) -> None:
        pen = QPen(QColor("#22D3EE"), 1.9)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QColor(34, 211, 238, 24))
        deck = QRectF(cx - 10.5, cy - 6.5, 21.0, 13.0)
        painter.drawRoundedRect(deck, 3.0, 3.0)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#67E8F9"))
        for row_y, cols in ((cy - 2.6, 4), (cy + 0.3, 4)):
            start_x = cx - (cols - 1) * 2.1
            for i in range(cols):
                painter.drawRoundedRect(
                    QRectF(start_x + i * 4.2 - 1.1, row_y - 0.85, 2.2, 1.7), 0.6, 0.6
                )
        # Space bar
        painter.drawRoundedRect(QRectF(cx - 5.2, cy + 2.8, 10.4, 1.7), 0.7, 0.7)

    def _draw_sparkle_icon(self, painter: QPainter, cx: float, cy: float) -> None:
        pulse = 0.92 + 0.12 * math.sin(self._phase * 1.4)
        star_color = QColor("#FBBF24")
        painter.save()
        painter.translate(cx, cy)
        painter.scale(pulse, pulse)

        def _star(sx: float, sy: float, outer_r: float, inner_r: float, color: QColor) -> None:
            path = QPainterPath()
            for i in range(8):
                ang = i * (math.pi / 4.0) - math.pi / 2.0
                rad = outer_r if i % 2 == 0 else inner_r
                px = sx + math.cos(ang) * rad
                py = sy + math.sin(ang) * rad
                if i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            path.closeSubpath()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPath(path)

        # Diagonal wand handle
        wand_pen = QPen(QColor("#FDE68A"), 2.0)
        wand_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(wand_pen)
        painter.drawLine(QPointF(-8.0, 8.0), QPointF(1.2, -1.2))
        _star(3.8, -3.8, 6.2, 2.0, star_color)
        _star(-4.8, -6.2, 2.9, 1.0, QColor("#FDE68A"))
        painter.restore()

    def _draw_globe_icon(self, painter: QPainter, cx: float, cy: float) -> None:
        pen = QPen(QColor("#38BDF8"), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(QColor(56, 189, 248, 22))
        r = 9.0
        painter.drawEllipse(QPointF(cx, cy), r, r)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Equator
        painter.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
        # Subtle latitude curves
        lat_pen = QPen(QColor(125, 211, 252, 185), 1.2)
        painter.setPen(lat_pen)
        painter.drawLine(QPointF(cx - 7.3, cy - 4.4), QPointF(cx + 7.3, cy - 4.4))
        painter.drawLine(QPointF(cx - 7.3, cy + 4.4), QPointF(cx + 7.3, cy + 4.4))
        # Meridian ellipse
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), 4.2, r)

    def _draw_calendar_icon(self, painter: QPainter, cx: float, cy: float) -> None:
        pen = QPen(QColor("#A78BFA"), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QColor(167, 139, 250, 24))
        body = QRectF(cx - 8.5, cy - 6.8, 17.0, 15.2)
        painter.drawRoundedRect(body, 2.8, 2.8)
        # Top header bar + binding rings
        painter.drawLine(QPointF(body.left(), cy - 2.2), QPointF(body.right(), cy - 2.2))
        painter.drawLine(QPointF(cx - 4.2, cy - 9.4), QPointF(cx - 4.2, cy - 5.2))
        painter.drawLine(QPointF(cx + 4.2, cy - 9.4), QPointF(cx + 4.2, cy - 5.2))
        # Checkmark inside calendar body
        check_pen = QPen(QColor("#DDD6FE"), 2.0)
        check_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        check_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(check_pen)
        check = QPainterPath()
        check.moveTo(cx - 3.6, cy + 2.7)
        check.lineTo(cx - 0.9, cy + 5.2)
        check.lineTo(cx + 4.0, cy + 0.4)
        painter.drawPath(check)


EdgeGlowOverlay = ScreenGlowOverlay
