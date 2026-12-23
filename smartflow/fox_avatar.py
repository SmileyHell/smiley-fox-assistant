"""Floating, click-through 3D/geometric Smiley Fox avatar widget.

Supports a dual rendering backend:
1. Three.js low-poly 3D fox inside ``QWebEngineView`` (with optional ``.glb``
   loading via ``GLTFLoader`` and an inline Canvas2D fallback if offline).
2. A smooth 30 fps ``QPainter`` geometric smiling fox fallback used when
   ``PyQt6-WebEngine`` is unavailable, fails to initialize, is forced off, or
   runs under ``QT_QPA_PLATFORM=offscreen``.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from smartflow.paths import get_resource_path

logger = logging.getLogger(__name__)

DEFAULT_GLB_REL_PATH = "assets/smiley_fox.glb"
_AVATAR_URL_SCHEME = b"smartflow"
_AVATAR_INDEX_URL = "smartflow://avatar/index.html"
_AVATAR_GLB_URL = "smartflow://avatar/smiley_fox.glb"

VALID_AVATAR_STATES: tuple[str, ...] = (
    "idle",
    "listening",
    "follow_up",
    "processing",
    "thinking",
    "searching",
    "screen_question",
    "highlight_screen",
    "dictating",
    "speaking",
)

_STATE_ALIASES: dict[str, str] = {
    "off": "idle",
    "idle": "idle",
    "hidden": "idle",
    "listening": "listening",
    "follow_up": "follow_up",
    "follow-up": "follow_up",
    "processing": "processing",
    "thinking": "thinking",
    "searching": "searching",
    "screen_question": "screen_question",
    "highlight_screen": "highlight_screen",
    "dictating": "dictating",
    "dictation": "dictating",
    "speaking": "speaking",
}

_MAGNIFIER_STATES: frozenset[str] = frozenset(
    {"thinking", "searching", "screen_question", "highlight_screen", "processing"}
)

_HALO_STATES: frozenset[str] = frozenset({"listening", "follow_up"})

# Win32 constants for zero-token screen awareness and click-through control
_SPI_GETWORKAREA = 0x0030
_VK_MENU = 0x12
_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000

_ROAM_TICK_MS = 250
_ROAM_ANIM_DURATION_MS = 450
_CURSOR_AVOID_MARGIN_PX = 50
_CARET_AVOID_MARGIN_PX = 90
_IDLE_ROAM_MIN_S = 20.0
_IDLE_ROAM_MAX_S = 35.0
_IDLE_ROAM_CURSOR_SAFE_PX = 140
_WORK_AREA_EDGE_MARGIN_PX = 16

# Smiley Fox Assistant palette
_FOX_PRIMARY = "#E86A2C"
_FOX_AMBER = "#FF9A3C"
_FOX_COPPER = "#C84B31"
_FOX_CREAM = "#FFF3E6"
_FOX_DARK = "#14151A"

# Smooth RMS lip-sync easing factors (per ~33 ms frame)
_RMS_ATTACK_FACTOR = 0.35
_RMS_RELEASE_FACTOR = 0.16

try:
    from PyQt6.QtCore import (
        QAbstractAnimation,
        QEasingCurve,
        QPoint,
        QPointF,
        QPropertyAnimation,
        QRect,
        QRectF,
        Qt,
        QTimer,
        QUrl,
    )
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QConicalGradient,
        QCursor,
        QGuiApplication,
        QMouseEvent,
        QPainter,
        QPaintEvent,
        QPainterPath,
        QPen,
        QPolygonF,
        QRadialGradient,
        QScreen,
        QShowEvent,
    )
    from PyQt6.QtWidgets import QVBoxLayout, QWidget

    _PYQT6_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYQT6_AVAILABLE = False
    QPoint = Any  # type: ignore[misc, assignment]
    QRect = Any  # type: ignore[misc, assignment]
    QScreen = Any  # type: ignore[misc, assignment]
    QMouseEvent = Any  # type: ignore[misc, assignment]
    QPaintEvent = Any  # type: ignore[misc, assignment]
    QShowEvent = Any  # type: ignore[misc, assignment]
    QWidget = object  # type: ignore[misc, assignment]


def resolve_glb_path(glb_path: str | None) -> Path | None:
    """Resolve a configured ``.glb`` path via ``get_resource_path`` then raw path."""
    raw = str(glb_path or "").strip()
    if not raw:
        return None
    resource_candidate = get_resource_path(raw)
    if resource_candidate.is_file():
        return resource_candidate.resolve()
    direct_candidate = Path(raw)
    if direct_candidate.is_file():
        return direct_candidate.resolve()
    return None


def register_avatar_url_scheme() -> bool:
    """Register the ``smartflow://`` WebEngine URL scheme before ``QApplication`` creation."""
    try:
        from PyQt6.QtWebEngineCore import QWebEngineUrlScheme
    except Exception:
        return False

    try:
        existing = QWebEngineUrlScheme.schemeByName(_AVATAR_URL_SCHEME)
        if existing.name():
            return True
        scheme = QWebEngineUrlScheme(_AVATAR_URL_SCHEME)
        scheme.setSyntax(QWebEngineUrlScheme.Syntax.Host)
        scheme.setFlags(
            QWebEngineUrlScheme.Flag.LocalScheme
            | QWebEngineUrlScheme.Flag.LocalAccessAllowed
            | QWebEngineUrlScheme.Flag.CorsEnabled
            | QWebEngineUrlScheme.Flag.FetchApiAllowed
            | QWebEngineUrlScheme.Flag.SecureScheme
        )
        QWebEngineUrlScheme.registerScheme(scheme)
        return True
    except Exception as exc:
        logger.debug("Failed to register smartflow:// WebEngine URL scheme: %s", exc)
        return False


def clamp_rms(rms: float) -> float:
    """Safely convert an RMS value to a finite float clamped to ``[0.0, 1.0]``."""
    if isinstance(rms, bool):
        return 0.0
    try:
        value = float(rms)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def normalize_avatar_state(state: str) -> str:
    """Normalize an assistant/avatar state string into ``VALID_AVATAR_STATES``.

    Maps ``"off"``, ``"idle"``, and ``"hidden"`` to ``"idle"``. Raises
    ``ValueError`` for unknown state values.
    """
    if not isinstance(state, str):
        raise ValueError(f"Avatar state must be a string, got {type(state).__name__}.")
    normalized = state.strip().lower()
    if normalized not in _STATE_ALIASES:
        valid = ", ".join(sorted(_STATE_ALIASES))
        raise ValueError(f"Unknown avatar state {state!r}. Expected one of: {valid}.")
    return _STATE_ALIASES[normalized]


def get_avatar_prop_for_state(state: str) -> str:
    """Return the active Three.js prop key for a given assistant/avatar state."""
    normalized = normalize_avatar_state(state)
    if normalized == "dictating":
        return "laptop"
    if normalized in _MAGNIFIER_STATES:
        return "magnifying_glass"
    if normalized == "speaking":
        return "audio_rings"
    if normalized in _HALO_STATES:
        return "halo_ring"
    return "none"


def compute_avatar_geometry(
    available_geom: QRect,
    size: int = 210,
    margin_right: int = 20,
    margin_bottom: int = 16,
) -> QRect:
    """Place the avatar square in the bottom-right corner above the taskbar."""
    target_size = max(64, int(size))
    x = available_geom.x() + available_geom.width() - target_size - int(margin_right)
    y = available_geom.y() + available_geom.height() - target_size - int(margin_bottom)

    min_x = available_geom.x()
    min_y = available_geom.y()
    max_x = max(min_x, available_geom.x() + available_geom.width() - target_size)
    max_y = max(min_y, available_geom.y() + available_geom.height() - target_size)

    clamped_x = max(min_x, min(max_x, x))
    clamped_y = max(min_y, min(max_y, y))
    return QRect(clamped_x, clamped_y, target_size, target_size)


class _Win32RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _Win32POINT(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_long),
        ("y", ctypes.c_long),
    ]


class _Win32GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("hwndActive", ctypes.c_void_p),
        ("hwndFocus", ctypes.c_void_p),
        ("hwndCapture", ctypes.c_void_p),
        ("hwndMenuOwner", ctypes.c_void_p),
        ("hwndMoveSize", ctypes.c_void_p),
        ("hwndCaret", ctypes.c_void_p),
        ("rcCaret", _Win32RECT),
    ]


def get_work_area_rect() -> tuple[int, int, int, int] | None:
    """Return usable desktop bounds ``(x, y, w, h)`` excluding the Windows taskbar."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    rect = _Win32RECT()
    try:
        ok = ctypes.windll.user32.SystemParametersInfoW(
            _SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
        )
        if not ok:
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w <= 0 or h <= 0:
            return None
        return (int(rect.left), int(rect.top), w, h)
    except Exception:
        logger.debug("SPI_GETWORKAREA query failed.", exc_info=True)
        return None


def get_cursor_pos_win32() -> tuple[int, int] | None:
    """Return global cursor ``(x, y)`` via ``user32.GetCursorPos``, or ``None``."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    pt = _Win32POINT()
    try:
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        logger.debug("GetCursorPos query failed.", exc_info=True)
    return None


def is_alt_key_pressed() -> bool:
    """Return ``True`` when the Alt key (``VK_MENU``) is currently held down."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return False
    try:
        state = ctypes.windll.user32.GetAsyncKeyState(_VK_MENU)
        return bool(int(state) & 0x8000)
    except Exception:
        return False


def get_foreground_caret_screen_rect() -> tuple[int, int, int, int] | None:
    """Return the active text caret rect ``(x, y, w, h)`` in screen coordinates, or ``None``."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    try:
        user32 = ctypes.windll.user32
        fg_hwnd = user32.GetForegroundWindow()
        if not fg_hwnd:
            return None
        tid = user32.GetWindowThreadProcessId(fg_hwnd, None)
        if not tid:
            return None
        info = _Win32GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_Win32GUITHREADINFO)
        if not user32.GetGUIThreadInfo(tid, ctypes.byref(info)):
            return None
        caret_hwnd = info.hwndCaret or info.hwndFocus
        if not caret_hwnd:
            return None
        rc = info.rcCaret
        if rc.left == 0 and rc.top == 0 and rc.right == 0 and rc.bottom == 0:
            return None
        tl = _Win32POINT(rc.left, rc.top)
        br = _Win32POINT(rc.right, rc.bottom)
        if not user32.ClientToScreen(ctypes.c_void_p(caret_hwnd), ctypes.byref(tl)):
            return None
        if not user32.ClientToScreen(ctypes.c_void_p(caret_hwnd), ctypes.byref(br)):
            return None
        x = int(min(tl.x, br.x))
        y = int(min(tl.y, br.y))
        w = max(1, int(abs(br.x - tl.x)))
        h = max(1, int(abs(br.y - tl.y)))
        return (x, y, w, h)
    except Exception:
        logger.debug("GetGUIThreadInfo caret query failed.", exc_info=True)
        return None


def _rects_intersect(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax < bx + bw) and (ax + aw > bx) and (ay < by + bh) and (ay + ah > by)


def _point_in_expanded_rect(
    pt: tuple[int, int],
    rect: tuple[int, int, int, int],
    margin: int,
) -> bool:
    px, py = pt
    rx, ry, rw, rh = rect
    m = max(0, int(margin))
    return (rx - m) <= px <= (rx + rw + m) and (ry - m) <= py <= (ry + rh + m)


def clamp_to_work_area(
    x: int,
    y: int,
    avatar_size: int,
    work_area: tuple[int, int, int, int],
    margin: int = 12,
) -> tuple[int, int]:
    """Clamp top-left avatar coordinates strictly inside ``work_area``."""
    wa_x, wa_y, wa_w, wa_h = (
        int(work_area[0]),
        int(work_area[1]),
        int(work_area[2]),
        int(work_area[3]),
    )
    size = max(1, int(avatar_size))
    m = max(0, int(margin))

    strict_min_x = wa_x
    strict_max_x = max(wa_x, wa_x + wa_w - size)
    strict_min_y = wa_y
    strict_max_y = max(wa_y, wa_y + wa_h - size)

    if wa_w >= size + 2 * m:
        min_x = wa_x + m
        max_x = wa_x + wa_w - size - m
    else:
        min_x, max_x = strict_min_x, strict_max_x

    if wa_h >= size + 2 * m:
        min_y = wa_y + m
        max_y = wa_y + wa_h - size - m
    else:
        min_y, max_y = strict_min_y, strict_max_y

    clamped_x = max(min_x, min(max_x, int(x)))
    clamped_y = max(min_y, min(max_y, int(y)))
    return (
        max(strict_min_x, min(strict_max_x, clamped_x)),
        max(strict_min_y, min(strict_max_y, clamped_y)),
    )


def compute_cursor_avoidance_target(
    avatar_rect: tuple[int, int, int, int],
    cursor_pos: tuple[int, int],
    work_area: tuple[int, int, int, int],
    margin: int = _CURSOR_AVOID_MARGIN_PX,
    edge_margin: int = _WORK_AREA_EDGE_MARGIN_PX,
) -> tuple[int, int] | None:
    """Return nearest clear edge target if cursor enters ``avatar_rect`` + ``margin``."""
    if not _point_in_expanded_rect(cursor_pos, avatar_rect, margin):
        return None

    ax, ay, aw, ah = avatar_rect
    size = max(1, int(aw))
    cx, _cy = cursor_pos
    wa_x, wa_y, wa_w, wa_h = work_area
    m = max(0, int(margin))

    bottom_y = wa_y + wa_h - size - int(edge_margin)
    top_y = wa_y + int(edge_margin)
    left_x = wa_x + int(edge_margin)
    right_x = wa_x + wa_w - size - int(edge_margin)
    center_x = wa_x + (wa_w - size) // 2

    # Prefer gliding along the bottom work-area edge to the nearest clear spot.
    bottom_candidates = [
        (cx - size - m - 24, bottom_y),
        (cx + m + 24, bottom_y),
        (left_x, bottom_y),
        (right_x, bottom_y),
        (center_x, bottom_y),
    ]
    fallback_candidates = [
        (left_x, top_y),
        (right_x, top_y),
        (center_x, top_y),
    ]

    def _pick_best(raw_candidates: list[tuple[int, int]]) -> tuple[int, int] | None:
        seen: set[tuple[int, int]] = set()
        valid: list[tuple[float, tuple[int, int]]] = []
        for raw_x, raw_y in raw_candidates:
            tx, ty = clamp_to_work_area(raw_x, raw_y, size, work_area, margin=edge_margin)
            if (tx, ty) in seen:
                continue
            seen.add((tx, ty))
            if not _point_in_expanded_rect(cursor_pos, (tx, ty, size, ah), m):
                dist = math.hypot(tx - ax, ty - ay)
                valid.append((dist, (tx, ty)))
        if not valid:
            return None
        valid.sort(key=lambda item: item[0])
        return valid[0][1]

    best = _pick_best(bottom_candidates)
    if best is not None:
        return best
    return _pick_best(fallback_candidates)


def compute_caret_avoidance_target(
    avatar_rect: tuple[int, int, int, int],
    caret_rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
    margin: int = _CARET_AVOID_MARGIN_PX,
    edge_margin: int = _WORK_AREA_EDGE_MARGIN_PX,
) -> tuple[int, int] | None:
    """Glide to the opposite side of ``work_area`` if caret overlaps ``avatar_rect`` + ``margin``."""
    ax, ay, aw, ah = avatar_rect
    m = max(0, int(margin))
    expanded = (ax - m, ay - m, aw + 2 * m, ah + 2 * m)
    if not _rects_intersect(expanded, caret_rect):
        return None

    size = max(1, int(aw))
    wa_x, wa_y, wa_w, wa_h = work_area
    avatar_cx = ax + aw / 2.0
    wa_mid_x = wa_x + wa_w / 2.0

    opp_x = (
        wa_x + int(edge_margin)
        if avatar_cx >= wa_mid_x
        else wa_x + wa_w - size - int(edge_margin)
    )
    bottom_y = wa_y + wa_h - size - int(edge_margin)
    top_y = wa_y + int(edge_margin)

    primary = clamp_to_work_area(opp_x, bottom_y, size, work_area, margin=edge_margin)
    primary_exp = (primary[0] - m, primary[1] - m, size + 2 * m, ah + 2 * m)
    if not _rects_intersect(primary_exp, caret_rect):
        return primary

    alt = clamp_to_work_area(opp_x, top_y, size, work_area, margin=edge_margin)
    alt_exp = (alt[0] - m, alt[1] - m, size + 2 * m, ah + 2 * m)
    if not _rects_intersect(alt_exp, caret_rect):
        return alt

    return primary


def compute_idle_roam_target(
    avatar_rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
    cursor_pos: tuple[int, int] | None = None,
    step_px: int | None = None,
    cursor_safe_margin: int = _IDLE_ROAM_CURSOR_SAFE_PX,
    edge_margin: int = _WORK_AREA_EDGE_MARGIN_PX,
    rng: Any | None = None,
) -> tuple[int, int] | None:
    """Compute a gentle hop/glide along the bottom work-area edge during idle roaming."""
    ax, ay, aw, ah = avatar_rect
    size = max(1, int(aw))
    wa_x, wa_y, wa_w, wa_h = work_area
    bottom_y = wa_y + wa_h - size - int(edge_margin)

    if cursor_pos is not None and _point_in_expanded_rect(
        cursor_pos, avatar_rect, cursor_safe_margin
    ):
        return None

    rand = rng if rng is not None else random
    if step_px is None:
        mag = int(rand.randint(70, 160))
        direction = -1 if rand.random() < 0.5 else 1
        delta = mag * direction
    else:
        delta = int(step_px)

    if abs(delta) < 30:
        return None

    candidates = [delta, -delta]
    for d in candidates:
        tx, ty = clamp_to_work_area(ax + d, bottom_y, size, work_area, margin=edge_margin)
        if abs(tx - ax) < 30 and abs(ty - ay) < 30:
            continue
        if cursor_pos is not None and _point_in_expanded_rect(
            cursor_pos, (tx, ty, size, ah), cursor_safe_margin
        ):
            continue
        return (tx, ty)
    return None


def _apply_win32_style_to_hwnd(hwnd: int, *, clickthrough: bool = True) -> None:
    """Apply or toggle click-through, layered, and no-activate styles on one HWND."""
    if not hwnd or sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    current_style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
    if clickthrough:
        target_style = current_style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE
    else:
        target_style = (current_style | _WS_EX_LAYERED | _WS_EX_NOACTIVATE) & ~_WS_EX_TRANSPARENT
    if target_style != current_style:
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, target_style)


def _set_win32_clickthrough(widget: QWidget, clickthrough: bool) -> None:
    """Toggle Win32 click-through extended styles on ``widget`` (children stay click-through)."""
    try:
        widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, bool(clickthrough))
    except Exception:
        pass
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
    except Exception:
        return
    if not hwnd:
        return

    try:
        _apply_win32_style_to_hwnd(hwnd, clickthrough=clickthrough)

        from ctypes import wintypes

        enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_child(child_hwnd: int, _lparam: int) -> bool:
            try:
                # Keep child HWNDs click-through so Chromium doesn't intercept Alt+Left-Drag.
                _apply_win32_style_to_hwnd(int(child_hwnd), clickthrough=True)
            except Exception:
                pass
            return True

        callback = enum_proc_type(_enum_child)
        ctypes.windll.user32.EnumChildWindows(hwnd, callback, 0)
    except Exception as exc:
        logger.debug("Unable to update Win32 click-through styles: %s", exc)


def _apply_win32_clickthrough(widget: QWidget) -> None:
    """Apply Win32 click-through extended styles to ``widget`` and all child HWNDs."""
    _set_win32_clickthrough(widget, True)


def _build_webengine_html(glb_url: str = "") -> str:
    """Build the self-contained HTML page for the Three.js WebEngine avatar.

    Includes an inline Canvas2D geometric fox renderer so the widget renders
    immediately offline or if CDN Three.js cannot load. When Three.js loads
    successfully, it promotes seamlessly to a low-poly 3D fox (or loads
    ``glb_url`` via ``GLTFLoader`` if provided).
    """
    glb_url_json = json.dumps(glb_url or "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
  }}
}}
</script>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent !important;
    pointer-events: none;
    user-select: none;
  }}
  #stage {{
    position: relative;
    width: 100%;
    height: 100%;
    background: transparent;
    pointer-events: none;
  }}
  canvas {{
    position: absolute;
    inset: 0;
    width: 100% !important;
    height: 100% !important;
    display: block;
    background: transparent;
    pointer-events: none;
  }}
  #fallback2d {{
    transition: opacity 280ms ease;
  }}
</style>
</head>
<body>
<div id="stage">
  <canvas id="fallback2d"></canvas>
  <canvas id="gl3d" style="opacity:0; transition: opacity 280ms ease;"></canvas>
</div>
<script>
(function() {{
  "use strict";

  const GLB_URL = {glb_url_json};
  const VALID_STATES = new Set([
    "idle",
    "listening",
    "follow_up",
    "processing",
    "thinking",
    "searching",
    "screen_question",
    "highlight_screen",
    "dictating",
    "speaking",
  ]);
  const MAGNIFIER_STATES = new Set([
    "thinking",
    "searching",
    "screen_question",
    "highlight_screen",
    "processing",
  ]);
  const stateObj = {{
    state: "idle",
    rms: 0.0,
    displayRms: 0.0,
    threeActive: false,
    blinkPhase: 0.0,
    nextBlink: 2.8,
    blinkDuration: 0.16,
    holdState: "",
    holdUntil: 0,
  }};

  window.setFoxState = function(nextState) {{
    let s = String(nextState || "idle").trim().toLowerCase();
    if (s === "off" || s === "hidden") {{
      s = "idle";
    }} else if (s === "follow-up") {{
      s = "follow_up";
    }} else if (s === "dictation") {{
      s = "dictating";
    }}
    if (!VALID_STATES.has(s)) return;
    const prev = stateObj.state;
    // Brief non-blocking hold so rapid dictations/searches visibly show their prop.
    if (
      (prev === "dictating" || prev === "searching") &&
      (s === "idle" || s === "listening")
    ) {{
      stateObj.holdState = prev;
      stateObj.holdUntil = performance.now() + 1800;
    }} else if (s !== "idle" && s !== "listening") {{
      stateObj.holdState = "";
      stateObj.holdUntil = 0;
    }}
    stateObj.state = s;
  }};

  function getEffectiveState() {{
    if (stateObj.holdState && performance.now() < stateObj.holdUntil) {{
      return stateObj.holdState;
    }}
    stateObj.holdState = "";
    return stateObj.state;
  }}

  window.setFoxRms = function(value) {{
    const n = Number(value);
    stateObj.rms = Number.isFinite(n) ? Math.max(0.0, Math.min(1.0, n)) : 0.0;
  }};

  // --- Immediate inline Canvas2D geometric fox renderer (works 100% offline) ---
  const c2d = document.getElementById("fallback2d");
  const ctx = c2d.getContext("2d");

  function resize2d() {{
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    c2d.width = Math.round(w * dpr);
    c2d.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  window.addEventListener("resize", resize2d);
  resize2d();

  function poly(points, fill, stroke, lineWidth) {{
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.closePath();
    if (fill) {{
      ctx.fillStyle = fill;
      ctx.fill();
    }}
    if (stroke) {{
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth || 1;
      ctx.lineJoin = "round";
      ctx.stroke();
    }}
  }}

  let lastTs = performance.now();
  function render2d(ts) {{
    const dt = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    const t = ts / 1000;

    // Softer exponential attack/release RMS easing (0.35 attack / 0.16 release per ~33ms)
    const baseFactor = stateObj.rms > stateObj.displayRms ? {_RMS_ATTACK_FACTOR} : {_RMS_RELEASE_FACTOR};
    const alpha = 1.0 - Math.pow(1.0 - baseFactor, dt / 0.033);
    stateObj.displayRms += (stateObj.rms - stateObj.displayRms) * Math.max(0.0, Math.min(1.0, alpha));

    // Blink scheduler
    stateObj.nextBlink -= dt;
    if (stateObj.nextBlink <= 0) {{
      stateObj.blinkPhase = stateObj.blinkDuration;
      stateObj.nextBlink = 2.6 + Math.random() * 2.8;
    }}
    if (stateObj.blinkPhase > 0) stateObj.blinkPhase = Math.max(0, stateObj.blinkPhase - dt);

    if (stateObj.threeActive) {{
      requestAnimationFrame(render2d);
      return;
    }}

    const w = window.innerWidth;
    const h = window.innerHeight;
    const s = Math.min(w, h) / 210;
    ctx.clearRect(0, 0, w, h);

    const st = getEffectiveState();
    const isMagnifier2d = MAGNIFIER_STATES.has(st);
    const rms = stateObj.displayRms;
    const bob = st === "speaking"
      ? Math.sin(t * 7.2) * (1.8 + rms * 2.5)
      : st === "dictating"
        ? Math.abs(Math.sin(t * 16.0)) * 2.4
        : (st === "listening" || st === "follow_up")
          ? Math.sin(t * 3.0) * 2.2 - 2.0
          : Math.sin(t * 2.0) * 2.6;
    const breathe = 1.0 + Math.sin(t * 2.0) * 0.018 + (st === "speaking" ? rms * 0.04 : 0);
    const earLift = (st === "listening" || st === "follow_up") ? 4.5 + Math.sin(t * 5.0) * 1.2 : Math.sin(t * 2.1) * 0.8;
    const tilt = isMagnifier2d
      ? Math.sin(t * 2.2) * 0.055
      : st === "listening"
        ? Math.sin(t * 1.7) * 0.028
        : Math.sin(t * 0.9) * 0.014;

    ctx.save();
    ctx.translate(w / 2, h / 2 + bob * s);
    ctx.scale(s * breathe, s * breathe);

    // Floating ground shadow
    const shadowGrad = ctx.createRadialGradient(0, 74, 4, 0, 74, 42);
    shadowGrad.addColorStop(0, "rgba(20,21,26,0.38)");
    shadowGrad.addColorStop(1, "rgba(20,21,26,0)");
    ctx.fillStyle = shadowGrad;
    ctx.beginPath();
    ctx.ellipse(0, 74, 42 - bob * 0.6, 10, 0, 0, Math.PI * 2);
    ctx.fill();

    // Soft ambient halo
    const glowRadius = st === "listening"
      ? 72 + Math.sin(t * 4.5) * 6
      : st === "speaking"
        ? 70 + rms * 16
        : 64;
    const glowAlpha = (st === "listening" || st === "follow_up") ? 0.34 : st === "speaking" ? 0.30 + rms * 0.24 : (isMagnifier2d || st === "dictating") ? 0.30 : 0.16;
    const haloGrad = ctx.createRadialGradient(0, 4, 18, 0, 4, glowRadius);
    haloGrad.addColorStop(0, `rgba(255,154,60,${{glowAlpha}})`);
    haloGrad.addColorStop(0.65, `rgba(232,106,44,${{glowAlpha * 0.45}})`);
    haloGrad.addColorStop(1, "rgba(232,106,44,0)");
    ctx.fillStyle = haloGrad;
    ctx.beginPath();
    ctx.arc(0, 4, glowRadius, 0, Math.PI * 2);
    ctx.fill();

    // State rings
    if (st === "listening") {{
      const p = (t * 0.9) % 1;
      ctx.strokeStyle = `rgba(255,154,60,${{(1 - p) * 0.72}})`;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(0, 6, 56 + p * 28, 0, Math.PI * 2);
      ctx.stroke();
    }} else if (st === "follow_up") {{
      const pulse = 0.5 + 0.5 * Math.sin(t * 5.0);
      ctx.strokeStyle = `rgba(240,116,39,${{0.35 + pulse * 0.45}})`;
      ctx.lineWidth = 3.0 + pulse * 1.4;
      ctx.beginPath();
      ctx.arc(0, 6, 62 + pulse * 8, 0, Math.PI * 2);
      ctx.stroke();
    }} else if (isMagnifier2d) {{
      ctx.save();
      ctx.translate(0, 4);
      ctx.rotate(t * 3.1);
      const rg = ctx.createLinearGradient(-68, 0, 68, 0);
      rg.addColorStop(0, "#C84B31");
      rg.addColorStop(0.5, "#FF9A3C");
      rg.addColorStop(1, "rgba(200,75,49,0.05)");
      ctx.strokeStyle = rg;
      ctx.lineWidth = 4.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(0, 0, 68, 0, Math.PI * 1.35);
      ctx.stroke();
      ctx.restore();
    }} else if (st === "dictating") {{
      ctx.strokeStyle = "rgba(34,211,238,0.68)";
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.roundRect(-28, 36, 56, 30, 5);
      ctx.stroke();
      ctx.fillStyle = "rgba(34,211,238,0.20)";
      ctx.fill();
    }} else if (st === "speaking") {{
      ctx.strokeStyle = `rgba(255,154,60,${{0.28 + rms * 0.55}})`;
      ctx.lineWidth = 2.4 + rms * 2.2;
      ctx.beginPath();
      ctx.arc(0, 6, 62 + rms * 14, 0, Math.PI * 2);
      ctx.stroke();
    }}

    ctx.rotate(tilt);

    // Seamless underfill silhouettes to eliminate subpixel facet seams
    poly([
      [-51.2, -70.4 - earLift], [-20.8, -30.4], [0, -38.4], [20.8, -30.4],
      [51.2, -70.4 - earLift], [51.2, -8.0], [64.0, 17.6], [40.0, 43.2],
      [0, 60.8], [-40.0, 43.2], [-64.0, 17.6], [-51.2, -8.0]
    ], "#E86A2C");
    poly([
      [-64.0, 17.6], [-27.2, 10.4], [-12.0, 28.0], [12.0, 28.0],
      [27.2, 10.4], [64.0, 17.6], [40.0, 43.2], [0, 60.8], [-40.0, 43.2]
    ], "#F2E0CE");

    // Tapered ears with #FFF3E6 cream inner facets
    poly([[-51.2, -8.0], [-51.2, -70.4 - earLift], [-20.8, -30.4]], "#E86A2C", "#E86A2C", 0.5);
    poly([[-51.2, -8.0], [-51.2, -70.4 - earLift], [-41.6, -16.0]], "#C84B31", "#C84B31", 0.5);
    poly([[-51.2, -70.4 - earLift], [-20.8, -30.4], [-35.2, -22.4]], "#FF9A3C", "#FF9A3C", 0.5);
    poly([[-44.0, -53.6 - earLift * 0.78], [-26.4, -28.0], [-41.6, -16.8]], "#FFF3E6", "#FFF3E6", 0.4);

    poly([[51.2, -8.0], [51.2, -70.4 - earLift], [20.8, -30.4]], "#E86A2C", "#E86A2C", 0.5);
    poly([[51.2, -8.0], [51.2, -70.4 - earLift], [41.6, -16.0]], "#C84B31", "#C84B31", 0.5);
    poly([[51.2, -70.4 - earLift], [20.8, -30.4], [35.2, -22.4]], "#F28A30", "#F28A30", 0.5);
    poly([[44.0, -53.6 - earLift * 0.78], [26.4, -28.0], [41.6, -16.8]], "#F7E8D8", "#F7E8D8", 0.4);

    // Crown & forehead facets
    poly([[0, -38.4], [-20.8, -30.4], [0, -4.8]], "#FF9A3C", "#FF9A3C", 0.5);
    poly([[0, -38.4], [20.8, -30.4], [0, -4.8]], "#F2822E", "#F2822E", 0.5);

    // Upper side face / brow facets
    poly([[-20.8, -30.4], [-51.2, -8.0], [-27.2, 10.4], [0, -4.8]], "#E86A2C", "#E86A2C", 0.5);
    poly([[20.8, -30.4], [51.2, -8.0], [27.2, 10.4], [0, -4.8]], "#DF6028", "#DF6028", 0.5);

    // Outer temple facets
    poly([[-51.2, -8.0], [-64.0, 17.6], [-27.2, 10.4]], "#C84B31", "#C84B31", 0.5);
    poly([[51.2, -8.0], [64.0, 17.6], [27.2, 10.4]], "#C04329", "#C04329", 0.5);

    // Tapered nose bridge
    poly([[0, -4.8], [-27.2, 10.4], [-12.0, 28.0], [0, 21.6]], "#FF9A3C", "#FF9A3C", 0.5);
    poly([[0, -4.8], [27.2, 10.4], [12.0, 28.0], [0, 21.6]], "#EF762C", "#EF762C", 0.5);

    // Warm cream cheeks & jaw (#FFF3E6)
    poly([[-64.0, 17.6], [-27.2, 10.4], [-12.0, 28.0]], "#FFF3E6", "#FFF3E6", 0.5);
    poly([[64.0, 17.6], [27.2, 10.4], [12.0, 28.0]], "#F6E6D6", "#F6E6D6", 0.5);
    poly([[-64.0, 17.6], [-12.0, 28.0], [-40.0, 43.2]], "#F5E4D3", "#F5E4D3", 0.5);
    poly([[64.0, 17.6], [12.0, 28.0], [40.0, 43.2]], "#ECD7C2", "#ECD7C2", 0.5);
    poly([[-40.0, 43.2], [-12.0, 28.0], [0, 60.8]], "#E9D3BC", "#E9D3BC", 0.5);
    poly([[40.0, 43.2], [12.0, 28.0], [0, 60.8]], "#DFC5AC", "#DFC5AC", 0.5);
    poly([[-12.0, 28.0], [12.0, 28.0], [0, 60.8]], "#FFF3E6", "#FFF3E6", 0.5);
    poly([[-8.0, 35.2], [8.0, 35.2], [0, 56.8]], "rgba(255,249,242,0.55)");

    // Expressive dark slate eyes (#14151A) with crisp white catchlights
    const isBlinking = stateObj.blinkPhase > 0;
    const happySquint = st === "speaking" && rms > 0.38;
    [-25.6, 25.6].forEach((ex) => {{
      const ey = -1.6;
      if (isBlinking) {{
        ctx.strokeStyle = "#14151A";
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ex - 7.5, ey + 1);
        ctx.quadraticCurveTo(ex, ey + 4.5, ex + 7.5, ey + 1);
        ctx.stroke();
      }} else if (happySquint) {{
        ctx.strokeStyle = "#14151A";
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ex - 7.5, ey + 2.2);
        ctx.quadraticCurveTo(ex, ey - 6.2, ex + 7.5, ey + 2.2);
        ctx.stroke();
      }} else {{
        ctx.fillStyle = "#14151A";
        ctx.beginPath();
        ctx.ellipse(ex, ey, 6.6, st === "listening" ? 7.4 : 6.6, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(ex - 2.2, ey - 2.4, 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = (st === "listening" || st === "processing") ? "rgba(255,154,60,0.9)" : "rgba(255,154,60,0.7)";
        ctx.beginPath();
        ctx.arc(ex + 2.3, ey + 2.4, 1.0, 0, Math.PI * 2);
        ctx.fill();
      }}
    }});

    // Geometric diamond nose
    poly([[0, 17.6], [-9.6, 25.6], [0, 33.2], [9.6, 25.6]], "#14151A");
    poly([[0, 19.6], [-5.2, 23.6], [0, 24.4], [5.2, 23.6]], "rgba(255,255,255,0.28)");

    // Minimalist smile / smooth RMS lip-sync jaw
    const openAmt = st === "speaking" ? Math.min(12.5, rms * 16.5 + 1.0) : 0.0;
    if (openAmt > 1.5) {{
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(-12.2, 37.8);
      ctx.quadraticCurveTo(0, 40.6, 12.2, 37.8);
      ctx.quadraticCurveTo(0, 41.8 + openAmt * 1.65, -12.2, 37.8);
      ctx.closePath();
      ctx.fillStyle = "#2A1513";
      ctx.fill();

      // Subtle tongue highlight clipped cleanly inside mouth cavity
      if (openAmt > 2.8) {{
        ctx.clip();
        ctx.beginPath();
        ctx.ellipse(0, 40.4 + openAmt * 0.68, 5.4, Math.min(4.8, openAmt * 0.36), 0, 0, Math.PI * 2);
        ctx.fillStyle = "#E86A2C";
        ctx.fill();
      }}
      ctx.restore();
      ctx.strokeStyle = "#14151A";
      ctx.lineWidth = 2.4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(-13.0, 37.4);
      ctx.quadraticCurveTo(0, 40.8, 13.0, 37.4);
      ctx.stroke();
    }} else {{
      ctx.strokeStyle = "#14151A";
      ctx.lineWidth = 2.8;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(0, 32.4);
      ctx.lineTo(0, 38.0);
      ctx.moveTo(-12.8, 38.8);
      ctx.quadraticCurveTo(-6.4, 45.2, 0, 38.0);
      ctx.quadraticCurveTo(6.4, 45.2, 12.8, 38.8);
      ctx.stroke();
    }}

    ctx.restore();
    requestAnimationFrame(render2d);
  }}
  requestAnimationFrame(render2d);

  // --- Progressive upgrade to Three.js WebGL procedural 3D fox (or GLB) ---
  function initThree(THREE, GLTFLoader, RoomEnvironment) {{
    try {{
      const canvas = document.getElementById("gl3d");
      canvas.addEventListener("webglcontextlost", (evt) => {{
        evt.preventDefault();
        console.error("[FoxAvatar] WebGL context lost");
      }});
      const renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true }});
      renderer.setClearColor(0x000000, 0);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.45;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(window.innerWidth, window.innerHeight, false);

      const scene = new THREE.Scene();
      if (RoomEnvironment && typeof THREE.PMREMGenerator === "function") {{
        try {{
          const pmremGenerator = new THREE.PMREMGenerator(renderer);
          const envTexture = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
          scene.environment = envTexture;
          pmremGenerator.dispose();
        }} catch (envErr) {{
          console.debug("[FoxAvatar] PMREM RoomEnvironment setup skipped:", envErr);
        }}
      }}
      const camera = new THREE.PerspectiveCamera(34, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
      camera.position.set(0, 0.18, 4.65);

      scene.add(new THREE.HemisphereLight(0xfff5e8, 0x3b3530, 1.4));
      scene.add(new THREE.AmbientLight(0xffffff, 0.55));
      const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
      keyLight.position.set(-2.4, 3.2, 4.2);
      scene.add(keyLight);
      const fillLight = new THREE.DirectionalLight(0xffe0c2, 1.1);
      fillLight.position.set(2.4, 1.0, 2.8);
      scene.add(fillLight);
      const rimLight = new THREE.DirectionalLight(0xff9a3c, 1.2);
      rimLight.position.set(2.6, 1.6, -2.6);
      scene.add(rimLight);

      const root = new THREE.Group();
      scene.add(root);

      const matOrange = new THREE.MeshStandardMaterial({{ color: 0xe86a2c, flatShading: true, roughness: 0.55 }});
      const matAmber = new THREE.MeshStandardMaterial({{ color: 0xff9a3c, flatShading: true, roughness: 0.45 }});
      const matCopper = new THREE.MeshStandardMaterial({{ color: 0xc84b31, flatShading: true, roughness: 0.6 }});
      const matCream = new THREE.MeshStandardMaterial({{ color: 0xfff3e6, flatShading: true, roughness: 0.62 }});
      const matDark = new THREE.MeshStandardMaterial({{ color: 0x14151a, flatShading: true, roughness: 0.25, metalness: 0.2 }});

      // State glow ring positioned horizontally underneath the fox (Fox Amber #F07427)
      const haloGeo = new THREE.TorusGeometry(0.84, 0.048, 16, 64);
      const haloMat = new THREE.MeshBasicMaterial({{ color: 0xf07427, transparent: true, opacity: 0.14 }});
      const haloRing = new THREE.Mesh(haloGeo, haloMat);
      haloRing.rotation.x = Math.PI / 2;
      haloRing.position.set(0, -0.96, 0);
      scene.add(haloRing);

      // --- Expressive Low-Poly Three.js State Props (attached to scene, GLB untouched) ---
      // 1. Mini-laptop prop for "dictating"
      const laptopGroup = new THREE.Group();
      laptopGroup.position.set(0.0, -0.62, 0.92);
      laptopGroup.rotation.set(0.18, -0.14, 0.0);
      laptopGroup.scale.setScalar(0.001);
      laptopGroup.visible = false;
      scene.add(laptopGroup);

      const lapBaseMat = new THREE.MeshStandardMaterial({{
        color: 0x1e2430,
        roughness: 0.38,
        metalness: 0.45,
        transparent: true,
        opacity: 0.0,
      }});
      const lapKeysMat = new THREE.MeshStandardMaterial({{
        color: 0x0f1219,
        roughness: 0.7,
        metalness: 0.1,
        transparent: true,
        opacity: 0.0,
      }});
      const lapScreenGlowMat = new THREE.MeshBasicMaterial({{
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.0,
      }});
      const lapScreenAccentMat = new THREE.MeshBasicMaterial({{
        color: 0xff9a3c,
        transparent: true,
        opacity: 0.0,
      }});

      const lapBase = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.055, 0.56), lapBaseMat);
      laptopGroup.add(lapBase);
      const lapKeys = new THREE.Mesh(new THREE.BoxGeometry(0.74, 0.015, 0.34), lapKeysMat);
      lapKeys.position.set(0, 0.032, -0.02);
      laptopGroup.add(lapKeys);

      const lapLidPivot = new THREE.Group();
      lapLidPivot.position.set(0, 0.026, -0.26);
      lapLidPivot.rotation.x = -0.34;
      laptopGroup.add(lapLidPivot);

      const lapLid = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.54, 0.04), lapBaseMat);
      lapLid.position.set(0, 0.27, 0);
      lapLidPivot.add(lapLid);
      const lapScreen = new THREE.Mesh(new THREE.PlaneGeometry(0.76, 0.44), lapScreenGlowMat);
      lapScreen.position.set(0, 0.27, 0.023);
      lapLidPivot.add(lapScreen);
      const lapBar = new THREE.Mesh(new THREE.PlaneGeometry(0.46, 0.055), lapScreenAccentMat);
      lapBar.position.set(-0.08, 0.36, 0.026);
      lapLidPivot.add(lapBar);

      // 2. Gold-rimmed magnifying glass prop for thinking/searching/screen_question/highlight_screen
      const magnifierGroup = new THREE.Group();
      magnifierGroup.position.set(0.58, 0.14, 0.92);
      magnifierGroup.scale.setScalar(0.001);
      magnifierGroup.visible = false;
      scene.add(magnifierGroup);

      const magGoldMat = new THREE.MeshStandardMaterial({{
        color: 0xf5b041,
        roughness: 0.28,
        metalness: 0.78,
        transparent: true,
        opacity: 0.0,
      }});
      const magHandleMat = new THREE.MeshStandardMaterial({{
        color: 0x3b2418,
        roughness: 0.55,
        metalness: 0.15,
        transparent: true,
        opacity: 0.0,
      }});
      const magLensMat = new THREE.MeshBasicMaterial({{
        color: 0x67e8f9,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
      }});
      const magRim = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.048, 12, 32), magGoldMat);
      magnifierGroup.add(magRim);
      const magLens = new THREE.Mesh(new THREE.CircleGeometry(0.245, 28), magLensMat);
      magnifierGroup.add(magLens);
      const magHandle = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.044, 0.38, 10), magHandleMat);
      magHandle.position.set(0.28, -0.32, 0);
      magHandle.rotation.z = 0.72;
      magnifierGroup.add(magHandle);

      // 3. Expanding warm-amber audio rings prop for "speaking"
      const audioRingsGroup = new THREE.Group();
      audioRingsGroup.position.set(0.0, 0.04, 0.18);
      audioRingsGroup.visible = false;
      scene.add(audioRingsGroup);

      const audioRingItems = [];
      for (let i = 0; i < 3; i++) {{
        const rMat = new THREE.MeshBasicMaterial({{
          color: i === 1 ? 0xfbbf24 : 0xff9a3c,
          transparent: true,
          opacity: 0.0,
        }});
        const rMesh = new THREE.Mesh(new THREE.TorusGeometry(0.92, 0.028, 12, 56), rMat);
        rMesh.rotation.x = Math.PI * 0.42;
        audioRingsGroup.add(rMesh);
        audioRingItems.push({{ mesh: rMesh, mat: rMat, offset: i / 3 }});
      }}

      const propWeights = {{
        laptop: 0.0,
        magnifier: 0.0,
        audioRings: 0.0,
      }};

      // Build sleeker procedural low-poly smiling 3D fox (fallback when GLB missing/fails)
      const foxGroup = new THREE.Group();
      foxGroup.visible = !GLB_URL;
      root.add(foxGroup);

      const cranium = new THREE.Mesh(new THREE.OctahedronGeometry(0.84, 1), matOrange);
      cranium.scale.set(1.12, 0.90, 0.86);
      foxGroup.add(cranium);

      // Forehead crest highlight
      const crest = new THREE.Mesh(new THREE.ConeGeometry(0.38, 0.56, 4), matAmber);
      crest.position.set(0, 0.39, 0.44);
      crest.rotation.x = Math.PI * 0.42;
      crest.rotation.y = Math.PI * 0.25;
      foxGroup.add(crest);

      // Sleeker tapered cream cheeks (#FFF3E6)
      const cheekL = new THREE.Mesh(new THREE.ConeGeometry(0.50, 0.78, 4), matCream);
      cheekL.position.set(-0.62, -0.19, 0.14);
      cheekL.rotation.set(0.16, 0.22, 1.38);
      foxGroup.add(cheekL);

      const cheekR = new THREE.Mesh(new THREE.ConeGeometry(0.50, 0.78, 4), matCream);
      cheekR.position.set(0.62, -0.19, 0.14);
      cheekR.rotation.set(0.16, -0.22, -1.38);
      foxGroup.add(cheekR);

      // Tapered snout
      const snout = new THREE.Mesh(new THREE.ConeGeometry(0.34, 0.90, 4), matAmber);
      snout.position.set(0, -0.15, 0.64);
      snout.rotation.x = Math.PI * 0.5;
      snout.rotation.y = Math.PI * 0.25;
      snout.scale.set(0.96, 1.0, 0.70);
      foxGroup.add(snout);

      // Articulated jaw for smooth RMS lip-sync
      const jawPivot = new THREE.Group();
      jawPivot.position.set(0, -0.26, 0.46);
      foxGroup.add(jawPivot);
      const jaw = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.11, 0.44), matCream);
      jaw.position.set(0, -0.055, 0.22);
      jawPivot.add(jaw);

      // Geometric nose
      const nose = new THREE.Mesh(new THREE.OctahedronGeometry(0.115, 0), matDark);
      nose.position.set(0, -0.09, 1.04);
      nose.scale.set(1.22, 0.82, 0.86);
      foxGroup.add(nose);

      // Expressive dark slate eyes with crisp white catchlights + amber bounce
      const eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.105, 12, 12), matDark);
      eyeL.position.set(-0.34, 0.10, 0.67);
      foxGroup.add(eyeL);
      const eyeR = new THREE.Mesh(new THREE.SphereGeometry(0.105, 12, 12), matDark);
      eyeR.position.set(0.34, 0.10, 0.67);
      foxGroup.add(eyeR);

      const glintL = new THREE.Mesh(new THREE.SphereGeometry(0.036, 8, 8), new THREE.MeshBasicMaterial({{ color: 0xffffff }}));
      glintL.position.set(-0.034, 0.034, 0.088);
      eyeL.add(glintL);
      const glintR = glintL.clone();
      eyeR.add(glintR);

      const bounceMat = new THREE.MeshBasicMaterial({{ color: 0xff9a3c }});
      const bounceL = new THREE.Mesh(new THREE.SphereGeometry(0.017, 6, 6), bounceMat);
      bounceL.position.set(0.034, -0.032, 0.09);
      eyeL.add(bounceL);
      const bounceR = bounceL.clone();
      eyeR.add(bounceR);

      // Sleek tapered ears with #FFF3E6 cream inner facets
      function makeEar(sign) {{
        const pivot = new THREE.Group();
        pivot.position.set(sign * 0.50, 0.50, -0.04);
        pivot.rotation.z = -sign * 0.24;
        const outer = new THREE.Mesh(new THREE.ConeGeometry(0.30, 0.98, 4), matOrange);
        outer.position.set(0, 0.48, 0);
        outer.rotation.y = Math.PI * 0.25;
        pivot.add(outer);
        const sideFacet = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.72, 3), matCopper);
        sideFacet.position.set(sign * 0.07, 0.34, -0.05);
        pivot.add(sideFacet);
        const inner = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.64, 3), matCream);
        inner.position.set(0, 0.36, 0.145);
        pivot.add(inner);
        return pivot;
      }}
      const earL = makeEar(-1);
      const earR = makeEar(1);
      foxGroup.add(earL, earR);

      // Load configured GLB model (with TripoSR vertex-color, normal, and orientation handling)
      let customGlb = null;
      if (GLB_URL && GLTFLoader) {{
        const loader = new GLTFLoader();
        loader.load(
          GLB_URL,
          (gltf) => {{
            const model = gltf.scene;
            let meshCount = 0;
            let vcCount = 0;
            model.traverse((child) => {{
              if (!child.isMesh) return;
              meshCount += 1;
              if (child.geometry && !child.geometry.attributes.normal) {{
                child.geometry.computeVertexNormals();
              }}
              const hasVertexColors = Boolean(
                child.geometry && child.geometry.attributes && child.geometry.attributes.color
              );
              const mats = Array.isArray(child.material) ? child.material : [child.material];
              for (const mat of mats) {{
                if (!mat) continue;
                if ("envMapIntensity" in mat) {{
                  mat.envMapIntensity = 0.65;
                }}
                if (hasVertexColors && !mat.map) {{
                  vcCount += 1;
                  mat.vertexColors = true;
                }}
                mat.needsUpdate = true;
              }}
            }});

            // TripoSR GLB meshes can export with ears along +X instead of +Y.
            const rawBox = new THREE.Box3().setFromObject(model);
            const rawSz = rawBox.getSize(new THREE.Vector3());
            if (rawSz.x > rawSz.y * 1.2 && rawSz.x > rawSz.z * 1.2) {{
              model.rotation.z = Math.PI / 2;
              model.updateMatrixWorld(true);
            }}

            const box = new THREE.Box3().setFromObject(model);
            const sz = box.getSize(new THREE.Vector3());
            const maxDim = Math.max(sz.x, sz.y, sz.z, 0.001);
            const sc = 2.05 / maxDim;
            model.scale.setScalar(sc);
            const center = box.getCenter(new THREE.Vector3());
            model.position.sub(center.multiplyScalar(sc));

            const modelHolder = new THREE.Group();
            modelHolder.add(model);
            foxGroup.visible = false;
            customGlb = modelHolder;
            root.add(modelHolder);
            console.info(
              "[FoxAvatar] smiley_fox.glb loaded successfully (meshes=" +
                meshCount +
                ", vertexColorMeshes=" +
                vcCount +
                ")"
            );
          }},
          undefined,
          (err) => {{
            console.error("[FoxAvatar] GLB load failed, using procedural fallback:", err);
            foxGroup.visible = true;
          }}
        );
      }} else if (GLB_URL) {{
        console.error("[FoxAvatar] GLTFLoader unavailable, using procedural fallback");
        foxGroup.visible = true;
      }}

      window.addEventListener("resize", () => {{
        const w = Math.max(1, window.innerWidth);
        const h = Math.max(1, window.innerHeight);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
      }});

      stateObj.threeActive = true;
      canvas.style.opacity = "1";
      c2d.style.opacity = "0";

      const BASE_YAW = -0.26;
      const anim = {{
        posY: 0.0,
        rotX: 0.0,
        rotY: BASE_YAW,
        rotZ: 0.0,
        scaleX: 1.0,
        scaleY: 1.0,
        scaleZ: 1.0,
        ringOpacity: 0.14,
        ringScale: 0.96,
      }};

      const clock = new THREE.Clock();
      function animate3d() {{
        const dt = Math.min(0.1, clock.getDelta());
        const t = clock.getElapsedTime();
        const st = getEffectiveState();
        const isDictating = st === "dictating";
        const isMagnifier = MAGNIFIER_STATES.has(st);
        const isSpeaking = st === "speaking";
        const rms = Math.max(0.0, Math.min(1.0, stateObj.displayRms || 0.0));

        let targetPosY = 0.0;
        let targetRotX = 0.0;
        let targetRotY = BASE_YAW;
        let targetRotZ = 0.0;
        let targetScaleX = 1.0;
        let targetScaleY = 1.0;
        let targetScaleZ = 1.0;
        let targetRingOpacity = 0.14;
        let targetRingScale = 0.96;

        if (st === "listening") {{
          // Attentive forward lean, turn toward screen center, pulsing Fox Amber halo
          targetRotX = 0.16;
          targetPosY = 0.05 + Math.sin(t * 3.4) * 0.025;
          targetRotY = BASE_YAW - 0.12 + Math.sin(t * 1.8) * 0.045;
          targetRotZ = Math.sin(t * 1.4) * 0.02;
          targetScaleX = 1.02;
          targetScaleY = 1.02 + Math.sin(t * 3.4) * 0.01;
          targetScaleZ = 1.02;
          targetRingOpacity = 0.58 + Math.sin(t * 4.8) * 0.28;
          targetRingScale = 1.06 + Math.sin(t * 4.8) * 0.10;
        }} else if (st === "follow_up") {{
          // Attentive forward lean with warm pulsing Fox Amber (#F07427) halo ring
          targetRotX = 0.14;
          targetPosY = 0.04 + Math.sin(t * 3.0) * 0.02;
          targetRotY = BASE_YAW - 0.08 + Math.sin(t * 1.6) * 0.05;
          targetRotZ = 0.04 + Math.sin(t * 1.8) * 0.025;
          targetScaleX = 1.015;
          targetScaleY = 1.015;
          targetScaleZ = 1.015;
          targetRingOpacity = 0.48 + Math.sin(t * 5.2) * 0.34;
          targetRingScale = 1.08 + Math.sin(t * 5.2) * 0.11;
        }} else if (isDictating) {{
          // Quick rhythmic micro-bounces simulating typing at the floating mini-laptop
          const typeBounce = Math.abs(Math.sin(t * 16.0));
          targetPosY = -0.02 + typeBounce * 0.045;
          targetRotX = 0.16 + Math.sin(t * 8.0) * 0.022;
          targetRotY = BASE_YAW - 0.04 + Math.sin(t * 5.2) * 0.035;
          targetRotZ = Math.sin(t * 10.5) * 0.028;
          targetScaleY = 1.0 + typeBounce * 0.028;
          targetScaleX = 1.0 - typeBounce * 0.012;
          targetScaleZ = 1.0 - typeBounce * 0.012;
          targetRingOpacity = 0.40 + typeBounce * 0.18;
          targetRingScale = 1.02 + typeBounce * 0.04;
        }} else if (isMagnifier) {{
          // Inquisitive slight head tilt while magnifying glass orbits and scans
          const p = 1.0 + Math.sin(t * 4.2) * 0.028;
          targetScaleX = p;
          targetScaleY = p;
          targetScaleZ = p;
          targetRotZ = 0.12 + Math.sin(t * 2.1) * 0.055;
          targetRotY = BASE_YAW + Math.sin(t * 1.8) * 0.18;
          targetRotX = 0.06;
          targetPosY = 0.02 + Math.sin(t * 3.0) * 0.024;
          targetRingOpacity = 0.44 + Math.sin(t * 4.0) * 0.16;
          targetRingScale = 1.02 + Math.sin(t * 4.0) * 0.06;
        }} else if (isSpeaking) {{
          // Lively vertical bounce + forward/back nod + squash-and-stretch driven by smoothed RMS
          const bounceWave = Math.abs(Math.sin(t * 7.6));
          const nodWave = Math.sin(t * 6.2);
          targetPosY = bounceWave * (0.035 + rms * 0.13);
          targetScaleY = 1.0 + rms * 0.095 + Math.sin(t * 7.6) * 0.018;
          const sxz = 1.0 - rms * 0.045 - Math.sin(t * 7.6) * 0.009;
          targetScaleX = sxz;
          targetScaleZ = sxz;
          targetRotY = BASE_YAW - 0.06 + Math.sin(t * 2.8) * 0.065;
          targetRotX = 0.03 + nodWave * (0.025 + rms * 0.055);
          targetRotZ = Math.sin(t * 4.2) * 0.02;
          targetRingOpacity = 0.38 + rms * 0.48;
          targetRingScale = 1.0 + rms * 0.14;
        }} else {{
          // Idle: gentle breathing scale, slow subtle ±5-7 deg sway, tiny float bob
          const breath = Math.sin(t * 1.9);
          targetScaleY = 1.0 + breath * 0.022;
          const sxz = 1.0 - breath * 0.011;
          targetScaleX = sxz;
          targetScaleZ = sxz;
          targetRotY = BASE_YAW + Math.sin(t * 0.85) * 0.105;
          targetRotZ = Math.sin(t * 0.7) * 0.022;
          targetPosY = Math.sin(t * 1.6) * 0.024;
          targetRotX = 0.0;
          targetRingOpacity = 0.10;
          targetRingScale = 0.94;
        }}

        const k = Math.min(1.0, dt * 10.0);
        anim.posY += (targetPosY - anim.posY) * k;
        anim.rotX += (targetRotX - anim.rotX) * k;
        anim.rotY += (targetRotY - anim.rotY) * k;
        anim.rotZ += (targetRotZ - anim.rotZ) * k;
        anim.scaleX += (targetScaleX - anim.scaleX) * k;
        anim.scaleY += (targetScaleY - anim.scaleY) * k;
        anim.scaleZ += (targetScaleZ - anim.scaleZ) * k;
        anim.ringOpacity += (targetRingOpacity - anim.ringOpacity) * k;
        anim.ringScale += (targetRingScale - anim.ringScale) * k;

        root.position.y = anim.posY;
        root.rotation.set(anim.rotX, anim.rotY, anim.rotZ);
        root.scale.set(anim.scaleX, anim.scaleY, anim.scaleZ);

        // Smooth prop fade/scale transitions
        const kp = Math.min(1.0, dt * 8.5);
        propWeights.laptop += ((isDictating ? 1.0 : 0.0) - propWeights.laptop) * kp;
        propWeights.magnifier += ((isMagnifier ? 1.0 : 0.0) - propWeights.magnifier) * kp;
        propWeights.audioRings += ((isSpeaking ? 1.0 : 0.0) - propWeights.audioRings) * kp;

        // Laptop prop update (cyan/amber screen pulse + typing micro-bob)
        const wl = propWeights.laptop;
        laptopGroup.visible = wl > 0.015;
        if (laptopGroup.visible) {{
          const sLap = 0.001 + wl * 0.96;
          laptopGroup.scale.setScalar(sLap);
          laptopGroup.position.set(0.0, -0.60 + Math.sin(t * 16.0) * 0.012, 0.96);
          laptopGroup.rotation.y = -0.14 + Math.sin(t * 2.2) * 0.06;
          lapBaseMat.opacity = wl * 0.98;
          lapKeysMat.opacity = wl * 0.95;
          const glowPulse = 0.5 + 0.5 * Math.sin(t * 6.5);
          lapScreenGlowMat.color.setHex(glowPulse > 0.35 ? 0x22d3ee : 0xff9a3c);
          lapScreenGlowMat.opacity = wl * (0.72 + glowPulse * 0.22);
          lapScreenAccentMat.opacity = wl * (0.65 + (1.0 - glowPulse) * 0.30);
        }}

        // Magnifying glass prop update (gentle orbit & scan)
        const wm = propWeights.magnifier;
        magnifierGroup.visible = wm > 0.015;
        if (magnifierGroup.visible) {{
          const sMag = 0.001 + wm * 1.0;
          magnifierGroup.scale.setScalar(sMag);
          magnifierGroup.position.set(
            Math.cos(t * 1.7) * 0.62,
            0.08 + Math.sin(t * 3.4) * 0.16,
            0.88 + Math.sin(t * 1.7) * 0.22
          );
          magnifierGroup.rotation.z = Math.sin(t * 2.4) * 0.18;
          magnifierGroup.rotation.y = -Math.cos(t * 1.7) * 0.28;
          magGoldMat.opacity = wm * 0.98;
          magHandleMat.opacity = wm * 0.96;
          magLensMat.opacity = wm * 0.30;
        }}

        // Expanding warm-amber audio rings update (speaking state)
        const wa = propWeights.audioRings;
        audioRingsGroup.visible = wa > 0.015;
        if (audioRingsGroup.visible) {{
          for (const item of audioRingItems) {{
            const phase = (t * 0.85 + item.offset) % 1.0;
            const ringScale = 0.82 + phase * (0.72 + rms * 0.34);
            item.mesh.scale.set(ringScale, ringScale, 1.0);
            item.mesh.position.y = (phase - 0.5) * 0.36;
            item.mat.opacity = wa * (1.0 - phase) * (0.42 + rms * 0.44);
          }}
        }}

        // Procedural fallback feature animations
        if (!customGlb) {{
          const earTilt = (st === "listening" || st === "follow_up") ? 0.12 + Math.sin(t * 6.0) * 0.035 : 0.24;
          earL.rotation.z = earTilt;
          earR.rotation.z = -earTilt;

          const eyeScaleY = stateObj.blinkPhase > 0 ? 0.14 : ((st === "listening" || st === "follow_up") ? 1.15 : 1.0);
          eyeL.scale.y = eyeScaleY;
          eyeR.scale.y = eyeScaleY;

          jawPivot.rotation.x = isSpeaking ? 0.06 + rms * 0.48 : 0.0;
        }}

        // Horizontal glow ring underneath the fox
        haloMat.color.setHex(
          (st === "listening" || st === "follow_up")
            ? 0xf07427
            : isDictating
              ? 0x22d3ee
              : isMagnifier
                ? 0xe86a2c
                : 0xff9a3c
        );
        haloMat.opacity = anim.ringOpacity;
        haloRing.scale.set(anim.ringScale, anim.ringScale, 1.0);

        renderer.render(scene, camera);
        requestAnimationFrame(animate3d);
      }}
      requestAnimationFrame(animate3d);
    }} catch (err) {{
      console.error("[FoxAvatar] Three.js initialization failed:", err);
      // Keep inline Canvas2D fox renderer active
    }}
  }}

  // Opportunistically load Three.js via importmap (never blocks or breaks offline)
  window.__FOX_GLB_URL = GLB_URL;
  window.__initFoxThree = initThree;
  const modScript = document.createElement("script");
  modScript.type = "module";
  modScript.textContent = `
    try {{
      const THREE = await import("three");
      let GLTFLoader = null;
      let RoomEnvironment = null;
      if (window.__FOX_GLB_URL) {{
        try {{
          ({{ GLTFLoader }} = await import("three/addons/loaders/GLTFLoader.js"));
        }} catch (e) {{
          console.error("[FoxAvatar] Failed to import GLTFLoader:", e);
        }}
      }}
      try {{
        ({{ RoomEnvironment }} = await import("three/addons/environments/RoomEnvironment.js"));
      }} catch (e) {{
        console.debug("[FoxAvatar] RoomEnvironment unavailable:", e);
      }}
      window.__initFoxThree && window.__initFoxThree(THREE, GLTFLoader, RoomEnvironment);
    }} catch (e) {{
      console.error("[FoxAvatar] Failed to import Three.js:", e);
    }}
  `;
  document.head.appendChild(modScript);
}})();
</script>
</body>
</html>
"""


class _QPainterFoxCanvas(QWidget):
    """Smooth 30 fps geometric smiling fox fallback rendered with ``QPainter``."""

    _TICK_INTERVAL_MS = 33  # ~30 fps

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._state: str = "idle"
        self._target_rms: float = 0.0
        self._display_rms: float = 0.0
        self._phase: float = 0.0
        self._blink_timer: float = 2.6
        self._blink_remaining: float = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(self._TICK_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        if self._timer.isActive():
            self._timer.stop()

    def set_state(self, state: str) -> None:
        self._state = normalize_avatar_state(state)
        self.update()

    def set_rms(self, rms: float) -> None:
        self._target_rms = clamp_rms(rms)

    def _tick(self) -> None:
        dt = self._TICK_INTERVAL_MS / 1000.0
        self._phase += dt

        # Softer exponential RMS attack/release easing (0.35 attack / 0.16 release per ~33ms)
        factor = _RMS_ATTACK_FACTOR if self._target_rms > self._display_rms else _RMS_RELEASE_FACTOR
        self._display_rms += (self._target_rms - self._display_rms) * factor

        # Gentle blink cycle
        self._blink_timer -= dt
        if self._blink_timer <= 0.0:
            self._blink_remaining = 0.16
            self._blink_timer = 3.1
        if self._blink_remaining > 0.0:
            self._blink_remaining = max(0.0, self._blink_remaining - dt)

        self.update()

    @staticmethod
    def _poly(
        painter: QPainter,
        pts: list[tuple[float, float]],
        color_hex: str,
        *,
        seam_width: float = 0.0,
        alpha: int | None = None,
    ) -> None:
        color = QColor(color_hex)
        if alpha is not None:
            color.setAlpha(alpha)
        painter.setBrush(QBrush(color))
        if seam_width > 0.0:
            pen = QPen(color, seam_width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        s = min(w, h) / 210.0
        t = self._phase
        st = self._state
        rms = self._display_rms

        is_mag = st in _MAGNIFIER_STATES
        if st == "speaking":
            bob = math.sin(t * 7.2) * (1.8 + rms * 2.5)
        elif st == "dictating":
            bob = abs(math.sin(t * 16.0)) * 2.4
        elif st in ("listening", "follow_up"):
            bob = math.sin(t * 3.0) * 2.2 - 2.0
        else:
            bob = math.sin(t * 2.0) * 2.6

        breathe = 1.0 + math.sin(t * 2.0) * 0.018 + (rms * 0.04 if st == "speaking" else 0.0)
        ear_lift = (
            4.5 + math.sin(t * 5.0) * 1.2
            if st in ("listening", "follow_up")
            else math.sin(t * 2.1) * 0.8
        )
        tilt_deg = (
            math.sin(t * 2.2) * 3.2
            if is_mag
            else math.sin(t * 1.7) * 1.6
            if st in ("listening", "follow_up")
            else math.sin(t * 0.9) * 0.8
        )

        painter.translate(w / 2.0, h / 2.0 + bob * s)
        painter.scale(s * breathe, s * breathe)

        # Floating shadow below the fox
        shadow = QRadialGradient(QPointF(0.0, 74.0), 42.0)
        shadow.setColorAt(0.0, QColor(20, 21, 26, 95))
        shadow.setColorAt(1.0, QColor(20, 21, 26, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(shadow))
        painter.drawEllipse(QRectF(-42.0, 64.0, 84.0, 20.0))

        # Ambient glow behind head
        if st in ("listening", "follow_up"):
            glow_radius = 72.0 + math.sin(t * 4.5) * 6.0
            glow_alpha = 90
        elif st == "speaking":
            glow_radius = 70.0 + rms * 16.0
            glow_alpha = int(min(180, 80 + rms * 75))
        elif is_mag or st == "dictating":
            glow_radius = 68.0
            glow_alpha = 78
        else:
            glow_radius = 64.0
            glow_alpha = 42

        glow = QRadialGradient(QPointF(0.0, 4.0), glow_radius)
        c_inner = QColor(_FOX_AMBER)
        c_inner.setAlpha(glow_alpha)
        c_mid = QColor(_FOX_PRIMARY)
        c_mid.setAlpha(int(glow_alpha * 0.45))
        c_outer = QColor(_FOX_PRIMARY)
        c_outer.setAlpha(0)
        glow.setColorAt(0.0, c_inner)
        glow.setColorAt(0.65, c_mid)
        glow.setColorAt(1.0, c_outer)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(
            QRectF(-glow_radius, 4.0 - glow_radius, glow_radius * 2.0, glow_radius * 2.0)
        )

        # State-specific halo rings
        if st == "listening":
            pulse = (t * 0.9) % 1.0
            ring_color = QColor(_FOX_AMBER)
            ring_color.setAlpha(int((1.0 - pulse) * 185))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring_color, 2.6))
            rad = 56.0 + pulse * 28.0
            painter.drawEllipse(QRectF(-rad, 6.0 - rad, rad * 2.0, rad * 2.0))
        elif st == "follow_up":
            pulse = 0.5 + 0.5 * math.sin(t * 5.0)
            ring_color = QColor("#F07427")
            ring_color.setAlpha(int(95 + pulse * 120))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring_color, 3.0 + pulse * 1.4))
            rad = 62.0 + pulse * 8.0
            painter.drawEllipse(QRectF(-rad, 6.0 - rad, rad * 2.0, rad * 2.0))
        elif is_mag:
            painter.save()
            painter.translate(0.0, 4.0)
            painter.rotate(t * 175.0)
            conical = QConicalGradient(QPointF(0.0, 0.0), 0.0)
            c_start = QColor(_FOX_COPPER)
            c_mid_p = QColor(_FOX_AMBER)
            c_end = QColor(_FOX_COPPER)
            c_end.setAlpha(20)
            conical.setColorAt(0.0, c_start)
            conical.setColorAt(0.5, c_mid_p)
            conical.setColorAt(1.0, c_end)
            pen = QPen(QBrush(conical), 4.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(pen)
            painter.drawArc(QRectF(-68.0, -68.0, 136.0, 136.0), 0, int(245 * 16))
            painter.restore()
        elif st == "dictating":
            lap_pen = QPen(QColor("#22D3EE"), 2.6)
            painter.setPen(lap_pen)
            painter.setBrush(QBrush(QColor(34, 211, 238, 52)))
            painter.drawRoundedRect(QRectF(-28.0, 36.0, 56.0, 30.0), 5.0, 5.0)
        elif st == "speaking":
            ring_color = QColor(_FOX_AMBER)
            ring_color.setAlpha(int(min(220, 72 + rms * 140)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring_color, 2.4 + rms * 2.2))
            rad = 62.0 + rms * 14.0
            painter.drawEllipse(QRectF(-rad, 6.0 - rad, rad * 2.0, rad * 2.0))

        painter.rotate(tilt_deg)

        # Seamless underfill silhouettes to eliminate subpixel facet seams
        self._poly(
            painter,
            [
                (-51.2, -70.4 - ear_lift),
                (-20.8, -30.4),
                (0.0, -38.4),
                (20.8, -30.4),
                (51.2, -70.4 - ear_lift),
                (51.2, -8.0),
                (64.0, 17.6),
                (40.0, 43.2),
                (0.0, 60.8),
                (-40.0, 43.2),
                (-64.0, 17.6),
                (-51.2, -8.0),
            ],
            _FOX_PRIMARY,
        )
        self._poly(
            painter,
            [
                (-64.0, 17.6),
                (-27.2, 10.4),
                (-12.0, 28.0),
                (12.0, 28.0),
                (27.2, 10.4),
                (64.0, 17.6),
                (40.0, 43.2),
                (0.0, 60.8),
                (-40.0, 43.2),
            ],
            "#F2E0CE",
        )

        # Left tapered ear with #FFF3E6 cream inner facet
        self._poly(
            painter,
            [(-51.2, -8.0), (-51.2, -70.4 - ear_lift), (-20.8, -30.4)],
            _FOX_PRIMARY,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(-51.2, -8.0), (-51.2, -70.4 - ear_lift), (-41.6, -16.0)],
            _FOX_COPPER,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(-51.2, -70.4 - ear_lift), (-20.8, -30.4), (-35.2, -22.4)],
            _FOX_AMBER,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(-44.0, -53.6 - ear_lift * 0.78), (-26.4, -28.0), (-41.6, -16.8)],
            _FOX_CREAM,
            seam_width=0.4,
        )

        # Right tapered ear with warm cream inner facet
        self._poly(
            painter,
            [(51.2, -8.0), (51.2, -70.4 - ear_lift), (20.8, -30.4)],
            _FOX_PRIMARY,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(51.2, -8.0), (51.2, -70.4 - ear_lift), (41.6, -16.0)],
            _FOX_COPPER,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(51.2, -70.4 - ear_lift), (20.8, -30.4), (35.2, -22.4)],
            "#F28A30",
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(44.0, -53.6 - ear_lift * 0.78), (26.4, -28.0), (41.6, -16.8)],
            "#F7E8D8",
            seam_width=0.4,
        )

        # Crown & forehead facets
        self._poly(painter, [(0.0, -38.4), (-20.8, -30.4), (0.0, -4.8)], _FOX_AMBER, seam_width=0.5)
        self._poly(painter, [(0.0, -38.4), (20.8, -30.4), (0.0, -4.8)], "#F2822E", seam_width=0.5)

        # Upper side face / brow facets
        self._poly(
            painter,
            [(-20.8, -30.4), (-51.2, -8.0), (-27.2, 10.4), (0.0, -4.8)],
            _FOX_PRIMARY,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(20.8, -30.4), (51.2, -8.0), (27.2, 10.4), (0.0, -4.8)],
            "#DF6028",
            seam_width=0.5,
        )

        # Outer temple facets
        self._poly(
            painter, [(-51.2, -8.0), (-64.0, 17.6), (-27.2, 10.4)], _FOX_COPPER, seam_width=0.5
        )
        self._poly(
            painter, [(51.2, -8.0), (64.0, 17.6), (27.2, 10.4)], "#C04329", seam_width=0.5
        )

        # Tapered nose bridge
        self._poly(
            painter,
            [(0.0, -4.8), (-27.2, 10.4), (-12.0, 28.0), (0.0, 21.6)],
            _FOX_AMBER,
            seam_width=0.5,
        )
        self._poly(
            painter,
            [(0.0, -4.8), (27.2, 10.4), (12.0, 28.0), (0.0, 21.6)],
            "#EF762C",
            seam_width=0.5,
        )

        # Warm cream cheeks & jaw (#FFF3E6)
        self._poly(
            painter, [(-64.0, 17.6), (-27.2, 10.4), (-12.0, 28.0)], _FOX_CREAM, seam_width=0.5
        )
        self._poly(
            painter, [(64.0, 17.6), (27.2, 10.4), (12.0, 28.0)], "#F6E6D6", seam_width=0.5
        )
        self._poly(
            painter, [(-64.0, 17.6), (-12.0, 28.0), (-40.0, 43.2)], "#F5E4D3", seam_width=0.5
        )
        self._poly(
            painter, [(64.0, 17.6), (12.0, 28.0), (40.0, 43.2)], "#ECD7C2", seam_width=0.5
        )
        self._poly(
            painter, [(-40.0, 43.2), (-12.0, 28.0), (0.0, 60.8)], "#E9D3BC", seam_width=0.5
        )
        self._poly(
            painter, [(40.0, 43.2), (12.0, 28.0), (0.0, 60.8)], "#DFC5AC", seam_width=0.5
        )
        self._poly(
            painter, [(-12.0, 28.0), (12.0, 28.0), (0.0, 60.8)], _FOX_CREAM, seam_width=0.5
        )
        self._poly(
            painter, [(-8.0, 35.2), (8.0, 35.2), (0.0, 56.8)], "#FFF9F2", alpha=140
        )

        # Expressive dark slate eyes (#14151A) with crisp white catchlights
        is_blinking = self._blink_remaining > 0.0
        happy_squint = st == "speaking" and rms > 0.38
        dark_pen = QPen(QColor(_FOX_DARK), 2.8)
        dark_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        ey = -1.6
        for ex in (-25.6, 25.6):
            if is_blinking:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(dark_pen)
                path = QPainterPath()
                path.moveTo(ex - 7.5, ey + 1.0)
                path.quadTo(ex, ey + 4.5, ex + 7.5, ey + 1.0)
                painter.drawPath(path)
            elif happy_squint:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(dark_pen)
                path = QPainterPath()
                path.moveTo(ex - 7.5, ey + 2.2)
                path.quadTo(ex, ey - 6.2, ex + 7.5, ey + 2.2)
                painter.drawPath(path)
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(_FOX_DARK)))
                eh = 7.4 if st == "listening" else 6.6
                painter.drawEllipse(QPointF(ex, ey), 6.6, eh)
                painter.setBrush(QBrush(QColor("#FFFFFF")))
                painter.drawEllipse(QPointF(ex - 2.2, ey - 2.4), 2.2, 2.2)
                amber_dot = QColor(_FOX_AMBER)
                amber_dot.setAlpha(230 if st in ("listening", "processing") else 180)
                painter.setBrush(QBrush(amber_dot))
                painter.drawEllipse(QPointF(ex + 2.3, ey + 2.4), 1.0, 1.0)

        # Geometric diamond nose
        self._poly(painter, [(0.0, 17.6), (-9.6, 25.6), (0.0, 33.2), (9.6, 25.6)], _FOX_DARK)
        self._poly(
            painter, [(0.0, 19.6), (-5.2, 23.6), (0.0, 24.4), (5.2, 23.6)], "#FFFFFF", alpha=72
        )

        # Minimalist smile / smooth RMS lip-sync jaw
        open_amt = min(12.5, rms * 16.5 + 1.0) if st == "speaking" else 0.0
        if open_amt > 1.5:
            mouth_path = QPainterPath()
            mouth_path.moveTo(-12.2, 37.8)
            mouth_path.quadTo(0.0, 40.6, 12.2, 37.8)
            mouth_path.quadTo(0.0, 41.8 + open_amt * 1.65, -12.2, 37.8)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#2A1513")))
            painter.drawPath(mouth_path)

            if open_amt > 2.8:
                painter.save()
                painter.setClipPath(mouth_path)
                painter.setBrush(QBrush(QColor(_FOX_PRIMARY)))
                painter.drawEllipse(
                    QPointF(0.0, 40.4 + open_amt * 0.68),
                    5.4,
                    min(4.8, open_amt * 0.36),
                )
                painter.restore()

            lip_pen = QPen(QColor(_FOX_DARK), 2.4)
            lip_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(lip_pen)
            lip_path = QPainterPath()
            lip_path.moveTo(-13.0, 37.4)
            lip_path.quadTo(0.0, 40.8, 13.0, 37.4)
            painter.drawPath(lip_path)
        else:
            smile_pen = QPen(QColor(_FOX_DARK), 2.8)
            smile_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            smile_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(smile_pen)
            smile_path = QPainterPath()
            smile_path.moveTo(0.0, 32.4)
            smile_path.lineTo(0.0, 38.0)
            smile_path.moveTo(-12.8, 38.8)
            smile_path.quadTo(-6.4, 45.2, 0.0, 38.0)
            smile_path.quadTo(6.4, 45.2, 12.8, 38.8)
            painter.drawPath(smile_path)

        painter.end()


class FoxAvatarWidget(QWidget):
    """Frameless, transparent, click-through floating Smiley Fox avatar."""

    def __init__(
        self,
        config: Any | None = None,
        parent: QWidget | None = None,
        *,
        force_fallback: bool = False,
        size: int = 210,
    ) -> None:
        if not _PYQT6_AVAILABLE:
            raise ImportError("PyQt6 is required to instantiate FoxAvatarWidget.")

        super().__init__(parent)

        self._size = max(64, int(size))
        self._enabled = bool(getattr(config, "enabled", True))
        self._roaming_enabled = bool(getattr(config, "screen_aware_roaming", True))
        if config is None:
            self._glb_path = DEFAULT_GLB_REL_PATH
        else:
            self._glb_path = str(getattr(config, "glb_path", DEFAULT_GLB_REL_PATH) or "").strip()
        self._resolved_glb_path: Path | None = resolve_glb_path(self._glb_path)
        self._state: str = "idle"
        self._rms: float = 0.0
        self._backend: str = "qpainter"
        self._web_view: Any | None = None
        self._web_profile: Any | None = None
        self._scheme_handler: Any | None = None
        self._web_ready: bool = False
        self._canvas: _QPainterFoxCanvas | None = None
        self._shut_down: bool = False
        self._alt_drag_mode: bool = False
        self._is_dragging: bool = False
        self._drag_offset: QPoint = QPoint(0, 0)
        self._idle_since: float = time.monotonic()
        self._next_idle_roam_delay: float = random.uniform(_IDLE_ROAM_MIN_S, _IDLE_ROAM_MAX_S)

        self.setWindowTitle("Smiley Fox Avatar")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet("background: transparent;")
        self.setFixedSize(self._size, self._size)

        self._pos_anim = QPropertyAnimation(self, b"pos", self)
        self._pos_anim.setDuration(_ROAM_ANIM_DURATION_MS)
        self._pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._roam_timer = QTimer(self)
        self._roam_timer.setInterval(_ROAM_TICK_MS)
        self._roam_timer.timeout.connect(self._on_roam_tick)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
        use_webengine = (not force_fallback) and (platform != "offscreen")

        if use_webengine and self._init_webengine_backend(layout):
            self._backend = "webengine"
        else:
            self._init_qpainter_backend(layout)
            self._backend = "qpainter"

        self.reposition()
        if self._enabled:
            if self._canvas is not None:
                self._canvas.start()
            if platform != "offscreen":
                self._roam_timer.start()
            self.show()
        else:
            self.hide()

    def _init_webengine_backend(self, layout: QVBoxLayout) -> bool:
        """Attempt to initialize ``QWebEngineView`` with transparent Three.js scene."""
        try:
            from PyQt6.QtCore import QBuffer, QIODevice
            from PyQt6.QtWebEngineCore import (
                QWebEnginePage,
                QWebEngineProfile,
                QWebEngineSettings,
                QWebEngineUrlRequestJob,
                QWebEngineUrlScheme,
                QWebEngineUrlSchemeHandler,
            )
            from PyQt6.QtWebEngineWidgets import QWebEngineView
        except Exception as exc:
            logger.info("PyQt6-WebEngine unavailable (%s); using QPainter fox fallback.", exc)
            return False

        try:

            class _FoxAssetSchemeHandler(QWebEngineUrlSchemeHandler):
                """Serves avatar HTML and local ``.glb`` model under ``smartflow://avatar/``."""

                def __init__(
                    self,
                    html_bytes: bytes,
                    glb_path: Path | None,
                    parent_obj: Any = None,
                ) -> None:
                    super().__init__(parent_obj)
                    self._html_bytes = html_bytes
                    self._glb_path = glb_path

                def requestStarted(self, job: QWebEngineUrlRequestJob) -> None:  # noqa: N802
                    req_path = job.requestUrl().path()
                    if req_path in ("/", "/index.html"):
                        buf = QBuffer(job)
                        buf.open(QIODevice.OpenModeFlag.WriteOnly)
                        buf.write(self._html_bytes)
                        buf.close()
                        buf.open(QIODevice.OpenModeFlag.ReadOnly)
                        job.reply(b"text/html; charset=utf-8", buf)
                        return
                    if req_path == "/smiley_fox.glb" and self._glb_path is not None:
                        try:
                            glb_bytes = self._glb_path.read_bytes()
                        except OSError as exc:
                            logger.error("Failed reading avatar GLB %s: %s", self._glb_path, exc)
                            job.fail(QWebEngineUrlRequestJob.Error.RequestFailed)
                            return
                        buf = QBuffer(job)
                        buf.open(QIODevice.OpenModeFlag.WriteOnly)
                        buf.write(glb_bytes)
                        buf.close()
                        buf.open(QIODevice.OpenModeFlag.ReadOnly)
                        job.reply(b"model/gltf-binary", buf)
                        return
                    job.fail(QWebEngineUrlRequestJob.Error.UrlNotFound)

            class _FoxWebEnginePage(QWebEnginePage):
                """Forwards WebEngine JS console messages into Python logging."""

                def javaScriptConsoleMessage(  # noqa: N802
                    self,
                    level: QWebEnginePage.JavaScriptConsoleMessageLevel,
                    message: str,
                    lineNumber: int,
                    sourceID: str,
                ) -> None:
                    if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                        logger.error(
                            "FoxAvatar WebEngine console error (%s:%s): %s",
                            sourceID,
                            lineNumber,
                            message,
                        )
                    elif level == QWebEnginePage.JavaScriptConsoleMessageLevel.WarningMessageLevel:
                        logger.warning(
                            "FoxAvatar WebEngine console warning (%s:%s): %s",
                            sourceID,
                            lineNumber,
                            message,
                        )
                    else:
                        logger.info("FoxAvatar WebEngine: %s", message)

            if self._glb_path and self._resolved_glb_path is None:
                logger.warning("Configured avatar glb_path not found: %s", self._glb_path)

            profile = QWebEngineProfile(self)
            view = QWebEngineView(self)
            view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            view.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
            view.setStyleSheet("background: transparent;")
            view.setFocusPolicy(Qt.FocusPolicy.NoFocus)

            page = _FoxWebEnginePage(profile, view)
            view.setPage(page)
            page.setBackgroundColor(QColor(0, 0, 0, 0))
            settings = page.settings()
            if settings is not None:
                settings.setAttribute(QWebEngineSettings.WebAttribute.ShowScrollBars, False)
                settings.setAttribute(
                    QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True
                )
                settings.setAttribute(
                    QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True
                )
                settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)

            view.loadFinished.connect(self._on_web_load_finished)

            scheme_registered = bool(QWebEngineUrlScheme.schemeByName(_AVATAR_URL_SCHEME).name())
            if scheme_registered:
                glb_url = _AVATAR_GLB_URL if self._resolved_glb_path is not None else ""
                html_bytes = _build_webengine_html(glb_url).encode("utf-8")
                handler = _FoxAssetSchemeHandler(html_bytes, self._resolved_glb_path, profile)
                profile.installUrlSchemeHandler(_AVATAR_URL_SCHEME, handler)
                self._scheme_handler = handler
                self._web_profile = profile
                view.setUrl(QUrl(_AVATAR_INDEX_URL))
            else:
                glb_url = (
                    QUrl.fromLocalFile(str(self._resolved_glb_path)).toString()
                    if self._resolved_glb_path is not None
                    else ""
                )
                base_url = (
                    QUrl.fromLocalFile(str(self._resolved_glb_path.parent) + "/")
                    if self._resolved_glb_path is not None
                    else QUrl("about:blank")
                )
                self._web_profile = profile
                view.setHtml(_build_webengine_html(glb_url), base_url)

            layout.addWidget(view)
            self._web_view = view
            logger.info(
                "FoxAvatarWidget initialized with WebEngine Three.js backend (glb=%s).",
                self._resolved_glb_path or "procedural-fallback",
            )
            return True
        except Exception as exc:
            logger.warning("QWebEngineView init failed (%s); using QPainter fox fallback.", exc)
            return False

    def _init_qpainter_backend(self, layout: QVBoxLayout) -> None:
        canvas = _QPainterFoxCanvas(self)
        canvas.set_state(self._state)
        canvas.set_rms(self._rms)
        layout.addWidget(canvas)
        self._canvas = canvas
        logger.info("FoxAvatarWidget initialized with QPainter geometric fox backend.")

    def _on_web_load_finished(self, ok: bool) -> None:
        if self._shut_down or self._web_view is None:
            return
        self._web_ready = bool(ok)
        _apply_win32_clickthrough(self)
        # Chromium may spawn RenderWidgetHostHWND slightly after loadFinished.
        QTimer.singleShot(250, lambda: (not self._shut_down) and _apply_win32_clickthrough(self))
        if self._web_ready:
            self._push_js_state()
            self._push_js_rms()

    def _push_js_state(self) -> None:
        if self._web_view is None or not self._web_ready or self._shut_down:
            return
        try:
            page = self._web_view.page()
            if page is not None:
                page.runJavaScript(
                    f"window.setFoxState && window.setFoxState({json.dumps(self._state)});"
                )
        except Exception as exc:
            logger.debug("Failed to push fox state to WebEngine: %s", exc)

    def _push_js_rms(self) -> None:
        if self._web_view is None or not self._web_ready or self._shut_down:
            return
        try:
            page = self._web_view.page()
            if page is not None:
                page.runJavaScript(f"window.setFoxRms && window.setFoxRms({self._rms:.4f});")
        except Exception as exc:
            logger.debug("Failed to push fox RMS to WebEngine: %s", exc)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        _set_win32_clickthrough(self, not self._alt_drag_mode)
        if self._canvas is not None and self._enabled and not self._shut_down:
            self._canvas.start()
        platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
        if (
            self._enabled
            and not self._shut_down
            and platform != "offscreen"
            and not self._roam_timer.isActive()
        ):
            self._roam_timer.start()

    def _set_alt_drag_mode(self, active: bool) -> None:
        flag = bool(active)
        if flag == self._alt_drag_mode:
            return
        self._alt_drag_mode = flag
        _set_win32_clickthrough(self, not flag)
        if flag:
            if self._pos_anim.state() == QAbstractAnimation.State.Running:
                self._pos_anim.stop()
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def _get_screen_and_dpr(self) -> tuple[QScreen | None, float]:
        screen: QScreen | None = None
        try:
            screen = QGuiApplication.screenAt(self.geometry().center())
        except Exception:
            screen = None
        if screen is None:
            try:
                screen = QGuiApplication.primaryScreen()
            except Exception:
                screen = None
        dpr = 1.0
        if screen is not None:
            try:
                dpr = float(screen.devicePixelRatio())
            except Exception:
                dpr = 1.0
        if dpr <= 0.0:
            dpr = 1.0
        return screen, dpr

    def _get_logical_work_area(self) -> tuple[int, int, int, int] | None:
        screen, dpr = self._get_screen_and_dpr()
        raw = get_work_area_rect()
        if raw is not None:
            wx, wy, ww, wh = raw
            return (
                int(round(wx / dpr)),
                int(round(wy / dpr)),
                max(1, int(round(ww / dpr))),
                max(1, int(round(wh / dpr))),
            )
        if screen is not None:
            g = screen.availableGeometry()
            return (int(g.x()), int(g.y()), max(1, int(g.width())), max(1, int(g.height())))
        return None

    def animate_to(self, x: int, y: int) -> None:
        """Smoothly glide the avatar window to ``(x, y)`` using OutCubic easing."""
        if self._shut_down:
            return
        target = QPoint(int(x), int(y))
        if target == self.pos():
            return
        self._pos_anim.stop()
        self._pos_anim.setStartValue(self.pos())
        self._pos_anim.setEndValue(target)
        self._pos_anim.start()

    def _on_roam_tick(self) -> None:
        if self._shut_down or not self._enabled or not self.isVisible():
            return

        if is_alt_key_pressed() or self._is_dragging:
            self._set_alt_drag_mode(True)
            return
        if self._alt_drag_mode:
            self._set_alt_drag_mode(False)

        if not self._roaming_enabled:
            return
        if self._pos_anim.state() == QAbstractAnimation.State.Running:
            return

        work_area = self._get_logical_work_area()
        if work_area is None:
            return
        _screen, dpr = self._get_screen_and_dpr()
        rect = self.geometry()
        avatar_rect = (int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height()))

        cursor_pos: tuple[int, int] | None = None
        raw_cursor = get_cursor_pos_win32()
        if raw_cursor is not None:
            cursor_pos = (
                int(round(raw_cursor[0] / dpr)),
                int(round(raw_cursor[1] / dpr)),
            )

        # 1. Cursor avoidance (50px margin)
        if cursor_pos is not None:
            cursor_target = compute_cursor_avoidance_target(
                avatar_rect,
                cursor_pos,
                work_area,
                margin=_CURSOR_AVOID_MARGIN_PX,
                edge_margin=_WORK_AREA_EDGE_MARGIN_PX,
            )
            if cursor_target is not None:
                self._idle_since = time.monotonic()
                self.animate_to(cursor_target[0], cursor_target[1])
                return

        # 2. Active text caret avoidance (90px margin)
        raw_caret = get_foreground_caret_screen_rect()
        if raw_caret is not None:
            caret_rect = (
                int(round(raw_caret[0] / dpr)),
                int(round(raw_caret[1] / dpr)),
                max(1, int(round(raw_caret[2] / dpr))),
                max(1, int(round(raw_caret[3] / dpr))),
            )
            caret_target = compute_caret_avoidance_target(
                avatar_rect,
                caret_rect,
                work_area,
                margin=_CARET_AVOID_MARGIN_PX,
                edge_margin=_WORK_AREA_EDGE_MARGIN_PX,
            )
            if caret_target is not None:
                self._idle_since = time.monotonic()
                self.animate_to(caret_target[0], caret_target[1])
                return

        # 3. Autonomous idle roaming along taskbar perch (20-35s interval)
        now = time.monotonic()
        if self._state == "idle" and (now - self._idle_since) >= self._next_idle_roam_delay:
            idle_target = compute_idle_roam_target(
                avatar_rect,
                work_area,
                cursor_pos=cursor_pos,
                cursor_safe_margin=_IDLE_ROAM_CURSOR_SAFE_PX,
                edge_margin=_WORK_AREA_EDGE_MARGIN_PX,
            )
            self._idle_since = now
            self._next_idle_roam_delay = random.uniform(_IDLE_ROAM_MIN_S, _IDLE_ROAM_MAX_S)
            if idle_target is not None:
                self.animate_to(idle_target[0], idle_target[1])

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and (bool(event.modifiers() & Qt.KeyboardModifier.AltModifier) or is_alt_key_pressed())
        ):
            self._pos_anim.stop()
            self._is_dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._is_dragging:
            desired = event.globalPosition().toPoint() - self._drag_offset
            work_area = self._get_logical_work_area()
            if work_area is not None:
                cx, cy = clamp_to_work_area(desired.x(), desired.y(), self._size, work_area, margin=0)
                self.move(cx, cy)
            else:
                self.move(desired)
            self._idle_since = time.monotonic()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._is_dragging and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging = False
            self._idle_since = time.monotonic()
            if is_alt_key_pressed():
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self._set_alt_drag_mode(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    @property
    def state(self) -> str:
        return self._state

    @property
    def rms(self) -> float:
        return self._rms

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def screen_aware_roaming(self) -> bool:
        return self._roaming_enabled

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def glb_path(self) -> str:
        return self._glb_path

    @property
    def resolved_glb_path(self) -> Path | None:
        return self._resolved_glb_path

    def set_state(self, state: str) -> None:
        """Update avatar animation state and active expressive Three.js prop."""
        normalized = normalize_avatar_state(state)
        if normalized != self._state:
            self._idle_since = time.monotonic()
            if normalized == "idle":
                self._next_idle_roam_delay = random.uniform(_IDLE_ROAM_MIN_S, _IDLE_ROAM_MAX_S)
        self._state = normalized
        if self._canvas is not None:
            self._canvas.set_state(normalized)
        self._push_js_state()

    def set_screen_aware_roaming(self, enabled: bool) -> None:
        """Enable or disable zero-token cursor/caret avoidance and idle roaming."""
        flag = bool(enabled)
        self._roaming_enabled = flag
        self._idle_since = time.monotonic()
        self._next_idle_roam_delay = random.uniform(_IDLE_ROAM_MIN_S, _IDLE_ROAM_MAX_S)
        if not flag and self._pos_anim.state() == QAbstractAnimation.State.Running:
            self._pos_anim.stop()

    def set_rms(self, rms: float) -> None:
        """Update live lip-sync RMS level clamped safely to ``[0.0, 1.0]``."""
        clamped = clamp_rms(rms)
        self._rms = clamped
        if self._canvas is not None:
            self._canvas.set_rms(clamped)
        self._push_js_rms()

    def set_enabled(self, enabled: bool) -> None:
        """Show or hide the floating avatar widget."""
        flag = bool(enabled)
        self._enabled = flag
        if self._shut_down:
            return
        if flag:
            self.reposition()
            if self._canvas is not None:
                self._canvas.start()
            platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
            if platform != "offscreen" and not self._roam_timer.isActive():
                self._roam_timer.start()
            self.show()
            _set_win32_clickthrough(self, not self._alt_drag_mode)
        else:
            self._roam_timer.stop()
            self._pos_anim.stop()
            if self._canvas is not None:
                self._canvas.stop()
            self.hide()

    def reposition(self, screen: QScreen | None = None) -> None:
        """Position the widget in the bottom-right corner above the taskbar."""
        target = screen
        if target is None:
            try:
                target = QGuiApplication.screenAt(QCursor.pos())
            except Exception:
                target = None
        if target is None:
            target = QGuiApplication.primaryScreen()
        if target is None:
            return
        geom = compute_avatar_geometry(target.availableGeometry(), size=self._size)
        self.setGeometry(geom)

    def clear(self) -> None:
        """Reset avatar to calm ``idle`` state with zero RMS."""
        self.set_state("idle")
        self.set_rms(0.0)

    def shutdown(self) -> None:
        """Stop animation timers and cleanly release any WebEngine resources."""
        if self._shut_down:
            return
        self._shut_down = True
        self._web_ready = False
        try:
            self._roam_timer.stop()
            self._pos_anim.stop()
        except Exception:
            pass
        if self._canvas is not None:
            self._canvas.stop()
        if self._web_view is not None:
            view = self._web_view
            self._web_view = None
            try:
                view.loadFinished.disconnect(self._on_web_load_finished)
            except Exception:
                pass
            try:
                view.stop()
                view.setHtml("")
                page = view.page()
                if page is not None:
                    page.deleteLater()
                view.deleteLater()
            except Exception as exc:
                logger.debug("Error during WebEngine cleanup: %s", exc)
        if self._web_profile is not None:
            profile = self._web_profile
            self._web_profile = None
            if self._scheme_handler is not None:
                handler = self._scheme_handler
                self._scheme_handler = None
                try:
                    profile.removeUrlSchemeHandler(handler)
                except Exception:
                    pass
                try:
                    handler.deleteLater()
                except Exception:
                    pass
            try:
                profile.deleteLater()
            except Exception:
                pass
        self.hide()


__all__ = [
    "DEFAULT_GLB_REL_PATH",
    "VALID_AVATAR_STATES",
    "clamp_rms",
    "normalize_avatar_state",
    "get_avatar_prop_for_state",
    "compute_avatar_geometry",
    "clamp_to_work_area",
    "compute_cursor_avoidance_target",
    "compute_caret_avoidance_target",
    "compute_idle_roam_target",
    "get_work_area_rect",
    "get_cursor_pos_win32",
    "get_foreground_caret_screen_rect",
    "is_alt_key_pressed",
    "resolve_glb_path",
    "register_avatar_url_scheme",
    "FoxAvatarWidget",
]
