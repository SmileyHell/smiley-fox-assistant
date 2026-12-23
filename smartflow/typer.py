"""Thread-safe clipboard-based text insertion."""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import logging
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from smartflow.config import TyperConfig

logger = logging.getLogger(__name__)

_MIN_PASTE_DELAY_MS = 60
_CLIPBOARD_WRITE_RETRIES = 5
_CLIPBOARD_RETRY_DELAY_S = 0.02
_OFFICE_RESTORE_DELAY_MS = 300
_DEFAULT_RESTORE_DELAY_MS = 150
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
_MODIFIER_KEY_NAMES: tuple[str, ...] = (
    "ctrl",
    "ctrl_l",
    "ctrl_r",
    "alt",
    "alt_l",
    "alt_r",
    "alt_gr",
    "shift",
    "shift_l",
    "shift_r",
    "cmd",
    "cmd_l",
    "cmd_r",
)


@dataclass(slots=True)
class _FallbackTyperConfig:
    """Default typer settings used when smartflow.config is not imported."""

    paste_delay_ms: int = 35
    restore_delay_ms: int = 150
    append_trailing_space: bool = True


def _build_default_config() -> TyperConfig | _FallbackTyperConfig:
    try:
        from smartflow.config import TyperConfig as ConfigClass

        return ConfigClass()
    except ImportError:
        return _FallbackTyperConfig()


def _default_clipboard_get() -> str:
    import pyperclip

    return pyperclip.paste()


def _default_clipboard_set(text: str) -> None:
    import pyperclip

    pyperclip.copy(text)


_MODIFIER_VKS: tuple[int, ...] = (
    0x11,  # VK_CONTROL
    0xA2,  # VK_LCONTROL
    0xA3,  # VK_RCONTROL
    0x12,  # VK_MENU (Alt)
    0xA4,  # VK_LMENU
    0xA5,  # VK_RMENU
    0x20,  # VK_SPACE
    0x10,  # VK_SHIFT
    0xA0,  # VK_LSHIFT
    0xA1,  # VK_RSHIFT
    0x5B,  # VK_LWIN
    0x5C,  # VK_RWIN
)


def wait_for_modifiers_released(
    timeout_s: float = 0.5,
    poll_interval_s: float = 0.01,
) -> bool:
    """Wait until hotkey modifiers (Ctrl/Alt/Space/Shift/Win) are released on Windows."""
    if sys.platform != "win32":
        return True
    try:
        user32 = ctypes.windll.user32
        get_key_state = user32.GetAsyncKeyState
    except Exception:
        return True

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    interval = max(0.002, float(poll_interval_s))
    while True:
        try:
            any_pressed = any(bool(get_key_state(vk) & 0x8000) for vk in _MODIFIER_VKS)
        except Exception:
            return True
        if not any_pressed:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            logger.debug("Timed out after %.2fs waiting for modifier keys to release", timeout_s)
            return False
        time.sleep(min(interval, remaining))


def _release_stuck_modifiers(controller: Any, key_enum: Any) -> None:
    """Release any modifier keys that may still be held from a global hotkey."""
    released_objs: list[Any] = []
    for name in _MODIFIER_KEY_NAMES:
        key_obj = getattr(key_enum, name, None)
        if key_obj is None or key_obj in released_objs:
            continue
        released_objs.append(key_obj)
        try:
            controller.release(key_obj)
        except Exception:
            logger.debug("Failed to release modifier %s", name, exc_info=True)
    logger.debug("Released %d modifier keys before paste", len(released_objs))


def _get_foreground_process_name() -> str:
    """Return the lowercase executable name of the foreground window on Windows, or ''."""
    if sys.platform != "win32":
        return ""
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                path = buf.value
                return path.rsplit("\\", 1)[-1].lower()
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return ""
    return ""


def _default_paste_trigger() -> None:
    from pynput.keyboard import Controller, Key

    wait_for_modifiers_released()
    controller = Controller()
    _release_stuck_modifiers(controller, Key)
    controller.press(Key.ctrl)
    try:
        controller.press("v")
        controller.release("v")
    finally:
        controller.release(Key.ctrl)


class ClipboardTyper:
    """Pastes dictated text via the system clipboard and restores prior contents."""

    def __init__(
        self,
        config: TyperConfig | None = None,
        clipboard_get: Callable[[], str] | None = None,
        clipboard_set: Callable[[str], None] | None = None,
        paste_trigger: Callable[[], None] | None = None,
    ) -> None:
        self.config = config if config is not None else _build_default_config()
        self._clipboard_get = clipboard_get or _default_clipboard_get
        self._clipboard_set = clipboard_set or _default_clipboard_set
        self._paste_trigger = paste_trigger or _default_paste_trigger
        self._lock = threading.RLock()
        self._history: deque[str] = deque(maxlen=10)
        self._history_lock = threading.Lock()

    def save_clipboard(self) -> tuple[bool, str | None]:
        """Thread-safely capture the current clipboard text for later restoration."""
        with self._lock:
            try:
                previous_clipboard = self._clipboard_get()
                logger.debug(
                    "ClipboardTyper: saved previous clipboard (%d chars)",
                    len(previous_clipboard) if previous_clipboard is not None else 0,
                )
                return True, previous_clipboard
            except Exception:
                logger.warning("ClipboardTyper: unable to read previous clipboard", exc_info=True)
                return False, None

    def _write_and_verify_clipboard(self, payload: str) -> bool:
        """Write payload to clipboard with retries and read-back verification."""
        for attempt in range(1, _CLIPBOARD_WRITE_RETRIES + 1):
            try:
                self._clipboard_set(payload)
                actual = self._clipboard_get()
                if actual == payload:
                    return True
                logger.debug(
                    "ClipboardTyper: clipboard verification mismatch on attempt %d/%d",
                    attempt,
                    _CLIPBOARD_WRITE_RETRIES,
                )
            except Exception:
                logger.debug(
                    "ClipboardTyper: clipboard write/read failed on attempt %d/%d",
                    attempt,
                    _CLIPBOARD_WRITE_RETRIES,
                    exc_info=True,
                )
            if attempt < _CLIPBOARD_WRITE_RETRIES:
                time.sleep(_CLIPBOARD_RETRY_DELAY_S)

        logger.error(
            "ClipboardTyper: failed to write and verify clipboard after %d attempts; aborting Ctrl+V",
            _CLIPBOARD_WRITE_RETRIES,
        )
        return False

    def paste_without_restore(
        self,
        text: str,
        *,
        record_history: bool = False,
        append_trailing_space: bool | None = None,
    ) -> bool:
        """Paste text via the clipboard without saving or restoring prior contents."""
        if not text or not text.strip():
            logger.debug("ClipboardTyper.paste_without_restore skipped empty text")
            return False

        should_append_space = (
            self.config.append_trailing_space
            if append_trailing_space is None
            else bool(append_trailing_space)
        )
        payload = text
        if should_append_space and not payload.endswith(" "):
            payload = f"{payload} "

        paste_delay_ms = max(int(self.config.paste_delay_ms), _MIN_PASTE_DELAY_MS)

        with self._lock:
            logger.info(
                "ClipboardTyper: pasting %d chars without restore (paste_delay_ms=%d)",
                len(payload),
                paste_delay_ms,
            )
            if not self._write_and_verify_clipboard(payload):
                return False
            logger.debug("ClipboardTyper: clipboard verified, sleeping %dms before paste", paste_delay_ms)
            time.sleep(paste_delay_ms / 1000.0)
            logger.debug("ClipboardTyper: triggering Ctrl+V paste")
            self._paste_trigger()

        if record_history:
            cleaned = text.strip()
            with self._history_lock:
                self._history.append(cleaned)

        return True

    def copy_verified(self, text: str) -> bool:
        """Write ``text`` to the clipboard with retries and read-back verification."""
        if not text:
            return False
        with self._lock:
            return self._write_and_verify_clipboard(text)

    def restore_clipboard(self, has_previous: bool, previous_clipboard: str | None) -> None:
        """Thread-safely restore a previously saved clipboard value with lock retries."""
        if not has_previous or previous_clipboard is None:
            return
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(1, 4):
                try:
                    self._clipboard_set(previous_clipboard)
                    logger.info("ClipboardTyper: restored previous clipboard")
                    return
                except Exception as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(_CLIPBOARD_RETRY_DELAY_S)
            if last_exc is not None:
                logger.warning(
                    "ClipboardTyper: failed to restore previous clipboard after 3 attempts: %s",
                    last_exc,
                )

    def type_text(self, text: str, record_history: bool = True) -> bool:
        """Paste text at the active cursor and restore the previous clipboard value."""
        if not text or not text.strip():
            logger.debug("ClipboardTyper.type_text skipped empty text")
            return False

        payload = text
        if self.config.append_trailing_space and not payload.endswith(" "):
            payload = f"{payload} "

        paste_delay_ms = max(int(self.config.paste_delay_ms), _MIN_PASTE_DELAY_MS)
        proc_name = _get_foreground_process_name()
        min_restore_ms = _OFFICE_RESTORE_DELAY_MS if proc_name in _OFFICE_PROCESS_NAMES else _DEFAULT_RESTORE_DELAY_MS
        restore_delay_ms = max(int(self.config.restore_delay_ms), min_restore_ms)

        with self._lock:
            logger.info(
                "ClipboardTyper: saving clipboard and pasting %d chars (paste_delay_ms=%d, restore_delay_ms=%d)",
                len(payload),
                paste_delay_ms,
                restore_delay_ms,
            )
            has_previous, previous_clipboard = self.save_clipboard()

            try:
                if not self._write_and_verify_clipboard(payload):
                    return False
                logger.debug("ClipboardTyper: clipboard verified, sleeping %dms before paste", paste_delay_ms)
                time.sleep(paste_delay_ms / 1000.0)
                logger.debug("ClipboardTyper: triggering Ctrl+V paste")
                self._paste_trigger()
                if restore_delay_ms > 0:
                    logger.debug("ClipboardTyper: sleeping %dms before restore", restore_delay_ms)
                    time.sleep(restore_delay_ms / 1000.0)
            except Exception:
                logger.exception("ClipboardTyper: error during clipboard paste")
                raise
            finally:
                self.restore_clipboard(has_previous, previous_clipboard)

        if record_history:
            cleaned = text.strip()
            with self._history_lock:
                self._history.append(cleaned)

        return True

    def get_history(self) -> list[str]:
        """Return up to the 10 most recent pasted dictations, newest first."""
        with self._history_lock:
            return list(reversed(self._history))

    def clear_history(self) -> None:
        """Remove all recorded dictation history entries."""
        with self._history_lock:
            self._history.clear()

    def retype_history_item(self, index: int) -> bool:
        """Re-paste the history item at ``index`` (0 = most recent) without recording it again."""
        if index < 0:
            return False
        with self._history_lock:
            if index >= len(self._history):
                return False
            item = self._history[-1 - index]
        return self.type_text(item, record_history=False)
