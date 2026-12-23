"""Configuration loading and Windows startup registry helpers for Smiley Fox Assistant."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows environments
    winreg = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv as _dotenv_load
except ImportError:  # pragma: no cover - fallback when python-dotenv is absent
    _dotenv_load = None

from smartflow.paths import get_app_dir

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"


VALID_INTELLIGENCE_MODES: tuple[str, ...] = ("balanced", "fast", "max")


@dataclass
class ModelsConfig:
    """Gemini model identifiers and hybrid intelligence settings."""

    router_model: str = "gemini-3.5-flash-lite"
    smart_model: str = "gemini-4-hydrogen"
    fallback_model: str = "gemini-3.8-flash"
    intelligence_mode: str = "balanced"
    dictation: str = "gemini-3.5-flash-lite"
    vision: str = "gemini-3.8-flash"
    live: str = "gemini-live-1"


@dataclass
class WhisperConfig:
    """Local faster-whisper transcription settings."""

    model_size: str = "small.en"
    device: str = "auto"
    compute_type: str = "int8"
    cpu_compute_type: str = "int8"
    language: str | None = "en"
    beam_size: int = 1
    condition_on_previous_text: bool = False
    vad_filter: bool = True
    vad_min_silence_ms: int = 350


@dataclass
class AudioConfig:
    """Microphone capture and voice-activity segmentation settings."""

    sample_rate: int = 16000
    channels: int = 1
    block_duration_ms: int = 100
    energy_threshold: float = 0.012
    silence_duration_s: float = 0.4
    min_speech_duration_s: float = 0.35
    max_utterance_duration_s: float = 15.0
    pre_roll_s: float = 0.3
    device_index: int | None = None


@dataclass
class HotkeysConfig:
    """Global hotkey bindings in pynput format."""

    toggle_listening: str = "<ctrl>+<alt>+<space>"
    screen_highlight: str = ""


@dataclass
class OverlayConfig:
    """On-screen highlight overlay, perimeter glow contour, and top-center status badge settings."""

    duration_seconds: float = 6.0
    fade_duration_ms: int = 800
    border_color: str = "#E86A2C"
    glow_color: str = "#FF9A3C"
    border_width: int = 3
    edge_glow_enabled: bool = True


@dataclass
class TyperConfig:
    """Clipboard paste-and-restore behavior settings."""

    paste_delay_ms: int = 35
    restore_delay_ms: int = 150
    append_trailing_space: bool = True
    smart_polish_dictation: bool = False


def validate_gemini_api_key(raw_key: str) -> tuple[bool, str, str]:
    """Validate and normalize a Gemini API key before persisting or using in HTTP headers.

    Returns ``(is_valid, cleaned_key, error_message)``.
    """
    cleaned = str(raw_key or "").strip()
    if not cleaned:
        return True, "", ""
    if "\n" in cleaned or "\r" in cleaned:
        return False, "", "Invalid API key: must not contain newlines."
    if any(ch.isspace() for ch in cleaned):
        return False, "", "Invalid API key: must not contain spaces."
    if len(cleaned) > 120:
        return False, "", "Invalid API key: must be 120 characters or fewer."
    if not all(33 <= ord(ch) <= 126 for ch in cleaned):
        return False, "", "Invalid API key: contains unsupported characters."
    return True, cleaned, ""


@dataclass
class UsageConfig:
    """Daily API usage database and timezone reset settings."""

    db_path: str = "smartflow_usage.db"
    reset_timezone: str = "America/Los_Angeles"


@dataclass
class CommandsConfig:
    """Local voice command configuration."""

    default_browser_url: str = "https://www.google.com"
    custom_aliases: dict[str, str] = field(default_factory=dict)


@dataclass
class ConversationConfig:
    """Rolling memory and follow-up conversation window settings."""

    follow_up_mode: bool = True
    follow_up_window_seconds: float = 5.0
    memory_max_turns: int = 5
    memory_ttl_seconds: float = 90.0


@dataclass
class TTSConfig:
    """Local Piper text-to-speech and feedback chime settings."""

    voice_mode: str = "hybrid_piper"
    model_name: str = "en_US-lessac-medium"
    models_dir: str = "models/piper"
    length_scale: float = 0.82
    chimes_enabled: bool = True


@dataclass
class LoggingConfig:
    """Application logging configuration."""

    log_file: str = "smartflow.log"
    level: str = "INFO"


@dataclass
class AvatarConfig:
    """Deprecated 3D Fox avatar settings kept for backward-compatible config.json parsing."""

    enabled: bool = True
    glb_path: str = "assets/smiley_fox.glb"
    screen_aware_roaming: bool = True


@dataclass
class AppConfig:
    """Top-level Smiley Fox Assistant runtime configuration."""

    models: ModelsConfig = field(default_factory=ModelsConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    typer: TyperConfig = field(default_factory=TyperConfig)
    usage: UsageConfig = field(default_factory=UsageConfig)
    commands: CommandsConfig = field(default_factory=CommandsConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    avatar: AvatarConfig = field(default_factory=AvatarConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    gemini_api_key: str = ""
    config_path: Path | None = None


def _sanitize_custom_aliases(raw: Any) -> dict[str, str]:
    """Normalize user-defined phrase -> target alias mappings from config.json."""
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            continue
        k = " ".join(key.strip().lower().split())
        v = val.strip()
        if k and v:
            cleaned[k] = v
    return cleaned


def _build_section(cls: type[T], raw: Any) -> T:
    """Instantiate a config dataclass using known keys from `raw` with defaults."""
    if not isinstance(raw, dict):
        return cls()
    valid_names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in raw.items() if k in valid_names}
    if cls is CommandsConfig and "custom_aliases" in kwargs:
        kwargs["custom_aliases"] = _sanitize_custom_aliases(kwargs["custom_aliases"])
    if cls is ModelsConfig:
        if "router_model" not in kwargs and isinstance(kwargs.get("dictation"), str) and kwargs["dictation"].strip():
            kwargs["router_model"] = kwargs["dictation"].strip()
        if "smart_model" not in kwargs:
            vis = kwargs.get("vision")
            if isinstance(vis, str) and vis.strip() and vis.strip() != "gemini-3.8-flash":
                kwargs["smart_model"] = vis.strip()
        mode = str(kwargs.get("intelligence_mode", "balanced") or "balanced").strip().lower()
        kwargs["intelligence_mode"] = mode if mode in VALID_INTELLIGENCE_MODES else "balanced"
        for field_name, default_val in (
            ("router_model", "gemini-3.5-flash-lite"),
            ("smart_model", "gemini-4-hydrogen"),
            ("fallback_model", "gemini-3.8-flash"),
        ):
            if field_name in kwargs:
                cleaned = str(kwargs[field_name] or "").strip()
                kwargs[field_name] = cleaned or default_val
    return cls(**kwargs)


def _fallback_load_dotenv(env_file: Path) -> None:
    """Minimal .env parser used when python-dotenv is not installed."""
    try:
        content = env_file.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("Failed to read .env file %s: %s", env_file, exc)
        return

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _resolve_existing_file(
    explicit_path: str | Path | None, default_name: str
) -> Path | None:
    """Resolve an explicit path or locate `default_name` in app dir / cwd."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None

    search_dirs = (
        (get_app_dir(), Path.cwd())
        if getattr(sys, "frozen", False)
        else (Path.cwd(), get_app_dir())
    )
    for base_dir in search_dirs:
        candidate = base_dir / default_name
        if candidate.is_file():
            return candidate
    return None


def load_config(
    config_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> AppConfig:
    """Load Smiley Fox Assistant configuration from `.env` and `config.json` with safe defaults."""
    resolved_env = _resolve_existing_file(env_path, ".env")
    if resolved_env is not None:
        if _dotenv_load is not None:
            _dotenv_load(dotenv_path=resolved_env, override=False)
        else:
            _fallback_load_dotenv(resolved_env)

    resolved_config = _resolve_existing_file(config_path, "config.json")
    raw_data: dict[str, Any] = {}
    if resolved_config is not None:
        try:
            loaded = json.loads(resolved_config.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                raw_data = loaded
            else:
                logger.warning(
                    "Config file %s did not contain a JSON object; using defaults.",
                    resolved_config,
                )
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Failed to load config file %s (%s); using defaults.",
                resolved_config,
                exc,
            )

    env_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    api_section = raw_data.get("api") if isinstance(raw_data.get("api"), dict) else {}
    cfg_api_key = str(
        api_section.get("gemini_api_key", "") or raw_data.get("gemini_api_key", "") or ""
    ).strip()
    raw_gemini_key = env_api_key or cfg_api_key
    is_valid_key, gemini_api_key, key_err = validate_gemini_api_key(raw_gemini_key)
    if not is_valid_key:
        logger.warning("Ignoring invalid GEMINI_API_KEY at startup (%s); running in local mode.", key_err)
        gemini_api_key = ""

    return AppConfig(
        models=_build_section(ModelsConfig, raw_data.get("models")),
        whisper=_build_section(WhisperConfig, raw_data.get("whisper")),
        audio=_build_section(AudioConfig, raw_data.get("audio")),
        hotkeys=_build_section(HotkeysConfig, raw_data.get("hotkeys")),
        overlay=_build_section(OverlayConfig, raw_data.get("overlay")),
        typer=_build_section(TyperConfig, raw_data.get("typer")),
        usage=_build_section(UsageConfig, raw_data.get("usage")),
        commands=_build_section(CommandsConfig, raw_data.get("commands")),
        conversation=_build_section(ConversationConfig, raw_data.get("conversation")),
        tts=_build_section(TTSConfig, raw_data.get("tts")),
        avatar=_build_section(AvatarConfig, raw_data.get("avatar")),
        logging=_build_section(LoggingConfig, raw_data.get("logging")),
        gemini_api_key=gemini_api_key,
        config_path=resolved_config,
    )


def save_config_updates(
    config_path: Path | None,
    updates: dict[str, dict[str, Any]],
) -> bool:
    """Merge nested section updates into `config.json` and save pretty-printed UTF-8 JSON."""
    target_path = Path(config_path) if config_path is not None else (get_app_dir() / "config.json")
    data: dict[str, Any] = {}
    if target_path.is_file():
        try:
            loaded = json.loads(target_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read existing config %s before saving: %s", target_path, exc)

    for section, values in updates.items():
        if not isinstance(values, dict):
            continue
        existing = data.get(section)
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged.update(values)
        data[section] = merged

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return True
    except OSError as exc:
        logger.warning("Failed to save config updates to %s: %s", target_path, exc)
        return False


def is_autostart_enabled(app_name: str = "Smiley Fox Assistant") -> bool:
    """Return True if `app_name` is registered in HKCU Run autostart."""
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH, 0, winreg.KEY_READ
        ) as key:
            value, _ = winreg.QueryValueEx(key, app_name)
            return bool(value)
    except (FileNotFoundError, OSError):
        return False


def set_autostart(
    enabled: bool,
    app_name: str = "Smiley Fox Assistant",
    command: str | None = None,
) -> bool:
    """Enable or disable HKCU Run autostart for `app_name`."""
    if winreg is None:
        return False
    try:
        if enabled:
            if command is not None:
                cmd = command
            elif getattr(sys, "frozen", False):
                cmd = f'"{sys.executable}"'
            else:
                cmd = f'"{sys.executable}" -m smartflow'
            try:
                key_ctx = winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE
                )
            except FileNotFoundError:
                key_ctx = winreg.CreateKey(winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH)
            with key_ctx as key:
                winreg.SetValueEx(key, app_name, 0, winreg.REG_SZ, cmd)
            return True

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE
        ) as key:
            try:
                winreg.DeleteValue(key, app_name)
            except FileNotFoundError:
                pass
        return True
    except OSError as exc:
        logger.warning("Failed to update autostart entry %s: %s", app_name, exc)
        return False
