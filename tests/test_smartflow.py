"""Comprehensive unit tests for SmartFlow modules (headless, zero external dependencies)."""

from __future__ import annotations

import json
import logging
import os
import struct
import sys
import tempfile
import threading
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from smartflow.audio_engine import (
    AudioEngine,
    _UtteranceSegmenter,
    is_hallucination_or_empty_transcript,
    should_skip_utterance_audio,
)
from smartflow.commands import (
    ALLOWED_ACTION_TYPES,
    ActionStep,
    CommandResult,
    CommandRouter,
    StartMenuAppIndex,
    format_unmapped_command_hint,
    is_barge_in_stop,
    is_browser_window_title,
    is_fast_screen_question,
    is_highlight_intent,
    strip_search_wrapper,
)
from smartflow.config import (
    AppConfig,
    AudioConfig,
    AvatarConfig,
    HotkeysConfig,
    ModelsConfig,
    OverlayConfig,
    TTSConfig,
    TyperConfig,
    WhisperConfig,
    _resolve_existing_file,
    is_autostart_enabled,
    load_config,
    save_config_updates,
    set_autostart,
)
from smartflow.fox_avatar import (
    DEFAULT_GLB_REL_PATH,
    FoxAvatarWidget,
    _QPainterFoxCanvas,
    _build_webengine_html,
    clamp_rms,
    clamp_to_work_area,
    compute_avatar_geometry,
    compute_caret_avoidance_target,
    compute_cursor_avoidance_target,
    compute_idle_roam_target,
    get_avatar_prop_for_state,
    normalize_avatar_state,
    resolve_glb_path,
)
from smartflow.gui import SmartFlowWindow
from smartflow.llm_client import (
    ALLOWED_COMMAND_IDS,
    CLIPBOARD_ACTION_JSON_SCHEMA,
    INTENT_JSON_SCHEMA,
    VALID_INTENTS,
    ClipboardActionResult,
    GeminiClient,
    GeminiLiveProviderStub,
    HighlightResult,
    IntentResult,
    detect_app_tone,
    normalize_dictation_formatting,
    parse_highlight_response,
    parse_intent_response,
    sanitize_action_steps,
)
from smartflow.main import (
    SmartFlowApp,
    _create_tray_icon,
    _encode_jpeg_from_rgb,
    _log_perf_metrics,
    capture_active_monitor,
    configure_logging,
    match_qscreen_for_monitor,
)
from smartflow.overlay import (
    EdgeGlowOverlay,
    LogicalBox,
    SubtitleHUD,
    monitor_rect_to_logical_geometry,
    normalized_to_logical_box,
    physical_to_logical_rect,
)
from smartflow.paths import get_app_dir, get_resource_path
from smartflow.tts import PiperTTS
from smartflow.typer import ClipboardTyper, _default_paste_trigger
import smartflow.usage_tracker as usage_tracker_mod
from smartflow.usage_tracker import UsageTracker


class TestConfig(unittest.TestCase):
    """Tests for configuration loading and Windows Run autostart registry helpers."""

    def test_load_config_defaults_when_files_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_cfg = Path(tmpdir) / "missing_config.json"
            missing_env = Path(tmpdir) / "missing.env"
            env_without_key = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
            with patch.dict(os.environ, env_without_key, clear=True):
                cfg = load_config(config_path=missing_cfg, env_path=missing_env)

        self.assertIsNone(cfg.config_path)
        self.assertEqual(cfg.gemini_api_key, "")
        self.assertEqual(cfg.models.dictation, "gemini-3.5-flash-lite")
        self.assertEqual(cfg.models.vision, "gemini-3.8-flash")
        self.assertEqual(cfg.models.live, "gemini-live-1")
        self.assertTrue(cfg.whisper.vad_filter)
        self.assertEqual(cfg.whisper.compute_type, "int8")
        self.assertEqual(cfg.overlay.duration_seconds, 6.0)
        self.assertEqual(cfg.overlay.border_color, "#E86A2C")
        self.assertEqual(cfg.overlay.glow_color, "#FF9A3C")
        self.assertAlmostEqual(cfg.audio.min_speech_duration_s, 0.35)
        self.assertEqual(cfg.avatar, AvatarConfig(enabled=True, glb_path="assets/smiley_fox.glb"))
        self.assertEqual(cfg.usage.reset_timezone, "America/Los_Angeles")
        self.assertEqual(cfg.commands.default_browser_url, "https://www.google.com")
        self.assertEqual(cfg.hotkeys.toggle_listening, "<ctrl>+<alt>+<space>")
        self.assertEqual(cfg.hotkeys.screen_highlight, "")
        self.assertEqual(cfg.tts, TTSConfig())
        self.assertEqual(cfg.tts.voice_mode, "hybrid_piper")
        self.assertEqual(cfg.tts.model_name, "en_US-lessac-medium")
        self.assertEqual(cfg.tts.models_dir, "models/piper")
        self.assertAlmostEqual(cfg.tts.length_scale, 0.82)
        self.assertTrue(cfg.tts.chimes_enabled)
        self.assertEqual(cfg.avatar.glb_path, "assets/smiley_fox.glb")
        self.assertEqual(cfg.logging.log_file, "smartflow.log")
        self.assertEqual(cfg.logging.level, "INFO")

    def test_load_config_with_env_and_json_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            env_file = tmp_path / ".env"
            env_file.write_text('GEMINI_API_KEY="dummy_test_value_123"\n', encoding="utf-8")

            cfg_file = tmp_path / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "whisper": {"model_size": "base.en", "beam_size": 2},
                        "overlay": {"duration_seconds": 7.5},
                        "commands": {"default_browser_url": "https://example.com"},
                        "logging": {"log_file": "custom.log", "level": "DEBUG"},
                    }
                ),
                encoding="utf-8",
            )

            env_without_key = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
            with patch.dict(os.environ, env_without_key, clear=True):
                cfg = load_config(config_path=cfg_file, env_path=env_file)

        self.assertEqual(cfg.config_path, cfg_file)
        self.assertEqual(cfg.gemini_api_key, "dummy_test_value_123")
        self.assertEqual(cfg.whisper.model_size, "base.en")
        self.assertEqual(cfg.whisper.beam_size, 2)
        self.assertTrue(cfg.whisper.vad_filter)  # default preserved
        self.assertEqual(cfg.overlay.duration_seconds, 7.5)
        self.assertEqual(cfg.commands.default_browser_url, "https://example.com")
        self.assertEqual(cfg.logging.log_file, "custom.log")
        self.assertEqual(cfg.logging.level, "DEBUG")

    def test_project_config_json_disables_screen_highlight_and_sets_logging(self) -> None:
        project_cfg = Path(__file__).resolve().parent.parent / "config.json"
        cfg = load_config(config_path=project_cfg)
        self.assertEqual(cfg.hotkeys.toggle_listening, "<ctrl>+<alt>+<space>")
        self.assertEqual(cfg.hotkeys.screen_highlight, "")
        self.assertEqual(cfg.tts.voice_mode, "hybrid_piper")
        self.assertEqual(cfg.tts.model_name, "en_US-lessac-medium")
        self.assertEqual(cfg.tts.models_dir, "models/piper")
        self.assertAlmostEqual(cfg.tts.length_scale, 0.82)
        self.assertTrue(cfg.tts.chimes_enabled)
        self.assertEqual(cfg.avatar.glb_path, "assets/smiley_fox.glb")
        self.assertEqual(cfg.logging.log_file, "smartflow.log")
        self.assertEqual(cfg.logging.level, "INFO")

    def test_load_config_tts_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = Path(tmpdir) / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "tts": {
                            "voice_mode": "silent",
                            "length_scale": 1.05,
                            "chimes_enabled": False,
                        }
                    }
                ),
                encoding="utf-8",
            )
            env_file = Path(tmpdir) / "missing.env"
            cfg = load_config(config_path=cfg_file, env_path=env_file)

        self.assertEqual(cfg.tts.voice_mode, "silent")
        self.assertEqual(cfg.tts.model_name, "en_US-lessac-medium")  # default preserved
        self.assertEqual(cfg.tts.models_dir, "models/piper")  # default preserved
        self.assertAlmostEqual(cfg.tts.length_scale, 1.05)
        self.assertFalse(cfg.tts.chimes_enabled)

    def test_overlay_edge_glow_default_and_save_config_updates(self) -> None:
        self.assertTrue(OverlayConfig().edge_glow_enabled)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg_path.write_text(
                json.dumps({"audio": {"sample_rate": 16000, "energy_threshold": 0.0045}}),
                encoding="utf-8",
            )
            ok = save_config_updates(
                cfg_path,
                {
                    "audio": {"energy_threshold": 0.015},
                    "overlay": {"edge_glow_enabled": False},
                },
            )
            self.assertTrue(ok)
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["audio"]["sample_rate"], 16000)
            self.assertAlmostEqual(saved["audio"]["energy_threshold"], 0.015)
            self.assertFalse(saved["overlay"]["edge_glow_enabled"])

    def test_is_autostart_enabled_with_mocked_winreg(self) -> None:
        mock_winreg = MagicMock()
        mock_winreg.HKEY_CURRENT_USER = 0x80000001
        mock_winreg.KEY_READ = 0x20019

        key_ctx = MagicMock()
        key_ctx.__enter__.return_value = "handle"
        mock_winreg.OpenKey.return_value = key_ctx
        mock_winreg.QueryValueEx.return_value = ('"python.exe" -m smartflow', 1)

        with patch("smartflow.config.winreg", mock_winreg):
            self.assertTrue(is_autostart_enabled())
            mock_winreg.OpenKey.assert_called_once_with(
                mock_winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Run",
                0,
                mock_winreg.KEY_READ,
            )
            mock_winreg.QueryValueEx.assert_called_once_with("handle", "Smiley Fox Assistant")

        mock_winreg.QueryValueEx.side_effect = FileNotFoundError()
        with patch("smartflow.config.winreg", mock_winreg):
            self.assertFalse(is_autostart_enabled("Smiley Fox Assistant"))

    def test_set_autostart_enable_and_disable_with_mocked_winreg(self) -> None:
        mock_winreg = MagicMock()
        mock_winreg.HKEY_CURRENT_USER = 0x80000001
        mock_winreg.KEY_SET_VALUE = 0x0002
        mock_winreg.REG_SZ = 1

        key_ctx = MagicMock()
        key_ctx.__enter__.return_value = "write_handle"
        mock_winreg.OpenKey.return_value = key_ctx

        with patch("smartflow.config.winreg", mock_winreg):
            enabled_ok = set_autostart(True, command='"C:\\app.exe" -m smartflow')
            self.assertTrue(enabled_ok)
            mock_winreg.SetValueEx.assert_called_once_with(
                "write_handle",
                "Smiley Fox Assistant",
                0,
                mock_winreg.REG_SZ,
                '"C:\\app.exe" -m smartflow',
            )

            disabled_ok = set_autostart(False)
            self.assertTrue(disabled_ok)
            mock_winreg.DeleteValue.assert_called_once_with("write_handle", "Smiley Fox Assistant")


class TestUsageTracker(unittest.TestCase):
    """Tests for daily SQLite API usage tracking and Pacific midnight resets."""

    def test_record_call_counts_and_totals(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "usage.db"
            tracker = UsageTracker(db_path=db_path, timezone_name="America/Los_Angeles")
            try:
                self.assertEqual(tracker.get_total_today(), 0)
                self.assertEqual(tracker.get_today_counts(), {})

                self.assertEqual(tracker.record_call("gemini-3.5-flash-lite"), 1)
                self.assertEqual(tracker.record_call("gemini-3.5-flash-lite", count=2), 3)
                self.assertEqual(tracker.record_call("gemini-3.8-flash"), 1)

                self.assertEqual(
                    tracker.get_today_counts(),
                    {"gemini-3.5-flash-lite": 3, "gemini-3.8-flash": 1},
                )
                self.assertEqual(tracker.get_total_today(), 4)
                self.assertIn("4 total", tracker.format_summary())
            finally:
                tracker.close()

    def test_midnight_reset_america_los_angeles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "usage_midnight.db"
            tracker = UsageTracker(db_path=db_path, timezone_name="America/Los_Angeles")
            try:
                # Verify PST (winter, UTC-8) and PDT (summer, UTC-7) midnight boundaries
                self.assertEqual(
                    tracker.current_day_key(datetime(2026, 1, 15, 7, 59, 59, tzinfo=timezone.utc)),
                    "2026-01-14",
                )
                self.assertEqual(
                    tracker.current_day_key(datetime(2026, 1, 15, 8, 0, 0, tzinfo=timezone.utc)),
                    "2026-01-15",
                )
                self.assertEqual(
                    tracker.current_day_key(datetime(2026, 7, 15, 6, 59, 59, tzinfo=timezone.utc)),
                    "2026-07-14",
                )
                self.assertEqual(
                    tracker.current_day_key(datetime(2026, 7, 15, 7, 0, 0, tzinfo=timezone.utc)),
                    "2026-07-15",
                )

                current_utc = [datetime(2026, 7, 15, 6, 59, 30, tzinfo=timezone.utc)]

                class _FakeDateTime(datetime):
                    @classmethod
                    def now(cls, tz=None):
                        if tz is None:
                            return current_utc[0].replace(tzinfo=None)
                        return current_utc[0].astimezone(tz)

                with patch.object(usage_tracker_mod, "datetime", _FakeDateTime):
                    tracker.record_call("gemini-3.5-flash-lite", count=3)
                    self.assertEqual(tracker.get_total_today(), 3)
                    self.assertEqual(tracker.get_today_counts(), {"gemini-3.5-flash-lite": 3})

                    # Cross 00:00 America/Los_Angeles (07:00 UTC during PDT)
                    current_utc[0] = datetime(2026, 7, 15, 7, 0, 0, tzinfo=timezone.utc)
                    self.assertEqual(tracker.get_total_today(), 0)
                    self.assertEqual(tracker.get_today_counts(), {})

                    tracker.record_call("gemini-3.8-flash", count=1)
                    self.assertEqual(tracker.get_total_today(), 1)
                    self.assertEqual(tracker.get_today_counts(), {"gemini-3.8-flash": 1})
            finally:
                tracker.close()


class TestCommands(unittest.TestCase):
    """Tests for zero-API local voice commands."""

    def test_all_five_required_commands(self) -> None:
        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []
        router = CommandRouter(
            default_browser_url="https://www.google.com",
            key_sender=sent_keys.append,
            url_opener=opened_urls.append,
        )

        res_browser = router.try_execute("Please open browser.")
        self.assertTrue(res_browser.matched)
        self.assertEqual(res_browser.command_name, "open browser")
        self.assertEqual(opened_urls, ["https://www.google.com"])
        self.assertEqual(sent_keys, [])

        res_link = router.try_execute("copy link")
        self.assertTrue(res_link.matched)
        self.assertEqual(res_link.command_name, "copy link")
        self.assertEqual(sent_keys, [["ctrl", "l"], ["ctrl", "c"]])
        sent_keys.clear()

        res_url = router.try_execute("Copy URL!")
        self.assertTrue(res_url.matched)
        self.assertEqual(res_url.command_name, "copy url")
        self.assertEqual(sent_keys, [["ctrl", "l"], ["ctrl", "c"]])
        sent_keys.clear()

        res_select = router.try_execute("select all and copy")
        self.assertTrue(res_select.matched)
        self.assertEqual(res_select.command_name, "select all and copy")
        self.assertEqual(sent_keys, [["ctrl", "a"], ["ctrl", "c"]])
        sent_keys.clear()

        res_undo = router.try_execute("Undo that")
        self.assertTrue(res_undo.matched)
        self.assertEqual(res_undo.command_name, "undo that")
        self.assertEqual(sent_keys, [["ctrl", "z"]])
        sent_keys.clear()

        res_tab = router.try_execute("open a new tab please")
        self.assertTrue(res_tab.matched)
        self.assertEqual(res_tab.command_name, "new tab")
        self.assertEqual(sent_keys, [["ctrl", "t"]])

    def test_unmatched_passthrough(self) -> None:
        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []
        router = CommandRouter(
            key_sender=sent_keys.append,
            url_opener=opened_urls.append,
        )

        res = router.try_execute("Schedule a meeting for tomorrow morning.")
        self.assertFalse(res.matched)
        self.assertIsNone(res.command_name)
        self.assertEqual(sent_keys, [])
        self.assertEqual(opened_urls, [])

        empty_res = router.try_execute("   ")
        self.assertFalse(empty_res.matched)

    def test_is_highlight_intent_phrases_and_word_boundaries(self) -> None:
        router = CommandRouter()
        positives = [
            "Highlight the submit button",
            "Where is the settings icon?",
            "Where's the save button?",
            "wheres the menu bar",
            "Show me the search box",
            "Point to the close button",
            "What is on my screen right now?",
            "Look on the screen for errors",
            "Find the download link",
        ]
        for phrase in positives:
            with self.subTest(phrase=phrase):
                self.assertTrue(is_highlight_intent(phrase))
                self.assertTrue(router.is_highlight_intent(phrase))

        negatives = [
            "",
            "   ",
            "This is highlighted text.",
            "Please send the report tomorrow.",
            "Showmen performed at the theater.",
        ]
        for phrase in negatives:
            with self.subTest(phrase=phrase):
                self.assertFalse(is_highlight_intent(phrase))
                self.assertFalse(router.is_highlight_intent(phrase))

    def test_local_commands_not_shadowed_by_highlight_intent(self) -> None:
        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []
        router = CommandRouter(
            key_sender=sent_keys.append,
            url_opener=opened_urls.append,
        )

        # Even if a transcript contains a highlight phrase, try_execute runs first
        res = router.try_execute("Open browser and show me the page")
        self.assertTrue(res.matched)
        self.assertEqual(res.command_name, "open browser")
        self.assertEqual(opened_urls, ["https://www.google.com"])

        res_tab = router.try_execute("New tab and find the settings")
        self.assertTrue(res_tab.matched)
        self.assertEqual(res_tab.command_name, "new tab")
        self.assertEqual(sent_keys, [["ctrl", "t"]])

    def test_execute_command_all_canonical_ids_and_invalid(self) -> None:
        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []
        scrolls: list[int] = []
        minimized: list[bool] = []
        router = CommandRouter(
            default_browser_url="https://example.org",
            key_sender=sent_keys.append,
            url_opener=opened_urls.append,
            scroll_sender=scrolls.append,
            window_minimizer=lambda: minimized.append(True),
        )

        # Verify exact 17-command parity across LLM allowlist and JSON schema
        expected_ids = {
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
        }
        self.assertEqual(len(ALLOWED_COMMAND_IDS), 17)
        self.assertEqual(set(ALLOWED_COMMAND_IDS), expected_ids)
        self.assertEqual(
            INTENT_JSON_SCHEMA["properties"]["intent"]["enum"],
            [
                "dictation",
                "actions",
                "highlight_screen",
                "screen_question",
                "screen_copy",
                "clipboard_action",
                "general_question",
                "google_workspace",
            ],
        )
        self.assertEqual(
            INTENT_JSON_SCHEMA["properties"]["actions"]["items"]["properties"]["type"]["enum"],
            list(ALLOWED_ACTION_TYPES),
        )
        self.assertEqual(len(ALLOWED_ACTION_TYPES), 67)

        res_open = router.execute_command("open_browser")
        self.assertTrue(res_open.matched)
        self.assertEqual(res_open.command_name, "open_browser")
        self.assertEqual(opened_urls, ["https://example.org"])
        self.assertEqual(sent_keys, [])

        expected_keys = {
            "copy_url": [["ctrl", "l"], ["ctrl", "c"]],
            "select_all_copy": [["ctrl", "a"], ["ctrl", "c"]],
            "undo": [["ctrl", "z"]],
            "new_tab": [["ctrl", "t"]],
            "close_tab": [["ctrl", "w"]],
            "reopen_tab": [["ctrl", "shift", "t"]],
            "next_tab": [["ctrl", "tab"]],
            "prev_tab": [["ctrl", "shift", "tab"]],
            "refresh_page": [["f5"]],
            "switch_window": [["alt", "tab"]],
            "volume_up": [["media_volume_up"]],
            "volume_down": [["media_volume_down"]],
            "mute_toggle": [["media_volume_mute"]],
        }
        for cmd_id, combos in expected_keys.items():
            with self.subTest(cmd_id=cmd_id):
                sent_keys.clear()
                res = router.execute_command(cmd_id)
                self.assertTrue(res.matched)
                self.assertEqual(res.command_name, cmd_id)
                self.assertTrue(res.description)
                self.assertEqual(sent_keys, combos)

        res_down = router.execute_command("scroll_down")
        self.assertTrue(res_down.matched)
        self.assertEqual(res_down.command_name, "scroll_down")
        self.assertTrue(res_down.description)

        res_up = router.execute_command("scroll_up")
        self.assertTrue(res_up.matched)
        self.assertEqual(res_up.command_name, "scroll_up")
        self.assertTrue(res_up.description)
        self.assertEqual(len(scrolls), 2)
        self.assertLess(scrolls[0], 0)
        self.assertGreater(scrolls[1], 0)

        res_min = router.execute_command("minimize_window")
        self.assertTrue(res_min.matched)
        self.assertEqual(res_min.command_name, "minimize_window")
        self.assertTrue(res_min.description)
        self.assertEqual(minimized, [True])

        for invalid in (None, "", "   ", "unknown_cmd", "open browser"):
            with self.subTest(invalid=invalid):
                sent_keys.clear()
                opened_urls.clear()
                scrolls.clear()
                minimized.clear()
                res = router.execute_command(invalid)
                self.assertFalse(res.matched)
                expected_name = (invalid or "").strip().lower() or None
                self.assertEqual(res.command_name, expected_name)
                self.assertTrue(res.description)
                self.assertNotEqual(res.description.strip().lower(), "unknown command")
                self.assertEqual(sent_keys, [])
                self.assertEqual(opened_urls, [])
                self.assertEqual(scrolls, [])
                self.assertEqual(minimized, [])

    def test_twelve_new_spoken_commands_and_aliases(self) -> None:
        sent_keys: list[list[str]] = []
        scrolls: list[int] = []
        minimized: list[bool] = []
        router = CommandRouter(
            key_sender=sent_keys.append,
            url_opener=MagicMock(),
            scroll_sender=scrolls.append,
            window_minimizer=lambda: minimized.append(True),
        )

        key_cases = [
            ("close tab", [["ctrl", "w"]]),
            ("reopen tab", [["ctrl", "shift", "t"]]),
            ("next tab", [["ctrl", "tab"]]),
            ("previous tab", [["ctrl", "shift", "tab"]]),
            ("prev tab", [["ctrl", "shift", "tab"]]),
            ("refresh page", [["f5"]]),
            ("reload page", [["f5"]]),
            ("switch window", [["alt", "tab"]]),
            ("volume up", [["media_volume_up"]]),
            ("volume down", [["media_volume_down"]]),
            ("mute toggle", [["media_volume_mute"]]),
            ("toggle mute", [["media_volume_mute"]]),
        ]
        for phrase, expected in key_cases:
            with self.subTest(phrase=phrase):
                sent_keys.clear()
                res = router.try_execute(f"Please {phrase}!")
                self.assertTrue(res.matched)
                self.assertTrue(res.description)
                self.assertEqual(sent_keys, expected)

        scrolls.clear()
        res_down = router.try_execute("scroll down")
        self.assertTrue(res_down.matched)
        self.assertEqual(len(scrolls), 1)
        self.assertLess(scrolls[0], 0)

        scrolls.clear()
        res_up = router.try_execute("scroll up")
        self.assertTrue(res_up.matched)
        self.assertEqual(len(scrolls), 1)
        self.assertGreater(scrolls[0], 0)

        res_min = router.try_execute("minimize window")
        self.assertTrue(res_min.matched)
        self.assertEqual(minimized, [True])

    def test_is_barge_in_stop(self) -> None:
        positives = [
            "stop talking",
            "Stop talking!",
            "Please, stop talking.",
            "Hey could you stop talking right now",
        ]
        for phrase in positives:
            with self.subTest(phrase=phrase):
                self.assertTrue(is_barge_in_stop(phrase))

        negatives = [
            "",
            "   ",
            "stop",
            "talking loudly",
            "we should stop talkingabout this",
            "schedule a meeting",
        ]
        for phrase in negatives:
            with self.subTest(phrase=phrase):
                self.assertFalse(is_barge_in_stop(phrase))

    def test_fast_route_all_required_commands_and_compound_fallthrough(self) -> None:
        router = CommandRouter(
            key_sender=MagicMock(),
            url_opener=MagicMock(),
            app_launcher=MagicMock(),
        )
        expected_cases = [
            ("close tab", [ActionStep("close_tab")]),
            ("close this tab", [ActionStep("close_tab")]),
            ("close the tab", [ActionStep("close_tab")]),
            ("reopen tab", [ActionStep("reopen_tab")]),
            ("reopen that tab", [ActionStep("reopen_tab")]),
            ("new tab", [ActionStep("new_tab")]),
            ("press enter", [ActionStep("press_enter")]),
            ("hit enter", [ActionStep("press_enter")]),
            ("hit send", [ActionStep("press_enter")]),
            ("press escape", [ActionStep("press_escape")]),
            ("undo", [ActionStep("undo")]),
            ("undo that", [ActionStep("undo")]),
            ("refresh", [ActionStep("refresh_page")]),
            ("reload page", [ActionStep("refresh_page")]),
            ("copy link", [ActionStep("copy_url")]),
            ("copy url", [ActionStep("copy_url")]),
            ("open whatsapp", [ActionStep("open_app", "whatsapp")]),
            ("launch obsidian", [ActionStep("open_app", "obsidian")]),
            ("search for dromedary camels", [ActionStep("search_web", "dromedary camels")]),
            ("google python docs", [ActionStep("search_web", "python docs")]),
            ("Search for Dromedary Camels!", [ActionStep("search_web", "Dromedary Camels")]),
            ("select all and copy", [ActionStep("select_all_copy")]),
            ("open a new tab", [ActionStep("new_tab")]),
        ]
        for phrase, expected in expected_cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(router.fast_route(phrase), expected)

        compound_cases = [
            "type hello and press enter",
            "open notepad then type hello",
            "search for cats and press enter",
            "hello world",
            "",
            "   ",
        ]
        for phrase in compound_cases:
            with self.subTest(compound=phrase):
                self.assertIsNone(router.fast_route(phrase))
        self.assertEqual(
            router.fast_route("open chrome and search for cats"),
            [ActionStep("open_app", "chrome"), ActionStep("search_web", "cats")],
        )

    def test_execute_actions_delays_search_web_and_clipboard_lifecycle(self) -> None:
        events: list[tuple[str, object]] = []
        clipboard = ["prior-clip"]

        def fake_get() -> str:
            events.append(("clip_get", clipboard[0]))
            return clipboard[0]

        def fake_set(val: str) -> None:
            clipboard[0] = val
            events.append(("clip_set", val))

        def fake_paste() -> None:
            events.append(("paste", clipboard[0]))

        def fake_sleep(seconds: float) -> None:
            events.append(("sleep", round(seconds, 3)))

        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []

        def fake_key_sender(keys: list[str]) -> None:
            sent_keys.append(list(keys))
            events.append(("key", list(keys)))

        def fake_url_opener(url: str) -> None:
            opened_urls.append(url)
            events.append(("url", url))

        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=35, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=fake_get,
            clipboard_set=fake_set,
            paste_trigger=fake_paste,
        )
        router = CommandRouter(
            key_sender=fake_key_sender,
            url_opener=fake_url_opener,
            sleep_fn=fake_sleep,
        )

        # 1. Sequential delays + clipboard saved once & restored AFTER press_enter
        with patch("smartflow.typer.time.sleep"):
            res = router.execute_actions(
                [
                    ActionStep("new_tab"),
                    ActionStep("focus_address_bar"),
                    ActionStep("paste_text", "hello"),
                    ActionStep("press_enter"),
                ],
                typer=typer,
                active_window_title="Google Chrome",
            )
        self.assertTrue(res.matched)
        self.assertEqual(clipboard[0], "prior-clip")
        self.assertEqual(sum(1 for kind, _ in events if kind == "clip_get"), 2)
        enter_idx = events.index(("key", ["enter"]))
        restore_idx = events.index(("clip_set", "prior-clip"))
        self.assertGreater(restore_idx, enter_idx)
        sleeps = [val for kind, val in events if kind == "sleep"]
        self.assertIn(0.11, sleeps)
        self.assertIn(0.04, sleeps)
        # Verify 0.11s occurred after new_tab and after focus_address_bar
        self.assertEqual(sleeps.count(0.11), 2)

        # 2. open_browser settle delay when followed by another action
        events.clear()
        router.execute_actions(
            [ActionStep("open_browser"), ActionStep("new_tab")],
            typer=typer,
            active_window_title="Notepad",
        )
        self.assertEqual([val for kind, val in events if kind == "sleep"], [0.11])

        # 3. search_web in-browser uses Ctrl+T -> 0.11s -> Ctrl+L -> paste -> 0.04s -> Enter
        events.clear()
        sent_keys.clear()
        opened_urls.clear()
        with patch("smartflow.typer.time.sleep"):
            res_browser_search = router.execute_actions(
                [ActionStep("search_web", "search for dromedary camels")],
                typer=typer,
                active_window_title="Docs - Microsoft Edge",
            )
        self.assertTrue(res_browser_search.matched)
        self.assertEqual(opened_urls, [])
        self.assertEqual(sent_keys, [["ctrl", "t"], ["ctrl", "l"], ["enter"]])
        self.assertEqual(clipboard[0], "prior-clip")
        self.assertIn(("paste", "dromedary camels"), events)
        self.assertEqual(sum(1 for kind, _ in events if kind == "clip_get"), 2)
        self.assertIn(("sleep", 0.11), events)
        self.assertIn(("sleep", 0.04), events)

        # 4. search_web outside browser launches direct Google search URL
        events.clear()
        sent_keys.clear()
        opened_urls.clear()
        res_non_browser = router.execute_actions(
            [ActionStep("search_web", "google python docs")],
            typer=typer,
            active_window_title="Visual Studio Code",
        )
        self.assertTrue(res_non_browser.matched)
        self.assertEqual(sent_keys, [])
        self.assertEqual(opened_urls, ["https://www.google.com/search?q=python+docs"])

        # 5. Exception safety: clipboard restored in finally even if press_enter raises
        clipboard[0] = "keep-me-safe"
        events.clear()

        def boom_key_sender(keys: list[str]) -> None:
            if keys == ["enter"]:
                raise RuntimeError("simulated enter failure")

        failing_router = CommandRouter(key_sender=boom_key_sender, sleep_fn=fake_sleep)
        with patch("smartflow.typer.time.sleep"), self.assertRaises(RuntimeError):
            failing_router.execute_actions(
                [ActionStep("paste_text", "secret"), ActionStep("press_enter")],
                typer=typer,
                active_window_title="Discord",
            )
        self.assertEqual(clipboard[0], "keep-me-safe")
        self.assertEqual(sum(1 for kind, _ in events if kind == "clip_get"), 2)

        # 6. Helper sanity check
        self.assertTrue(is_browser_window_title("YouTube - Google Chrome"))
        self.assertFalse(is_browser_window_title("Notepad"))
        self.assertEqual(strip_search_wrapper("Google Python docs!"), "Python docs")

    def test_open_app_aliases_start_menu_index_cache_and_which_fallback(self) -> None:
        # 1. StartMenuAppIndex scans disk once and caches subsequent lookups
        with tempfile.TemporaryDirectory() as tmpdir:
            menu_dir = Path(tmpdir) / "Programs"
            sub_dir = menu_dir / "Tools"
            sub_dir.mkdir(parents=True)
            lnk_path = sub_dir / "Cool Editor.lnk"
            lnk_path.write_bytes(b"fake-lnk")

            index = StartMenuAppIndex(search_dirs=(menu_dir,))
            with patch.object(Path, "rglob", autospec=True, wraps=Path.rglob) as mock_rglob:
                self.assertEqual(index.lookup("cool editor"), lnk_path)
                self.assertEqual(index.lookup("cool editor"), lnk_path)
                self.assertEqual(index.lookup("cool"), lnk_path)
                self.assertEqual(index.lookup("cool"), lnk_path)
                self.assertIsNone(index.lookup("missing app"))
                self.assertIsNone(index.lookup("missing app"))
                self.assertEqual(mock_rglob.call_count, 1)

            # 2. All 11 required Windows aliases/URI schemes launch cleanly
            launched: list[str] = []
            router = CommandRouter(
                app_launcher=launched.append,
                which_fn=lambda name: f"C:\\Windows\\{name}" if name.endswith(".exe") else None,
                start_menu_index=index,
            )
            alias_expectations = {
                "whatsapp": "whatsapp:",
                "word": "C:\\Windows\\winword.exe /w",
                "excel": "excel",
                "powerpoint": "powerpnt",
                "notepad": "C:\\Windows\\notepad.exe",
                "vscode": "code",
                "obsidian": "obsidian:",
                "spotify": "spotify:",
                "calculator": "C:\\Windows\\calc.exe",
                "discord": "discord:",
                "explorer": "C:\\Windows\\explorer.exe",
            }
            for app_name, expected_target in alias_expectations.items():
                with self.subTest(alias=app_name):
                    launched.clear()
                    res = router.open_app(app_name)
                    self.assertTrue(res.matched)
                    self.assertEqual(launched, [expected_target])

            # 3. Cached Start Menu .lnk lookup launches shortcut
            launched.clear()
            res_lnk = router.open_app("Cool Editor")
            self.assertTrue(res_lnk.matched)
            self.assertEqual(launched, [str(lnk_path)])

            # 4. shutil.which() fallback when not an alias or Start Menu shortcut
            launched.clear()
            which_calls: list[str] = []

            def fake_which(name: str) -> str | None:
                which_calls.append(name)
                return "C:\\Tools\\customcli.exe" if name == "customcli" else None

            router_which = CommandRouter(
                app_launcher=launched.append,
                which_fn=fake_which,
                start_menu_index=index,
            )
            res_which = router_which.open_app("customcli")
            self.assertTrue(res_which.matched)
            self.assertEqual(launched, ["C:\\Tools\\customcli.exe"])
            self.assertIn("customcli", which_calls)

            # 5. Unknown app returns matched=False
            res_missing = router_which.open_app("definitely_not_installed_xyz")
            self.assertFalse(res_missing.matched)


class TestClipboardTyper(unittest.TestCase):
    """Tests for clipboard-based typing and clipboard restoration."""

    def test_save_paste_restore_sequence(self) -> None:
        events: list[tuple[str, object]] = []
        clipboard = ["prior content"]

        def fake_get() -> str:
            events.append(("get", clipboard[0]))
            return clipboard[0]

        def fake_set(val: str) -> None:
            clipboard[0] = val
            events.append(("set", val))

        def fake_paste() -> None:
            events.append(("paste", clipboard[0]))

        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=10, restore_delay_ms=20, append_trailing_space=True),
            clipboard_get=fake_get,
            clipboard_set=fake_set,
            paste_trigger=fake_paste,
        )

        with patch("smartflow.typer.time.sleep"):
            ok = typer.type_text("Hello SmartFlow")

        self.assertTrue(ok)
        self.assertEqual(clipboard[0], "prior content")
        self.assertEqual(
            events,
            [
                ("get", "prior content"),
                ("set", "Hello SmartFlow "),
                ("get", "Hello SmartFlow "),
                ("paste", "Hello SmartFlow "),
                ("set", "prior content"),
            ],
        )

        self.assertFalse(typer.type_text("   "))

    def test_restore_clipboard_on_paste_exception(self) -> None:
        clipboard = ["original text"]
        set_history: list[str] = []

        def fake_set(val: str) -> None:
            clipboard[0] = val
            set_history.append(val)

        def failing_paste() -> None:
            raise RuntimeError("Simulated paste failure")

        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=0, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=lambda: clipboard[0],
            clipboard_set=fake_set,
            paste_trigger=failing_paste,
        )

        with self.assertRaises(RuntimeError):
            typer.type_text("New dictation")

        self.assertEqual(set_history, ["New dictation", "original text"])
        self.assertEqual(clipboard[0], "original text")

    def test_min_paste_delay_enforced(self) -> None:
        clipboard = ["prior"]
        typer_low = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=10, restore_delay_ms=150, append_trailing_space=False),
            clipboard_get=lambda: clipboard[0],
            clipboard_set=lambda v: clipboard.__setitem__(0, v),
            paste_trigger=lambda: None,
        )
        with patch("smartflow.typer.time.sleep") as mock_sleep:
            typer_low.type_text("hi")

        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list],
            [0.06, 0.15],
        )

        typer_high = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=120, restore_delay_ms=50, append_trailing_space=False),
            clipboard_get=lambda: clipboard[0],
            clipboard_set=lambda v: clipboard.__setitem__(0, v),
            paste_trigger=lambda: None,
        )
        with patch("smartflow.typer.time.sleep") as mock_sleep:
            typer_high.type_text("hi")

        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list],
            [0.12, 0.15],
        )

    def test_abort_paste_when_clipboard_verification_fails(self) -> None:
        paste_mock = MagicMock()
        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=60, restore_delay_ms=150, append_trailing_space=False),
            clipboard_get=lambda: "stale clipboard",
            clipboard_set=lambda _v: None,
            paste_trigger=paste_mock,
        )

        with patch("smartflow.typer.time.sleep"):
            ok = typer.type_text("new dictated text")

        self.assertFalse(ok)
        paste_mock.assert_not_called()

    def test_default_paste_trigger_releases_stuck_modifiers(self) -> None:
        actions: list[tuple[str, object]] = []

        class _FakeKey:
            ctrl = "KEY_CTRL"
            ctrl_l = "KEY_CTRL_L"
            ctrl_r = "KEY_CTRL_R"
            alt = "KEY_ALT"
            alt_l = "KEY_ALT_L"
            alt_r = "KEY_ALT_R"
            alt_gr = "KEY_ALT_GR"
            shift = "KEY_SHIFT"
            shift_l = "KEY_SHIFT_L"
            shift_r = "KEY_SHIFT_R"
            cmd = "KEY_CMD"
            cmd_l = "KEY_CMD_L"
            cmd_r = "KEY_CMD_R"

        class _FakeController:
            def press(self, key: object) -> None:
                actions.append(("press", key))

            def release(self, key: object) -> None:
                actions.append(("release", key))

        fake_kb = types.ModuleType("pynput.keyboard")
        fake_kb.Controller = _FakeController  # type: ignore[attr-defined]
        fake_kb.Key = _FakeKey  # type: ignore[attr-defined]
        fake_pynput = types.ModuleType("pynput")
        fake_pynput.keyboard = fake_kb  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"pynput": fake_pynput, "pynput.keyboard": fake_kb}):
            _default_paste_trigger()

        paste_start = actions.index(("press", "KEY_CTRL"))
        released_before_paste = [k for op, k in actions[:paste_start] if op == "release"]
        for expected_mod in (
            "KEY_CTRL",
            "KEY_CTRL_L",
            "KEY_CTRL_R",
            "KEY_ALT",
            "KEY_ALT_L",
            "KEY_ALT_R",
            "KEY_ALT_GR",
            "KEY_SHIFT",
            "KEY_SHIFT_L",
            "KEY_SHIFT_R",
            "KEY_CMD",
            "KEY_CMD_L",
            "KEY_CMD_R",
        ):
            self.assertIn(expected_mod, released_before_paste)

        self.assertEqual(
            actions[paste_start:],
            [
                ("press", "KEY_CTRL"),
                ("press", "v"),
                ("release", "v"),
                ("release", "KEY_CTRL"),
            ],
        )

    def test_dictation_history_deque_retype_and_clear(self) -> None:
        pasted: list[str] = []
        clipboard = ["orig"]

        def fake_set(val: str) -> None:
            clipboard[0] = val

        def fake_paste() -> None:
            pasted.append(clipboard[0])

        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=0, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=lambda: clipboard[0],
            clipboard_set=fake_set,
            paste_trigger=fake_paste,
        )

        with patch("smartflow.typer.time.sleep"):
            # Empty text should not be recorded
            self.assertFalse(typer.type_text("   "))
            self.assertEqual(typer.get_history(), [])

            # Record 12 items; only newest 10 should remain, newest first
            for i in range(1, 13):
                self.assertTrue(typer.type_text(f"  item {i}  "))

            history = typer.get_history()
            self.assertEqual(len(history), 10)
            self.assertEqual(history, [f"item {i}" for i in range(12, 2, -1)])

            # record_history=False pastes without adding to history
            pasted.clear()
            self.assertTrue(typer.type_text("ephemeral", record_history=False))
            self.assertEqual(pasted, ["ephemeral"])
            self.assertEqual(typer.get_history(), [f"item {i}" for i in range(12, 2, -1)])

            # Retype valid index (0 = newest, 2 = 3rd newest) without re-recording
            pasted.clear()
            self.assertTrue(typer.retype_history_item(0))
            self.assertTrue(typer.retype_history_item(2))
            self.assertEqual(pasted, ["item 12", "item 10"])
            self.assertEqual(typer.get_history(), [f"item {i}" for i in range(12, 2, -1)])

            # Negative and out-of-range indices return False without pasting
            pasted.clear()
            self.assertFalse(typer.retype_history_item(-1))
            self.assertFalse(typer.retype_history_item(10))
            self.assertFalse(typer.retype_history_item(99))
            self.assertEqual(pasted, [])

            # clear_history empties the deque
            typer.clear_history()
            self.assertEqual(typer.get_history(), [])

    def test_dictation_history_does_not_record_failed_paste(self) -> None:
        clipboard = ["orig"]
        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=0, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=lambda: clipboard[0],
            clipboard_set=lambda v: clipboard.__setitem__(0, v),
            paste_trigger=MagicMock(side_effect=RuntimeError("boom")),
        )
        with patch("smartflow.typer.time.sleep"), self.assertRaises(RuntimeError):
            typer.type_text("should not be saved")
        self.assertEqual(typer.get_history(), [])


class TestLLMClient(unittest.TestCase):
    """Tests for GeminiClient, rolling dictation context, vision parsing, and Live stub."""

    def test_rolling_two_sentence_buffer_and_usage_increment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = UsageTracker(db_path=Path(tmpdir) / "llm_usage.db")
            try:
                mock_genai = MagicMock()
                mock_genai.interactions.create.side_effect = [
                    SimpleNamespace(output_text="First sentence. Second sentence."),
                    SimpleNamespace(output_text="Third sentence."),
                    SimpleNamespace(output_text="Fourth sentence!"),
                ]

                client = GeminiClient(
                    api_key="test-key",
                    models=ModelsConfig(),
                    usage_tracker=tracker,
                    genai_client=mock_genai,
                )

                out1 = client.cleanup_dictation("um first sentence second sentence")
                self.assertEqual(out1, "First sentence. Second sentence.")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["First sentence.", "Second sentence."],
                )

                out2 = client.cleanup_dictation("uh third sentence")
                self.assertEqual(out2, "Third sentence.")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["Second sentence.", "Third sentence."],
                )

                out3 = client.cleanup_dictation("like fourth sentence")
                self.assertEqual(out3, "Fourth sentence!")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["Third sentence.", "Fourth sentence!"],
                )

                # Verify prompt on 2nd call carried rolling context and omitted custom sampling params
                second_call_kwargs = mock_genai.interactions.create.call_args_list[1].kwargs
                self.assertEqual(second_call_kwargs["model"], "gemini-3.5-flash-lite")
                self.assertFalse(second_call_kwargs["store"])
                self.assertIn("First sentence. Second sentence.", second_call_kwargs["input"])
                for forbidden in ("temperature", "top_p", "top_k"):
                    self.assertNotIn(forbidden, second_call_kwargs)

                self.assertEqual(tracker.get_today_counts(), {"gemini-3.5-flash-lite": 3})

                client.reset_dictation_context()
                self.assertEqual(client.get_context_sentences(), [])
            finally:
                tracker.close()

    def test_analyze_screen_highlight_object_array_and_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = UsageTracker(db_path=Path(tmpdir) / "vision_usage.db")
            try:
                mock_genai = MagicMock()
                mock_genai.interactions.create.side_effect = [
                    SimpleNamespace(
                        output_text=(
                            "```json\n"
                            '{"ymin": -25, "xmin": 150, "ymax": 1200, "xmax": 950, "label": "Submit button"}'
                            "\n```"
                        )
                    ),
                    SimpleNamespace(output_text='[100, 200, 300, 400, "Search bar"]'),
                ]

                client = GeminiClient(
                    api_key="test-key",
                    models=ModelsConfig(),
                    usage_tracker=tracker,
                    genai_client=mock_genai,
                )

                res_obj = client.analyze_screen_highlight(b"\x89PNG\r\n\x1a\nfake", "Where is Submit?")
                self.assertEqual(res_obj, HighlightResult(0, 150, 1000, 950, "Submit button"))

                vision_kwargs = mock_genai.interactions.create.call_args_list[0].kwargs
                self.assertEqual(vision_kwargs["model"], "gemini-4-hydrogen")
                self.assertFalse(vision_kwargs["store"])
                for forbidden in ("temperature", "top_p", "top_k"):
                    self.assertNotIn(forbidden, vision_kwargs)

                res_arr = client.analyze_screen_highlight(b"\x89PNG\r\n\x1a\nfake", "Where is Search?")
                self.assertEqual(res_arr, HighlightResult(100, 200, 300, 400, "Search bar"))
                self.assertEqual(res_arr.to_list(), [100, 200, 300, 400, "Search bar"])
                self.assertEqual(tracker.get_today_counts(), {"gemini-4-hydrogen": 2})

                with self.assertRaises(ValueError):
                    parse_highlight_response('{"ymin": 500, "xmin": 100, "ymax": 400, "xmax": 200, "label": "bad"}')
            finally:
                tracker.close()

    def test_highlight_result_answer_parsing_variants(self) -> None:
        res_with_answer = parse_highlight_response(
            '{"ymin": 10, "xmin": 20, "ymax": 300, "xmax": 400, "label": "Save", "answer": "Click Save at top left."}'
        )
        self.assertEqual(
            res_with_answer,
            HighlightResult(10, 20, 300, 400, "Save", "Click Save at top left."),
        )
        # to_list() remains 5-element for backward compatibility
        self.assertEqual(res_with_answer.to_list(), [10, 20, 300, 400, "Save"])

        res_without_answer = parse_highlight_response(
            '{"ymin": 10, "xmin": 20, "ymax": 300, "xmax": 400, "label": "Save"}'
        )
        self.assertEqual(res_without_answer.answer, "")

        res_null_answer = parse_highlight_response(
            '{"ymin": 10, "xmin": 20, "ymax": 300, "xmax": 400, "label": "Save", "answer": null}'
        )
        self.assertEqual(res_null_answer.answer, "")

        res_list_5 = parse_highlight_response('[5, 10, 50, 60, "Menu"]')
        self.assertEqual(res_list_5, HighlightResult(5, 10, 50, 60, "Menu", ""))

        res_list_6 = parse_highlight_response('[5, 10, 50, 60, "Menu", "Top-left menu icon."]')
        self.assertEqual(
            res_list_6,
            HighlightResult(5, 10, 50, 60, "Menu", "Top-left menu icon."),
        )

        res_list_4 = parse_highlight_response('[1, 2, 3, 4]')
        self.assertEqual(res_list_4, HighlightResult(1, 2, 3, 4, "", ""))

        with self.assertRaises(ValueError):
            parse_highlight_response('[1, 2, 3]')
        with self.assertRaises(ValueError):
            parse_highlight_response('[1, 2, 3, 4, "a", "b", "c"]')

    def test_analyze_screen_highlight_log_regression_and_fallbacks(self) -> None:
        # Exact truncated preamble observed in smartflow.log at 13:50:29
        with self.assertRaises(ValueError) as ctx_truncated:
            parse_highlight_response("Here is the JSON requested")
        self.assertIn("Invalid JSON", str(ctx_truncated.exception))

        # {"box_2d": null} should return a clean not-found message
        with self.assertRaises(ValueError) as ctx_null:
            parse_highlight_response('{"box_2d": null}')
        self.assertEqual(str(ctx_null.exception), "Could not find that element on screen.")

        # Verify max_output_tokens >= 512 and candidates[0].content.parts fallback
        part = types.SimpleNamespace(text='{"box_2d": [51, 149, 68, 184], "label": "References"}')
        candidate = types.SimpleNamespace(
            finish_reason="STOP",
            content=types.SimpleNamespace(parts=[part]),
        )
        fake_interaction = types.SimpleNamespace(
            output_text="",
            candidates=[candidate],
        )
        captured_kwargs: dict[str, object] = {}

        def _fake_create_vision_interaction(**kwargs: object) -> object:
            captured_kwargs.update(kwargs)
            return fake_interaction

        client = GeminiClient(api_key="test-key", models=ModelsConfig())
        with unittest.mock.patch.object(client, "_get_client", return_value=object()):
            with unittest.mock.patch.object(
                client,
                "_create_vision_interaction",
                side_effect=_fake_create_vision_interaction,
            ):
                res = client.analyze_screen_highlight(
                    b"\x89PNG\r\n\x1a\nfake",
                    "Can you highlight on the screen the reference function of the Word document?",
                )

        self.assertGreaterEqual(int(captured_kwargs["max_output_tokens"]), 512)
        self.assertEqual(res, HighlightResult(51, 149, 68, 184, "References", ""))

    def test_detect_app_tone_mapping(self) -> None:
        cases = [
            ("#general - Discord", "casual, concise"),
            ("WhatsApp Web", "casual, concise"),
            ("Telegram Desktop", "casual, concise"),
            ("Notes - Obsidian", "clean, well-punctuated prose"),
            ("Document1 - Word", "clean, well-punctuated prose"),
            ("Roadmap - Notion", "clean, well-punctuated prose"),
            ("Untitled - Notepad", "clean, well-punctuated prose"),
            ("Inbox - Gmail - Chrome", "formal, polished email tone"),
            ("Mail - Outlook", "formal, polished email tone"),
            ("Mozilla Thunderbird", "formal, polished email tone"),
            ("main.py - Visual Studio Code", "concise, technical"),
            ("Windows PowerShell", "concise, technical"),
            ("Command Prompt", "concise, technical"),
            ("Windows Terminal", "concise, technical"),
            ("RStudio", "concise, technical"),
            ("Calculator", "clean, natural, well-punctuated"),
            ("", "clean, natural, well-punctuated"),
        ]
        for title, expected_tone in cases:
            with self.subTest(title=title):
                self.assertEqual(detect_app_tone(title), expected_tone)

    def test_parse_intent_response_valid_fenced_and_invalid(self) -> None:
        valid_dict = parse_intent_response(
            '{"intent": "dictation", "text": " Hello world. ", "command": "", "clipboard_instruction": null}'
        )
        self.assertEqual(
            valid_dict,
            IntentResult(intent="dictation", text="Hello world.", command=None, clipboard_instruction=None),
        )

        fenced_cmd = parse_intent_response(
            "```json\n"
            '{"intent": "command", "text": "", "command": "new_tab", "clipboard_instruction": "   "}'
            "\n```"
        )
        self.assertEqual(
            fenced_cmd,
            IntentResult(intent="command", text="", command="new_tab", clipboard_instruction=None),
        )

        clip_intent = parse_intent_response(
            '{"intent": "clipboard_action", "text": "", "command": null, "clipboard_instruction": "Summarize this"}'
        )
        self.assertEqual(
            clip_intent,
            IntentResult(
                intent="clipboard_action",
                text="",
                command=None,
                clipboard_instruction="Summarize this",
            ),
        )

        for bad in (
            "",
            "   ",
            "not json",
            '["dictation"]',
            '{"intent": "unknown_intent", "text": "hi"}',
            '{"text": "missing intent"}',
            None,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_intent_response(bad)  # type: ignore[arg-type]

    def test_route_utterance_context_tone_and_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = UsageTracker(db_path=Path(tmpdir) / "intent_usage.db")
            try:
                mock_genai = MagicMock()
                mock_genai.interactions.create.side_effect = [
                    SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "intent": "dictation",
                                "text": "First sentence. Second sentence.",
                                "command": None,
                                "clipboard_instruction": None,
                            }
                        )
                    ),
                    SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "intent": "command",
                                "text": "",
                                "command": "new_tab",
                                "clipboard_instruction": None,
                            }
                        )
                    ),
                    SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "intent": "screen_question",
                                "text": "Where is submit?",
                                "command": None,
                                "clipboard_instruction": None,
                            }
                        )
                    ),
                    SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "intent": "dictation",
                                "text": "Third sentence.",
                                "command": None,
                                "clipboard_instruction": None,
                            }
                        )
                    ),
                ]

                client = GeminiClient(
                    api_key="test-key",
                    models=ModelsConfig(),
                    usage_tracker=tracker,
                    genai_client=mock_genai,
                )

                # Blank utterance short-circuits with zero API calls
                blank_res = client.route_utterance("   ", active_window_title="Discord")
                self.assertEqual(blank_res, IntentResult("dictation", "", None, None))
                self.assertEqual(mock_genai.interactions.create.call_count, 0)

                # 1. Dictation updates rolling 2-sentence context
                res1 = client.route_utterance("um first second", active_window_title="#chat - Discord")
                self.assertEqual(res1.intent, "dictation")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["First sentence.", "Second sentence."],
                )
                kw1 = mock_genai.interactions.create.call_args_list[0].kwargs
                self.assertEqual(kw1["model"], "gemini-3.5-flash-lite")
                self.assertFalse(kw1["store"])
                self.assertEqual(kw1["response_format"]["schema"], INTENT_JSON_SCHEMA)
                self.assertIn("#chat - Discord", kw1["input"])
                self.assertIn("casual, concise", kw1["input"])

                # 2. Command does NOT update rolling context
                res2 = client.route_utterance("open a new tab", active_window_title="Inbox - Gmail")
                self.assertEqual(res2.intent, "command")
                self.assertEqual(res2.command, "new_tab")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["First sentence.", "Second sentence."],
                )
                kw2 = mock_genai.interactions.create.call_args_list[1].kwargs
                self.assertIn("formal, polished email tone", kw2["input"])
                self.assertIn("First sentence. Second sentence.", kw2["input"])

                # 3. screen_question does NOT update rolling context
                res3 = client.route_utterance("where is submit", active_window_title="main.py - VS Code")
                self.assertEqual(res3.intent, "screen_question")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["First sentence.", "Second sentence."],
                )

                # 4. Next dictation rolls buffer forward
                res4 = client.route_utterance("third sentence", active_window_title="Notes - Obsidian")
                self.assertEqual(res4.intent, "dictation")
                self.assertEqual(
                    client.get_context_sentences(),
                    ["Second sentence.", "Third sentence."],
                )
                kw4 = mock_genai.interactions.create.call_args_list[3].kwargs
                self.assertIn("clean, well-punctuated prose", kw4["input"])
                self.assertIn("First sentence. Second sentence.", kw4["input"])

                self.assertEqual(tracker.get_today_counts(), {"gemini-3.5-flash-lite": 4})
            finally:
                tracker.close()

    def test_process_clipboard_action_summarize_vs_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = UsageTracker(db_path=Path(tmpdir) / "clip_usage.db")
            try:
                mock_genai = MagicMock()
                mock_genai.interactions.create.side_effect = [
                    SimpleNamespace(
                        output_text='{"response_text": "Short summary.", "should_paste": false}'
                    ),
                    SimpleNamespace(
                        output_text='```json\n{"response_text": "Fixed grammar.", "should_paste": true}\n```'
                    ),
                    SimpleNamespace(output_text='{"response_text": "oops", "should_paste": "yes"}'),
                ]

                client = GeminiClient(
                    api_key="test-key",
                    models=ModelsConfig(),
                    usage_tracker=tracker,
                    genai_client=mock_genai,
                )

                sum_res = client.process_clipboard_action(
                    "Long article text",
                    "summarize this",
                    active_window_title="Inbox - Gmail",
                )
                self.assertEqual(
                    sum_res,
                    ClipboardActionResult(response_text="Short summary.", should_paste=False),
                )
                kw_sum = mock_genai.interactions.create.call_args_list[0].kwargs
                self.assertEqual(kw_sum["response_format"]["schema"], CLIPBOARD_ACTION_JSON_SCHEMA)
                self.assertIn("formal, polished email tone", kw_sum["input"])
                self.assertIn("summarize this", kw_sum["input"])
                self.assertIn("Long article text", kw_sum["input"])

                fix_res = client.process_clipboard_action(
                    "me want fix",
                    "rewrite cleanly",
                    active_window_title="Notes - Word",
                )
                self.assertEqual(
                    fix_res,
                    ClipboardActionResult(response_text="Fixed grammar.", should_paste=True),
                )

                with self.assertRaises(ValueError):
                    client.process_clipboard_action("text", "do something")

                self.assertEqual(tracker.get_today_counts(), {"gemini-3.5-flash-lite": 3})
            finally:
                tracker.close()

    def test_gemini_live_provider_stub(self) -> None:
        client = GeminiClient(api_key="test-key", models=ModelsConfig())
        provider = client.create_live_provider()
        self.assertIsInstance(provider, GeminiLiveProviderStub)
        self.assertEqual(provider.model, "gemini-live-1")

        with self.assertRaises(NotImplementedError):
            provider.connect()
        with self.assertRaises(NotImplementedError):
            provider.send_audio_chunk(b"\x00\x01")
        with self.assertRaises(NotImplementedError):
            provider.send_frame(b"\xff\xd8")
        provider.close()  # should be a safe no-op

    def test_single_call_actions_schema_generation_config_and_sanitization(self) -> None:
        self.assertEqual(
            VALID_INTENTS,
            (
                "dictation",
                "actions",
                "highlight_screen",
                "screen_question",
                "screen_copy",
                "clipboard_action",
                "general_question",
                "google_workspace",
            ),
        )
        self.assertEqual(len(ALLOWED_ACTION_TYPES), 67)
        self.assertEqual(
            INTENT_JSON_SCHEMA["required"],
            ["intent", "text", "actions", "clipboard_instruction"],
        )
        self.assertEqual(
            INTENT_JSON_SCHEMA["properties"]["actions"]["items"]["properties"]["type"]["enum"],
            list(ALLOWED_ACTION_TYPES),
        )
        self.assertFalse(INTENT_JSON_SCHEMA["additionalProperties"])

        # Meta-command stripping and newline formatting helpers
        self.assertEqual(
            normalize_dictation_formatting("Hello world new line second line new paragraph next block"),
            "Hello world\nsecond line\n\nnext block",
        )
        self.assertEqual(
            sanitize_action_steps(
                [
                    ActionStep("search_web", "search for dromedary camels!"),
                    ActionStep("open_app", "launch Obsidian."),
                    ActionStep("paste_text", "hi new line there"),
                ]
            ),
            [
                ActionStep("search_web", "dromedary camels"),
                ActionStep("open_app", "Obsidian"),
                ActionStep("paste_text", "hi\nthere"),
            ],
        )

        # Single-call multi-step parsing & generation_config verification
        mock_genai = MagicMock()
        mock_genai.interactions.create.side_effect = [
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "intent": "actions",
                        "text": None,
                        "actions": [
                            {"type": "paste_text", "value": "hello"},
                            {"type": "press_enter", "value": None},
                        ],
                        "clipboard_instruction": None,
                    }
                )
            ),
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "intent": "actions",
                        "text": None,
                        "actions": [
                            {"type": "search_web", "value": "search for dromedary camels"},
                        ],
                        "clipboard_instruction": None,
                    }
                )
            ),
            SimpleNamespace(
                output_text=json.dumps(
                    {
                        "intent": "dictation",
                        "text": "First line new line second line new paragraph third.",
                        "actions": [],
                        "clipboard_instruction": None,
                    }
                )
            ),
        ]
        client = GeminiClient(api_key="k", models=ModelsConfig(), genai_client=mock_genai)

        r1 = client.route_utterance("type hello and press enter", active_window_title="Discord")
        self.assertEqual(r1.intent, "actions")
        self.assertEqual(
            r1.actions,
            [ActionStep("paste_text", "hello"), ActionStep("press_enter", None)],
        )
        gen_cfg = mock_genai.interactions.create.call_args_list[0].kwargs["generation_config"]
        self.assertEqual(gen_cfg["thinking_level"], "minimal")
        self.assertLessEqual(gen_cfg["max_output_tokens"], 220)

        r2 = client.route_utterance("search for dromedary camels", active_window_title="Chrome")
        self.assertEqual(r2.actions, [ActionStep("search_web", "dromedary camels")])

        r3 = client.route_utterance("first line new line second line new paragraph third")
        self.assertEqual(r3.text, "First line\nsecond line\n\nthird.")

        # Reject invalid action type
        with self.assertRaises(ValueError):
            parse_intent_response(
                json.dumps(
                    {
                        "intent": "actions",
                        "text": None,
                        "actions": [{"type": "telekinesis", "value": None}],
                        "clipboard_instruction": None,
                    }
                )
            )


class TestOverlay(unittest.TestCase):
    """Tests for overlay coordinate conversion and DPI scaling helpers."""

    def test_normalized_to_logical_box(self) -> None:
        box = normalized_to_logical_box(
            ymin=250,
            xmin=100,
            ymax=750,
            xmax=600,
            logical_width=1920,
            logical_height=1080,
            label="Save",
        )
        self.assertEqual(box, LogicalBox(x=192, y=270, width=960, height=540, label="Save"))

        clamped = normalized_to_logical_box(
            ymin=-50,
            xmin=-10,
            ymax=1500,
            xmax=1200,
            logical_width=1280,
            logical_height=720,
            label="Full",
        )
        self.assertEqual(clamped, LogicalBox(x=0, y=0, width=1280, height=720, label="Full"))

    def test_physical_to_logical_rect_dpi_scaling(self) -> None:
        self.assertEqual(
            physical_to_logical_rect(0, 0, 3840, 2160, 1.5),
            (0, 0, 2560, 1440),
        )
        self.assertEqual(
            physical_to_logical_rect(3840, 0, 2880, 1620, 1.5),
            (2560, 0, 1920, 1080),
        )
        with self.assertRaises(ValueError):
            physical_to_logical_rect(0, 0, 1920, 1080, 0.0)

    def test_monitor_rect_to_logical_geometry_dpi_and_negative_offsets(self) -> None:
        from PyQt6.QtCore import QRect

        class _Screen:
            def __init__(self, x: int, y: int, w: int, h: int, dpr: float) -> None:
                self._geom = QRect(x, y, w, h)
                self._dpr = dpr

            def geometry(self) -> QRect:
                return self._geom

            def devicePixelRatio(self) -> float:
                return self._dpr

        # 1.0x DPI
        s_100 = _Screen(0, 0, 1920, 1080, 1.0)
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": 0, "top": 0, "width": 1920, "height": 1080}, s_100),  # type: ignore[arg-type]
            (0, 0, 1920, 1080),
        )
        # 1.25x DPI
        s_125 = _Screen(0, 0, 1536, 864, 1.25)
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": 0, "top": 0, "width": 1920, "height": 1080}, s_125),  # type: ignore[arg-type]
            (0, 0, 1536, 864),
        )
        # 1.5x DPI
        s_150 = _Screen(0, 0, 2560, 1440, 1.5)
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": 0, "top": 0, "width": 3840, "height": 2160}, s_150),  # type: ignore[arg-type]
            (0, 0, 2560, 1440),
        )
        # Negative secondary monitor offset (left of primary)
        s_neg = _Screen(-1920, 0, 1920, 1080, 1.0)
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": -1920, "top": 0, "width": 1920, "height": 1080}, s_neg),  # type: ignore[arg-type]
            (-1920, 0, 1920, 1080),
        )
        # Negative secondary monitor offset with 1.5x DPI when screen is None
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": -2880, "top": -150, "width": 2880, "height": 1620}, None),
            (-2880, -150, 2880, 1620),
        )
        # Negative secondary monitor offset with 1.5x DPI when physical size mismatches screen
        s_diff = _Screen(0, 0, 2560, 1440, 1.5)
        self.assertEqual(
            monitor_rect_to_logical_geometry({"left": -2880, "top": 0, "width": 2880, "height": 1620}, s_diff),  # type: ignore[arg-type]
            (-1920, 0, 1920, 1080),
        )


class TestAudioEngine(unittest.TestCase):
    """Tests for CUDA int8 -> CPU fallback and Whisper transcription."""

    def test_cuda_int8_success_and_cpu_fallback(self) -> None:
        whisper_cfg = WhisperConfig(model_size="small.en", device="auto", compute_type="int8", cpu_compute_type="int8")
        audio_cfg = AudioConfig()

        fake_ct2 = SimpleNamespace(get_cuda_device_count=lambda: 1)
        cuda_model_cls = MagicMock(return_value=MagicMock())
        with (
            patch("smartflow.audio_engine._resolve_whisper_model_cls", return_value=cuda_model_cls),
            patch("smartflow.audio_engine._resolve_ctranslate2", return_value=fake_ct2),
        ):
            engine = AudioEngine(whisper_cfg, audio_cfg)
            engine.load_model()
            self.assertEqual(engine.active_device, "cuda")
            cuda_model_cls.assert_called_once_with("small.en", device="cuda", compute_type="int8")

        # CUDA initialization error -> falls back cleanly to CPU int8
        fallback_model_cls = MagicMock(side_effect=[RuntimeError("CUDA driver missing"), MagicMock()])
        with (
            patch("smartflow.audio_engine._resolve_whisper_model_cls", return_value=fallback_model_cls),
            patch("smartflow.audio_engine._resolve_ctranslate2", return_value=fake_ct2),
        ):
            engine = AudioEngine(whisper_cfg, audio_cfg)
            engine.load_model()
            self.assertEqual(engine.active_device, "cpu")
            self.assertEqual(
                fallback_model_cls.call_args_list[0].kwargs,
                {"device": "cuda", "compute_type": "int8"},
            )
            self.assertEqual(
                fallback_model_cls.call_args_list[1].kwargs,
                {"device": "cpu", "compute_type": "int8"},
            )

    def test_transcribe_audio_with_mocked_whisper_model(self) -> None:
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            [SimpleNamespace(text=" Hello "), SimpleNamespace(text="SmartFlow. ")],
            SimpleNamespace(language="en"),
        )
        fake_ct2 = SimpleNamespace(get_cuda_device_count=lambda: 0)

        with (
            patch("smartflow.audio_engine._resolve_whisper_model_cls", return_value=MagicMock(return_value=mock_model)),
            patch("smartflow.audio_engine._resolve_ctranslate2", return_value=fake_ct2),
            patch("smartflow.audio_engine.np", None),
        ):
            engine = AudioEngine(WhisperConfig(vad_filter=True, vad_min_silence_ms=500), AudioConfig())
            engine.load_model()
            transcript = engine.transcribe_audio([0.05, -0.05, 0.1])

        self.assertEqual(transcript, "Hello SmartFlow.")
        mock_model.transcribe.assert_called_once_with(
            [0.05, -0.05, 0.1],
            language="en",
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

    def test_mute_unmute_discards_frames_and_resets_segmenter(self) -> None:
        engine = AudioEngine(WhisperConfig(), AudioConfig())
        self.assertFalse(engine.is_muted)

        fake_segmenter = MagicMock()
        fake_segmenter.feed.return_value = None
        engine._segmenter = fake_segmenter

        # Muting resets segmenter and discards incoming callback frames
        engine.set_muted(True)
        self.assertTrue(engine.is_muted)
        fake_segmenter.reset.assert_called_once()

        with patch("smartflow.audio_engine._to_mono_float32", return_value=[0.5, 0.5]):
            engine._audio_callback([0.5, 0.5], 2, None, None)
        self.assertTrue(engine._audio_queue.empty())

        # Worker loop skips pre-queued frames while muted
        engine._audio_queue.put_nowait([0.5, 0.5])
        engine._audio_queue.put_nowait(None)
        engine._stop_event.clear()
        engine._worker_loop()
        fake_segmenter.feed.assert_not_called()

        # Unmuting resumes callback ingestion
        engine.set_muted(False)
        self.assertFalse(engine.is_muted)
        with patch("smartflow.audio_engine._to_mono_float32", return_value=[0.2, 0.2]):
            engine._audio_callback([0.2, 0.2], 2, None, None)
        self.assertEqual(engine._audio_queue.get_nowait(), [0.2, 0.2])

    def test_utterance_segmenter_flush_returns_buffered_audio(self) -> None:
        import numpy as np

        audio_cfg = AudioConfig(
            sample_rate=16000,
            block_duration_ms=100,
            energy_threshold=0.012,
            silence_duration_s=0.2,
            min_speech_duration_s=0.2,
            max_utterance_duration_s=5.0,
            pre_roll_s=0.1,
        )
        seg = _UtteranceSegmenter(audio_cfg)
        silence = np.zeros(1600, dtype=np.float32)
        speech = np.full(1600, 0.05, dtype=np.float32)

        self.assertIsNone(seg.feed(silence))
        self.assertIsNone(seg.feed(speech))
        self.assertIsNone(seg.feed(speech))
        self.assertTrue(seg.in_speech)

        # First silent block does not flush yet (needs 2)
        self.assertIsNone(seg.feed(silence))
        # Second silent block flushes: 1 pre-roll + 2 speech + 2 silence = 5 * 1600 samples
        utterance = seg.feed(silence)
        self.assertIsNotNone(utterance)
        assert utterance is not None
        self.assertEqual(len(utterance), 5 * 1600)
        self.assertEqual(utterance.dtype, np.float32)
        self.assertFalse(seg.in_speech)

    def test_set_energy_threshold_and_on_level_callback(self) -> None:
        import numpy as np

        levels: list[tuple[float, float]] = []
        audio_cfg = AudioConfig(energy_threshold=0.012)
        engine = AudioEngine(
            WhisperConfig(),
            audio_cfg,
            on_level=lambda rms, peak: levels.append((rms, peak)),
        )
        engine.set_energy_threshold(0.025)
        self.assertAlmostEqual(engine.audio_config.energy_threshold, 0.025)
        self.assertAlmostEqual(engine._segmenter._threshold, 0.025)

        engine.set_energy_threshold(0.0)
        self.assertAlmostEqual(engine.audio_config.energy_threshold, 0.0005)

        chunk = np.full(1600, 0.01, dtype=np.float32)
        engine._audio_queue.put_nowait(chunk)
        engine._audio_queue.put_nowait(None)
        engine._stop_event.clear()
        engine._worker_loop()
        self.assertEqual(len(levels), 1)
        self.assertAlmostEqual(levels[0][0], 0.01, places=5)
        self.assertAlmostEqual(levels[0][1], 0.01, places=5)

        # Muting emits a zero level so the GUI meter resets cleanly
        engine.set_muted(True)
        self.assertEqual(levels[-1], (0.0, 0.0))


class TestAudioFilter(unittest.TestCase):
    """Tests for zero-API silence and Whisper hallucination pre-filtering."""

    def test_should_skip_utterance_audio(self) -> None:
        import numpy as np

        self.assertEqual(should_skip_utterance_audio(None, 16000, 0.012), (True, "empty_audio"))
        self.assertEqual(
            should_skip_utterance_audio(np.array([], dtype=np.float32), 16000, 0.012),
            (True, "empty_audio"),
        )
        short_audio = np.full(int(16000 * 0.25), 0.1, dtype=np.float32)
        self.assertEqual(
            should_skip_utterance_audio(short_audio, 16000, 0.012, min_duration_s=0.35),
            (True, "too_short"),
        )
        quiet_audio = np.full(int(16000 * 0.5), 0.002, dtype=np.float32)
        self.assertEqual(
            should_skip_utterance_audio(quiet_audio, 16000, 0.012, min_duration_s=0.35),
            (True, "below_energy_threshold"),
        )
        valid_audio = np.full(int(16000 * 0.5), 0.08, dtype=np.float32)
        self.assertEqual(
            should_skip_utterance_audio(valid_audio, 16000, 0.012, min_duration_s=0.35),
            (False, ""),
        )

    def test_is_hallucination_or_empty_transcript(self) -> None:
        filtered_cases = [
            ("", "empty"),
            ("   ", "empty"),
            ("...", "punctuation_only"),
            ("?!", "punctuation_only"),
            ("thank you", "hallucination"),
            ("Thank you.", "hallucination"),
            ("thanks for watching", "hallucination"),
            ("you", "hallucination"),
            ("bye", "hallucination"),
            ("Subtitles by Amara.org", "hallucination"),
        ]
        for text, expected_reason in filtered_cases:
            with self.subTest(text=text):
                self.assertEqual(is_hallucination_or_empty_transcript(text), (True, expected_reason))

        valid_cases = [
            "Open the browser please.",
            "Thank you for sending the quarterly report yesterday.",
            "Remind me to email Sarah at 3pm.",
        ]
        for text in valid_cases:
            with self.subTest(text=text):
                self.assertEqual(is_hallucination_or_empty_transcript(text), (False, ""))

    def test_worker_loop_skips_filtered_audio_and_hallucinations(self) -> None:
        import numpy as np

        transcripts: list[str] = []
        filtered_reasons: list[str] = []
        audio_cfg = AudioConfig(
            sample_rate=16000,
            block_duration_ms=100,
            energy_threshold=0.012,
            min_speech_duration_s=0.35,
        )
        engine = AudioEngine(
            WhisperConfig(),
            audio_cfg,
            on_transcript=transcripts.append,
            on_filtered=filtered_reasons.append,
        )

        quiet_utt = np.full(int(16000 * 0.5), 0.002, dtype=np.float32)
        loud_utt = np.full(int(16000 * 0.5), 0.08, dtype=np.float32)
        engine._segmenter = MagicMock()
        engine._segmenter.feed.side_effect = [quiet_utt, loud_utt]

        with patch.object(engine, "transcribe_audio", return_value="Thank you.") as mock_transcribe:
            engine._audio_queue.put_nowait(np.full(1600, 0.01, dtype=np.float32))
            engine._audio_queue.put_nowait(np.full(1600, 0.08, dtype=np.float32))
            engine._audio_queue.put_nowait(None)
            engine._stop_event.clear()
            engine._worker_loop()

        self.assertEqual(mock_transcribe.call_count, 1)
        self.assertEqual(transcripts, [])
        self.assertEqual(engine.filtered_count, 2)
        self.assertEqual(filtered_reasons, ["below_energy_threshold", "hallucination"])


class TestMainHelpers(unittest.TestCase):
    """Tests for multi-monitor DPI screen matching and on-demand mss capture."""

    def test_match_qscreen_for_monitor_with_dpi(self) -> None:
        class _FakeRect:
            def __init__(self, x: int, y: int, width: int, height: int) -> None:
                self._x, self._y, self._w, self._h = x, y, width, height

            def x(self) -> int:
                return self._x

            def y(self) -> int:
                return self._y

            def width(self) -> int:
                return self._w

            def height(self) -> int:
                return self._h

        class _FakeScreen:
            def __init__(self, name: str, x: int, y: int, w: int, h: int, dpr: float) -> None:
                self.name = name
                self._geom = _FakeRect(x, y, w, h)
                self._dpr = dpr

            def geometry(self) -> _FakeRect:
                return self._geom

            def devicePixelRatio(self) -> float:
                return self._dpr

        primary = _FakeScreen("Primary4K", 0, 0, 2560, 1440, 1.5)
        secondary = _FakeScreen("Side1080p", 2560, 0, 1920, 1080, 1.0)

        matched = match_qscreen_for_monitor(
            {"left": 2560, "top": 0, "width": 1920, "height": 1080},
            [primary, secondary],  # type: ignore[list-item]
        )
        self.assertIs(matched, secondary)

    def test_capture_active_monitor_uses_static_mss_grab(self) -> None:
        fake_shot = SimpleNamespace(rgb=b"rgbbytes", size=(1920, 1080))
        fake_sct = MagicMock()
        fake_sct.monitors = [
            {"left": 0, "top": 0, "width": 3840, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 1920, "top": 0, "width": 1920, "height": 1080},
        ]
        fake_sct.grab.return_value = fake_shot

        fake_mss_cm = MagicMock()
        fake_mss_cm.__enter__.return_value = fake_sct
        fake_mss_cm.__exit__.return_value = False

        fake_mss_tools = types.ModuleType("mss.tools")
        fake_mss_tools.to_png = MagicMock(return_value=b"png-bytes")  # type: ignore[attr-defined]

        fake_mss = types.ModuleType("mss")
        fake_mss.mss = MagicMock(return_value=fake_mss_cm)  # type: ignore[attr-defined]
        fake_mss.tools = fake_mss_tools  # type: ignore[attr-defined]

        with (
            patch.dict(sys.modules, {"mss": fake_mss, "mss.tools": fake_mss_tools}),
            patch("smartflow.main._get_cursor_pos", return_value=(2100, 300)),
        ):
            png_bytes, rect = capture_active_monitor()

        self.assertEqual(png_bytes, b"png-bytes")
        self.assertEqual(rect, {"left": 1920, "top": 0, "width": 1920, "height": 1080})
        fake_sct.grab.assert_called_once_with(fake_sct.monitors[2])

    def test_configure_logging_writes_utf8_file(self) -> None:
        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                log_path = configure_logging(
                    log_file="smartflow_test.log",
                    level="INFO",
                    base_dir=Path(tmpdir),
                )
                logging.getLogger("smartflow.test").info("hello logging check ✓")
                for handler in root_logger.handlers:
                    handler.flush()
                    handler.close()
                root_logger.handlers.clear()

                self.assertTrue(log_path.is_file())
                content = log_path.read_text(encoding="utf-8")
                self.assertIn("[INFO] smartflow.test: hello logging check ✓", content)
        finally:
            for handler in root_logger.handlers:
                handler.close()
            root_logger.handlers = orig_handlers
            root_logger.setLevel(orig_level)

    def test_process_transcript_unified_routing_and_local_fallback(self) -> None:
        def _make_dummy_app(
            with_llm: bool = True,
            route_result: IntentResult | None = None,
        ) -> SimpleNamespace:
            sent_keys: list[list[str]] = []
            typed_texts: list[str] = []
            llm_mock = None
            if with_llm:
                llm_mock = MagicMock()
                llm_mock.route_utterance.return_value = route_result or IntentResult(
                    intent="dictation", text="Cleaned sentence."
                )
            dummy = SimpleNamespace(
                command_router=CommandRouter(key_sender=sent_keys.append, url_opener=MagicMock()),
                llm_client=llm_mock,
                typer=SimpleNamespace(type_text=lambda text: typed_texts.append(text) or True),
                tts=SimpleNamespace(is_speaking=False),
                audio_engine=SimpleNamespace(is_listening=False),
                status_changed=MagicMock(),
                notification_requested=MagicMock(),
                subtitle_ready=MagicMock(),
                subtitle_fade_requested=MagicMock(),
                assistant_state_changed=MagicMock(),
                activity_logged=MagicMock(),
                usage_updated=MagicMock(),
                recent_dictations_updated=MagicMock(),
                error_occurred=MagicMock(),
                stop_speaking=MagicMock(),
                _play_chime=MagicMock(),
                _speak_reply=MagicMock(),
                _run_highlight_for_utterance=MagicMock(return_value=("Settings icon", False)),
                _capture_external_hwnd=lambda: None,
                _emit_activity=lambda **kwargs: SmartFlowApp._emit_activity(dummy, **kwargs),
                _restore_idle_or_listening_state=lambda: SmartFlowApp._restore_idle_or_listening_state(dummy),
                _paste_dictation_text=None,
                _sent_keys=sent_keys,
                _typed_texts=typed_texts,
            )
            dummy._paste_dictation_text = lambda text, perf=None: SmartFlowApp._paste_dictation_text(
                dummy, text, perf=perf
            )
            return dummy

        # (a) Barge-in stop bypasses LLM entirely
        app_stop = _make_dummy_app(with_llm=True)
        self.assertEqual(SmartFlowApp.process_transcript(app_stop, "Stop talking!"), "barge_in")
        app_stop.stop_speaking.assert_called_once()
        app_stop.llm_client.route_utterance.assert_not_called()
        app_stop.subtitle_ready.emit.assert_called_once_with("Stopped speaking", None, 2.0)

        # (b) Empty transcript returns "empty" with zero LLM calls
        app_empty = _make_dummy_app(with_llm=True)
        self.assertEqual(SmartFlowApp.process_transcript(app_empty, "   "), "empty")
        app_empty.llm_client.route_utterance.assert_not_called()

        # (c) AI-routed command executes canonical ID and plays command chime
        app_cmd = _make_dummy_app(
            with_llm=True,
            route_result=IntentResult(intent="command", text="", command="new_tab"),
        )
        with (
            patch("smartflow.main.get_foreground_window_title", return_value="Chrome"),
            patch("smartflow.main.get_foreground_process_name", return_value="chrome.exe"),
        ):
            route_cmd = SmartFlowApp.process_transcript(app_cmd, "switch to a different view please")
        self.assertEqual(route_cmd, "command")
        app_cmd.llm_client.route_utterance.assert_called_once_with(
            "switch to a different view please",
            active_window_title="Chrome",
            active_process_name="chrome.exe",
            smart_polish=False,
        )
        self.assertEqual(app_cmd._sent_keys, [["ctrl", "t"]])
        app_cmd._play_chime.assert_called_once_with("command")
        app_cmd._run_highlight_for_utterance.assert_not_called()

        # (d) Fast zero-API highlight_screen skips route_utterance entirely
        app_hl_fast = _make_dummy_app(with_llm=True)
        with patch("smartflow.main.get_foreground_window_title", return_value="Settings"):
            route_hl_fast = SmartFlowApp.process_transcript(app_hl_fast, "Where's the settings icon?")
        self.assertEqual(route_hl_fast, "highlight_screen")
        app_hl_fast.llm_client.route_utterance.assert_not_called()
        app_hl_fast._run_highlight_for_utterance.assert_called_once()
        self.assertEqual(app_hl_fast._run_highlight_for_utterance.call_args.args[0], "Where's the settings icon?")
        self.assertEqual(app_hl_fast._typed_texts, [])

        # (d2) Ambiguous screen question still goes through route_utterance
        app_hl = _make_dummy_app(
            with_llm=True,
            route_result=IntentResult(intent="screen_question", text="What does that red icon mean?"),
        )
        app_hl._run_screen_question_for_utterance = MagicMock(
            return_value=("It indicates an unsaved warning.", False)
        )
        with (
            patch("smartflow.main.get_foreground_window_title", return_value="Settings"),
            patch("smartflow.main.get_foreground_process_name", return_value="SystemSettings.exe"),
        ):
            route_hl = SmartFlowApp.process_transcript(app_hl, "What does that red icon mean?")
        self.assertEqual(route_hl, "screen_question")
        app_hl.llm_client.route_utterance.assert_called_once_with(
            "What does that red icon mean?",
            active_window_title="Settings",
            active_process_name="SystemSettings.exe",
            smart_polish=False,
        )
        app_hl._run_screen_question_for_utterance.assert_called_once()
        self.assertEqual(
            app_hl._run_screen_question_for_utterance.call_args.args[0],
            "What does that red icon mean?",
        )
        self.assertEqual(app_hl._typed_texts, [])

        # (e) AI-routed dictation pastes cleaned text
        app_dict = _make_dummy_app(
            with_llm=True,
            route_result=IntentResult(intent="dictation", text="Cleaned sentence."),
        )
        with (
            patch("smartflow.main.get_foreground_window_title", return_value="Notes"),
            patch("smartflow.main.get_foreground_process_name", return_value="Notepad.exe"),
        ):
            route_dict = SmartFlowApp.process_transcript(app_dict, "um schedule a meeting")
        self.assertEqual(route_dict, "dictation")
        app_dict.llm_client.route_utterance.assert_called_once_with(
            "um schedule a meeting",
            active_window_title="Notes",
            active_process_name="Notepad.exe",
            smart_polish=False,
        )
        self.assertEqual(app_dict._typed_texts, ["Cleaned sentence."])

        # (f) route_utterance exception falls back to raw paste
        app_err = _make_dummy_app(with_llm=True)
        app_err.llm_client.route_utterance.side_effect = RuntimeError("network down")
        with patch("smartflow.main.get_foreground_window_title", return_value="Notes"):
            route_err = SmartFlowApp.process_transcript(app_err, "raw fallback")
        self.assertEqual(route_err, "dictation")
        self.assertEqual(app_err._typed_texts, ["raw fallback"])

        # (g) Local fallback without API key: command, highlight notice, raw dictation
        app_cmd_nokey = _make_dummy_app(with_llm=False)
        self.assertEqual(SmartFlowApp.process_transcript(app_cmd_nokey, "new tab"), "actions")
        self.assertEqual(app_cmd_nokey._sent_keys, [["ctrl", "t"]])
        app_cmd_nokey._play_chime.assert_called_once_with("command")

        app_hl_nokey = _make_dummy_app(with_llm=False)
        self.assertEqual(
            SmartFlowApp.process_transcript(app_hl_nokey, "Highlight the save button"),
            "highlight",
        )
        app_hl_nokey.notification_requested.emit.assert_called_once()
        app_hl_nokey._run_highlight_for_utterance.assert_not_called()

        app_dict_nokey = _make_dummy_app(with_llm=False)
        self.assertEqual(SmartFlowApp.process_transcript(app_dict_nokey, "raw text works"), "dictation")
        self.assertEqual(app_dict_nokey._typed_texts, ["raw text works"])

        # (h) Hallucination / punctuation-only transcript returns "filtered" with 0 LLM calls
        app_filtered = _make_dummy_app(with_llm=True)
        app_filtered._filter_lock = threading.Lock()
        app_filtered._api_calls_saved = 0
        app_filtered.filter_saved_updated = MagicMock()
        self.assertEqual(SmartFlowApp.process_transcript(app_filtered, "Thank you."), "filtered")
        self.assertEqual(SmartFlowApp.process_transcript(app_filtered, "..."), "filtered")
        self.assertEqual(SmartFlowApp.process_transcript(app_filtered, "Subtitles by Amara.org"), "filtered")
        app_filtered.llm_client.route_utterance.assert_not_called()
        self.assertEqual(app_filtered._api_calls_saved, 3)
        self.assertEqual(
            [c.args[0] for c in app_filtered.filter_saved_updated.emit.call_args_list],
            [1, 2, 3],
        )

        # (i) Unmapped command emits descriptive subtitle hint (never bare "Unknown command")
        app_unmapped = _make_dummy_app(
            with_llm=True,
            route_result=IntentResult(intent="command", text="", command="do_backflip"),
        )
        with patch("smartflow.main.get_foreground_window_title", return_value="Chrome"):
            route_unmapped = SmartFlowApp.process_transcript(app_unmapped, "do a backflip")
        self.assertEqual(route_unmapped, "command")
        app_unmapped.subtitle_ready.emit.assert_called_once()
        hint_text = app_unmapped.subtitle_ready.emit.call_args.args[0]
        self.assertTrue(hint_text)
        self.assertNotEqual(hint_text.strip().lower(), "unknown command")
        self.assertIn("do_backflip", hint_text)
        app_unmapped.status_changed.emit.assert_called_once_with(hint_text)
        app_unmapped.activity_logged.emit.assert_called_once()

    def test_tray_icon_and_fox_avatar_helpers(self) -> None:
        _get_or_create_qapp()
        idle_icon = _create_tray_icon(active=False)
        active_icon = _create_tray_icon(active=True)
        self.assertFalse(idle_icon.isNull())
        self.assertFalse(active_icon.isNull())

        # _on_tts_audio_chunk scales & clamps safely
        rms_values: list[float] = []
        dummy = SimpleNamespace(
            _is_shutting_down=False,
            tts_rms_updated=SimpleNamespace(emit=rms_values.append),
        )
        SmartFlowApp._on_tts_audio_chunk(dummy, 0.1)
        SmartFlowApp._on_tts_audio_chunk(dummy, 0.5)
        SmartFlowApp._on_tts_audio_chunk(dummy, -0.2)
        SmartFlowApp._on_tts_audio_chunk(dummy, float("nan"))
        SmartFlowApp._on_tts_audio_chunk(dummy, float("inf"))
        self.assertAlmostEqual(rms_values[0], 0.45, places=5)
        self.assertEqual(rms_values[1:], [1.0, 0.0, 0.0, 0.0])

        # set_edge_glow_enabled syncs overlay, tray action, window, and persists config
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg_path.write_text(json.dumps({"overlay": {"edge_glow_enabled": True}}), encoding="utf-8")
            fake_action = MagicMock()
            fake_window = MagicMock()
            fake_glow = MagicMock()
            app_dummy = SimpleNamespace(
                config=AppConfig(config_path=cfg_path, overlay=OverlayConfig(edge_glow_enabled=True)),
                edge_glow=fake_glow,
                _edge_glow_action=fake_action,
                window=fake_window,
            )
            SmartFlowApp.set_edge_glow_enabled(app_dummy, False, persist=True)
            self.assertFalse(app_dummy.config.overlay.edge_glow_enabled)
            fake_glow.set_enabled.assert_called_once_with(False)
            fake_action.setChecked.assert_called_once_with(False)
            fake_window.set_edge_glow_checked.assert_called_once_with(False)
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(saved["overlay"]["edge_glow_enabled"])

    def test_process_transcript_clipboard_action_empty_and_non_empty(self) -> None:
        fake_pyperclip = types.SimpleNamespace(paste=MagicMock(return_value="   "))

        def _make_clip_app(clip_result: ClipboardActionResult | None = None) -> SimpleNamespace:
            typed_texts: list[str] = []
            llm_mock = MagicMock()
            llm_mock.route_utterance.return_value = IntentResult(
                intent="clipboard_action",
                text="",
                command=None,
                clipboard_instruction="Summarize this",
            )
            if clip_result is not None:
                llm_mock.process_clipboard_action.return_value = clip_result
            dummy = SimpleNamespace(
                command_router=CommandRouter(key_sender=MagicMock(), url_opener=MagicMock()),
                llm_client=llm_mock,
                typer=SimpleNamespace(type_text=lambda text: typed_texts.append(text) or True),
                tts=SimpleNamespace(is_speaking=False),
                audio_engine=SimpleNamespace(is_listening=False),
                status_changed=MagicMock(),
                notification_requested=MagicMock(),
                subtitle_ready=MagicMock(),
                assistant_state_changed=MagicMock(),
                activity_logged=MagicMock(),
                usage_updated=MagicMock(),
                recent_dictations_updated=MagicMock(),
                error_occurred=MagicMock(),
                _play_chime=MagicMock(),
                _speak_reply=MagicMock(),
                _capture_external_hwnd=lambda: None,
                _typed_texts=typed_texts,
            )
            dummy._emit_activity = lambda **kwargs: SmartFlowApp._emit_activity(dummy, **kwargs)
            dummy._restore_idle_or_listening_state = lambda: SmartFlowApp._restore_idle_or_listening_state(dummy)
            return dummy

        # Empty clipboard -> speaks "Clipboard is empty." without calling process_clipboard_action
        app_empty = _make_clip_app()
        with (
            patch("smartflow.main.pyperclip", fake_pyperclip),
            patch("smartflow.main.get_foreground_window_title", return_value="Discord"),
        ):
            route = SmartFlowApp.process_transcript(app_empty, "summarize my clipboard")
        self.assertEqual(route, "clipboard_action")
        app_empty._speak_reply.assert_called_once()
        self.assertEqual(app_empty._speak_reply.call_args.args[0], "Clipboard is empty.")
        app_empty.llm_client.process_clipboard_action.assert_not_called()
        self.assertEqual(app_empty._typed_texts, [])

        # Non-empty summarize (should_paste=False) -> speaks reply without pasting
        fake_pyperclip.paste.return_value = "Quarterly earnings rose 12 percent."
        app_sum = _make_clip_app(
            ClipboardActionResult(response_text="Earnings rose 12%.", should_paste=False)
        )
        with (
            patch("smartflow.main.pyperclip", fake_pyperclip),
            patch("smartflow.main.get_foreground_window_title", return_value="Gmail"),
        ):
            route = SmartFlowApp.process_transcript(app_sum, "summarize this")
        self.assertEqual(route, "clipboard_action")
        app_sum.llm_client.process_clipboard_action.assert_called_once_with(
            "Quarterly earnings rose 12 percent.",
            "Summarize this",
            active_window_title="Gmail",
        )
        self.assertEqual(app_sum._typed_texts, [])
        app_sum._speak_reply.assert_called_once()
        self.assertEqual(app_sum._speak_reply.call_args.args[0], "Earnings rose 12%.")

        # Non-empty rewrite (should_paste=True) -> pastes AND speaks reply
        app_fix = _make_clip_app(
            ClipboardActionResult(response_text="Polished sentence.", should_paste=True)
        )
        with (
            patch("smartflow.main.pyperclip", fake_pyperclip),
            patch("smartflow.main.get_foreground_window_title", return_value="Word"),
        ):
            route = SmartFlowApp.process_transcript(app_fix, "rewrite my clipboard")
        self.assertEqual(route, "clipboard_action")
        self.assertEqual(app_fix._typed_texts, ["Polished sentence."])
        app_fix._speak_reply.assert_called_once()
        self.assertEqual(app_fix._speak_reply.call_args.args[0], "Polished sentence.")

    def test_screen_question_emits_highlight_and_spoken_reply(self) -> None:
        monitor_rect = {"left": 0, "top": 0, "width": 1920, "height": 1080}

        for result, expected_spoken in (
            (
                HighlightResult(10, 20, 200, 300, "Save button", "Click Save in the toolbar."),
                "Click Save in the toolbar.",
            ),
            (
                HighlightResult(10, 20, 200, 300, "Save button", ""),
                "Save button",
            ),
        ):
            with self.subTest(expected_spoken=expected_spoken):
                dummy = SimpleNamespace(
                    llm_client=MagicMock(),
                    _highlight_in_progress=threading.Lock(),
                    highlight_ready=MagicMock(),
                    _speak_reply=MagicMock(),
                    error_occurred=MagicMock(),
                )
                dummy.llm_client.analyze_screen_highlight.return_value = result
                with patch(
                    "smartflow.main.capture_active_monitor",
                    return_value=(b"png-bytes", monitor_rect),
                ):
                    SmartFlowApp._run_highlight_for_utterance(dummy, "Where is Save?")

                dummy.highlight_ready.emit.assert_called_once_with(
                    10, 20, 200, 300, "Save button", monitor_rect
                )
                dummy._speak_reply.assert_called_once_with(
                    expected_spoken, monitor_rect=monitor_rect, perf=None
                )

    def test_stop_speaking_and_esc_barge_in_listener(self) -> None:
        dummy = SimpleNamespace(
            _speak_lock=threading.Lock(),
            _speak_seq=1,
            _esc_key="ESC",
            tts=MagicMock(is_speaking=False),
            audio_engine=MagicMock(is_listening=False),
            subtitle_fade_requested=MagicMock(),
            assistant_state_changed=MagicMock(),
            stop_speaking=None,
        )
        dummy.stop_speaking = lambda: SmartFlowApp.stop_speaking(dummy)

        # Direct stop_speaking() stops TTS, unmutes mic, fades subtitle, increments seq
        SmartFlowApp.stop_speaking(dummy)
        self.assertEqual(dummy._speak_seq, 2)
        dummy.tts.stop.assert_called_once()
        dummy.audio_engine.set_muted.assert_called_once_with(False)
        dummy.subtitle_fade_requested.emit.assert_called_once_with(0)

        # Reset mocks for Esc listener tests
        dummy.tts.stop.reset_mock()
        dummy.audio_engine.set_muted.reset_mock()
        dummy.subtitle_fade_requested.emit.reset_mock()

        # Esc while NOT speaking does nothing
        dummy.tts.is_speaking = False
        SmartFlowApp._on_key_press(dummy, "ESC")
        dummy.tts.stop.assert_not_called()

        # Non-Esc key while speaking does nothing
        dummy.tts.is_speaking = True
        SmartFlowApp._on_key_press(dummy, "ENTER")
        dummy.tts.stop.assert_not_called()

        # Esc while speaking triggers stop_speaking()
        SmartFlowApp._on_key_press(dummy, "ESC")
        dummy.tts.stop.assert_called_once()
        dummy.audio_engine.set_muted.assert_called_once_with(False)
        dummy.subtitle_fade_requested.emit.assert_called_once_with(0)

    def test_speak_reply_stale_token_guard(self) -> None:
        captured: dict[str, object] = {}

        def fake_speak(text: str, on_start=None, on_finish=None) -> None:
            captured["text"] = text
            captured["on_start"] = on_start
            captured["on_finish"] = on_finish

        dummy = SimpleNamespace(
            _is_shutting_down=False,
            _voice_mode="hybrid_piper",
            _speak_lock=threading.Lock(),
            _speak_seq=0,
            tts=SimpleNamespace(is_loaded=True, speak=fake_speak, stop=MagicMock()),
            audio_engine=MagicMock(is_listening=True),
            subtitle_ready=MagicMock(),
            subtitle_fade_requested=MagicMock(),
            assistant_state_changed=MagicMock(),
        )
        SmartFlowApp._speak_reply(dummy, "Hello there")
        self.assertEqual(dummy._speak_seq, 1)
        captured["on_start"]()  # type: ignore[misc]
        dummy.audio_engine.set_muted.assert_called_once_with(True)

        # Simulate barge-in interrupting first reply
        dummy.audio_engine.set_muted.reset_mock()
        dummy.subtitle_fade_requested.emit.reset_mock()
        SmartFlowApp.stop_speaking(dummy)
        dummy.audio_engine.set_muted.assert_called_once_with(False)
        dummy.subtitle_fade_requested.emit.assert_called_once_with(0)

        # Stale on_finish from interrupted utterance must NOT unmute or fade
        dummy.audio_engine.set_muted.reset_mock()
        dummy.subtitle_fade_requested.emit.reset_mock()
        captured["on_finish"]()  # type: ignore[misc]
        dummy.audio_engine.set_muted.assert_not_called()
        dummy.subtitle_fade_requested.emit.assert_not_called()

    def test_start_global_hotkeys_registers_only_non_empty_hotkeys(self) -> None:
        registered_maps: list[dict[str, object]] = []

        class _FakeGlobalHotKeys:
            def __init__(self, mapping: dict[str, object]) -> None:
                registered_maps.append(mapping)

            def start(self) -> None:
                pass

        fake_kb = types.ModuleType("pynput.keyboard")
        fake_kb.GlobalHotKeys = _FakeGlobalHotKeys  # type: ignore[attr-defined]
        fake_kb.Key = SimpleNamespace(esc="ESC")  # type: ignore[attr-defined]
        fake_kb.Listener = MagicMock()  # type: ignore[attr-defined]
        fake_pynput = types.ModuleType("pynput")
        fake_pynput.keyboard = fake_kb  # type: ignore[attr-defined]

        dummy = SimpleNamespace(
            config=SimpleNamespace(
                hotkeys=HotkeysConfig(
                    toggle_listening="<ctrl>+<alt>+<space>",
                    screen_highlight="",
                )
            ),
            _hotkeys=None,
            _esc_listener=None,
            _esc_key=None,
            _on_key_press=lambda _key: None,
            _start_esc_listener=lambda: SmartFlowApp._start_esc_listener(dummy),
            _on_hotkey_toggle_listening=lambda: None,
            _on_hotkey_screen_highlight=lambda: None,
            _show_tray_message=MagicMock(),
        )
        with patch.dict(sys.modules, {"pynput": fake_pynput, "pynput.keyboard": fake_kb}):
            SmartFlowApp._start_global_hotkeys(dummy)

        self.assertEqual(len(registered_maps), 1)
        self.assertEqual(list(registered_maps[0].keys()), ["<ctrl>+<alt>+<space>"])

    def test_latency_defaults_jpeg_resize_fast_precheck_and_perf_logs(self) -> None:
        # 1. Verify tighter latency defaults
        cfg_audio = AudioConfig()
        cfg_whisper = WhisperConfig()
        cfg_typer = TyperConfig()
        cfg_tts = TTSConfig()
        self.assertAlmostEqual(cfg_audio.silence_duration_s, 0.4)
        self.assertEqual(cfg_whisper.vad_min_silence_ms, 350)
        self.assertFalse(cfg_whisper.condition_on_previous_text)
        self.assertEqual(cfg_typer.paste_delay_ms, 35)
        self.assertAlmostEqual(cfg_tts.length_scale, 0.82)

        # 2. Verify fast screen visual pre-check helpers (split highlight_screen vs screen_question)
        self.assertFalse(is_fast_screen_question("Where is the send button?"))
        self.assertFalse(is_fast_screen_question("Click on save"))
        self.assertFalse(is_fast_screen_question("Highlight the error"))
        self.assertFalse(is_fast_screen_question("Show me that icon on the screen"))
        self.assertTrue(is_fast_screen_question("What is on my screen?"))
        self.assertTrue(is_fast_screen_question("Explain this error"))
        self.assertTrue(is_fast_screen_question("Read this"))
        self.assertTrue(is_fast_screen_question("What does this error mean?"))
        self.assertTrue(is_fast_screen_question("Look this up"))
        self.assertFalse(is_fast_screen_question("What does that red icon mean?"))
        self.assertFalse(is_fast_screen_question("Remind me to email Sarah tomorrow"))

        # 3. Verify JPEG resize/encode (1920x1080 -> 1280x720) and mime auto-detection
        _get_or_create_qapp()
        rgb = bytes([30, 80, 140]) * (1920 * 1080)
        jpeg_bytes, mime = _encode_jpeg_from_rgb(rgb, 1920, 1080, max_edge=1280, quality=75)
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(jpeg_bytes[:2], b"\xff\xd8")
        from PyQt6.QtGui import QImage

        decoded = QImage.fromData(jpeg_bytes, "JPEG")
        self.assertFalse(decoded.isNull())
        self.assertEqual(decoded.width(), 1280)
        self.assertEqual(decoded.height(), 720)

        fake_client = MagicMock()
        fake_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {"ymin": 10, "xmin": 20, "ymax": 100, "xmax": 200, "label": "Btn", "answer": "Top left."}
            )
        )
        llm = GeminiClient(api_key="k", models=ModelsConfig(), genai_client=fake_client)
        llm.analyze_screen_highlight(jpeg_bytes, "Where is btn?")
        sent_image = fake_client.interactions.create.call_args.kwargs["input"][0]
        self.assertEqual(sent_image["mime_type"], "image/jpeg")

        # 4. Verify [PERF] log line contains every required stage timing field
        with self.assertLogs("smartflow.main", level="INFO") as logs:
            _log_perf_metrics(
                "screen_question",
                {
                    "vad_wait_ms": 500.0,
                    "whisper_ms": 340.5,
                    "intent_ms": 0.0,
                    "vision_ms": 2150.2,
                    "paste_ms": None,
                    "tts_start_ms": 118.3,
                },
            )
        joined = "\n".join(logs.output)
        for token in (
            "[PERF] route=screen_question",
            "vad_wait_ms=500.0",
            "whisper_ms=340.5",
            "intent_ms=0.0",
            "vision_ms=2150.2",
            "paste_ms=n/a",
            "tts_start_ms=118.3",
            "total_ms=3109.0",
        ):
            self.assertIn(token, joined)

    def test_fast_visual_precheck_skips_router_and_logs_perf(self) -> None:
        phrases = [
            ("where is the save button", "highlight_screen"),
            ("where's the settings icon", "highlight_screen"),
            ("highlight the submit button", "highlight_screen"),
            ("show me the toolbar", "highlight_screen"),
            ("point to the close icon", "highlight_screen"),
            ("find the search box", "highlight_screen"),
            ("what is on the screen", "screen_question"),
            ("what does this error mean", "screen_question"),
        ]
        for phrase, expected_route in phrases:
            with self.subTest(phrase=phrase):
                dummy = SimpleNamespace(
                    command_router=CommandRouter(key_sender=MagicMock(), url_opener=MagicMock()),
                    llm_client=MagicMock(),
                    typer=MagicMock(),
                    tts=SimpleNamespace(is_speaking=False),
                    audio_engine=SimpleNamespace(
                        is_listening=False,
                        get_last_perf=lambda: {"vad_wait_ms": 400.0, "whisper_ms": 220.0},
                    ),
                    status_changed=MagicMock(),
                    notification_requested=MagicMock(),
                    subtitle_ready=MagicMock(),
                    assistant_state_changed=MagicMock(),
                    activity_logged=MagicMock(),
                    usage_updated=MagicMock(),
                    recent_dictations_updated=MagicMock(),
                    error_occurred=MagicMock(),
                    _highlight_in_progress=threading.Lock(),
                    highlight_ready=MagicMock(),
                    _speak_reply=MagicMock(),
                    _capture_external_hwnd=lambda: None,
                    _emit_activity=lambda **kwargs: SmartFlowApp._emit_activity(dummy, **kwargs),
                    _restore_idle_or_listening_state=lambda: "off",
                )
                dummy._run_highlight_for_utterance = (
                    lambda utt, perf=None: SmartFlowApp._run_highlight_for_utterance(dummy, utt, perf=perf)
                )
                dummy._run_screen_question_for_utterance = (
                    lambda utt, perf=None: SmartFlowApp._run_screen_question_for_utterance(dummy, utt, perf=perf)
                )
                dummy.llm_client.analyze_screen_highlight.return_value = HighlightResult(
                    10, 20, 100, 200, "Button", "Right there."
                )
                dummy.llm_client.answer_screen_question.return_value = "That is a warning dialog."
                with (
                    patch("smartflow.main.get_foreground_window_title", return_value="Chrome"),
                    patch(
                        "smartflow.main.capture_active_monitor",
                        return_value=(b"\xff\xd8fake", {"left": 0, "top": 0, "width": 1920, "height": 1080}),
                    ),
                    self.assertLogs("smartflow.main", level="INFO") as logs,
                ):
                    route = SmartFlowApp.process_transcript(dummy, phrase)

                self.assertEqual(route, expected_route)
                dummy.llm_client.route_utterance.assert_not_called()
                joined = "\n".join(logs.output)
                self.assertIn(f"[PERF] route={expected_route}", joined)
                self.assertIn("fast_path=True", joined)
                self.assertIn("intent_ms=0.0", joined)
                self.assertNotIn("capture_ms=n/a", joined)
                self.assertNotIn("vision_ms=n/a", joined)

    def test_capture_active_monitor_default_jpeg_quality_and_max_edge(self) -> None:
        import inspect

        sig = inspect.signature(capture_active_monitor)
        self.assertEqual(sig.parameters["max_edge"].default, 1280)
        self.assertEqual(sig.parameters["jpeg_quality"].default, 80)

        enc_sig = inspect.signature(_encode_jpeg_from_rgb)
        self.assertEqual(enc_sig.parameters["max_edge"].default, 1280)
        self.assertEqual(enc_sig.parameters["quality"].default, 80)

        # Confirm capture_active_monitor invokes _encode_jpeg_from_rgb with max_edge=1280, quality=80
        rgb = bytes([20, 40, 60]) * (1920 * 1080)
        fake_shot = SimpleNamespace(rgb=rgb, size=(1920, 1080))
        fake_sct = MagicMock()
        fake_sct.monitors = [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]
        fake_sct.grab.return_value = fake_shot
        fake_mss_cm = MagicMock()
        fake_mss_cm.__enter__.return_value = fake_sct
        fake_mss_cm.__exit__.return_value = False
        fake_mss_tools = types.ModuleType("mss.tools")
        fake_mss_tools.to_png = MagicMock(return_value=b"png")  # type: ignore[attr-defined]
        fake_mss = types.ModuleType("mss")
        fake_mss.mss = MagicMock(return_value=fake_mss_cm)  # type: ignore[attr-defined]
        fake_mss.tools = fake_mss_tools  # type: ignore[attr-defined]

        _get_or_create_qapp()
        with (
            patch.dict(sys.modules, {"mss": fake_mss, "mss.tools": fake_mss_tools}),
            patch("smartflow.main._get_cursor_pos", return_value=(100, 100)),
            patch("smartflow.main._encode_jpeg_from_rgb", wraps=_encode_jpeg_from_rgb) as mock_enc,
        ):
            data, rect = capture_active_monitor()

        self.assertEqual(data[:2], b"\xff\xd8")
        self.assertEqual(rect, {"left": 0, "top": 0, "width": 1920, "height": 1080})
        self.assertEqual(mock_enc.call_args.kwargs["max_edge"], 1280)
        self.assertEqual(mock_enc.call_args.kwargs["quality"], 80)

    def test_perf_log_format_includes_all_required_fields(self) -> None:
        with self.assertLogs("smartflow.main", level="INFO") as logs:
            _log_perf_metrics(
                "actions",
                {
                    "fast_path": True,
                    "vad_wait_ms": 100.0,
                    "whisper_ms": 250.5,
                    "intent_ms": 0.0,
                    "capture_ms": 15.2,
                    "vision_ms": 300.3,
                    "action_ms": 42.0,
                    "paste_ms": None,
                    "tts_start_ms": None,
                },
            )
        line = logs.output[0]
        for token in (
            "[PERF] route=actions",
            "fast_path=True",
            "whisper_ms=250.5",
            "intent_ms=0.0",
            "capture_ms=15.2",
            "vision_ms=300.3",
            "action_ms=42.0",
            "total_ms=708.0",
        ):
            self.assertIn(token, line)


_SHARED_QAPP: object | None = None


def _get_or_create_qapp() -> object:
    global _SHARED_QAPP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    _SHARED_QAPP = app
    return app


class TestEdgeGlowOverlay(unittest.TestCase):
    """Headless state-transition tests for Gemini-style EdgeGlowOverlay."""

    def test_state_transitions_aliases_and_enable_toggle(self) -> None:
        _get_or_create_qapp()
        overlay = EdgeGlowOverlay(config=OverlayConfig(edge_glow_enabled=True))
        try:
            self.assertEqual(overlay.state, "off")
            self.assertTrue(overlay.enabled)
            self.assertFalse(overlay.isVisible())

            overlay.set_state("listening")
            self.assertEqual(overlay.state, "listening")
            self.assertTrue(overlay.isVisible())
            self.assertTrue(overlay._anim_timer.isActive())

            overlay.set_state("speaking")
            self.assertEqual(overlay.state, "processing")
            self.assertTrue(overlay.isVisible())

            overlay.set_state("idle")
            self.assertEqual(overlay.state, "off")
            self.assertFalse(overlay.isVisible())
            self.assertFalse(overlay._anim_timer.isActive())

            overlay.set_state("hidden")
            self.assertEqual(overlay.state, "off")

            overlay.set_state("processing")
            self.assertTrue(overlay.isVisible())
            overlay.set_enabled(False)
            self.assertFalse(overlay.enabled)
            self.assertFalse(overlay.isVisible())
            self.assertFalse(overlay._anim_timer.isActive())

            # Re-enabling restores visibility for active non-off state
            overlay.set_enabled(True)
            self.assertTrue(overlay.enabled)
            self.assertTrue(overlay.isVisible())

            overlay.clear()
            self.assertEqual(overlay.state, "off")
            self.assertFalse(overlay.isVisible())

            with self.assertRaises(ValueError):
                overlay.set_state("invalid_state")
        finally:
            overlay.clear()


class TestSubtitleHUD(unittest.TestCase):
    """Tests for glassmorphic SubtitleHUD sizing and separate fade animations."""

    def test_geometry_and_fade_animations(self) -> None:
        from PyQt6.QtCore import QRect

        _get_or_create_qapp()
        hud = SubtitleHUD(config=OverlayConfig())
        try:
            self.assertEqual(hud.fade_in_duration_ms, 180)
            self.assertEqual(hud.fade_out_duration_ms, 350)
            self.assertEqual(hud._CORNER_RADIUS, 18)

            screen_geom = QRect(0, 0, 1920, 1080)
            long_text = " ".join(["Smiley Fox Assistant glassmorphic subtitle wrapping cleanly."] * 8)
            rect = hud._compute_geometry(long_text, screen_geom)
            self.assertLessEqual(rect.width(), round(1920 * 0.65) + 1)
            self.assertGreater(rect.height(), 50)

            hud.show_subtitle("Hello fox!", duration_seconds=None)
            self.assertTrue(hud.isVisible())
            # Triggering fade-in animation started _fade_in_anim
            self.assertEqual(hud._fade_in_anim.duration(), 180)
            hud._fade_in_anim.setCurrentTime(180)
            self.assertTrue(hud.isVisible())  # fade-in completion must NOT hide HUD

            hud.fade_out(delay_ms=0)
            self.assertEqual(hud._fade_out_anim.duration(), 350)
            hud._fade_out_anim.stop()
            hud._on_fade_finished()
            self.assertFalse(hud.isVisible())
        finally:
            hud.clear()


class TestFoxAvatarAndTTS(unittest.TestCase):
    """Tests for FoxAvatarWidget helpers, QPainter fallback, and PiperTTS RMS streaming."""

    def test_fox_avatar_helpers(self) -> None:
        from PyQt6.QtCore import QRect

        self.assertEqual(clamp_rms(-0.5), 0.0)
        self.assertEqual(clamp_rms(1.8), 1.0)
        self.assertEqual(clamp_rms(float("nan")), 0.0)
        self.assertEqual(clamp_rms(float("inf")), 0.0)
        self.assertEqual(clamp_rms(float("-inf")), 0.0)
        self.assertEqual(clamp_rms("not-a-number"), 0.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(clamp_rms(0.42), 0.42, places=5)

        for raw, expected in (
            ("off", "idle"),
            ("idle", "idle"),
            ("hidden", "idle"),
            ("listening", "listening"),
            ("processing", "processing"),
            ("speaking", "speaking"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_avatar_state(raw), expected)

        with self.assertRaises(ValueError):
            normalize_avatar_state("dancing")

        geom = compute_avatar_geometry(QRect(0, 0, 1920, 1032), size=210, margin_right=20, margin_bottom=16)
        self.assertEqual(geom.width(), 210)
        self.assertEqual(geom.height(), 210)
        self.assertEqual(geom.x(), 1920 - 210 - 20)
        self.assertEqual(geom.y(), 1032 - 210 - 16)

    def test_fox_avatar_widget_offscreen_lifecycle(self) -> None:
        _get_or_create_qapp()
        widget = FoxAvatarWidget(config=AvatarConfig(enabled=True))
        try:
            self.assertEqual(widget.backend, "qpainter")
            self.assertTrue(widget.enabled)
            self.assertEqual(widget.state, "idle")
            self.assertEqual(widget.rms, 0.0)

            for st in ("listening", "processing", "speaking", "off"):
                widget.set_state(st)
                expected = "idle" if st == "off" else st
                self.assertEqual(widget.state, expected)

            widget.set_rms(1.5)
            self.assertEqual(widget.rms, 1.0)
            widget.set_rms(-0.3)
            self.assertEqual(widget.rms, 0.0)
            widget.set_rms(0.6)
            self.assertAlmostEqual(widget.rms, 0.6, places=5)

            widget.set_enabled(False)
            self.assertFalse(widget.enabled)
            self.assertFalse(widget.isVisible())
            widget.set_enabled(True)
            self.assertTrue(widget.enabled)

            widget.clear()
            self.assertEqual(widget.rms, 0.0)
            self.assertEqual(widget.state, "idle")
        finally:
            widget.shutdown()
            widget.shutdown()  # idempotent

    def test_piper_tts_speak_streams_rms_and_resets_to_zero(self) -> None:
        import numpy as np

        written_chunks: list[int] = []
        rms_samples: list[float] = []
        finished = threading.Event()

        class _FakeOutputStream:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def start(self) -> None:
                pass

            def write(self, data: object) -> None:
                written_chunks.append(len(data))  # type: ignore[arg-type]

            def stop(self) -> None:
                pass

            def abort(self) -> None:
                pass

            def close(self) -> None:
                pass

        fake_sd = SimpleNamespace(OutputStream=_FakeOutputStream)
        fake_chunk = SimpleNamespace(
            sample_rate=22050,
            sample_channels=1,
            audio_float_array=np.full(2205, 0.25, dtype=np.float32),  # ~0.1s -> two 50ms slices
        )
        fake_voice = SimpleNamespace(synthesize=lambda _text, syn_config=None: iter([fake_chunk]))
        fake_syn_cfg = lambda length_scale=1.0: SimpleNamespace(length_scale=length_scale)

        tts = PiperTTS(config=TTSConfig(length_scale=0.82))
        tts._voice = fake_voice

        with (
            patch("smartflow.tts._resolve_sounddevice", return_value=fake_sd),
            patch("smartflow.tts._resolve_numpy", return_value=np),
            patch("smartflow.tts._import_synthesis_config", return_value=fake_syn_cfg),
        ):
            tts.speak(
                "Hello",
                on_finish=finished.set,
                on_audio_chunk=rms_samples.append,
            )
            self.assertTrue(finished.wait(timeout=3.0))

        self.assertGreaterEqual(len(written_chunks), 2)
        self.assertGreaterEqual(len(rms_samples), 3)
        self.assertAlmostEqual(rms_samples[0], 0.25, places=3)
        self.assertEqual(rms_samples[-1], 0.0)

    def test_glb_path_resolution_and_missing_fallback(self) -> None:
        expected_glb = (Path(__file__).resolve().parent.parent / DEFAULT_GLB_REL_PATH).resolve()
        self.assertEqual(resolve_glb_path(DEFAULT_GLB_REL_PATH), expected_glb)
        self.assertIsNone(resolve_glb_path("assets/does_not_exist.glb"))
        self.assertIsNone(resolve_glb_path(""))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            exe_dir = tmp_path / "app"
            meipass_dir = tmp_path / "bundle"
            exe_dir.mkdir()
            meipass_dir.mkdir()
            bundled_glb = meipass_dir / "assets" / "smiley_fox.glb"
            bundled_glb.parent.mkdir(parents=True)
            bundled_glb.write_bytes(b"glTF")

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "executable", str(exe_dir / "SmileyFox.exe")),
                patch.object(sys, "_MEIPASS", str(meipass_dir), create=True),
            ):
                self.assertEqual(resolve_glb_path("assets/smiley_fox.glb"), bundled_glb.resolve())

        _get_or_create_qapp()
        widget = FoxAvatarWidget(config=AvatarConfig(enabled=True, glb_path="assets/does_not_exist.glb"))
        try:
            self.assertEqual(widget.backend, "qpainter")
            self.assertIsNone(widget.resolved_glb_path)
        finally:
            widget.shutdown()

    def test_webengine_html_includes_importmap_vertex_colors_and_animations(self) -> None:
        html = _build_webengine_html("smartflow://avatar/smiley_fox.glb")
        for token in (
            '<script type="importmap">',
            '"three":',
            '"three/addons/":',
            "GLTFLoader",
            "smartflow://avatar/smiley_fox.glb",
            "vertexColors = true",
            "computeVertexNormals",
            "0xff9a3c",
            "idle",
            "listening",
            "processing",
            "speaking",
            "BASE_YAW",
            "model.rotation.z = Math.PI / 2",
        ):
            with self.subTest(token=token):
                self.assertIn(token, html)

    def test_main_module_has_no_undefined_project_root(self) -> None:
        main_src = (Path(__file__).resolve().parent.parent / "smartflow" / "main.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("_PROJECT_ROOT", main_src)


class TestSmartFlowWindow(unittest.TestCase):
    """Headless creation and state-sync tests for standalone SmartFlowWindow."""

    def test_window_creation_updates_and_close_behavior(self) -> None:
        _get_or_create_qapp()
        cfg = AppConfig(
            audio=AudioConfig(energy_threshold=0.014),
            overlay=OverlayConfig(edge_glow_enabled=True),
            tts=TTSConfig(voice_mode="silent"),
            avatar=AvatarConfig(enabled=True),
        )
        win = SmartFlowWindow(config=cfg)
        try:
            self.assertEqual(win.windowTitle(), "Smiley Fox Assistant")
            self.assertAlmostEqual(win._mic_meter.threshold, 0.014)
            self.assertTrue(win._edge_glow_checkbox.isChecked())
            self.assertFalse(hasattr(win, "_fox_avatar_checkbox"))
            self.assertFalse(hasattr(win, "_screen_aware_roaming_checkbox"))
            self.assertEqual(win._voice_mode_combo.currentData(), "silent")

            # Filter-saved badge and Screen Glow & Status Badge checkbox signal/setter
            win.set_api_calls_saved(12)
            self.assertEqual(win._filter_saved_badge.text(), "API calls saved by local filter: 12")

            glow_toggles: list[bool] = []
            win.edge_glow_toggled.connect(glow_toggles.append)
            win._edge_glow_checkbox.setChecked(False)
            self.assertEqual(glow_toggles, [False])
            win.set_edge_glow_checked(True)
            self.assertTrue(win._edge_glow_checkbox.isChecked())
            self.assertEqual(glow_toggles, [False])  # setter blocks signals

            # Live threshold slider emits changed & updates meter
            emitted_thr: list[float] = []
            win.energy_threshold_changed.connect(emitted_thr.append)
            win._threshold_slider.setValue(200)  # 0.0200
            self.assertAlmostEqual(emitted_thr[-1], 0.02)
            self.assertAlmostEqual(win._mic_meter.threshold, 0.02)

            # Mic level & state updates
            win.update_mic_level(0.032, 0.08)
            self.assertAlmostEqual(win._mic_meter.rms, 0.032)

            win.set_listening_state(True)
            self.assertEqual(win._toggle_btn.text(), "Stop Listening")
            win.set_assistant_state("speaking")
            self.assertEqual(win._status_pill.text(), "Speaking")
            win.set_model_status("Whisper (CUDA) • Piper Ready")
            self.assertIn("CUDA", win._model_status_label.text())

            # Activity feed, usage, and recent dictations
            win.append_activity(
                {
                    "timestamp": "21:40:00",
                    "intent": "dictation",
                    "window_title": "VS Code",
                    "raw_transcript": "um hello world",
                    "output": "Hello world.",
                }
            )
            self.assertIn("Hello world.", win._activity_feed.toPlainText())
            win.update_usage({"gemini-3.5-flash-lite": 7}, 7)
            self.assertIn("gemini-3.5-flash-lite: 7", win._usage_label.text())
            self.assertIn("Total today: 7", win._usage_label.text())

            win.update_recent_dictations(["First paste", "Second paste"])
            self.assertEqual(win._recent_list.count(), 2)
            clicked: list[int] = []
            win.recent_dictation_clicked.connect(clicked.append)
            win._recent_list.itemClicked.emit(win._recent_list.item(1))
            self.assertEqual(clicked, [1])

            # Closing normally hides to tray instead of destroying
            win.show()
            win.close()
            self.assertFalse(win.isVisible())
        finally:
            win.force_close()


class TestIconAndAvatar(unittest.TestCase):
    """Tests for generated fox icons and smooth RMS lip-sync easing."""

    def test_icon_png_and_ico_dimensions(self) -> None:
        from PyQt6.QtGui import QIcon, QImage

        _get_or_create_qapp()
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        png_path = assets_dir / "smiley_fox_icon.png"
        ico_path = assets_dir / "smiley_fox_icon.ico"
        self.assertTrue(png_path.is_file())
        self.assertTrue(ico_path.is_file())

        img = QImage(str(png_path))
        self.assertFalse(img.isNull())
        self.assertEqual((img.width(), img.height()), (256, 256))

        raw_ico = ico_path.read_bytes()
        reserved, ico_type, count = struct.unpack_from("<HHH", raw_ico, 0)
        self.assertEqual(reserved, 0)
        self.assertEqual(ico_type, 1)
        self.assertEqual(count, 5)
        sizes: list[int] = []
        for idx in range(count):
            offset = 6 + idx * 16
            width_b, height_b = struct.unpack_from("<BB", raw_ico, offset)
            sizes.append(256 if width_b == 0 else width_b)
            self.assertEqual(256 if height_b == 0 else height_b, sizes[-1])
        self.assertEqual(sorted(sizes), [16, 32, 48, 64, 256])

        icon = QIcon(str(ico_path))
        self.assertFalse(icon.isNull())

    def test_fox_avatar_smooth_rms_easing(self) -> None:
        _get_or_create_qapp()
        canvas = _QPainterFoxCanvas()
        try:
            canvas.set_state("speaking")
            self.assertEqual(canvas._display_rms, 0.0)

            # Attack: 0.0 -> 1.0 eases smoothly instead of jumping instantaneously
            canvas.set_rms(1.0)
            canvas._tick()
            self.assertAlmostEqual(canvas._display_rms, 0.35, places=4)
            canvas._tick()
            self.assertAlmostEqual(canvas._display_rms, 0.35 + (1.0 - 0.35) * 0.35, places=4)

            # Release: decays gently at _RMS_RELEASE_FACTOR (0.16)
            before_release = canvas._display_rms
            canvas.set_rms(0.0)
            canvas._tick()
            self.assertAlmostEqual(canvas._display_rms, before_release * (1.0 - 0.16), places=4)
        finally:
            canvas.stop()


class TestPathsAndRouting(unittest.TestCase):
    """Tests for smartflow/paths.py and dev/frozen routing across config, tts, and usage_tracker."""

    def test_paths_dev_and_frozen_meipass(self) -> None:
        expected_dev_root = Path(__file__).resolve().parent.parent
        with patch.object(sys, "frozen", False, create=True):
            self.assertEqual(get_app_dir(), expected_dev_root)
            self.assertEqual(
                get_resource_path("assets/smiley_fox_icon.png"),
                expected_dev_root / "assets" / "smiley_fox_icon.png",
            )
            abs_path = Path(tempfile.gettempdir()) / "abs_check.bin"
            self.assertEqual(get_resource_path(abs_path), abs_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            exe_dir = tmp_path / "app"
            meipass_dir = tmp_path / "bundle"
            exe_dir.mkdir()
            meipass_dir.mkdir()
            bundled_file = meipass_dir / "assets" / "fox.png"
            bundled_file.parent.mkdir(parents=True)
            bundled_file.write_bytes(b"png")
            app_only_file = exe_dir / "user.json"
            app_only_file.write_text("{}", encoding="utf-8")

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "executable", str(exe_dir / "SmileyFox.exe")),
                patch.object(sys, "_MEIPASS", str(meipass_dir), create=True),
            ):
                self.assertEqual(get_app_dir(), exe_dir.resolve())
                self.assertEqual(get_resource_path("assets/fox.png"), bundled_file)
                self.assertEqual(get_resource_path("user.json"), app_only_file)

    def test_config_tts_usage_tracker_path_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app_dir = tmp_path / "app_dir"
            cwd_dir = tmp_path / "cwd_dir"
            meipass_dir = tmp_path / "meipass"
            app_dir.mkdir()
            cwd_dir.mkdir()
            meipass_dir.mkdir()

            app_cfg = app_dir / "config.json"
            cwd_cfg = cwd_dir / "config.json"
            app_cfg.write_text("{}", encoding="utf-8")
            cwd_cfg.write_text("{}", encoding="utf-8")

            # _resolve_existing_file prefers cwd when unfrozen, app_dir when frozen
            with (
                patch.object(sys, "frozen", False, create=True),
                patch("smartflow.config.get_app_dir", return_value=app_dir),
                patch("smartflow.config.Path.cwd", return_value=cwd_dir),
            ):
                self.assertEqual(_resolve_existing_file(None, "config.json"), cwd_cfg)
            with (
                patch.object(sys, "frozen", True, create=True),
                patch("smartflow.config.get_app_dir", return_value=app_dir),
                patch("smartflow.config.Path.cwd", return_value=cwd_dir),
            ):
                self.assertEqual(_resolve_existing_file(None, "config.json"), app_cfg)

            # save_config_updates defaults to get_app_dir() / "config.json"
            target_app_dir = tmp_path / "save_dir"
            with patch("smartflow.config.get_app_dir", return_value=target_app_dir):
                self.assertTrue(save_config_updates(None, {"overlay": {"edge_glow_enabled": False}}))
            saved = json.loads((target_app_dir / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["overlay"]["edge_glow_enabled"])

            # set_autostart command omits -m smartflow when frozen
            mock_winreg = MagicMock()
            mock_winreg.HKEY_CURRENT_USER = 0x80000001
            mock_winreg.KEY_SET_VALUE = 0x0002
            mock_winreg.REG_SZ = 1
            key_ctx = MagicMock()
            key_ctx.__enter__.return_value = "h"
            mock_winreg.OpenKey.return_value = key_ctx
            with (
                patch("smartflow.config.winreg", mock_winreg),
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "executable", r"C:\Apps\SmileyFox.exe"),
            ):
                self.assertTrue(set_autostart(True))
                self.assertEqual(mock_winreg.SetValueEx.call_args.args[4], r'"C:\Apps\SmileyFox.exe"')

            # PiperTTS._resolve_models_dir uses get_resource_path when directory exists, else get_app_dir
            bundled_piper = meipass_dir / "models" / "piper"
            bundled_piper.mkdir(parents=True)
            tts = PiperTTS(config=TTSConfig(models_dir="models/piper"))
            with (
                patch("smartflow.tts.get_resource_path", return_value=bundled_piper),
                patch("smartflow.tts.get_app_dir", return_value=app_dir),
            ):
                self.assertEqual(tts._resolve_models_dir(), bundled_piper)
            with (
                patch("smartflow.tts.get_resource_path", return_value=meipass_dir / "missing"),
                patch("smartflow.tts.get_app_dir", return_value=app_dir),
            ):
                self.assertEqual(tts._resolve_models_dir(), app_dir / "models" / "piper")

            # UsageTracker resolves relative db_path against get_app_dir(), preserves :memory: and absolute
            with patch("smartflow.usage_tracker.get_app_dir", return_value=app_dir):
                rel_tracker = UsageTracker(db_path="usage_rel.db")
                mem_tracker = UsageTracker(db_path=":memory:")
                abs_db = tmp_path / "explicit.db"
                abs_tracker = UsageTracker(db_path=abs_db)
                try:
                    self.assertEqual(rel_tracker.db_path, app_dir / "usage_rel.db")
                    self.assertEqual(str(mem_tracker.db_path), ":memory:")
                    self.assertEqual(abs_tracker.db_path, abs_db)
                finally:
                    rel_tracker.close()
                    mem_tracker.close()
                    abs_tracker.close()


class TestPreCompilePolishAndAvatarLighting(unittest.TestCase):
    """Verify studio 3D lighting, config.json API key persistence, and single-instance mutex."""

    def test_webengine_html_contains_bright_studio_lighting_and_env_map(self) -> None:
        from smartflow.fox_avatar import _build_webengine_html

        html = _build_webengine_html("smartflow://avatar/smiley_fox.glb")
        self.assertIn("THREE.ACESFilmicToneMapping", html)
        self.assertIn("renderer.toneMappingExposure = 1.45", html)
        self.assertIn("HemisphereLight(0xfff5e8, 0x3b3530, 1.4)", html)
        self.assertIn("DirectionalLight(0xffffff, 2.2)", html)
        self.assertIn("DirectionalLight(0xffe0c2, 1.1)", html)
        self.assertIn("DirectionalLight(0xff9a3c, 1.2)", html)
        self.assertIn("AmbientLight(0xffffff, 0.55)", html)
        self.assertIn("RoomEnvironment", html)
        self.assertIn("envMapIntensity", html)

    def test_load_config_reads_gemini_api_key_from_config_json_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg_file = tmp_path / "config.json"
            cfg_file.write_text(
                json.dumps({"api": {"gemini_api_key": "json_key_456"}}),
                encoding="utf-8",
            )
            missing_env = tmp_path / "missing.env"
            env_without_key = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
            with patch.dict(os.environ, env_without_key, clear=True):
                cfg = load_config(config_path=cfg_file, env_path=missing_env)
                self.assertEqual(cfg.gemini_api_key, "json_key_456")

            with patch.dict(os.environ, {"GEMINI_API_KEY": "env_key_789"}, clear=True):
                cfg_env = load_config(config_path=cfg_file, env_path=missing_env)
                self.assertEqual(cfg_env.gemini_api_key, "env_key_789")

    def test_gui_emits_gemini_api_key_saved(self) -> None:
        if os.environ.get("QT_QPA_PLATFORM", "").strip() == "":
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PyQt6.QtWidgets import QApplication
        from smartflow.gui import SmartFlowWindow

        app = QApplication.instance() or QApplication([])
        cfg = AppConfig(gemini_api_key="initial_key")
        win = SmartFlowWindow(config=cfg)
        captured: list[str] = []
        win.gemini_api_key_saved.connect(captured.append)
        win._api_key_input.setText("  new_secret_key  ")
        win._api_key_save_btn.click()
        app.processEvents()
        self.assertEqual(captured, ["new_secret_key"])
        win.force_close()

    def test_single_instance_mutex_prevents_duplicate_and_releases(self) -> None:
        import time

        from smartflow.main import (
            acquire_single_instance_lock,
            release_single_instance_lock,
        )

        mutex_name = f"Local\\SmileyFoxTestMutex_{os.getpid()}_{time.monotonic_ns()}"
        first = acquire_single_instance_lock(mutex_name)
        self.assertIsNotNone(first)
        try:
            if sys.platform == "win32":
                second = acquire_single_instance_lock(mutex_name)
                self.assertIsNone(second)
        finally:
            release_single_instance_lock(first)

        reacquired = acquire_single_instance_lock(mutex_name)
        self.assertIsNotNone(reacquired)
        release_single_instance_lock(reacquired)


class TestUpgradesSuite(unittest.TestCase):
    """Tests for split visual intents, grounding, resilient app launching, polish, and key validation."""

    def test_split_visual_intents_and_search_grounding(self) -> None:
        from smartflow.commands import classify_fast_visual_intent, is_fast_highlight_screen
        from smartflow.llm_client import should_use_search_grounding, strip_markdown_for_speech

        self.assertEqual(classify_fast_visual_intent("Where is the send button?"), "highlight_screen")
        self.assertEqual(classify_fast_visual_intent("Where's the settings icon?"), "highlight_screen")
        self.assertEqual(classify_fast_visual_intent("Highlight the login box"), "highlight_screen")
        self.assertEqual(classify_fast_visual_intent("Point to the close button"), "highlight_screen")
        self.assertEqual(classify_fast_visual_intent("Find the button"), "highlight_screen")
        self.assertTrue(is_fast_highlight_screen("Where is Submit?"))

        self.assertEqual(classify_fast_visual_intent("What is on my screen?"), "screen_question")
        self.assertEqual(classify_fast_visual_intent("What is this?"), "screen_question")
        self.assertEqual(classify_fast_visual_intent("Explain this"), "screen_question")
        self.assertEqual(classify_fast_visual_intent("Read this"), "screen_question")
        self.assertEqual(classify_fast_visual_intent("What does this error mean?"), "screen_question")
        self.assertEqual(classify_fast_visual_intent("Look this up"), "screen_question")
        self.assertFalse(is_fast_highlight_screen("What is on my screen?"))

        self.assertTrue(should_use_search_grounding("look this up"))
        self.assertTrue(should_use_search_grounding("What does this error mean?"))
        self.assertFalse(should_use_search_grounding("Read this paragraph"))

        self.assertEqual(
            strip_markdown_for_speech("## Error\n- **Code 400**: check `thinking_level` [docs](https://example.com)."),
            "Error Code 400: check thinking_level docs.",
        )

    def test_vision_thinking_level_low_grounding_and_fallbacks(self) -> None:
        mock_genai = MagicMock()
        mock_genai.interactions.create.side_effect = [
            # 1. analyze_screen_highlight rejects thinking_level -> retries without thinking_level
            RuntimeError("400 INVALID_ARGUMENT: thinking_level unsupported"),
            SimpleNamespace(output_text='{"ymin": 10, "xmin": 20, "ymax": 100, "xmax": 200, "label": "OK", "answer": "Top left."}'),
            # 2. answer_screen_question with google_search fails -> falls back without tools
            RuntimeError("google_search unavailable"),
            SimpleNamespace(output_text="**Error 404** means the page was not found."),
        ]
        client = GeminiClient(api_key="test-key", models=ModelsConfig(), genai_client=mock_genai)

        hl = client.analyze_screen_highlight(b"\xff\xd8fake", "Where is OK?")
        self.assertEqual(hl.label, "OK")
        first_call = mock_genai.interactions.create.call_args_list[0].kwargs
        retry_call = mock_genai.interactions.create.call_args_list[1].kwargs
        self.assertEqual(first_call["generation_config"]["thinking_level"], "low")
        self.assertNotIn("thinking_level", retry_call["generation_config"])

        ans = client.answer_screen_question(b"\xff\xd8fake", "Look this up")
        self.assertEqual(ans, "Error 404 means the page was not found.")
        grounded_call = mock_genai.interactions.create.call_args_list[2].kwargs
        fallback_call = mock_genai.interactions.create.call_args_list[3].kwargs
        self.assertEqual(grounded_call["tools"], [{"type": "google_search"}])
        self.assertEqual(grounded_call["generation_config"]["thinking_level"], "low")
        self.assertNotIn("tools", fallback_call)

    def test_vision_timeout_and_parse_guard_clears_stale_highlight(self) -> None:
        dummy = SimpleNamespace(
            llm_client=MagicMock(),
            _highlight_in_progress=threading.Lock(),
            highlight_ready=MagicMock(),
            highlight_clear_requested=MagicMock(),
            subtitle_ready=MagicMock(),
            _speak_reply=MagicMock(),
            error_occurred=MagicMock(),
        )
        dummy.llm_client.analyze_screen_highlight.side_effect = TimeoutError("timed out")
        with patch("smartflow.main.capture_active_monitor", return_value=(b"\xff\xd8fake", {"left": 0, "top": 0, "width": 1920, "height": 1080})):
            msg, is_err = SmartFlowApp._run_highlight_for_utterance(dummy, "Where is Save?")
        self.assertTrue(is_err)
        self.assertIn("timed out", msg.lower())
        dummy.highlight_clear_requested.emit.assert_called_once()
        dummy.subtitle_ready.emit.assert_called_once()

        # Parse error on screen question also clears stale highlight and shows concise subtitle
        dummy2 = SimpleNamespace(
            llm_client=MagicMock(),
            _highlight_in_progress=threading.Lock(),
            highlight_clear_requested=MagicMock(),
            subtitle_ready=MagicMock(),
            _speak_reply=MagicMock(),
            error_occurred=MagicMock(),
        )
        dummy2.llm_client.answer_screen_question.side_effect = ValueError("bad output")
        with patch("smartflow.main.capture_active_monitor", return_value=(b"\xff\xd8fake", {"left": 0, "top": 0, "width": 1920, "height": 1080})):
            msg2, is_err2 = SmartFlowApp._run_screen_question_for_utterance(dummy2, "Explain this")
        self.assertTrue(is_err2)
        self.assertIn("parsed", msg2.lower())
        dummy2.highlight_clear_requested.emit.assert_called_once()
        dummy2.subtitle_ready.emit.assert_called_once()

    def test_compute_dpi_scaled_highlight_rect_and_cached_overlay_reuse(self) -> None:
        from smartflow.overlay import HighlightOverlay, compute_dpi_scaled_highlight_rect

        # Primary 3840x2160 at 1.5x -> logical 2560x1440
        rect, mon_geom = compute_dpi_scaled_highlight_rect(
            ymin=250,
            xmin=100,
            ymax=750,
            xmax=600,
            monitor_rect={"left": 0, "top": 0, "width": 3840, "height": 2160},
            screen_snapshots=[(0, 0, 2560, 1440, 1.5)],
        )
        self.assertEqual(mon_geom, (0, 0, 2560, 1440))
        self.assertEqual(rect, (256, 360, 1280, 720))

        # Secondary monitor left of primary (-1920, 0, 1920, 1080, 1.0x)
        rect2, mon_geom2 = compute_dpi_scaled_highlight_rect(
            ymin=0,
            xmin=500,
            ymax=500,
            xmax=1000,
            monitor_rect={"left": -1920, "top": 0, "width": 1920, "height": 1080},
            screen_snapshots=[(0, 0, 2560, 1440, 1.5), (-1920, 0, 1920, 1080, 1.0)],
        )
        self.assertEqual(mon_geom2, (-1920, 0, 1920, 1080))
        self.assertEqual(rect2, (-960, 0, 960, 540))

        _get_or_create_qapp()
        overlay = HighlightOverlay(config=OverlayConfig())
        try:
            overlay.show_highlight_rect(256, 360, 1280, 720, "Button", monitor_geometry=mon_geom)
            self.assertTrue(overlay.isVisible())
            self.assertEqual(overlay._box, LogicalBox(x=256, y=360, width=1280, height=720, label="Button"))
            # Reuse cached widget on second call
            overlay.show_highlight_rect(100, 200, 300, 400, "Other", monitor_geometry=mon_geom)
            self.assertEqual(overlay._box, LogicalBox(x=100, y=200, width=300, height=400, label="Other"))
        finally:
            overlay.clear()

    def test_default_browser_resolution_and_open_my_browser(self) -> None:
        from smartflow.commands import _parse_windows_browser_command, resolve_windows_default_browser_command

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_exe = Path(tmpdir) / "vivaldi.exe"
            fake_exe.write_bytes(b"mz")
            parsed = _parse_windows_browser_command(
                f'"{fake_exe}" --single-argument %1',
                "https://www.google.com",
            )
            self.assertEqual(parsed, [str(fake_exe), "--single-argument", "https://www.google.com"])

            mock_winreg = MagicMock()
            mock_winreg.HKEY_CURRENT_USER = 1
            mock_winreg.HKEY_CLASSES_ROOT = 2
            ctx1 = MagicMock()
            ctx1.__enter__.return_value = "k1"
            ctx2 = MagicMock()
            ctx2.__enter__.return_value = "k2"
            mock_winreg.OpenKey.side_effect = [ctx1, ctx2]
            mock_winreg.QueryValueEx.side_effect = [
                ("VivaldiHTM.TEST", 1),
                (f'"{fake_exe}" --single-argument %1', 1),
            ]
            with (
                patch("smartflow.commands.sys.platform", "win32"),
                patch("smartflow.commands.winreg", mock_winreg),
            ):
                cmd = resolve_windows_default_browser_command("https://www.google.com")
            self.assertEqual(cmd, [str(fake_exe), "--single-argument", "https://www.google.com"])

        router = CommandRouter(url_opener=MagicMock())
        self.assertEqual(router.fast_route("open my browser"), [ActionStep("open_browser")])
        self.assertEqual(router.fast_route("launch my browser"), [ActionStep("open_browser")])

    def test_whatsapp_normalization_and_resilient_fallback_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            menu_dir = Path(tmpdir) / "Programs"
            menu_dir.mkdir()
            wa_lnk = menu_dir / "WhatsApp.lnk"
            wa_lnk.write_bytes(b"lnk")
            index = StartMenuAppIndex(search_dirs=(menu_dir,))

            # 1. Normalization in fast_route
            router_norm = CommandRouter(app_launcher=MagicMock(), start_menu_index=index)
            self.assertEqual(router_norm.fast_route("open whats app"), [ActionStep("open_app", "whatsapp")])
            self.assertEqual(router_norm.fast_route("launch what's app"), [ActionStep("open_app", "whatsapp")])

            # 2. Full fallback chain: startfile fails -> cmd fails -> lnk fails -> explorer AppsFolder succeeds
            proc_calls: list[tuple[list[str], int]] = []

            def fake_app_launcher(target: str) -> None:
                raise OSError(f"cannot launch {target}")

            def fake_proc_launcher(args: list[str], *, creationflags: int = 0) -> None:
                proc_calls.append((args, creationflags))
                if args[0] == "cmd":
                    raise OSError("cmd failed")

            router_fb = CommandRouter(
                app_launcher=fake_app_launcher,
                process_launcher=fake_proc_launcher,
                start_menu_index=index,
            )
            res = router_fb.open_app("whats app")
            self.assertTrue(res.matched)
            self.assertEqual(proc_calls[0][0], ["cmd", "/c", "start", "", "whatsapp:"])
            self.assertNotEqual(proc_calls[0][1], 0)  # CREATE_NO_WINDOW set
            self.assertEqual(
                proc_calls[1][0],
                ["explorer.exe", r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"],
            )

    def test_word_blank_document_and_new_fast_routes(self) -> None:
        sent_keys: list[list[str]] = []
        proc_calls: list[list[str]] = []

        router = CommandRouter(
            key_sender=sent_keys.append,
            process_launcher=lambda args, creationflags=0: proc_calls.append(list(args)),
            which_fn=lambda name: r"C:\Office\WINWORD.EXE" if name.lower().startswith("winword") else None,
        )

        # open_app("word") -> winword.exe /w
        res_word = router.open_app("word")
        self.assertTrue(res_word.matched)
        self.assertEqual(proc_calls, [[r"C:\Office\WINWORD.EXE", "/w"]])

        # new_blank_document in focused WINWORD.EXE -> Ctrl+N
        res_doc_focused = router.execute_actions(
            [ActionStep("new_blank_document")],
            active_window_title="Document1",
            active_process_name="WINWORD.EXE",
        )
        self.assertTrue(res_doc_focused.matched)
        self.assertEqual(sent_keys, [["ctrl", "n"]])

        # new_blank_document outside Word -> launches WINWORD.EXE /w
        proc_calls.clear()
        res_doc_unfocused = router.execute_actions(
            [ActionStep("new_blank_document")],
            active_window_title="Desktop",
            active_process_name="explorer.exe",
        )
        self.assertTrue(res_doc_unfocused.matched)
        self.assertEqual(proc_calls, [[r"C:\Office\WINWORD.EXE", "/w"]])

        # Expanded zero-API fast routes
        self.assertEqual(router.fast_route("snap left"), [ActionStep("snap_left")])
        self.assertEqual(router.fast_route("snap right"), [ActionStep("snap_right")])
        self.assertEqual(router.fast_route("new folder"), [ActionStep("new_folder")])
        self.assertEqual(router.fast_route("new blank document"), [ActionStep("new_blank_document")])
        self.assertEqual(router.fast_route("clipboard history"), [ActionStep("clipboard_history")])
        self.assertEqual(router.fast_route("take a screenshot"), [ActionStep("take_screenshot")])
        self.assertEqual(router.fast_route("polish that"), [ActionStep("polish_text")])
        self.assertEqual(router.fast_route("fix grammar"), [ActionStep("polish_text")])

        # Verify key mappings
        expected_combos = {
            "new_folder": [["ctrl", "shift", "n"]],
            "snap_left": [["cmd", "left"]],
            "snap_right": [["cmd", "right"]],
            "clipboard_history": [["cmd", "v"]],
            "take_screenshot": [["cmd", "shift", "s"]],
        }
        for action_type, combo in expected_combos.items():
            sent_keys.clear()
            r = router.execute_actions([ActionStep(action_type)])
            self.assertTrue(r.matched)
            self.assertEqual(sent_keys, combo)

    def test_polish_flow_and_smart_polish_single_call_prompt(self) -> None:
        # 1. Smart Polish injected in single router call only when enabled and >10 words
        mock_genai = MagicMock()
        mock_genai.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {
                    "intent": "dictation",
                    "text": "Clean polished sentence.",
                    "actions": [],
                    "clipboard_instruction": None,
                }
            )
        )
        client = GeminiClient(api_key="k", models=ModelsConfig(), genai_client=mock_genai)
        long_text = "um I think that we should definitely meet tomorrow morning at nine o clock sharp"
        client.route_utterance(
            long_text,
            active_window_title="Doc1 - Word",
            active_process_name="WINWORD.EXE",
            smart_polish=True,
        )
        long_kw = mock_genai.interactions.create.call_args_list[0].kwargs
        self.assertIn("WINWORD.EXE | Doc1 - Word", long_kw["input"])
        self.assertIn("Smart Polish Dictation enabled", long_kw["input"])

        client.route_utterance("short hello world", active_window_title="Notes", smart_polish=True)
        short_kw = mock_genai.interactions.create.call_args_list[1].kwargs
        self.assertNotIn("Smart Polish Dictation enabled", short_kw["input"])

        # 2. On-demand polish_text flow uses Ctrl+Z + wait + Ctrl+V on recent dictation (same HWND, <=90s)
        import time as _time

        pasted: list[str] = []
        sent_keys: list[list[str]] = []
        clip = ["keep-me"]
        fake_clip = SimpleNamespace(
            paste=lambda: clip[0],
            copy=lambda val: clip.__setitem__(0, val),
        )
        dummy = SimpleNamespace(
            llm_client=MagicMock(),
            command_router=SimpleNamespace(_key_sender=lambda keys: sent_keys.append(list(keys))),
            typer=SimpleNamespace(
                type_text=lambda txt: pasted.append(txt) or True,
                get_history=lambda: [],
                save_clipboard=lambda: (True, clip[0]),
                restore_clipboard=lambda has, prev: clip.__setitem__(0, prev) if has and prev is not None else None,
            ),
            last_dictation_text="um this are bad grammar",
            _last_dictated_text="um this are bad grammar",
            last_dictation_hwnd=1234,
            last_dictation_time=_time.monotonic(),
            _play_chime=MagicMock(),
            subtitle_ready=MagicMock(),
            assistant_state_changed=MagicMock(),
            _emit_activity=MagicMock(),
        )
        dummy.llm_client.polish_text.return_value = "This is good grammar."
        with (
            patch("smartflow.main.pyperclip", fake_clip),
            patch("smartflow.main._get_foreground_hwnd", return_value=1234),
            patch("smartflow.main.time.sleep"),
        ):
            res = SmartFlowApp._run_polish_text_flow(
                dummy,
                window_title="Doc1 - Word",
                process_name="WINWORD.EXE",
                raw_transcript="polish the text",
            )
        self.assertEqual(res, "polish")
        dummy.llm_client.polish_text.assert_called_once_with(
            "um this are bad grammar",
            active_window_title="Doc1 - Word",
            active_process_name="WINWORD.EXE",
        )
        self.assertEqual(sent_keys, [["ctrl", "c"], ["ctrl", "z"]])
        self.assertEqual(pasted, ["This is good grammar."])
        self.assertEqual(clip[0], "keep-me")

    def test_api_key_validation_gui_warning_and_safe_persistence(self) -> None:
        from smartflow.config import validate_gemini_api_key

        self.assertEqual(validate_gemini_api_key("  validKey_123  "), (True, "validKey_123", ""))
        self.assertEqual(validate_gemini_api_key("   "), (True, "", ""))
        self.assertFalse(validate_gemini_api_key("bad\nkey")[0])
        self.assertFalse(validate_gemini_api_key("bad\rkey")[0])
        self.assertFalse(validate_gemini_api_key("bad key")[0])
        self.assertFalse(validate_gemini_api_key("a" * 121)[0])

        # GUI rejects bad key inline without emitting gemini_api_key_saved
        _get_or_create_qapp()
        win = SmartFlowWindow(config=AppConfig())
        try:
            emitted: list[str] = []
            win.gemini_api_key_saved.connect(emitted.append)
            win._api_key_input.setText("bad key with spaces")
            win._api_key_save_btn.click()
            self.assertEqual(emitted, [])
            self.assertFalse(win._api_key_warning_label.isHidden())
            self.assertIn("spaces", win._api_key_warning_label.text().lower())

            # Smart polish toggle emits smart_polish_toggled
            sp_events: list[bool] = []
            win.smart_polish_toggled.connect(sp_events.append)
            win._smart_polish_checkbox.setChecked(True)
            self.assertEqual(sp_events, [True])
        finally:
            win.force_close()

        # set_gemini_api_key survives save_config_updates and GeminiClient exceptions without crashing
        app_dummy = SimpleNamespace(
            config=AppConfig(config_path=Path("nonexistent_cfg.json"), gemini_api_key="old"),
            usage_tracker=None,
            llm_client="existing_client",
            window=MagicMock(),
        )
        with patch("smartflow.main.save_config_updates", side_effect=OSError("disk full")):
            SmartFlowApp.set_gemini_api_key(app_dummy, "valid_key_abc")
        self.assertEqual(app_dummy.llm_client, "existing_client")
        app_dummy.window.set_api_key_warning.assert_called()

        with (
            patch("smartflow.main.save_config_updates", return_value=True),
            patch("smartflow.main.GeminiClient", side_effect=RuntimeError("init boom")),
        ):
            SmartFlowApp.set_gemini_api_key(app_dummy, "valid_key_abc")
        app_dummy.window.append_activity.assert_called()


class TestDailyAssistantUpgrades(unittest.TestCase):
    """Tests for keyword-pair routing, media keys, timers, SQLite notes, context, and Google Workspace."""

    def test_keyword_pair_fast_routing_positives_and_negatives(self) -> None:
        router = CommandRouter(
            key_sender=MagicMock(),
            url_opener=MagicMock(),
            app_launcher=MagicMock(),
            media_key_sender=MagicMock(),
        )
        positives = [
            ("please open my browser", [ActionStep("open_browser")]),
            ("can you launch the web for me", [ActionStep("open_browser")]),
            ("start internet", [ActionStep("open_browser")]),
            ("open whats app", [ActionStep("open_app", "whatsapp")]),
            ("launch my whatsapp please", [ActionStep("open_app", "whatsapp")]),
            ("start word", [ActionStep("open_app", "word")]),
            ("open a doc", [ActionStep("open_app", "word")]),
            ("open the document", [ActionStep("open_app", "word")]),
            ("start excel", [ActionStep("open_app", "excel")]),
            ("open spreadsheet", [ActionStep("open_app", "excel")]),
            ("shut this tab", [ActionStep("close_tab")]),
            ("close the tab for me", [ActionStep("close_tab")]),
            ("restore the tab", [ActionStep("reopen_tab")]),
            ("reopen my tab", [ActionStep("reopen_tab")]),
            ("open a new tab", [ActionStep("new_tab")]),
            ("open another tab", [ActionStep("new_tab")]),
            ("open a new blank document", [ActionStep("new_blank_document")]),
            ("new blank doc", [ActionStep("new_blank_document")]),
            ("new folder", [ActionStep("new_folder")]),
            ("create a new folder", [ActionStep("new_folder")]),
            ("move left", [ActionStep("snap_left")]),
            ("snap to the right", [ActionStep("snap_right")]),
            ("improve that paragraph", [ActionStep("polish_text")]),
            ("fix the text please", [ActionStep("polish_text")]),
            ("pause music", [ActionStep("media_play_pause")]),
            ("play music", [ActionStep("media_play_pause")]),
            ("next song", [ActionStep("media_next_track")]),
            ("previous song", [ActionStep("media_prev_track")]),
        ]
        for phrase, expected in positives:
            with self.subTest(positive=phrase):
                self.assertEqual(router.fast_route(phrase), expected)

        negatives = [
            "my browser won't open",
            "this is a new folder",
            "I bought a new tab yesterday",
            "I want to open word and write an email later today",
            "Next song on that album was recorded live in London",
            "we should fix grammar errors across the entire quarterly report tomorrow",
            "I need to pause music while taking a phone call in the conference room",
            "please open spreadsheet and update the budget figures",
        ]
        for phrase in negatives:
            with self.subTest(negative=phrase):
                self.assertIsNone(router.fast_route(phrase))
        self.assertEqual(
            router.fast_route("open the browser and search for python tutorials"),
            [ActionStep("open_browser"), ActionStep("search_web", "python tutorials")],
        )

    def test_media_virtual_keys_sender_and_win32_keybd_event(self) -> None:
        from smartflow.commands import (
            VK_MEDIA_NEXT_TRACK,
            VK_MEDIA_PLAY_PAUSE,
            VK_MEDIA_PREV_TRACK,
            _default_media_key_sender,
        )

        sent_vk: list[int] = []
        router = CommandRouter(media_key_sender=sent_vk.append)
        for action_type, expected_vk in (
            ("media_play_pause", VK_MEDIA_PLAY_PAUSE),
            ("media_next_track", VK_MEDIA_NEXT_TRACK),
            ("media_prev_track", VK_MEDIA_PREV_TRACK),
        ):
            sent_vk.clear()
            res = router.execute_actions([ActionStep(action_type)])
            self.assertTrue(res.matched)
            self.assertEqual(sent_vk, [expected_vk])

        mock_user32 = MagicMock()
        mock_windll = SimpleNamespace(user32=mock_user32)
        with (
            patch("smartflow.commands.sys.platform", "win32"),
            patch("smartflow.commands.ctypes.windll", mock_windll, create=True),
        ):
            _default_media_key_sender(VK_MEDIA_PLAY_PAUSE)
        self.assertEqual(mock_user32.keybd_event.call_count, 2)
        self.assertEqual(mock_user32.keybd_event.call_args_list[0].args[0], VK_MEDIA_PLAY_PAUSE)
        self.assertEqual(mock_user32.keybd_event.call_args_list[1].args[0], VK_MEDIA_PLAY_PAUSE)
        self.assertEqual(mock_user32.keybd_event.call_args_list[0].args[2], 0x0001)
        self.assertEqual(mock_user32.keybd_event.call_args_list[1].args[2], 0x0003)

    def test_timer_parsing_and_routing(self) -> None:
        from smartflow.utilities import parse_timer_command

        spec1 = parse_timer_command("set a timer for 5 minutes")
        self.assertIsNotNone(spec1)
        self.assertAlmostEqual(spec1.duration_seconds, 300.0)
        self.assertEqual(spec1.label, "5 minutes")

        spec2 = parse_timer_command("Set timer for 2 minutes and 30 seconds.")
        self.assertIsNotNone(spec2)
        self.assertAlmostEqual(spec2.duration_seconds, 150.0)
        self.assertEqual(spec2.label, "2 minutes 30 seconds")

        spec3 = parse_timer_command("start a timer for forty five seconds")
        self.assertIsNotNone(spec3)
        self.assertAlmostEqual(spec3.duration_seconds, 45.0)

        spec4 = parse_timer_command("set a 10 second timer")
        self.assertIsNotNone(spec4)
        self.assertAlmostEqual(spec4.duration_seconds, 10.0)

        spec5 = parse_timer_command("set a timer for half a minute")
        self.assertIsNotNone(spec5)
        self.assertAlmostEqual(spec5.duration_seconds, 30.0)

        spec6 = parse_timer_command("set a timer for an hour")
        self.assertIsNotNone(spec6)
        self.assertAlmostEqual(spec6.duration_seconds, 3600.0)

        for neg in ("I bought a kitchen timer yesterday", "timer failed", "set a timer for 0 seconds"):
            self.assertIsNone(parse_timer_command(neg))

        dummy = SimpleNamespace(
            command_router=CommandRouter(),
            llm_client=MagicMock(),
            typer=SimpleNamespace(type_text=MagicMock()),
            tts=SimpleNamespace(is_speaking=False),
            audio_engine=SimpleNamespace(is_listening=False),
            timer_start_requested=MagicMock(),
            status_changed=MagicMock(),
            notification_requested=MagicMock(),
            subtitle_ready=MagicMock(),
            assistant_state_changed=MagicMock(),
            activity_logged=MagicMock(),
            usage_updated=MagicMock(),
            recent_dictations_updated=MagicMock(),
            error_occurred=MagicMock(),
            _play_chime=MagicMock(),
            _speak_reply=MagicMock(),
            _capture_external_hwnd=lambda: None,
            _emit_activity=lambda **kw: SmartFlowApp._emit_activity(dummy, **kw),
            _restore_idle_or_listening_state=lambda: "off",
        )
        route = SmartFlowApp.process_transcript(dummy, "set a timer for 2 minutes")
        self.assertEqual(route, "timer")
        dummy.timer_start_requested.emit.assert_called_once_with(120000, "2 minutes")
        dummy._speak_reply.assert_called_once()
        dummy.llm_client.route_utterance.assert_not_called()

    def test_local_sqlite_notes_and_routing(self) -> None:
        from smartflow.utilities import (
            ConversationContext,
            NotesStore,
            format_notes_recall_reply,
            parse_note_recall_command,
            parse_note_save_command,
        )

        self.assertEqual(parse_note_save_command("note that the wifi password is fox42"), "the wifi password is fox42")
        self.assertEqual(parse_note_save_command("Remember that gate code is 1234."), "gate code is 1234")
        self.assertIsNone(parse_note_save_command("This is just a normal note."))

        self.assertEqual(parse_note_recall_command("what did I note about wifi"), "wifi")
        self.assertEqual(parse_note_recall_command("What did I remember about the gate?"), "the gate")
        self.assertEqual(parse_note_recall_command("what did I note"), "")
        self.assertIsNone(parse_note_recall_command("where is my browser"))

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "notes.db"
            store = NotesStore(db_path=db_path)
            try:
                store.add_note("wifi password is fox42")
                store.add_note("call Alice about quarterly budget on Friday")
                store.add_note("parking spot is level 3B")

                matches = store.search_notes("wifi")
                self.assertEqual(len(matches), 1)
                self.assertIn("fox42", matches[0]["content"])
                reply = format_notes_recall_reply("wifi", matches)
                self.assertIn("fox42", reply)

                missing = store.search_notes("unicorn")
                self.assertEqual(missing, [])
                self.assertIn("didn't find", format_notes_recall_reply("unicorn", missing).lower())
            finally:
                store.close()

            # Re-open to verify SQLite persistence and test process_transcript save + recall
            store2 = NotesStore(db_path=db_path)
            try:
                ctx = ConversationContext(max_turns=3)
                spoken_replies: list[str] = []
                dummy = SimpleNamespace(
                    command_router=CommandRouter(),
                    notes_store=store2,
                    conversation_context=ctx,
                    llm_client=MagicMock(),
                    typer=SimpleNamespace(type_text=MagicMock()),
                    tts=SimpleNamespace(is_speaking=False),
                    audio_engine=SimpleNamespace(is_listening=False),
                    status_changed=MagicMock(),
                    notification_requested=MagicMock(),
                    subtitle_ready=MagicMock(),
                    assistant_state_changed=MagicMock(),
                    activity_logged=MagicMock(),
                    usage_updated=MagicMock(),
                    recent_dictations_updated=MagicMock(),
                    error_occurred=MagicMock(),
                    _play_chime=MagicMock(),
                    _speak_reply=lambda text, **_kw: spoken_replies.append(text),
                    _capture_external_hwnd=lambda: None,
                    _emit_activity=lambda **kw: SmartFlowApp._emit_activity(dummy, **kw),
                    _restore_idle_or_listening_state=lambda: "off",
                )
                r_save = SmartFlowApp.process_transcript(dummy, "remember that milk is on aisle 7")
                self.assertEqual(r_save, "note")
                self.assertEqual(spoken_replies[-1], "Noted.")
                r_recall = SmartFlowApp.process_transcript(dummy, "what did I note about milk")
                self.assertEqual(r_recall, "note")
                self.assertIn("aisle 7", spoken_replies[-1])
                dummy.llm_client.route_utterance.assert_not_called()
            finally:
                store2.close()

    def test_short_term_conversation_context(self) -> None:
        from smartflow.utilities import ConversationContext

        ctx = ConversationContext(max_turns=3)
        ctx.add_turn("q1", "a1", intent="screen_question")
        ctx.add_turn("q2", "a2", intent="calendar")
        ctx.add_turn("q3", "a3", intent="tasks")
        ctx.add_turn("q4", "Buy oat milk", intent="note")

        turns = ctx.get_turns()
        self.assertEqual(len(turns), 3)
        self.assertEqual([t.user_text for t in turns], ["q2", "q3", "q4"])
        self.assertEqual(ctx.resolve_pronoun_reference("it"), "Buy oat milk")
        self.assertEqual(ctx.resolve_pronoun_reference("that"), "Buy oat milk")
        self.assertIsNone(ctx.resolve_pronoun_reference("buy bread"))
        formatted = ctx.format_for_prompt()
        self.assertIn("Buy oat milk", formatted)

        mock_genai = MagicMock()
        mock_genai.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {"intent": "dictation", "text": "Done.", "actions": [], "clipboard_instruction": None}
            )
        )
        client = GeminiClient(api_key="k", models=ModelsConfig(), genai_client=mock_genai)
        client.route_utterance("remember it", recent_turns=formatted)
        call_input = mock_genai.interactions.create.call_args.kwargs["input"]
        self.assertIn("Recent assistant turns", call_input)
        self.assertIn("Buy oat milk", call_input)

    def test_google_workspace_parsers_mocked_api_gui_and_routing(self) -> None:
        from smartflow.google_workspace import (
            GoogleTaskPayload,
            GoogleWorkspaceClient,
            classify_google_workspace_intent,
            format_events_summary,
            parse_calendar_event_json,
            parse_task_json,
        )

        # 1. Intent classification
        self.assertEqual(
            classify_google_workspace_intent("add this to my calendar"),
            ("calendar_add_screen", "add this to my calendar"),
        )
        self.assertEqual(
            classify_google_workspace_intent("add this to my to-do list"),
            ("task_add_screen", "add this to my to-do list"),
        )
        self.assertEqual(
            classify_google_workspace_intent("add buy coffee beans to my tasks"),
            ("task_add_voice", "buy coffee beans"),
        )
        self.assertEqual(
            classify_google_workspace_intent("what's on my calendar today"),
            ("calendar_today", "what's on my calendar today"),
        )
        self.assertEqual(
            classify_google_workspace_intent("what's my next meeting"),
            ("calendar_next", "what's my next meeting"),
        )

        # 2. Calendar & Task JSON payload parsing
        ev = parse_calendar_event_json(
            '```json\n{"title":"Design Review","start_iso":"2026-12-21T14:00:00+01:00","end_iso":"","location":"Room 4","description":"Review UI"}\n```'
        )
        self.assertEqual(ev.title, "Design Review")
        self.assertEqual(ev.location, "Room 4")
        body = ev.to_google_event_body()
        self.assertEqual(body["summary"], "Design Review")
        self.assertEqual(body["start"]["dateTime"], "2026-12-21T14:00:00+01:00")
        self.assertEqual(body["end"]["dateTime"], "2026-12-21T15:00:00+01:00")

        ev_all_day = parse_calendar_event_json(
            '{"title":"Holiday","start_iso":"2026-12-25","end_iso":"","location":"","description":""}'
        )
        all_day_body = ev_all_day.to_google_event_body()
        self.assertEqual(all_day_body["start"], {"date": "2026-12-25"})
        self.assertEqual(all_day_body["end"], {"date": "2026-12-26"})

        with self.assertRaises(ValueError):
            parse_calendar_event_json('{"title":"","start_iso":"2026-12-21T10:00:00Z"}')

        task = parse_task_json('{"title":"Submit report","due_iso":"2026-12-22","notes":"Q4 PDF"}')
        task_body = task.to_google_task_body()
        self.assertEqual(task_body["title"], "Submit report")
        self.assertEqual(task_body["due"], "2026-12-22T00:00:00.000Z")
        self.assertEqual(task_body["notes"], "Q4 PDF")

        # 3. Event summary formatting
        now_ref = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
        sample_events = [
            {"summary": "Standup", "start": {"dateTime": "2026-12-20T08:30:00+00:00"}},
            {"summary": "Sync", "start": {"dateTime": "2026-12-20T11:00:00+00:00"}, "location": "Meet"},
        ]
        summary_today = format_events_summary(sample_events, mode="today", now=now_ref)
        self.assertIn("2 events today", summary_today)
        self.assertIn("Sync", summary_today)
        summary_next = format_events_summary(sample_events, mode="next", now=now_ref)
        self.assertIn("Sync", summary_next)
        self.assertIn("Meet", summary_next)

        # 4. Graceful failure when credentials.json is missing
        with tempfile.TemporaryDirectory() as tmpdir:
            gw_missing = GoogleWorkspaceClient(app_dir=Path(tmpdir))
            self.assertFalse(gw_missing.is_connected())
            ok, msg = gw_missing.connect(interactive=True)
            self.assertFalse(ok)
            self.assertIn("credentials.json", msg)

        # 5. Mocked Calendar & Tasks API calls
        mock_cal_service = MagicMock()
        mock_cal_service.events().insert().execute.return_value = {"id": "ev1"}
        mock_cal_service.events().list().execute.return_value = {"items": sample_events}
        mock_tasks_service = MagicMock()
        mock_tasks_service.tasks().insert().execute.return_value = {"id": "t1"}

        gw = GoogleWorkspaceClient(
            app_dir=Path(tempfile.gettempdir()),
            calendar_service=mock_cal_service,
            tasks_service=mock_tasks_service,
        )
        self.assertTrue(gw.is_connected())
        self.assertEqual(gw.create_calendar_event(ev)["id"], "ev1")
        self.assertEqual(gw.create_task(GoogleTaskPayload(title="Buy milk"))["id"], "t1")
        self.assertEqual(len(gw.get_today_events(now=now_ref)), 2)

        # 6. SmartFlowWindow Google button & status label
        _get_or_create_qapp()
        win = SmartFlowWindow(config=AppConfig())
        try:
            clicked: list[bool] = []
            win.connect_google_clicked.connect(lambda: clicked.append(True))
            win.set_google_status(False, "Place credentials.json in app folder")
            self.assertEqual(win._google_status_label.text(), "Place credentials.json in app folder")
            self.assertEqual(win._google_connect_btn.text(), "Connect Google Account")
            win._google_connect_btn.click()
            self.assertEqual(clicked, [True])
            win.set_google_status(True, "Connected")
            self.assertEqual(win._google_status_label.text(), "Connected")
            self.assertEqual(win._google_connect_btn.text(), "Reconnect Google")
        finally:
            win.force_close()

        # 7. Voice routing flows via process_transcript
        spoken: list[str] = []
        mock_llm = MagicMock()
        mock_llm.extract_calendar_event.return_value = ev
        mock_llm.extract_task.return_value = GoogleTaskPayload(title="buy milk")
        dummy = SimpleNamespace(
            command_router=CommandRouter(),
            google_workspace=gw,
            llm_client=mock_llm,
            typer=SimpleNamespace(type_text=MagicMock()),
            tts=SimpleNamespace(is_speaking=False),
            audio_engine=SimpleNamespace(is_listening=False),
            status_changed=MagicMock(),
            notification_requested=MagicMock(),
            subtitle_ready=MagicMock(),
            assistant_state_changed=MagicMock(),
            activity_logged=MagicMock(),
            usage_updated=MagicMock(),
            recent_dictations_updated=MagicMock(),
            error_occurred=MagicMock(),
            _play_chime=MagicMock(),
            _speak_reply=lambda text, **_kw: spoken.append(text),
            _capture_external_hwnd=lambda: None,
            _emit_activity=lambda **kw: SmartFlowApp._emit_activity(dummy, **kw),
            _restore_idle_or_listening_state=lambda: "off",
        )
        with patch(
            "smartflow.main.capture_active_monitor",
            return_value=(b"\xff\xd8fake", {"left": 0, "top": 0, "width": 1920, "height": 1080}),
        ):
            r_cal = SmartFlowApp.process_transcript(dummy, "add this to my calendar")
        self.assertEqual(r_cal, "calendar")
        self.assertIn("Design Review", spoken[-1])

        r_task = SmartFlowApp.process_transcript(dummy, "add buy milk to my tasks")
        self.assertEqual(r_task, "tasks")
        self.assertIn("buy milk", spoken[-1].lower())

        r_today = SmartFlowApp.process_transcript(dummy, "what's on my calendar today")
        self.assertEqual(r_today, "calendar")
        self.assertIn("2 events today", spoken[-1])

    def test_highlight_tolerant_parsing_and_box_2d_variants(self) -> None:
        from smartflow.llm_client import HIGHLIGHT_JSON_SCHEMA, parse_highlight_response

        # Strict schema enforces box_2d + label
        self.assertEqual(HIGHLIGHT_JSON_SCHEMA["required"], ["box_2d", "label"])
        self.assertIn("box_2d", HIGHLIGHT_JSON_SCHEMA["properties"])

        # Markdown-fenced JSON with surrounding prose
        fenced = (
            "Sure, here is the element:\n"
            "```json\n"
            '{"box_2d": [120, 340, 220, 480], "label": "Save button"}\n'
            "```\n"
            "Let me know if you need anything else."
        )
        self.assertEqual(
            parse_highlight_response(fenced),
            HighlightResult(120, 340, 220, 480, "Save button"),
        )

        # Alternative keys: box, bbox, coordinates + list of boxes
        self.assertEqual(
            parse_highlight_response('{"box": [10, 20, 30, 40], "label": "OK"}'),
            HighlightResult(10, 20, 30, 40, "OK"),
        )
        self.assertEqual(
            parse_highlight_response('{"bbox": [[50, 60, 70, 80], [100, 110, 120, 130]], "label": "First"}'),
            HighlightResult(50, 60, 70, 80, "First"),
        )
        self.assertEqual(
            parse_highlight_response('{"coordinates": [15, 25, 35, 45], "label": "Cancel"}'),
            HighlightResult(15, 25, 35, 45, "Cancel"),
        )

        # List of boxes at top-level
        self.assertEqual(
            parse_highlight_response("[[5, 10, 25, 30], [40, 50, 60, 70]]"),
            HighlightResult(5, 10, 25, 30, ""),
        )

        # null box_2d or unparseable output logs truncated raw response (<= 300 chars) and raises ValueError
        with self.assertLogs("smartflow.llm_client", level="WARNING") as cm:
            with self.assertRaises(ValueError):
                parse_highlight_response('{"box_2d": null, "label": "Missing"}')
        self.assertTrue(any("raw_response=" in msg for msg in cm.output))

        long_garbage = "not json at all " * 30
        with self.assertLogs("smartflow.llm_client", level="WARNING") as cm2:
            with self.assertRaises(ValueError):
                parse_highlight_response(long_garbage)
        self.assertTrue(any("raw_response=" in msg for msg in cm2.output))

    def test_general_question_routing_and_dictation_unaffected(self) -> None:
        from collections import deque
        from smartflow.llm_client import parse_intent_response

        # Router response for general_question strips markdown
        parsed_q = parse_intent_response(
            '{"intent": "general_question", "text": "**Paris** is the capital of France.", '
            '"actions": [], "clipboard_instruction": null}'
        )
        self.assertEqual(parsed_q.intent, "general_question")
        self.assertEqual(parsed_q.text, "Paris is the capital of France.")

        # Normal dictation still parses as dictation
        parsed_d = parse_intent_response(
            '{"intent": "dictation", "text": "Hi team, please review the PR.", '
            '"actions": [], "clipboard_instruction": null}'
        )
        self.assertEqual(parsed_d.intent, "dictation")
        self.assertEqual(parsed_d.text, "Hi team, please review the PR.")

        # End-to-end SmartFlowApp.process_transcript: general_question speaks & logs, does NOT paste
        spoken: list[str] = []
        activities: list[dict] = []
        mock_llm = MagicMock()
        mock_llm.route_utterance.side_effect = [
            IntentResult(
                intent="general_question",
                text="Paris is the capital of France.",
            ),
            IntentResult(
                intent="dictation",
                text="Let's meet tomorrow at 10 AM.",
            ),
        ]
        dummy = SimpleNamespace(
            command_router=CommandRouter(),
            google_workspace=None,
            llm_client=mock_llm,
            typer=SimpleNamespace(type_text=MagicMock(return_value=True)),
            tts=SimpleNamespace(is_speaking=False),
            audio_engine=SimpleNamespace(is_listening=False),
            status_changed=MagicMock(),
            notification_requested=MagicMock(),
            subtitle_ready=MagicMock(),
            assistant_state_changed=MagicMock(),
            activity_logged=SimpleNamespace(emit=lambda entry: activities.append(entry)),
            usage_updated=MagicMock(),
            recent_dictations_updated=MagicMock(),
            recent_dictations=deque(maxlen=10),
            error_occurred=MagicMock(),
            _smart_polish_dictation=False,
            _conversation_history=deque(maxlen=4),
            _history_lock=threading.Lock(),
            _play_chime=MagicMock(),
            _speak_reply=lambda text, **_kw: (
                spoken.append(text),
                dummy.subtitle_ready.emit(text, None, None),
            ),
            _paste_dictation_text=lambda text, perf=None: SmartFlowApp._paste_dictation_text(
                dummy, text, perf=perf
            ),
            _record_dictation_history=lambda text: dummy.recent_dictations.appendleft(text),
            _capture_external_hwnd=lambda: None,
            _emit_activity=lambda **kw: SmartFlowApp._emit_activity(dummy, **kw),
            _restore_idle_or_listening_state=lambda: "off",
        )

        r_q = SmartFlowApp.process_transcript(dummy, "What is the capital of France?")
        self.assertEqual(r_q, "general_question")
        self.assertEqual(spoken, ["Paris is the capital of France."])
        dummy.typer.type_text.assert_not_called()
        dummy.subtitle_ready.emit.assert_called_once_with("Paris is the capital of France.", None, None)
        self.assertEqual(activities[-1]["intent"], "general_question")
        self.assertEqual(activities[-1]["output"], "Paris is the capital of France.")

        # Normal statement still dictates and pastes
        r_d = SmartFlowApp.process_transcript(dummy, "Let's meet tomorrow at 10 AM.")
        self.assertEqual(r_d, "dictation")
        dummy.typer.type_text.assert_called_once_with("Let's meet tomorrow at 10 AM.")
        self.assertEqual(activities[-1]["intent"], "dictation")


class TestOverhaulSuite(unittest.TestCase):
    """Comprehensive verification for Phases 1-4 overhaul."""

    def test_screen_question_window_title_and_memory_carryover(self) -> None:
        from smartflow.utilities import ConversationContext

        now_clock = [100.0]
        ctx = ConversationContext(max_turns=5, ttl_seconds=90.0, clock=lambda: now_clock[0])

        mock_genai = MagicMock()
        mock_genai.interactions.create.return_value = SimpleNamespace(
            output_text="That is a **TypeError** in `main.py`."
        )
        client = GeminiClient(api_key="valid_test_key", models=ModelsConfig(), genai_client=mock_genai)
        ans = client.answer_screen_question(
            b"\xff\xd8fake",
            "Read this error",
            active_window_title="main.py - Visual Studio Code",
            recent_context="",
        )
        self.assertEqual(ans, "That is a TypeError in main.py.")
        prompt_sent = mock_genai.interactions.create.call_args.kwargs["input"][1]["text"]
        self.assertIn("Active window title: main.py - Visual Studio Code", prompt_sent)

        # Record compact screen summary and verify carryover + 90s TTL expiration
        ctx.set_last_screen_summary(ans, window_title="main.py - Visual Studio Code")
        ctx.add_turn("Read this error", ans, intent="screen_question", window_title="main.py - Visual Studio Code")
        formatted = ctx.format_for_prompt()
        self.assertIn("Last screen inspection", formatted)
        self.assertIn("TypeError in main.py", formatted)
        self.assertEqual(ctx.resolve_pronoun_reference("it"), ans)

        # Still active at +89s
        now_clock[0] = 189.0
        self.assertEqual(len(ctx.get_turns()), 1)
        self.assertIn("TypeError", ctx.get_last_screen_summary())

        # Expired past 90s inactivity
        now_clock[0] = 280.0
        self.assertEqual(ctx.get_turns(), [])
        self.assertEqual(ctx.get_last_screen_summary(), "")
        self.assertEqual(ctx.format_for_prompt(), "")

    def test_follow_up_window_state_transitions_and_esc_cancel(self) -> None:
        from smartflow.config import ConversationConfig

        _get_or_create_qapp()
        cfg = AppConfig(conversation=ConversationConfig(follow_up_mode=True, follow_up_window_seconds=5.0))
        app_dummy = SimpleNamespace(
            config=cfg,
            _is_shutting_down=False,
            _in_follow_up=False,
            _follow_up_started_mic=False,
            _model_ready=threading.Event(),
            audio_engine=MagicMock(is_listening=False),
            assistant_state_changed=MagicMock(),
            listening_state_changed=MagicMock(),
            subtitle_fade_requested=MagicMock(),
            _follow_up_timer=MagicMock(),
            _esc_key="ESC",
            tts=SimpleNamespace(is_speaking=False),
            stop_speaking=MagicMock(),
            follow_up_cancel_requested=MagicMock(),
        )
        app_dummy._is_follow_up_enabled = lambda: SmartFlowApp._is_follow_up_enabled(app_dummy)
        app_dummy._get_follow_up_window_ms = lambda: SmartFlowApp._get_follow_up_window_ms(app_dummy)
        app_dummy.cancel_follow_up = lambda: SmartFlowApp.cancel_follow_up(app_dummy)
        app_dummy._model_ready.set()

        # Enter follow-up -> starts mic, enters follow_up state, starts 5000ms timer
        SmartFlowApp._enter_follow_up_window(app_dummy)
        self.assertTrue(app_dummy._in_follow_up)
        self.assertTrue(app_dummy._follow_up_started_mic)
        app_dummy.audio_engine.start_listening.assert_called_once()
        app_dummy.assistant_state_changed.emit.assert_called_with("follow_up")
        app_dummy._follow_up_timer.start.assert_called_with(5000)

        # Esc cancels follow-up
        SmartFlowApp._on_key_press(app_dummy, "ESC")
        app_dummy.follow_up_cancel_requested.emit.assert_called_once()

        # Timeout stops follow-up-owned mic and returns to off/idle
        app_dummy.audio_engine.is_listening = True
        SmartFlowApp._on_follow_up_timeout(app_dummy)
        self.assertFalse(app_dummy._in_follow_up)
        app_dummy.audio_engine.stop_listening.assert_called_once()
        app_dummy.listening_state_changed.emit.assert_called_with(False)
        app_dummy.assistant_state_changed.emit.assert_called_with("off")

        # Disabled config prevents reopening mic
        app_dummy.config.conversation.follow_up_mode = False
        app_dummy.audio_engine.start_listening.reset_mock()
        app_dummy.audio_engine.is_listening = False
        SmartFlowApp._enter_follow_up_window(app_dummy)
        self.assertFalse(app_dummy._in_follow_up)
        app_dummy.audio_engine.start_listening.assert_not_called()

    def test_tier0_zero_token_rules_folders_search_notes_and_aliases(self) -> None:
        from smartflow.commands import classify_fast_visual_intent
        from smartflow.utilities import append_markdown_note, parse_note_save_command

        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            (home / "Downloads").mkdir()
            (home / "Desktop").mkdir()
            (home / "Documents").mkdir()
            shots = home / "Pictures" / "Screenshots"
            shots.mkdir(parents=True)
            old_shot = shots / "old.png"
            new_shot = shots / "new.png"
            old_shot.write_bytes(b"old")
            new_shot.write_bytes(b"new")
            os.utime(old_shot, (1000, 1000))
            os.utime(new_shot, (2000, 2000))

            launched: list[str] = []
            opened_urls: list[str] = []
            sent_keys: list[list[str]] = []
            router = CommandRouter(
                key_sender=sent_keys.append,
                url_opener=opened_urls.append,
                app_launcher=launched.append,
                home_dir=home,
                custom_aliases={"open my dashboard": "https://example.com/dash", "my notes": str(home / "Documents")},
            )

            # Fast route checks
            self.assertEqual(router.fast_route("minimize all"), [ActionStep("minimize_all")])
            self.assertEqual(router.fast_route("mute"), [ActionStep("mute_toggle")])
            self.assertEqual(router.fast_route("volume up"), [ActionStep("volume_up")])
            self.assertEqual(router.fast_route("volume down"), [ActionStep("volume_down")])
            self.assertEqual(router.fast_route("read this"), [ActionStep("read_aloud")])
            self.assertEqual(router.fast_route("read selection"), [ActionStep("read_aloud")])
            self.assertEqual(router.fast_route("repeat that"), [ActionStep("repeat_last")])
            self.assertEqual(router.fast_route("open downloads"), [ActionStep("open_folder", "downloads")])
            self.assertEqual(router.fast_route("open desktop"), [ActionStep("open_folder", "desktop")])
            self.assertEqual(router.fast_route("open documents"), [ActionStep("open_folder", "documents")])
            self.assertEqual(router.fast_route("open latest screenshot"), [ActionStep("open_latest_screenshot")])

            # Deep searches
            yt = router.fast_route("search youtube for lo-fi beats")
            self.assertEqual(yt, [ActionStep("open_url", "https://www.youtube.com/results?search_query=lo-fi+beats")])
            sc = router.fast_route("search scholar for attention is all you need")
            self.assertEqual(sc, [ActionStep("open_url", "https://scholar.google.com/scholar?q=attention+is+all+you+need")])
            mp = router.fast_route("open maps for Eiffel Tower")
            self.assertEqual(mp, [ActionStep("open_url", "https://www.google.com/maps/search/?api=1&query=Eiffel+Tower")])

            # Clipboard transforms
            self.assertEqual(router.fast_route("summarize this"), [ActionStep("clipboard_transform", "Summarize this")])
            self.assertEqual(router.fast_route("make this concise"), [ActionStep("clipboard_transform", "Make this concise")])
            self.assertEqual(router.fast_route("turn into bullet points"), [ActionStep("clipboard_transform", "Turn into bullet points")])
            self.assertEqual(router.fast_route("translate to Spanish"), [ActionStep("clipboard_transform", "Translate to Spanish")])

            # "read this error" stays screen_question, NOT read_aloud!
            self.assertIsNone(router.fast_route("read this error"))
            self.assertEqual(classify_fast_visual_intent("read this error"), "screen_question")

            # Custom aliases
            self.assertEqual(router.fast_route("open my dashboard"), [ActionStep("open_url", "https://example.com/dash")])
            self.assertEqual(router.fast_route("my notes"), [ActionStep("open_app", str(home / "Documents"))])

            # Negative dictation guards
            for neg in (
                "we should minimize all risks and stay focused on the launch",
                "please turn volume down and open the report later",
                "I will read this tomorrow morning after coffee",
            ):
                with self.subTest(negative=neg):
                    self.assertIsNone(router.fast_route(neg))

            # Execute folder & latest screenshot
            res_dl = router.execute_actions([ActionStep("open_folder", "downloads")])
            self.assertTrue(res_dl.matched)
            self.assertEqual(launched[-1], str(home / "Downloads"))
            res_shot = router.execute_actions([ActionStep("open_latest_screenshot")])
            self.assertTrue(res_shot.matched)
            self.assertEqual(launched[-1], str(new_shot))

            # Execute minimize_all
            res_min = router.execute_actions([ActionStep("minimize_all")])
            self.assertTrue(res_min.matched)
            self.assertEqual(sent_keys, [["cmd", "d"]])

            # capture note -> notes.md
            self.assertEqual(parse_note_save_command("capture note buy thermal paste"), "buy thermal paste")
            notes_md = append_markdown_note("buy thermal paste", app_dir=home)
            self.assertTrue(notes_md.is_file())
            self.assertIn("buy thermal paste", notes_md.read_text(encoding="utf-8"))

    def test_read_aloud_and_clipboard_transform_flows(self) -> None:
        spoken: list[str] = []
        typed: list[str] = []

        # Zero-token Read Aloud
        dummy_read = SimpleNamespace(
            _capture_selected_text=lambda: "Hello from selection.",
            _play_chime=MagicMock(),
            _speak_reply=lambda text, **_kw: spoken.append(text),
            _emit_activity=MagicMock(),
        )
        route = SmartFlowApp._run_read_aloud_flow(dummy_read, raw_transcript="read selection")
        self.assertEqual(route, "read_aloud")
        self.assertEqual(spoken, ["Hello from selection."])

        # Clipboard transform single-call replace + clipboard restore via typer
        mock_llm = MagicMock()
        mock_llm.process_clipboard_action.return_value = ClipboardActionResult(
            response_text="Hola mundo", should_paste=True
        )
        dummy_tf = SimpleNamespace(
            llm_client=mock_llm,
            typer=SimpleNamespace(type_text=lambda txt: typed.append(txt) or True),
            _capture_selected_text=lambda: "Hello world",
            _play_chime=MagicMock(),
            subtitle_ready=MagicMock(),
            _emit_activity=MagicMock(),
            conversation_context=None,
        )
        r_tf = SmartFlowApp._run_clipboard_transform_flow(
            dummy_tf,
            instruction="Translate to Spanish",
            window_title="Word",
            raw_transcript="translate to Spanish",
        )
        self.assertEqual(r_tf, "clipboard_action")
        mock_llm.process_clipboard_action.assert_called_once_with(
            "Hello world", "Translate to Spanish", active_window_title="Word"
        )
        self.assertEqual(typed, ["Hola mundo"])

    def test_llm_client_rejects_invalid_api_key(self) -> None:
        for bad_key in ("bad\nkey", "bad\rkey", "bad key", "x" * 121):
            client = GeminiClient(api_key=bad_key, models=ModelsConfig())
            with self.assertRaises(ValueError):
                client._get_client()

    def test_ambient_hud_and_upgraded_window_ui(self) -> None:
        from smartflow.overlay import OverlayWindow

        _get_or_create_qapp()
        # OverlayWindow alias works
        ov = OverlayWindow(config=OverlayConfig())
        ov.clear()

        # Ambient HUD 12-bar waveform, route badge, and follow-up ring
        hud = SubtitleHUD(config=OverlayConfig())
        try:
            self.assertEqual(hud.waveform_bar_count, 12)
            hud.set_audio_level(0.7)
            hud.set_follow_up_active(True)
            hud.show_subtitle("Paris is the capital of France.", route_badge="AI", duration_seconds=None)
            self.assertEqual(hud.route_badge, "AI")
            self.assertTrue(hud.follow_up_active)
            self.assertTrue(hud.isVisible())
        finally:
            hud.clear()

        # Upgraded SmartFlowWindow 4-view rail, follow-up toggle, latency tile, custom aliases
        win = SmartFlowWindow(config=AppConfig())
        try:
            self.assertEqual(len(win._nav_buttons), 4)
            self.assertEqual(win._stack.count(), 4)

            fu_events: list[bool] = []
            win.follow_up_mode_toggled.connect(fu_events.append)
            win._follow_up_checkbox.setChecked(False)
            self.assertEqual(fu_events, [False])

            win.set_last_latency(142.4, "actions")
            self.assertEqual(win._metric_latency_value.text(), "142 ms")
            self.assertIn("actions", win._metric_latency_label.text())

            added: list[tuple[str, str]] = []
            win.custom_alias_added.connect(lambda p, t: added.append((p, t)))
            win._alias_phrase_input.setText("open wiki")
            win._alias_target_input.setText("https://wikipedia.org")
            win._add_alias_btn.click()
            self.assertEqual(added, [("open wiki", "https://wikipedia.org")])
        finally:
            win.force_close()


class TestFoxAvatarRoamingAndProps(unittest.TestCase):
    """Tests for zero-token screen-aware roaming math, state-to-prop mapping, and Settings toggle."""

    def test_state_normalization_and_prop_mapping(self) -> None:
        expected = {
            "idle": "none",
            "off": "none",
            "hidden": "none",
            "listening": "halo_ring",
            "follow_up": "halo_ring",
            "follow-up": "halo_ring",
            "processing": "magnifying_glass",
            "thinking": "magnifying_glass",
            "searching": "magnifying_glass",
            "screen_question": "magnifying_glass",
            "highlight_screen": "magnifying_glass",
            "dictating": "laptop",
            "dictation": "laptop",
            "speaking": "audio_rings",
        }
        for state, expected_prop in expected.items():
            with self.subTest(state=state):
                self.assertEqual(get_avatar_prop_for_state(state), expected_prop)

        self.assertEqual(normalize_avatar_state("dictation"), "dictating")
        self.assertEqual(normalize_avatar_state("thinking"), "thinking")
        self.assertEqual(normalize_avatar_state("searching"), "searching")
        self.assertEqual(normalize_avatar_state("screen_question"), "screen_question")
        self.assertEqual(normalize_avatar_state("highlight_screen"), "highlight_screen")

    def test_clamp_to_work_area_keeps_avatar_strictly_inside_bounds(self) -> None:
        wa = (0, 0, 1920, 1032)
        self.assertEqual(clamp_to_work_area(500, 300, 210, wa, margin=16), (500, 300))
        self.assertEqual(clamp_to_work_area(-100, -50, 210, wa, margin=16), (16, 16))
        self.assertEqual(
            clamp_to_work_area(2000, 1200, 210, wa, margin=16),
            (1920 - 210 - 16, 1032 - 210 - 16),
        )
        # Small work area clamps strictly without going negative
        small_wa = (100, 50, 220, 220)
        self.assertEqual(clamp_to_work_area(0, 0, 210, small_wa, margin=16), (100, 50))
        self.assertEqual(clamp_to_work_area(999, 999, 210, small_wa, margin=16), (110, 60))

    def test_cursor_avoidance_target_margin_and_clear_spot(self) -> None:
        wa = (0, 0, 1920, 1032)
        avatar = (1694, 806, 210, 210)
        # Outside 50px margin -> stays put
        self.assertIsNone(compute_cursor_avoidance_target(avatar, (1600, 800), wa, margin=50))
        # Inside 50px margin -> glides to a clear spot strictly inside work area
        target = compute_cursor_avoidance_target(avatar, (1720, 900), wa, margin=50)
        self.assertIsNotNone(target)
        tx, ty = target  # type: ignore[misc]
        self.assertGreaterEqual(tx, wa[0])
        self.assertLessEqual(tx + 210, wa[0] + wa[2])
        self.assertGreaterEqual(ty, wa[1])
        self.assertLessEqual(ty + 210, wa[1] + wa[3])
        # Cursor must be outside new avatar rect + 50px margin
        self.assertTrue(
            1720 < tx - 50 or 1720 > tx + 210 + 50 or 900 < ty - 50 or 900 > ty + 210 + 50
        )

    def test_caret_avoidance_glides_to_opposite_side(self) -> None:
        wa = (0, 0, 1920, 1032)
        avatar_right = (1694, 806, 210, 210)
        # Far away caret -> None
        self.assertIsNone(
            compute_caret_avoidance_target(avatar_right, (200, 200, 2, 20), wa, margin=90)
        )
        # Overlapping caret (inside 90px margin) -> glides to left side
        target_left = compute_caret_avoidance_target(
            avatar_right, (1630, 850, 2, 20), wa, margin=90
        )
        self.assertIsNotNone(target_left)
        assert target_left is not None
        self.assertLess(target_left[0], wa[2] // 2)
        self.assertGreaterEqual(target_left[0], 0)
        self.assertLessEqual(target_left[1] + 210, wa[3])

        # Avatar on left overlapping caret -> glides to right side
        avatar_left = (16, 806, 210, 210)
        target_right = compute_caret_avoidance_target(
            avatar_left, (250, 860, 2, 20), wa, margin=90
        )
        self.assertIsNotNone(target_right)
        assert target_right is not None
        self.assertGreater(target_right[0], wa[2] // 2)
        self.assertLessEqual(target_right[0] + 210, wa[2])

    def test_idle_roam_target_stays_on_bottom_edge_and_respects_cursor(self) -> None:
        wa = (0, 0, 1920, 1032)
        avatar = (900, 806, 210, 210)
        # Cursor too close -> skips roaming
        self.assertIsNone(
            compute_idle_roam_target(avatar, wa, cursor_pos=(950, 900), step_px=120)
        )
        # Cursor far away -> moves smoothly along bottom edge within bounds
        target = compute_idle_roam_target(avatar, wa, cursor_pos=(50, 50), step_px=120)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target[1], 1032 - 210 - 16)
        self.assertGreaterEqual(target[0], 16)
        self.assertLessEqual(target[0] + 210, 1920 - 16)
        self.assertNotEqual(target[0], avatar[0])

    def test_webengine_html_contains_expressive_props_and_preserves_glb(self) -> None:
        html = _build_webengine_html("smartflow://avatar/smiley_fox.glb")
        for token in (
            "laptopGroup",
            "magnifierGroup",
            "audioRingsGroup",
            "0xf07427",
            "0x22d3ee",
            "0xf5b041",
            "dictating",
            "thinking",
            "searching",
            "screen_question",
            "highlight_screen",
            "follow_up",
            "smartflow://avatar/smiley_fox.glb",
        ):
            with self.subTest(token=token):
                self.assertIn(token, html)

    def test_roaming_config_default_and_settings_replacement(self) -> None:
        self.assertTrue(AvatarConfig().screen_aware_roaming)
        project_cfg = Path(__file__).resolve().parent.parent / "config.json"
        cfg = load_config(config_path=project_cfg)
        self.assertTrue(cfg.overlay.edge_glow_enabled)

        _get_or_create_qapp()
        win = SmartFlowWindow(config=AppConfig(overlay=OverlayConfig(edge_glow_enabled=True)))
        try:
            self.assertTrue(win._edge_glow_checkbox.isChecked())
            self.assertFalse(hasattr(win, "_fox_avatar_checkbox"))
            self.assertFalse(hasattr(win, "_screen_aware_roaming_checkbox"))
            glow_events: list[bool] = []
            win.edge_glow_toggled.connect(glow_events.append)
            win._edge_glow_checkbox.setChecked(False)
            self.assertEqual(glow_events, [False])
            win.set_edge_glow_checked(True)
            self.assertTrue(win._edge_glow_checkbox.isChecked())
            self.assertEqual(glow_events, [False])
        finally:
            win.force_close()


class TestTargetedFixesAndUpgrades(unittest.TestCase):
    """Tests for Google Search grounding, deictic routing, 3-case polish, and top-center badge."""

    def test_google_search_grounding_attachment_fallback_and_url_stripping(self) -> None:
        from smartflow.llm_client import strip_markdown_for_speech

        # Markdown, raw URLs, and citation brackets stripped for speech
        cleaned = strip_markdown_for_speech(
            "**Breaking:** check https://example.com/news [1, 2] and www.test.org."
        )
        self.assertEqual(cleaned, "Breaking: check and.")
        self.assertNotIn("http", cleaned)
        self.assertNotIn("www.", cleaned)
        self.assertNotIn("[1", cleaned)

        # general_question attaches google_search and falls back cleanly on error with warning log
        mock_genai = MagicMock()
        mock_genai.interactions.create.side_effect = [
            RuntimeError("google_search not supported for model"),
            SimpleNamespace(output_text="It is **sunny** today https://weather.example.com."),
        ]
        client = GeminiClient(api_key="test-key", models=ModelsConfig(), genai_client=mock_genai)
        with self.assertLogs("smartflow.llm_client", level="WARNING") as cm:
            ans = client.answer_general_question(
                "What is the weather today?",
                recent_context="User asked about NYC",
                active_window_title="Chrome",
                active_process_name="chrome.exe",
            )
        self.assertEqual(ans, "It is sunny today.")
        first_kw = mock_genai.interactions.create.call_args_list[0].kwargs
        second_kw = mock_genai.interactions.create.call_args_list[1].kwargs
        self.assertEqual(first_kw["tools"], [{"type": "google_search"}])
        self.assertNotIn("tools", second_kw)
        self.assertIn("chrome.exe | Chrome", first_kw["input"])
        self.assertTrue(any("falling back without search tool" in m for m in cm.output))

        # screen_question attaches google_search BY DEFAULT even without explicit 'look up' cue
        mock_genai2 = MagicMock()
        mock_genai2.interactions.create.return_value = SimpleNamespace(
            steps=[
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "That claim is **false** [1]."}],
                }
            ]
        )
        client2 = GeminiClient(api_key="test-key", models=ModelsConfig(), genai_client=mock_genai2)
        s_ans = client2.answer_screen_question(
            b"\xff\xd8fake",
            "What do you think about this?",
            active_window_title="X - Feed",
            active_process_name="chrome.exe",
            recent_context="Previous turn context",
        )
        self.assertEqual(s_ans, "That claim is false.")
        s_kw = mock_genai2.interactions.create.call_args.kwargs
        self.assertEqual(s_kw["tools"], [{"type": "google_search"}])
        prompt_text = s_kw["input"][1]["text"]
        self.assertIn("Active window title: X - Feed", prompt_text)
        self.assertIn("Active process name: chrome.exe", prompt_text)
        self.assertIn("Recent context:", prompt_text)

    def test_deictic_screen_question_routing_and_read_this_fallback(self) -> None:
        from smartflow.commands import classify_fast_visual_intent

        deictic_phrases = [
            "what do you think about this",
            "What is this?",
            "is this true",
            "explain this post",
            "summarize this page",
            "read this",
            "what am I looking at",
            "react to this",
        ]
        for phrase in deictic_phrases:
            with self.subTest(phrase=phrase):
                self.assertEqual(classify_fast_visual_intent(phrase), "screen_question")

        # Ambiguous icon question stays non-fast
        self.assertIsNone(classify_fast_visual_intent("What does that red icon mean?"))

        # "read this" with no selection delegates to screen_question when llm_client is available
        dispatched: list[tuple[str, str, str, str]] = []
        dummy = SimpleNamespace(
            llm_client=MagicMock(),
            _capture_selected_text=lambda: "",
            _dispatch_visual_intent=lambda intent, utt, win, perf=None, process_name="": (
                dispatched.append((intent, utt, win, process_name)) or intent
            ),
            _play_chime=MagicMock(),
            _speak_reply=MagicMock(),
            _emit_activity=MagicMock(),
        )
        route = SmartFlowApp._run_read_aloud_flow(
            dummy,
            window_title="Article - Chrome",
            process_name="chrome.exe",
            raw_transcript="read this",
        )
        self.assertEqual(route, "screen_question")
        self.assertEqual(dispatched, [("screen_question", "read this", "Article - Chrome", "chrome.exe")])

        # Verify "polish the text" fast route
        router = CommandRouter()
        self.assertEqual(router.fast_route("polish the text"), [ActionStep("polish_text")])
        self.assertEqual(router.fast_route("Polish the text."), [ActionStep("polish_text")])

    def test_polish_text_three_cases(self) -> None:
        import time as _time

        def _make_polish_dummy(
            *,
            selected_copy: str | None,
            last_text: str = "",
            last_hwnd: int = 0,
            last_time: float = 0.0,
        ) -> tuple[SimpleNamespace, list[str], list[list[str]], list[str], list[float]]:
            clip = ["original-user-clipboard"]
            events: list[str] = []
            sent_keys: list[list[str]] = []
            pasted: list[str] = []
            sleeps: list[float] = []

            def _copy(val: str) -> None:
                clip[0] = val

            def _key_sender(keys: list[str]) -> None:
                sent_keys.append(list(keys))
                events.append(f"key:{'+'.join(keys)}")
                if keys == ["ctrl", "c"] and selected_copy is not None:
                    clip[0] = selected_copy

            def _type_text(txt: str) -> bool:
                events.append(f"paste:{txt}")
                pasted.append(txt)
                return True

            fake_clip = SimpleNamespace(paste=lambda: clip[0], copy=_copy)
            dummy = SimpleNamespace(
                llm_client=MagicMock(),
                command_router=SimpleNamespace(_key_sender=_key_sender),
                typer=SimpleNamespace(
                    type_text=_type_text,
                    save_clipboard=lambda: (True, clip[0]),
                    restore_clipboard=lambda has, prev: _copy(prev) if has and prev is not None else None,
                ),
                last_dictation_text=last_text,
                _last_dictated_text=last_text,
                last_dictation_hwnd=last_hwnd,
                last_dictation_time=last_time,
                _play_chime=MagicMock(),
                subtitle_ready=MagicMock(),
                assistant_state_changed=MagicMock(),
                _emit_activity=MagicMock(),
                _fake_clip=fake_clip,
                _clip=clip,
            )
            return dummy, events, sent_keys, pasted, sleeps

        # Case A: User highlighted text -> polish selection, Ctrl+V (NO Ctrl+Z), restore clipboard
        d_a, ev_a, keys_a, pasted_a, sleeps_a = _make_polish_dummy(selected_copy="um hello world")
        d_a.llm_client.polish_text.return_value = "Hello, world."
        with (
            patch("smartflow.main.pyperclip", d_a._fake_clip),
            patch("smartflow.main._get_foreground_hwnd", return_value=500),
            patch("smartflow.main.time.sleep", side_effect=sleeps_a.append),
        ):
            SmartFlowApp._run_polish_text_flow(d_a, raw_transcript="polish the text")
        self.assertEqual(keys_a, [["ctrl", "c"]])
        self.assertEqual(sleeps_a, [0.08])
        self.assertEqual(pasted_a, ["Hello, world."])
        self.assertEqual(d_a._clip[0], "original-user-clipboard")
        d_a.assistant_state_changed.emit.assert_called_with("clipboard_action")

        # Case B: Nothing highlighted + recent dictation within 90s on same HWND -> Ctrl+Z, 60ms, Ctrl+V, updates for consecutive polish
        d_b, ev_b, keys_b, pasted_b, sleeps_b = _make_polish_dummy(
            selected_copy=None,
            last_text="um first draft",
            last_hwnd=777,
            last_time=_time.monotonic() - 10.0,
        )
        d_b.llm_client.polish_text.side_effect = ["First draft.", "First draft, refined."]
        with (
            patch("smartflow.main.pyperclip", d_b._fake_clip),
            patch("smartflow.main._get_foreground_hwnd", return_value=777),
            patch("smartflow.main.time.sleep", side_effect=sleeps_b.append),
        ):
            SmartFlowApp._run_polish_text_flow(d_b, raw_transcript="polish the text")
            SmartFlowApp._run_polish_text_flow(d_b, raw_transcript="polish the text")
        self.assertEqual(keys_b, [["ctrl", "c"], ["ctrl", "z"], ["ctrl", "c"], ["ctrl", "z"]])
        self.assertEqual(sleeps_b, [0.08, 0.06, 0.08, 0.06])
        self.assertEqual(pasted_b, ["First draft.", "First draft, refined."])
        self.assertEqual(d_b.last_dictation_text, "First draft, refined.")
        self.assertEqual(d_b._clip[0], "original-user-clipboard")
        # Second call polished the updated string
        self.assertEqual(d_b.llm_client.polish_text.call_args_list[1].args[0], "First draft.")

        # Case C: No selection and (1) no dictation, (2) stale >90s, (3) different HWND -> no paste, HUD hint, clipboard restored
        case_c_variants = [
            ("", 777, _time.monotonic()),
            ("old text", 777, _time.monotonic() - 120.0),
            ("other window text", 999, _time.monotonic() - 5.0),
        ]
        for l_text, l_hwnd, l_time in case_c_variants:
            with self.subTest(last_text=l_text, last_hwnd=l_hwnd):
                d_c, _ev_c, keys_c, pasted_c, _sl_c = _make_polish_dummy(
                    selected_copy=None,
                    last_text=l_text,
                    last_hwnd=l_hwnd,
                    last_time=l_time,
                )
                with (
                    patch("smartflow.main.pyperclip", d_c._fake_clip),
                    patch("smartflow.main._get_foreground_hwnd", return_value=777),
                    patch("smartflow.main.time.sleep"),
                ):
                    SmartFlowApp._run_polish_text_flow(d_c, raw_transcript="polish the text")
                d_c.llm_client.polish_text.assert_not_called()
                self.assertEqual(pasted_c, [])
                self.assertEqual(keys_c, [["ctrl", "c"]])
                self.assertEqual(d_c._clip[0], "original-user-clipboard")
                d_c.subtitle_ready.emit.assert_called_once_with(
                    "Highlight the text you want to polish first.", None, 3.5
                )

    def test_top_center_badge_state_mapping_rendering_and_no_webengine_in_main(self) -> None:
        from smartflow.overlay import ScreenGlowOverlay, get_badge_icon_for_state

        expected_icons = {
            "listening": "fox",
            "follow_up": "fox",
            "speaking": "fox",
            "idle": "fox",
            "off": "fox",
            "searching": "magnifying_glass",
            "screen_question": "magnifying_glass",
            "highlight_screen": "magnifying_glass",
            "dictating": "keyboard",
            "clipboard_action": "sparkle",
            "general_question": "globe",
            "thinking": "globe",
            "google_workspace": "calendar",
        }
        for state, expected_icon in expected_icons.items():
            with self.subTest(state=state):
                self.assertEqual(get_badge_icon_for_state(state), expected_icon)

        _get_or_create_qapp()
        overlay = ScreenGlowOverlay(config=OverlayConfig(edge_glow_enabled=True))
        try:
            overlay.resize(640, 360)
            for state, expected_icon in expected_icons.items():
                overlay.set_state(state)
                self.assertEqual(overlay.badge_icon, expected_icon)
                if state not in ("idle", "off"):
                    overlay._on_anim_tick()
                    pixmap = overlay.grab()
                    self.assertFalse(pixmap.isNull())
        finally:
            overlay.clear()

        # Verify main.py no longer imports fox_avatar or QtWebEngineWidgets
        main_src = (Path(__file__).resolve().parent.parent / "smartflow" / "main.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("from smartflow.fox_avatar", main_src)
        self.assertNotIn("QtWebEngineWidgets", main_src)
        self.assertNotIn("register_avatar_url_scheme", main_src)

        # Verify Settings UI shows "Screen Glow & Status Badge" and not "3D Fox Avatar"
        win = SmartFlowWindow(config=AppConfig())
        try:
            labels = [lbl.text() for lbl in win.findChildren(type(win._model_status_label))]
            self.assertIn("Screen Glow & Status Badge", labels)
            self.assertNotIn("3D Fox Avatar", labels)
        finally:
            win.force_close()


class TestFinalAuditHardening(unittest.TestCase):
    """Regression tests for log-driven audit fixes, focus safety, cooldown, OAuth, and spec."""

    def test_audio_engine_mute_suppresses_idle_warning_and_unmute_drains_queue(self) -> None:
        from smartflow.audio_engine import AudioEngine
        from smartflow.config import AudioConfig, WhisperConfig

        engine = AudioEngine(
            whisper_config=WhisperConfig(),
            audio_config=AudioConfig(),
            on_transcript=lambda _t: None,
        )
        engine._audio_queue.put_nowait(object())
        engine._audio_queue.put_nowait(object())
        engine.set_muted(True)
        self.assertTrue(engine._muted_during_idle_window)
        engine.set_muted(False)
        self.assertTrue(engine._audio_queue.empty())

    def test_overlay_widgets_do_not_accept_focus(self) -> None:
        from PyQt6.QtCore import Qt
        from smartflow.config import OverlayConfig
        from smartflow.overlay import HighlightOverlay, ScreenGlowOverlay, SubtitleHUD

        _get_or_create_qapp()
        cfg = OverlayConfig(edge_glow_enabled=True)
        widgets = [
            HighlightOverlay(config=cfg),
            SubtitleHUD(config=cfg),
            ScreenGlowOverlay(config=cfg),
        ]
        for w in widgets:
            try:
                flags = w.windowFlags()
                self.assertTrue(bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus))
                self.assertTrue(w.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating))
                self.assertEqual(w.focusPolicy(), Qt.FocusPolicy.NoFocus)
            finally:
                w.close()

    def test_wait_for_modifiers_released_polls_until_clear_or_timeout(self) -> None:
        from smartflow.typer import wait_for_modifiers_released

        states = iter([0x8000, 0x0000])
        fake_user32 = MagicMock()
        fake_user32.GetAsyncKeyState.side_effect = lambda _vk: next(states, 0)
        with (
            patch("smartflow.typer.sys.platform", "win32"),
            patch("smartflow.typer.ctypes.windll", create=True) as mock_windll,
        ):
            mock_windll.user32 = fake_user32
            self.assertTrue(wait_for_modifiers_released(timeout_s=0.2, poll_interval_s=0.002))

        stuck_user32 = MagicMock()
        stuck_user32.GetAsyncKeyState.return_value = 0x8000
        with (
            patch("smartflow.typer.sys.platform", "win32"),
            patch("smartflow.typer.ctypes.windll", create=True) as mock_windll,
        ):
            mock_windll.user32 = stuck_user32
            self.assertFalse(wait_for_modifiers_released(timeout_s=0.02, poll_interval_s=0.002))

    def test_polish_flow_skips_paste_when_foreground_hwnd_changes(self) -> None:
        import time as _time
        from smartflow.main import SmartFlowApp

        app = SmartFlowApp.__new__(SmartFlowApp)
        app.llm_client = MagicMock()
        app.llm_client.polish_text.return_value = "Polished sentence."
        app.typer = MagicMock()
        app.typer.save_clipboard.return_value = (True, "orig_clip")
        app.subtitle_ready = MagicMock()
        app.assistant_state_changed = MagicMock()
        app._emit_activity = MagicMock()
        app._play_chime = MagicMock()
        app.command_router = MagicMock()
        app.last_dictation_text = "raw sentence"
        app.last_dictation_hwnd = 111
        app.last_dictation_time = _time.monotonic()

        hwnd_seq = iter([111, 222])
        fake_pyperclip = MagicMock()
        fake_pyperclip.paste.return_value = "__SENTINEL__"
        with (
            patch("smartflow.main._get_foreground_hwnd", side_effect=lambda: next(hwnd_seq, 222)),
            patch("smartflow.main.pyperclip", fake_pyperclip),
            patch("smartflow.main.SmartFlowApp._send_key_combo") as mock_keys,
        ):
            res = SmartFlowApp._run_polish_text_flow(
                app,
                window_title="Word",
                process_name="winword.exe",
                raw_transcript="polish the text",
            )
        self.assertEqual(res, "polish")
        app.typer.type_text.assert_not_called()
        app.typer.restore_clipboard.assert_called()
        mock_keys.assert_called_once_with(app, ["ctrl", "c"])

    def test_follow_up_echo_cooldown_is_400ms_and_cancels_on_stop(self) -> None:
        from smartflow.main import _FOLLOW_UP_ECHO_COOLDOWN_MS, SmartFlowApp

        self.assertEqual(_FOLLOW_UP_ECHO_COOLDOWN_MS, 400)
        app = SmartFlowApp.__new__(SmartFlowApp)
        app._is_shutting_down = False
        app._speak_lock = threading.Lock()
        app._speak_seq = 7
        app._follow_up_echo_cooldown_ms = _FOLLOW_UP_ECHO_COOLDOWN_MS
        app._follow_up_cooldown_timer = MagicMock()
        app._follow_up_timer = MagicMock()
        app._in_follow_up = False
        app._follow_up_started_mic = False
        app.audio_engine = MagicMock()
        app.tts = MagicMock()
        app.tts_rms_updated = MagicMock()
        app.subtitle_fade_requested = MagicMock()
        app.assistant_state_changed = MagicMock()

        SmartFlowApp._schedule_follow_up_after_cooldown(app, 7)
        app._follow_up_cooldown_timer.start.assert_called_once_with(400)

        # Calling stop_speaking cancels pending cooldown and increments _speak_seq
        SmartFlowApp.stop_speaking(app)
        app._follow_up_cooldown_timer.stop.assert_called_once()
        self.assertEqual(app._speak_seq, 8)

    def test_analyze_screen_highlight_retries_once_on_prose_response(self) -> None:
        from smartflow.config import ModelsConfig
        from smartflow.llm_client import GeminiClient

        fake_client = MagicMock()
        bad_resp = SimpleNamespace(output_text="Here is the JSON requested:")
        good_resp = SimpleNamespace(
            output_text='{"ymin": 100, "xmin": 200, "ymax": 300, "xmax": 400, "label": "Submit", "answer": "Top button"}'
        )
        fake_client.interactions.create.side_effect = [bad_resp, good_resp]

        client = GeminiClient(api_key="AIzaTestKey123", models=ModelsConfig(), genai_client=fake_client)
        result = client.analyze_screen_highlight(b"\xff\xd8\xff\xe0fakejpeg", "Where is Submit?")
        self.assertEqual(result.label, "Submit")
        self.assertEqual((result.ymin, result.xmin, result.ymax, result.xmax), (100, 200, 300, 400))
        self.assertEqual(fake_client.interactions.create.call_count, 2)

    def test_process_transcript_guards_concurrent_double_trigger(self) -> None:
        from smartflow.main import SmartFlowApp

        app = SimpleNamespace(
            _request_in_progress=threading.Lock(),
            _capture_external_hwnd=MagicMock(),
            _in_follow_up=False,
            _follow_up_started_mic=False,
            audio_engine=SimpleNamespace(get_last_perf=lambda: {}),
        )
        app._request_in_progress.acquire()
        try:
            self.assertEqual(SmartFlowApp.process_transcript(app, "open chrome"), "busy")
        finally:
            app._request_in_progress.release()

    def test_google_workspace_refresh_expired_and_credentials_fallback(self) -> None:
        from smartflow.google_workspace import _EXPIRED_SESSION_MESSAGE, GoogleWorkspaceClient

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app_dir = tmp_path / "app"
            bundled_dir = tmp_path / "meipass"
            app_dir.mkdir()
            bundled_dir.mkdir()
            bundled_creds = bundled_dir / "credentials.json"
            bundled_creds.write_text('{"installed":{}}', encoding="utf-8")

            with (
                patch("smartflow.google_workspace.sys.frozen", True, create=True),
                patch("smartflow.google_workspace.get_resource_path", return_value=bundled_creds),
            ):
                client = GoogleWorkspaceClient(app_dir=app_dir)
                self.assertEqual(client.credentials_path, bundled_creds)
                self.assertTrue(client.has_credentials_file())

            # Runtime token refresh persists updated token.json
            token_file = app_dir / "token.json"
            token_file.write_text("{}", encoding="utf-8")
            fake_creds = MagicMock()
            fake_creds.expired = True
            fake_creds.refresh_token = "r-tok"
            fake_creds.valid = True
            fake_creds.to_json.return_value = '{"refreshed": true}'

            def _do_refresh(_req: Any) -> None:
                fake_creds.expired = False

            fake_creds.refresh.side_effect = _do_refresh
            with (
                patch("smartflow.google_workspace._GOOGLE_LIBS_AVAILABLE", True),
                patch("smartflow.google_workspace.GoogleCredentials") as mock_gc,
                patch("smartflow.google_workspace.GoogleAuthRequest", return_value=object()),
                patch("smartflow.google_workspace.google_api_build", return_value=MagicMock()),
            ):
                mock_gc.from_authorized_user_file.return_value = fake_creds
                refreshed_client = GoogleWorkspaceClient(app_dir=app_dir)
                self.assertTrue(refreshed_client.is_connected())
                self.assertEqual(token_file.read_text(encoding="utf-8"), '{"refreshed": true}')

            # RefreshError / invalid_grant yields a single clear non-fatal status message
            class RefreshError(Exception):
                pass

            expired_creds = MagicMock()
            expired_creds.expired = True
            expired_creds.refresh_token = "dead-tok"
            expired_creds.valid = False
            expired_creds.refresh.side_effect = RefreshError("invalid_grant: Token has been expired or revoked")
            with (
                patch("smartflow.google_workspace._GOOGLE_LIBS_AVAILABLE", True),
                patch("smartflow.google_workspace.GoogleCredentials") as mock_gc,
                patch("smartflow.google_workspace.GoogleAuthRequest", return_value=object()),
            ):
                mock_gc.from_authorized_user_file.return_value = expired_creds
                exp_client = GoogleWorkspaceClient(app_dir=app_dir)
                self.assertFalse(exp_client.is_connected())
                self.assertEqual(exp_client.get_status_message(), (False, _EXPIRED_SESSION_MESSAGE))

    def test_pyinstaller_spec_excludes_webengine_and_glb(self) -> None:
        spec_text = (Path(__file__).resolve().parent.parent / "smiley_fox.spec").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("smiley_fox.glb", spec_text)
        self.assertIn("PyQt6.QtWebEngineWidgets", spec_text)
        self.assertIn("excludes", spec_text)
        for mod in (
            "google.genai",
            "googleapiclient.discovery",
            "google_auth_oauthlib.flow",
            "google.auth.transport.requests",
            "pydantic",
            "certifi",
            "mss",
            "PIL",
            "sqlite3",
        ):
            self.assertIn(mod, spec_text)


class TestFinalPolishPass(unittest.TestCase):
    """Regression tests for pipelined Piper TTS, truncated answers, dictation buffer, and export."""

    def test_piper_tts_split_sentences_and_pipelined_multi_sentence_queue(self) -> None:
        import numpy as np
        from smartflow.tts import PiperTTS, split_sentences

        self.assertEqual(
            split_sentences(
                "Dr. Smith tested v2.0 at 3.14 p.m. today. Second sentence! Third sentence? Trailing note"
            ),
            [
                "Dr. Smith tested v2.0 at 3.14 p.m. today.",
                "Second sentence!",
                "Third sentence?",
                "Trailing note",
            ],
        )

        synthesized: list[str] = []
        written_samples: list[int] = []
        events: list[str] = []
        finished = threading.Event()

        class _FakeOutputStream:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def start(self) -> None:
                events.append("stream_start")

            def write(self, data: object) -> None:
                written_samples.append(len(data))  # type: ignore[arg-type]

            def stop(self) -> None:
                events.append("stream_stop")

            def abort(self) -> None:
                events.append("stream_abort")

            def close(self) -> None:
                events.append("stream_close")

        def _fake_synthesize(sentence: str, syn_config: object = None):
            synthesized.append(sentence)
            idx = len(synthesized)
            yield SimpleNamespace(
                sample_rate=22050,
                sample_channels=1,
                audio_float_array=np.full(1102 * idx, 0.2, dtype=np.float32),
            )

        fake_voice = SimpleNamespace(synthesize=_fake_synthesize)
        fake_sd = SimpleNamespace(OutputStream=_FakeOutputStream)
        fake_syn_cfg = lambda length_scale=1.0: SimpleNamespace(length_scale=length_scale)

        tts = PiperTTS(config=TTSConfig(length_scale=0.82))
        tts._voice = fake_voice
        with (
            patch("smartflow.tts._resolve_sounddevice", return_value=fake_sd),
            patch("smartflow.tts._resolve_numpy", return_value=np),
            patch("smartflow.tts._import_synthesis_config", return_value=fake_syn_cfg),
        ):
            tts.speak(
                "First sentence. Second sentence! Third sentence?",
                on_audio_start=lambda: events.append("audio_start"),
                on_finish=lambda: (events.append("finish"), finished.set()),
            )
            self.assertTrue(finished.wait(timeout=3.0))

        self.assertEqual(
            synthesized,
            ["First sentence.", "Second sentence!", "Third sentence?"],
        )
        # Total written frames = 1102 + 2204 + 3306 = 6612 (none dropped)
        self.assertEqual(sum(written_samples), 1102 + 2204 + 3306)
        self.assertEqual(events.count("audio_start"), 1)
        self.assertEqual(events[-1], "finish")
        # Normal completion closes cleanly without aborting the final sentence
        self.assertIn("stream_stop", events)
        self.assertNotIn("stream_abort", events)

    def test_llm_full_text_extraction_600_tokens_and_screen_question_jpeg_size(self) -> None:
        from smartflow.llm_client import _extract_interaction_text
        from smartflow.main import (
            _HIGHLIGHT_SCREEN_JPEG_QUALITY,
            _HIGHLIGHT_SCREEN_MAX_EDGE,
            _SCREEN_QUESTION_JPEG_QUALITY,
            _SCREEN_QUESTION_MAX_EDGE,
            VisionWorker,
        )

        # Partial trailing output_text must NOT truncate full multi-part grounded steps
        grounded = SimpleNamespace(
            output_text="Final sentence.",
            steps=[
                {
                    "type": "model_output",
                    "content": [
                        {"type": "text", "text": "First sentence. "},
                        {"type": "citation", "url": "https://example.com"},
                        {"type": "text", "text": "Second sentence. "},
                        {"type": "text", "text": "Final sentence."},
                    ],
                },
                {
                    "type": "thought",
                    "content": [{"type": "text", "text": "Internal reasoning hidden"}],
                },
            ],
        )
        extracted = _extract_interaction_text(grounded)
        self.assertEqual(extracted, "First sentence. Second sentence. Final sentence.")
        self.assertNotIn("Internal reasoning", extracted)

        # Both general_question and screen_question pass max_output_tokens=600
        mock_genai = MagicMock()
        mock_genai.interactions.create.return_value = SimpleNamespace(
            output_text="Sentence one. Sentence two. Sentence three."
        )
        client = GeminiClient(api_key="test-key", models=ModelsConfig(), genai_client=mock_genai)
        client.answer_general_question("Explain quantum tunneling")
        self.assertEqual(
            mock_genai.interactions.create.call_args.kwargs["generation_config"]["max_output_tokens"],
            600,
        )
        client.answer_screen_question(b"\xff\xd8jpeg", "Explain this screen")
        self.assertEqual(
            mock_genai.interactions.create.call_args.kwargs["generation_config"]["max_output_tokens"],
            600,
        )

        # Verify screen_question uses 1024/q72 while highlight_screen keeps 1280/q80
        self.assertEqual((_SCREEN_QUESTION_MAX_EDGE, _SCREEN_QUESTION_JPEG_QUALITY), (1024, 72))
        self.assertEqual((_HIGHLIGHT_SCREEN_MAX_EDGE, _HIGHLIGHT_SCREEN_JPEG_QUALITY), (1280, 80))

        _get_or_create_qapp()
        captured_calls: list[tuple[int, int]] = []

        def _fake_capture(max_edge: int = 1280, jpeg_quality: int = 80):
            captured_calls.append((max_edge, jpeg_quality))
            return (b"\xff\xd8jpeg", {"left": 0, "top": 0, "width": 1920, "height": 1080})

        fake_llm = MagicMock()
        fake_llm.answer_screen_question.return_value = "Screen answer."
        fake_llm.analyze_screen_highlight.return_value = HighlightResult(10, 20, 100, 200, "Btn", "Here.")

        w_sq = VisionWorker(
            mode="screen_question",
            utterance="What is this?",
            window_title="Chrome",
            llm_client=fake_llm,
            screen_snapshots=[(0, 0, 1920, 1080, 1.0)],
        )
        w_hl = VisionWorker(
            mode="highlight_screen",
            utterance="Where is Submit?",
            window_title="Chrome",
            llm_client=fake_llm,
            screen_snapshots=[(0, 0, 1920, 1080, 1.0)],
        )
        with patch("smartflow.main.capture_active_monitor", side_effect=_fake_capture):
            w_sq.run()
            w_hl.run()
        self.assertEqual(captured_calls, [(1024, 72), (1280, 80)])

    def test_hotkey_cancels_pending_echo_cooldown_before_follow_up_starts(self) -> None:
        app = SmartFlowApp.__new__(SmartFlowApp)
        app._is_shutting_down = False
        app._last_toggle_monotonic = 0.0
        app._in_follow_up = False
        app._follow_up_started_mic = False
        app._pending_follow_up_token = 4
        app._speak_lock = threading.Lock()
        app._speak_seq = 4
        app._follow_up_cooldown_timer = MagicMock()
        app._follow_up_cooldown_timer.isActive.return_value = True
        app._follow_up_timer = MagicMock()
        app._model_load_error = None
        app._model_ready = threading.Event()
        app._model_ready.set()
        app.tts = SimpleNamespace(is_speaking=False)
        app.audio_engine = MagicMock()
        app.audio_engine.is_listening = False
        app.audio_engine.active_device = "cuda"
        app._play_chime = MagicMock()
        app.listening_state_changed = MagicMock()

        SmartFlowApp.toggle_listening(app)
        app._follow_up_cooldown_timer.stop.assert_called_once()
        app.audio_engine.set_muted.assert_called_once_with(False)
        self.assertEqual(app._pending_follow_up_token, 0)
        self.assertEqual(app._speak_seq, 5)
        app.audio_engine.start_listening.assert_called_once()

    def test_dictation_buffer_paragraph_polish_and_hwnd_guard(self) -> None:
        import time as _time

        clip = ["keep-clipboard"]
        sent_keys: list[list[str]] = []
        pasted: list[str] = []
        sleeps: list[float] = []
        fake_clip = SimpleNamespace(
            paste=lambda: clip[0],
            copy=lambda val: clip.__setitem__(0, val),
        )

        app = SmartFlowApp.__new__(SmartFlowApp)
        app.llm_client = MagicMock()
        app.llm_client.polish_text.return_value = "First sentence. Second sentence. Third sentence."
        app.command_router = SimpleNamespace(_key_sender=lambda keys: sent_keys.append(list(keys)))
        app.typer = SimpleNamespace(
            type_text=lambda txt: (pasted.append(txt), True)[1],
            save_clipboard=lambda: (True, clip[0]),
            restore_clipboard=lambda has, prev: clip.__setitem__(0, prev) if has and prev is not None else None,
        )
        app._play_chime = MagicMock()
        app.subtitle_ready = MagicMock()
        app.assistant_state_changed = MagicMock()
        app._emit_activity = MagicMock()
        app._dictation_buffer = []
        app._dictation_paste_count = 0
        app.last_dictation_text = ""
        app._last_dictated_text = ""
        app.last_dictation_hwnd = 0
        app.last_dictation_time = 0.0

        # Record 3 dictations in HWND 9001
        now = _time.monotonic()
        SmartFlowApp._record_dictation_entry(app, "um first sentence", 9001, now=now)
        SmartFlowApp._record_dictation_entry(app, "uh second sentence", 9001, now=now + 1.0)
        SmartFlowApp._record_dictation_entry(app, "like third sentence", 9001, now=now + 2.0)
        self.assertEqual(len(app._dictation_buffer), 3)
        self.assertEqual(app.paste_count, 3)

        # Polish paragraph: 1 Gemini call, 3x Ctrl+Z with 45ms gaps, 1 paste, buffer collapsed to 1 entry
        with (
            patch("smartflow.main.pyperclip", fake_clip),
            patch("smartflow.main._get_foreground_hwnd", return_value=9001),
            patch("smartflow.main.time.sleep", side_effect=sleeps.append),
        ):
            res = SmartFlowApp._run_polish_text_flow(
                app,
                window_title="Notes",
                process_name="notepad.exe",
                raw_transcript="polish the paragraph",
            )
        self.assertEqual(res, "polish")
        app.llm_client.polish_text.assert_called_once_with(
            "um first sentence uh second sentence like third sentence",
            active_window_title="Notes",
            active_process_name="notepad.exe",
        )
        self.assertEqual(sent_keys, [["ctrl", "c"], ["ctrl", "z"], ["ctrl", "z"], ["ctrl", "z"]])
        self.assertEqual(sleeps, [0.08, 0.045, 0.045, 0.045])
        self.assertEqual(pasted, ["First sentence. Second sentence. Third sentence."])
        self.assertEqual(len(app._dictation_buffer), 1)
        self.assertEqual(app.paste_count, 1)
        self.assertEqual(clip[0], "keep-clipboard")

        # Window switch during undo loop aborts before pasting and leaves clipboard intact
        sent_keys.clear()
        pasted.clear()
        SmartFlowApp._record_dictation_entry(app, "another sentence", 9001, now=_time.monotonic())
        self.assertEqual(app.paste_count, 2)
        hwnd_seq = iter([9001, 9001, 7777])  # initial -> post_llm -> mid-undo changed!
        with (
            patch("smartflow.main.pyperclip", fake_clip),
            patch("smartflow.main._get_foreground_hwnd", side_effect=lambda: next(hwnd_seq, 7777)),
            patch("smartflow.main.time.sleep"),
        ):
            SmartFlowApp._run_polish_text_flow(app, raw_transcript="polish all")
        self.assertEqual(sent_keys, [["ctrl", "c"], ["ctrl", "z"]])
        self.assertEqual(pasted, [])
        self.assertEqual(clip[0], "keep-clipboard")

        # Switching HWND or exceeding 120s idle resets buffer
        SmartFlowApp._record_dictation_entry(app, "new window text", 4444, now=_time.monotonic())
        self.assertEqual(len(app._dictation_buffer), 1)
        self.assertEqual(app.paste_count, 1)
        self.assertEqual(
            SmartFlowApp._prune_dictation_buffer(app, 4444, now=_time.monotonic() + 125.0),
            [],
        )
        self.assertEqual(app.paste_count, 0)

    def test_debug_export_redacts_secrets_and_gui_search_activity(self) -> None:
        from smartflow.commands import build_commands_debug_export
        from smartflow.config import CommandsConfig

        secret_key = "AQ.Ab8RN6SECRET_TEST_KEY_9876543210"
        fake_oauth_access = "ya29.a0AfH6SMC_SECRET_ACCESS_TOKEN_XYZ"
        fake_refresh = "1//0gFAKE_REFRESH_TOKEN_ABC"
        fake_client_secret = "GOCSPX-FAKE_CLIENT_SECRET_123"

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "smartflow.log"
            lines = [f"2026-12-20 15:00:{i:02d} [INFO] line-{i}" for i in range(100)]
            lines[-2] = f"2026-12-20 15:01:38 [INFO] auth access_token={fake_oauth_access} refresh_token={fake_refresh}"
            lines[-1] = f"2026-12-20 15:01:39 [INFO] key={secret_key} client_secret={fake_client_secret}"
            log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            cfg = AppConfig(
                gemini_api_key=secret_key,
                commands=CommandsConfig(custom_aliases={"open dash": "https://example.com/dash"}),
            )
            export_text = build_commands_debug_export(
                config=cfg,
                custom_aliases=cfg.commands.custom_aliases,
                log_path=log_file,
                max_log_lines=80,
            )

        # Must contain rules, aliases, model config, and last 80 log lines (line-99 yes, line-0 no)
        self.assertIn("Built-in Zero-Token Keyword-Pair Rules", export_text)
        self.assertIn('"open dash": "https://example.com/dash"', export_text)
        self.assertIn('"dictation": "gemini-3.5-flash-lite"', export_text)
        self.assertIn('"vision": "gemini-3.8-flash"', export_text)
        self.assertIn("line-20", export_text)
        self.assertNotIn("line-0\n", export_text)
        # Must completely redact every secret
        self.assertNotIn(secret_key, export_text)
        self.assertNotIn(fake_oauth_access, export_text)
        self.assertNotIn(fake_refresh, export_text)
        self.assertNotIn(fake_client_secret, export_text)
        self.assertIn("[REDACTED]", export_text)

        # Verify GUI Commands search filters both built-in commands and custom aliases,
        # and Activity tab wraps multi-sentence answers cleanly with copy support.
        _get_or_create_qapp()
        win = SmartFlowWindow(
            config=AppConfig(
                gemini_api_key=secret_key,
                commands=CommandsConfig(
                    custom_aliases={
                        "open dash": "https://example.com/dash",
                        "open music": "spotify:",
                    }
                ),
            )
        )
        try:
            self.assertTrue(hasattr(win, "_export_debug_btn"))
            win._command_search.setText("dash")
            alias_labels = []
            for i in range(win._aliases_list_layout.count()):
                w = win._aliases_list_layout.itemAt(i).widget()
                if w is not None:
                    alias_labels.extend(
                        lbl.text() for lbl in w.findChildren(type(win._toast_label))
                        if lbl.objectName() == ""
                    )
            self.assertTrue(any("open dash" in t for t in alias_labels))
            self.assertFalse(any("open music" in t for t in alias_labels))

            long_answer = (
                "First sentence explaining the screen clearly. "
                "Second sentence verifying the claim using search grounding. "
                "Third sentence giving helpful context for the user. "
                "Fourth sentence wrapping up nicely with full plain-text clarity."
            ) * 2
            win.append_activity(
                {
                    "timestamp": "15:25:00",
                    "intent": "screen_question",
                    "window_title": "Browser",
                    "raw_transcript": "What is this?",
                    "output": long_answer,
                }
            )
            self.assertIn(long_answer, win._activity_feed.toPlainText())
            exported = win.build_debug_export(log_path=Path(tmpdir) / "missing.log")
            self.assertNotIn(secret_key, exported)
        finally:
            win.force_close()


class TestConsolidatedUpgradeSuite(unittest.TestCase):
    """Tests covering Phases 1-5: contextual search, launcher, power features, OAuth fix, and hybrid models."""

    def _make_dummy_app(self, with_llm: bool = False) -> Any:
        import threading

        sent_keys: list[list[str]] = []
        app = SimpleNamespace(
            _sent_keys=sent_keys,
            _dictation_buffer=[],
            _dictation_paste_count=0,
            _last_dictated_text="",
            last_dictation_text="",
            last_dictation_hwnd=0,
            last_dictation_time=0.0,
            _highlight_in_progress=threading.Lock(),
            llm_client=MagicMock() if with_llm else None,
            typer=None,
            command_router=SimpleNamespace(_key_sender=sent_keys.append),
            subtitle_ready=MagicMock(),
            error_occurred=MagicMock(),
            _emit_activity=MagicMock(),
            _play_chime=MagicMock(),
            _speak_reply=MagicMock(),
        )
        return app

    def test_phase1_active_youtube_tab_and_cross_app_search(self) -> None:
        from smartflow.commands import classify_fast_visual_intent
        sent_keys: list[list[str]] = []
        opened_urls: list[str] = []
        clip = ["prior"]

        def fake_get() -> str:
            return clip[0]

        def fake_set(val: str) -> None:
            clip[0] = val

        pasted: list[str] = []
        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=10, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=fake_get,
            clipboard_set=fake_set,
            paste_trigger=lambda: pasted.append(clip[0]),
        )
        router = CommandRouter(
            key_sender=sent_keys.append,
            url_opener=opened_urls.append,
            sleep_fn=lambda _s: None,
        )

        # Active YouTube tab in Vivaldi navigates current tab (NO Ctrl+T, NO Google Search)
        with patch("smartflow.typer.time.sleep"):
            res = router.execute_actions(
                router.fast_route("search lo-fi jazz"),
                typer=typer,
                active_window_title="Home - YouTube - Vivaldi",
                active_process_name="vivaldi.exe",
            )
        self.assertTrue(res.matched)
        self.assertEqual(opened_urls, [])
        self.assertEqual(sent_keys, [["ctrl", "l"], ["enter"]])
        self.assertEqual(pasted, ["https://www.youtube.com/results?search_query=lo-fi+jazz"])
        self.assertEqual(clip[0], "prior")

        # Cross-app search works from anywhere
        self.assertEqual(
            router.fast_route("search github for fastapi"),
            [ActionStep("open_url", "https://github.com/search?q=fastapi")],
        )
        self.assertEqual(
            router.fast_route("search ambient on spotify"),
            [ActionStep("open_url", "https://open.spotify.com/search/ambient")],
        )
        self.assertEqual(
            router.fast_route("search transformers on scholar"),
            [ActionStep("open_url", "https://scholar.google.com/scholar?q=transformers")],
        )

        # Distinguish find on page vs explicit search google for
        self.assertEqual(
            router.fast_route("find on page pricing"),
            [ActionStep("find_on_page", "pricing")],
        )
        self.assertEqual(
            router.fast_route("search google for python 3.14"),
            [ActionStep("search_google", "python 3.14")],
        )

        # "find the button" stays highlight_screen, NOT search_web
        self.assertIsNone(router.fast_route("find the button"))
        self.assertEqual(classify_fast_visual_intent("find the button"), "highlight_screen")

    def test_phase1_desktop_app_search_hotkeys(self) -> None:
        cases = [
            ("explorer.exe", "Downloads", ["ctrl", "e"], True),
            ("Code.exe", "main.py - Visual Studio Code", ["ctrl", "shift", "f"], True),
            ("Spotify.exe", "Spotify Free", ["ctrl", "k"], False),
            ("Obsidian.exe", "Vault - Obsidian", ["ctrl", "shift", "f"], True),
            ("WhatsApp.exe", "WhatsApp", ["ctrl", "f"], False),
        ]
        for proc, title, expected_hotkey, expects_enter in cases:
            with self.subTest(proc=proc):
                sent_keys: list[list[str]] = []
                opened_urls: list[str] = []
                clip = ["orig"]
                pasted: list[str] = []
                typer = ClipboardTyper(
                    config=TyperConfig(paste_delay_ms=10, restore_delay_ms=0, append_trailing_space=False),
                    clipboard_get=lambda c=clip: c[0],
                    clipboard_set=lambda v, c=clip: c.__setitem__(0, v),
                    paste_trigger=lambda c=clip, p=pasted: p.append(c[0]),
                )
                router = CommandRouter(
                    key_sender=sent_keys.append,
                    url_opener=opened_urls.append,
                    sleep_fn=lambda _s: None,
                )
                with patch("smartflow.typer.time.sleep"):
                    res = router.execute_actions(
                        [ActionStep("search_web", "my query")],
                        typer=typer,
                        active_window_title=title,
                        active_process_name=proc,
                    )
                self.assertTrue(res.matched)
                self.assertEqual(opened_urls, [])
                expected_keys = [expected_hotkey, ["enter"]] if expects_enter else [expected_hotkey]
                self.assertEqual(sent_keys, expected_keys)
                self.assertEqual(pasted, ["my query"])
                self.assertEqual(clip[0], "orig")

    def test_phase2_fuzzy_launcher_window_switcher_sites_and_yt_controls(self) -> None:
        from smartflow.commands import find_matching_window

        with tempfile.TemporaryDirectory() as tmpdir:
            menu_dir = Path(tmpdir) / "Programs"
            menu_dir.mkdir(parents=True)
            obs_lnk = menu_dir / "Obsidian.lnk"
            obs_lnk.write_bytes(b"fake")
            idx = StartMenuAppIndex(search_dirs=(menu_dir,))
            # Fuzzy typo match
            self.assertEqual(idx.lookup("obsidin"), obs_lnk)
            self.assertEqual(idx.count, 1)

        # Window matching
        fake_windows = [
            (101, "Spotify.exe", "Spotify Premium"),
            (202, "chrome.exe", "GitHub - Google Chrome"),
            (303, "SmileyFoxAssistant.exe", "Smiley Fox Assistant"),
        ]
        self.assertEqual(find_matching_window("spotify", fake_windows), fake_windows[0])
        self.assertEqual(find_matching_window("github", fake_windows), fake_windows[1])

        # Single-instance app focuses existing window first instead of spawning duplicate
        focused_calls: list[str] = []
        launched: list[str] = []
        sent_keys: list[list[str]] = []
        router = CommandRouter(
            key_sender=sent_keys.append,
            app_launcher=launched.append,
            window_focuser=lambda target: (focused_calls.append(target) or True, "Spotify Premium"),
        )
        res = router.open_app("spotify")
        self.assertTrue(res.matched)
        self.assertEqual(res.command_name, "focus_window")
        self.assertEqual(focused_calls, ["spotify"])
        self.assertEqual(launched, [])

        # Zero-token website opener & spoken domains
        self.assertEqual(router.fast_route("open github"), [ActionStep("open_url", "https://github.com")])
        self.assertEqual(router.fast_route("go to reddit"), [ActionStep("open_url", "https://www.reddit.com")])
        self.assertEqual(router.fast_route("go to example.io"), [ActionStep("open_url", "https://example.io")])
        self.assertEqual(router.fast_route("go to example dot com"), [ActionStep("open_url", "https://example.com")])
        self.assertEqual(router.fast_route("switch to discord"), [ActionStep("focus_window", "discord")])

        # YouTube controls only active when YouTube tab is focused
        self.assertEqual(
            router.fast_route(
                "pause video",
                active_window_title="Music - YouTube - Vivaldi",
                active_process_name="vivaldi.exe",
            ),
            [ActionStep("yt_toggle_play")],
        )
        self.assertIsNone(
            router.fast_route(
                "pause video",
                active_window_title="Inbox - Gmail - Vivaldi",
                active_process_name="vivaldi.exe",
            )
        )
        res_yt_blocked = router.execute_actions(
            [ActionStep("yt_toggle_play")],
            active_window_title="Inbox - Gmail - Vivaldi",
            active_process_name="vivaldi.exe",
        )
        self.assertFalse(res_yt_blocked.matched)
        res_yt_ok = router.execute_actions(
            [ActionStep("yt_toggle_play")],
            active_window_title="Lo-fi - YouTube - Vivaldi",
            active_process_name="vivaldi.exe",
        )
        self.assertTrue(res_yt_ok.matched)
        self.assertEqual(sent_keys, [["k"]])

    def test_phase3_compound_chaining_scratch_math_files_aliases_and_screen_copy(self) -> None:
        from smartflow.commands import classify_fast_visual_intent
        from smartflow.llm_client import strip_code_fences_for_clipboard
        from smartflow.utilities import append_markdown_note, try_evaluate_local_query
        import time

        launched: list[str] = []
        sent_keys: list[list[str]] = []
        locked: list[bool] = []
        router = CommandRouter(
            key_sender=sent_keys.append,
            app_launcher=launched.append,
            screen_locker=lambda: (locked.append(True) or True),
            custom_aliases={"work mode": "https://github.com, code"},
        )

        # Compound chaining at zero tokens
        self.assertEqual(
            router.fast_route("open youtube and search ambient"),
            [ActionStep("open_url", "https://www.youtube.com/results?search_query=ambient")],
        )
        self.assertEqual(
            router.fast_route("open word and blank document"),
            [ActionStep("open_app", "word"), ActionStep("new_blank_document")],
        )
        self.assertEqual(
            router.fast_route("open chrome and go to github"),
            [ActionStep("open_app", "chrome"), ActionStep("open_url", "https://github.com")],
        )
        # Ordinary multi-clause sentence stays None (routes to dictation)
        self.assertIsNone(router.fast_route("I went to the store and bought some milk"))

        # Multi-target comma-separated custom alias
        self.assertEqual(
            router.fast_route("work mode"),
            [ActionStep("open_url", "https://github.com"), ActionStep("open_app", "code")],
        )

        # Lock screen
        res_lock = router.execute_actions(router.fast_route("lock screen"))
        self.assertTrue(res_lock.matched)
        self.assertEqual(locked, [True])

        # Local math, units & timezone
        self.assertEqual(try_evaluate_local_query("what is 20 percent of 150"), ("math", "30"))
        self.assertEqual(try_evaluate_local_query("what is 12 * 8"), ("math", "96"))
        unit_res = try_evaluate_local_query("100 km to miles")
        self.assertIsNotNone(unit_res)
        self.assertEqual(unit_res[0], "unit")
        self.assertIn("62.14", unit_res[1])
        tz_res = try_evaluate_local_query(
            "what time is it in Tokyo",
            now_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(tz_res, ("timezone", "It is 9:00 PM in Tokyo."))

        # Scratch that pops _dictation_buffer and sends Ctrl+Z
        dummy_app = self._make_dummy_app(with_llm=False)
        dummy_app._dictation_buffer = [
            {"text": "first sentence", "hwnd": 777, "timestamp": time.monotonic()},
            {"text": "second sentence", "hwnd": 777, "timestamp": time.monotonic()},
        ]
        dummy_app._dictation_paste_count = 2
        with patch("smartflow.main._get_foreground_hwnd", return_value=777):
            route = SmartFlowApp._run_scratch_that_flow(dummy_app, window_title="Word", raw_transcript="scratch that")
        self.assertEqual(route, "scratch_that")
        self.assertEqual(len(dummy_app._dictation_buffer), 1)
        self.assertEqual(dummy_app._dictation_buffer[0]["text"], "first sentence")
        self.assertEqual(dummy_app._sent_keys, [["ctrl", "z"]])

        # open_latest_file & notes.md with window title
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            dl = home / "Downloads"
            dl.mkdir()
            old_pdf = dl / "old.pdf"
            new_pdf = dl / "new.pdf"
            old_pdf.write_bytes(b"1")
            new_pdf.write_bytes(b"2")
            os.utime(old_pdf, (1000, 1000))
            os.utime(new_pdf, (3000, 3000))
            r_files = CommandRouter(app_launcher=launched.append, home_dir=home)
            launched.clear()
            res_pdf = r_files.open_latest_file("pdf")
            self.assertTrue(res_pdf.matched)
            self.assertEqual(launched, [str(new_pdf)])

            note_path = append_markdown_note("copied snippet", app_dir=home, window_title="VS Code")
            content = note_path.read_text(encoding="utf-8")
            self.assertIn("(VS Code) copied snippet", content)

        # screen_copy fence stripping + verified clipboard write + TTS confirmation
        self.assertEqual(
            strip_code_fences_for_clipboard("```python\nprint('hi')\n```"),
            "print('hi')",
        )
        self.assertEqual(classify_fast_visual_intent("copy that code"), "screen_copy")
        clip_store = [""]
        spoken_msgs: list[str] = []
        sc_app = self._make_dummy_app(with_llm=True)
        sc_app.llm_client.extract_screen_text.return_value = "```python\nx = 1\n```"
        sc_app.typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=10, restore_delay_ms=0, append_trailing_space=False),
            clipboard_get=lambda: clip_store[0],
            clipboard_set=lambda v: clip_store.__setitem__(0, v),
            paste_trigger=lambda: None,
        )
        sc_app._speak_reply = lambda text, **_kw: spoken_msgs.append(text)
        with patch("smartflow.main.capture_active_monitor", return_value=(b"\xff\xd8jpg", {"left": 0, "top": 0, "width": 100, "height": 100})):
            extracted, is_err = SmartFlowApp._run_screen_copy_for_utterance(sc_app, "copy that code")
        self.assertFalse(is_err)
        self.assertEqual(extracted, "x = 1")
        self.assertEqual(clip_store[0], "x = 1")
        self.assertEqual(spoken_msgs, ["Copied to clipboard."])

    def test_phase4_oauth_timeout_reset_and_word_clipboard_guard(self) -> None:
        from smartflow.google_workspace import GoogleWorkspaceClient, OAUTH_TIMEOUT_SECONDS
        import threading
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            app_dir = Path(tmpdir)
            (app_dir / "credentials.json").write_text('{"installed":{}}', encoding="utf-8")
            gw = GoogleWorkspaceClient(app_dir=app_dir)
            captured_kwargs: dict[str, Any] = {}

            fake_flow = MagicMock()

            def _timeout_server(**kwargs: Any) -> Any:
                captured_kwargs.update(kwargs)
                raise TimeoutError("timed out")

            fake_flow.run_local_server.side_effect = _timeout_server
            with (
                patch("smartflow.google_workspace._GOOGLE_LIBS_AVAILABLE", True),
                patch("smartflow.google_workspace.InstalledAppFlow") as mock_flow_cls,
            ):
                mock_flow_cls.from_client_secrets_file.return_value = fake_flow
                ok, msg = gw.connect(interactive=True)
            self.assertFalse(ok)
            self.assertEqual(captured_kwargs.get("timeout_seconds"), OAUTH_TIMEOUT_SECONDS)
            self.assertTrue(captured_kwargs.get("open_browser"))
            self.assertIn("timed out", msg.lower())

        # OAuth thread finally resets UI status even on unexpected exception
        statuses: list[tuple[bool, str]] = []
        app = SimpleNamespace(
            _is_shutting_down=False,
            _google_connect_lock=threading.Lock(),
            _google_connect_seq=0,
            google_workspace=MagicMock(),
            google_status_updated=MagicMock(),
            _emit_activity=MagicMock(),
            subtitle_ready=MagicMock(),
        )
        app.google_status_updated.emit.side_effect = lambda ok, m: statuses.append((ok, m))
        app.google_workspace.connect.side_effect = RuntimeError("socket reset")
        SmartFlowApp.connect_google_account(app)
        deadline = time.monotonic() + 2.0
        while len(statuses) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(statuses[0], (False, "Connecting to Google..."))
        self.assertFalse(statuses[-1][0])
        self.assertIn("socket reset", statuses[-1][1])

        # Word (WINWORD.EXE) waits >=300ms before restoring clipboard and verifies write
        sleeps: list[float] = []
        clip_box = ["orig"]
        pasted: list[str] = []
        typer = ClipboardTyper(
            config=TyperConfig(paste_delay_ms=35, restore_delay_ms=50, append_trailing_space=False),
            clipboard_get=lambda: clip_box[0],
            clipboard_set=lambda v: clip_box.__setitem__(0, v),
            paste_trigger=lambda: pasted.append(clip_box[0]),
        )
        with (
            patch("smartflow.typer._get_foreground_process_name", return_value="winword.exe"),
            patch("smartflow.typer.time.sleep", side_effect=lambda s: sleeps.append(s)),
        ):
            ok = typer.type_text("Hello Word")
        self.assertTrue(ok)
        self.assertEqual(pasted, ["Hello Word"])
        self.assertEqual(clip_box[0], "orig")
        self.assertTrue(any(s >= 0.30 for s in sleeps))

    def test_phase5_hybrid_model_tiers_fallback_and_structured_context(self) -> None:
        cfg = ModelsConfig()
        client = GeminiClient(api_key="test-key", models=cfg, genai_client=MagicMock())
        self.assertEqual(client.resolve_model("router"), "gemini-3.5-flash-lite")
        self.assertEqual(client.resolve_model("general_question"), "gemini-4-hydrogen")
        self.assertEqual(client.resolve_model("screen_question"), "gemini-4-hydrogen")
        self.assertEqual(client.resolve_model("screen_copy"), "gemini-4-hydrogen")

        cfg.intelligence_mode = "fast"
        self.assertEqual(client.resolve_model("general_question"), "gemini-3.5-flash-lite")
        cfg.intelligence_mode = "max"
        self.assertEqual(client.resolve_model("router"), "gemini-4-hydrogen")

        # Automatic 404 fallback to gemini-3.8-flash
        cfg.intelligence_mode = "balanced"
        mock_genai = MagicMock()
        mock_genai.interactions.create.side_effect = [
            RuntimeError("404 NOT_FOUND: model gemini-4-hydrogen unavailable"),
            SimpleNamespace(output_text="Fallback answer."),
        ]
        fb_client = GeminiClient(api_key="test-key", models=cfg, genai_client=mock_genai)
        ans = fb_client.answer_general_question("Who invented Python?", use_search_grounding=False)
        self.assertEqual(ans, "Fallback answer.")
        self.assertEqual(mock_genai.interactions.create.call_args_list[0].kwargs["model"], "gemini-4-hydrogen")
        self.assertEqual(mock_genai.interactions.create.call_args_list[1].kwargs["model"], "gemini-3.8-flash")

        # Structured active context injected into Tier 1 router prompt
        ctx_genai = MagicMock()
        ctx_genai.interactions.create.return_value = SimpleNamespace(
            output_text='{"intent":"dictation","text":"Hello","actions":[],"clipboard_instruction":null}'
        )
        ctx_client = GeminiClient(api_key="test-key", models=cfg, genai_client=ctx_genai)
        ctx_client.route_utterance(
            "hello",
            active_window_title="Lo-fi - YouTube - Vivaldi",
            active_process_name="vivaldi.exe",
            recent_turns="User: hi",
        )
        sent_prompt = ctx_genai.interactions.create.call_args.kwargs["input"]
        self.assertIn("Active context:", sent_prompt)
        self.assertIn('"active_site": "youtube"', sent_prompt)
        self.assertIn('"process_name": "vivaldi.exe"', sent_prompt)


if __name__ == "__main__":
    unittest.main()
