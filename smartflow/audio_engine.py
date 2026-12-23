"""Continuous and on-demand local speech capture and Faster-Whisper transcription for Smiley Fox Assistant."""

from __future__ import annotations

from collections import deque
import logging
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]

try:
    import ctranslate2
except ImportError:
    ctranslate2 = None  # type: ignore[assignment]

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from smartflow.config import AudioConfig, WhisperConfig

logger = logging.getLogger(__name__)

_LOW_PEAK_THRESHOLD = 0.01
_IDLE_RMS_LOG_INTERVAL_S = 5.0
_CHIME_DURATION_S = 0.060
_CHIME_AMPLITUDE = 0.12
_VALID_CHIMES = frozenset({"listen_on", "listen_off", "command"})
_DLL_DIR_HANDLES: list[Any] = []

HALLUCINATION_EXACT_PHRASES: frozenset[str] = frozenset(
    {
        "thank you",
        "thanks for watching",
        "thank you for watching",
        "you",
        "bye",
        "bye bye",
    }
)
HALLUCINATION_PREFIXES: tuple[str, ...] = (
    "subtitles by",
    "captioned by",
    "transcribed by",
)


def should_skip_utterance_audio(
    utterance: Any,
    sample_rate: int,
    energy_threshold: float,
    min_duration_s: float = 0.35,
) -> tuple[bool, str]:
    """Return (True, reason) if an utterance buffer should skip Whisper locally."""
    if utterance is None or len(utterance) == 0:
        return True, "empty_audio"
    sr = max(1, int(sample_rate))
    duration_s = len(utterance) / float(sr)
    if duration_s < float(min_duration_s):
        return True, "too_short"
    rms, _peak = _chunk_metrics(utterance)
    if rms < float(energy_threshold):
        return True, "below_energy_threshold"
    return False, ""


def is_hallucination_or_empty_transcript(text: str) -> tuple[bool, str]:
    """Return (True, reason) if a Whisper transcript is empty, punctuation-only, or a known hallucination."""
    stripped = text.strip() if text else ""
    if not stripped:
        return True, "empty"
    normalized = re.sub(r"[^\w\s]|_", "", stripped.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return True, "punctuation_only"
    if normalized in HALLUCINATION_EXACT_PHRASES or any(
        normalized.startswith(prefix) for prefix in HALLUCINATION_PREFIXES
    ):
        return True, "hallucination"
    return False, ""


def _register_nvidia_dll_directories() -> None:
    """Register bundled nvidia/*/bin DLL directories on Windows for CUDA Whisper."""
    if sys.platform != "win32":
        return
    try:
        import site

        site_dirs = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
        venv_site = Path(sys.prefix) / "Lib" / "site-packages"
        if str(venv_site) not in site_dirs:
            site_dirs.append(str(venv_site))
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass and str(meipass) not in site_dirs:
                site_dirs.insert(0, str(meipass))
            exe_dir = str(Path(sys.executable).resolve().parent)
            if exe_dir not in site_dirs:
                site_dirs.append(exe_dir)

        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        path_lower = {entry.lower() for entry in path_entries if entry}
        added: list[str] = []

        for site_dir in site_dirs:
            nvidia_root = Path(site_dir) / "nvidia"
            if not nvidia_root.is_dir():
                continue
            for bin_dir in sorted(nvidia_root.glob("*/bin")):
                if not bin_dir.is_dir():
                    continue
                bin_str = str(bin_dir)
                if hasattr(os, "add_dll_directory"):
                    try:
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(bin_str))
                    except OSError:
                        logger.debug("add_dll_directory failed for %s", bin_str, exc_info=True)
                if bin_str.lower() not in path_lower:
                    added.append(bin_str)
                    path_lower.add(bin_str.lower())

        if added:
            os.environ["PATH"] = os.pathsep.join([*added, *path_entries])
            logger.info("Registered NVIDIA CUDA DLL directories: %s", added)
    except Exception:
        logger.debug("Failed to register NVIDIA CUDA DLL directories", exc_info=True)


def _build_chime_wave(kind: str, sample_rate: int, numpy_mod: Any) -> Any | None:
    """Synthesize a short subtle chime waveform for the given cue kind."""
    sr = max(8000, int(sample_rate))
    n_samples = max(1, int(round(sr * _CHIME_DURATION_S)))
    t = numpy_mod.arange(n_samples, dtype=numpy_mod.float32) / float(sr)
    hann = numpy_mod.hanning(n_samples).astype(numpy_mod.float32)

    if kind == "listen_on":
        freqs = numpy_mod.linspace(520.0, 780.0, n_samples, dtype=numpy_mod.float32)
        phase = (2.0 * numpy_mod.pi * numpy_mod.cumsum(freqs) / float(sr)).astype(
            numpy_mod.float32
        )
        wave = numpy_mod.sin(phase) * hann * _CHIME_AMPLITUDE
    elif kind == "listen_off":
        freqs = numpy_mod.linspace(780.0, 480.0, n_samples, dtype=numpy_mod.float32)
        phase = (2.0 * numpy_mod.pi * numpy_mod.cumsum(freqs) / float(sr)).astype(
            numpy_mod.float32
        )
        wave = numpy_mod.sin(phase) * hann * _CHIME_AMPLITUDE
    elif kind == "command":
        decay = numpy_mod.exp(-t * 45.0).astype(numpy_mod.float32)
        fade_len = max(1, int(round(sr * 0.003)))
        fade_in = numpy_mod.linspace(0.0, 1.0, fade_len, dtype=numpy_mod.float32)
        env = decay.copy()
        env[:fade_len] *= fade_in
        env[-fade_len:] *= fade_in[::-1]
        wave = numpy_mod.sin(2.0 * numpy_mod.pi * 920.0 * t) * env * _CHIME_AMPLITUDE
    else:
        return None

    return numpy_mod.asarray(wave, dtype=numpy_mod.float32)


def play_chime(kind: str, sample_rate: int = 16000) -> None:
    """Play a subtle non-blocking feedback chime ('listen_on', 'listen_off', 'command')."""
    if kind not in _VALID_CHIMES:
        logger.debug("Ignoring unknown chime kind: %r", kind)
        return

    def _run() -> None:
        try:
            sounddevice_mod = _resolve_sounddevice()
            numpy_mod = _resolve_numpy()
            wave = _build_chime_wave(kind, sample_rate, numpy_mod)
            if wave is None:
                return
            sounddevice_mod.play(wave, samplerate=max(8000, int(sample_rate)), blocking=True)
        except Exception as exc:
            logger.debug("Chime playback failed for %r: %s", kind, exc)

    threading.Thread(
        target=_run,
        name=f"SmileyFoxChime-{kind}",
        daemon=True,
    ).start()


def _resolve_whisper_model_cls() -> Any:
    if WhisperModel is not None:
        return WhisperModel
    try:
        from faster_whisper import WhisperModel as imported_cls

        return imported_cls
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required to load the speech model"
        ) from exc


def _resolve_ctranslate2() -> Any:
    if ctranslate2 is not None:
        return ctranslate2
    try:
        import ctranslate2 as imported_ct2

        return imported_ct2
    except ImportError:
        return None


def _resolve_sounddevice() -> Any:
    if sd is not None:
        return sd
    try:
        import sounddevice as imported_sd

        return imported_sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for microphone capture"
        ) from exc


def _resolve_numpy() -> Any:
    if np is not None:
        return np
    try:
        import numpy as imported_np

        return imported_np
    except ImportError as exc:
        raise RuntimeError("numpy is required for audio processing") from exc


def _chunk_metrics(chunk: Any) -> tuple[float, float]:
    """Return (rms, peak) amplitude for a 1D audio buffer."""
    numpy_mod = _resolve_numpy()
    if len(chunk) == 0:
        return 0.0, 0.0
    rms = float(numpy_mod.sqrt(numpy_mod.mean(numpy_mod.square(chunk))))
    peak = float(numpy_mod.max(numpy_mod.abs(chunk)))
    return rms, peak


def _chunk_rms(chunk: Any) -> float:
    rms, _peak = _chunk_metrics(chunk)
    return rms


def _to_mono_float32(indata: Any) -> Any:
    numpy_mod = _resolve_numpy()
    arr = numpy_mod.asarray(indata, dtype=numpy_mod.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    return arr.reshape(-1).copy()


class _UtteranceSegmenter:
    """Energy-threshold utterance segmenter with pre-roll and silence hang-over."""

    def __init__(self, audio_config: AudioConfig) -> None:
        self._block_duration_ms = float(audio_config.block_duration_ms)
        block_s = max(0.001, audio_config.block_duration_ms / 1000.0)
        self._threshold = float(audio_config.energy_threshold)
        self._pre_roll_blocks = max(0, int(round(audio_config.pre_roll_s / block_s)))
        self._silence_blocks_needed = max(
            1, int(round(audio_config.silence_duration_s / block_s))
        )
        self._min_speech_blocks = max(
            1, math.ceil(audio_config.min_speech_duration_s / block_s - 1e-9)
        )
        self._max_utterance_blocks = max(
            1, int(round(audio_config.max_utterance_duration_s / block_s))
        )
        self._pre_roll: deque[Any] = deque(maxlen=self._pre_roll_blocks)
        self._in_speech = False
        self._frames: list[Any] = []
        self._speech_blocks = 0
        self._silent_blocks = 0
        self._last_vad_wait_ms: float = 0.0

    @property
    def in_speech(self) -> bool:
        """Return whether the segmenter is currently inside an active utterance."""
        return self._in_speech

    @property
    def last_vad_wait_ms(self) -> float:
        """Return silence tail wait duration (ms) of the last flushed utterance."""
        return self._last_vad_wait_ms

    def set_threshold(self, threshold: float) -> None:
        """Update the RMS energy threshold used to detect speech blocks."""
        self._threshold = max(0.0, float(threshold))

    def reset(self) -> None:
        """Discard any buffered audio and return to idle state."""
        self._pre_roll.clear()
        self._in_speech = False
        self._frames.clear()
        self._speech_blocks = 0
        self._silent_blocks = 0

    def feed(self, chunk: Any) -> Any | None:
        """Process one audio block and return a completed utterance array when ready."""
        energy = _chunk_rms(chunk)
        is_speech = energy >= self._threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._frames = [*self._pre_roll, chunk]
                self._pre_roll.clear()
                self._speech_blocks = 1
                self._silent_blocks = 0
            else:
                self._pre_roll.append(chunk)
            return None

        self._frames.append(chunk)
        if is_speech:
            self._speech_blocks += 1
            self._silent_blocks = 0
        else:
            self._silent_blocks += 1

        if (
            self._silent_blocks >= self._silence_blocks_needed
            or len(self._frames) >= self._max_utterance_blocks
        ):
            return self.flush()

        return None

    def flush(self) -> Any | None:
        """Finalize and return the buffered utterance if it meets minimum duration."""
        frames = list(self._frames)
        speech_blocks = self._speech_blocks
        vad_wait_ms = self._silent_blocks * self._block_duration_ms
        self.reset()
        if not frames or speech_blocks < self._min_speech_blocks:
            return None
        self._last_vad_wait_ms = vad_wait_ms
        numpy_mod = _resolve_numpy()
        return numpy_mod.concatenate(frames)


class AudioEngine:
    """Manages Faster-Whisper model loading, microphone streaming, and transcription."""

    def __init__(
        self,
        whisper_config: WhisperConfig,
        audio_config: AudioConfig,
        on_transcript: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_level: Callable[[float, float], None] | None = None,
        on_filtered: Callable[[str], None] | None = None,
    ) -> None:
        self.whisper_config = whisper_config
        self.audio_config = audio_config
        self._on_transcript = on_transcript
        self._on_status = on_status
        self._on_error = on_error
        self._on_level = on_level
        self._on_filtered = on_filtered

        self._model: Any = None
        self._active_device = "cpu"
        self._listening = False
        self._muted = False
        self._muted_during_idle_window = False

        self._state_lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._capture_op_lock = threading.Lock()
        self._mute_lock = threading.Lock()
        self._segmenter_lock = threading.Lock()
        self._perf_lock = threading.Lock()
        self._filter_lock = threading.Lock()
        self._filtered_count = 0
        self._last_perf: dict[str, float] = {"vad_wait_ms": 0.0, "whisper_ms": 0.0}

        self._stream: Any = None
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[Any] = queue.Queue()
        self._capture_queue: queue.Queue[Any] | None = None
        self._worker_thread: threading.Thread | None = None
        self._segmenter = _UtteranceSegmenter(audio_config)

    @property
    def is_listening(self) -> bool:
        """Return whether continuous microphone listening is currently active."""
        return self._listening

    @property
    def is_muted(self) -> bool:
        """Return whether microphone frame ingestion is currently muted."""
        with self._mute_lock:
            return self._muted

    @property
    def filtered_count(self) -> int:
        """Return total utterances or transcripts skipped by local pre-filters."""
        with self._filter_lock:
            return self._filtered_count

    def _record_filtered(self, reason: str) -> None:
        with self._filter_lock:
            self._filtered_count += 1
        if self._on_filtered is not None:
            try:
                self._on_filtered(reason)
            except Exception:
                logger.debug("on_filtered callback failed", exc_info=True)

    def set_muted(self, muted: bool) -> None:
        """Mute or unmute microphone frame ingestion, resetting partial speech and draining stale frames."""
        muted_flag = bool(muted)
        with self._mute_lock:
            self._muted = muted_flag
            if muted_flag:
                self._muted_during_idle_window = True
        if muted_flag:
            with self._segmenter_lock:
                self._segmenter.reset()
            self._emit_level(0.0, 0.0)
            logger.debug("AudioEngine muted; segmenter reset")
        else:
            drained = 0
            while True:
                try:
                    item = self._audio_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._audio_queue.put_nowait(None)
                    break
                drained += 1
            with self._segmenter_lock:
                self._segmenter.reset()
            logger.debug("AudioEngine unmuted (drained=%d stale chunks)", drained)

    def set_energy_threshold(self, threshold: float) -> None:
        """Live-update the RMS energy threshold for utterance segmentation."""
        clamped = max(0.0005, float(threshold))
        self.audio_config.energy_threshold = clamped
        with self._segmenter_lock:
            self._segmenter.set_threshold(clamped)
        logger.debug("AudioEngine energy_threshold updated to %.5f", clamped)

    def get_last_perf(self) -> dict[str, float]:
        """Return the latest utterance timing metrics ('vad_wait_ms', 'whisper_ms')."""
        with self._perf_lock:
            return dict(self._last_perf)

    def _emit_level(self, rms: float, peak: float) -> None:
        if self._on_level is not None:
            try:
                self._on_level(float(rms), float(peak))
            except Exception:
                logger.debug("on_level callback failed", exc_info=True)

    def play_chime(self, kind: str) -> None:
        """Play a subtle non-blocking feedback chime using the configured sample rate."""
        play_chime(kind, sample_rate=self.audio_config.sample_rate)

    @property
    def active_device(self) -> str:
        """Return the compute device currently used by the Whisper model."""
        return self._active_device

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            try:
                self._on_status(message)
            except Exception:
                logger.exception("on_status callback failed")

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                logger.exception("on_error callback failed")

    def load_model(self) -> None:
        """Load the Faster-Whisper model, preferring CUDA int8 with CPU fallback."""
        with self._model_lock:
            _register_nvidia_dll_directories()
            model_cls = _resolve_whisper_model_cls()
            ct2 = _resolve_ctranslate2()
            requested_device = (self.whisper_config.device or "auto").lower()

            if requested_device in ("auto", "cuda"):
                cuda_count = 0
                if ct2 is not None:
                    try:
                        cuda_count = int(ct2.get_cuda_device_count())
                    except Exception:
                        logger.warning("Failed to query CUDA device count", exc_info=True)
                        cuda_count = 0

                if cuda_count > 0:
                    try:
                        self._model = model_cls(
                            self.whisper_config.model_size,
                            device="cuda",
                            compute_type=self.whisper_config.compute_type,
                        )
                        self._active_device = "cuda"
                        logger.info(
                            "Loaded Whisper model=%s on cuda (compute_type=%s)",
                            self.whisper_config.model_size,
                            self.whisper_config.compute_type,
                        )
                        self._emit_status(
                            f"Whisper loaded on cuda ({self.whisper_config.compute_type})"
                        )
                        return
                    except Exception as exc:
                        logger.warning(
                            "CUDA Whisper initialization failed (%s); falling back to CPU",
                            exc,
                            exc_info=True,
                        )
                elif requested_device == "cuda":
                    logger.warning(
                        "CUDA requested but no CUDA device detected; falling back to CPU"
                    )

            self._model = model_cls(
                self.whisper_config.model_size,
                device="cpu",
                compute_type=self.whisper_config.cpu_compute_type,
            )
            self._active_device = "cpu"
            logger.info(
                "Loaded Whisper model=%s on cpu (compute_type=%s)",
                self.whisper_config.model_size,
                self.whisper_config.cpu_compute_type,
            )
            self._emit_status(
                f"Whisper loaded on cpu ({self.whisper_config.cpu_compute_type})"
            )

    def _run_transcribe(self, audio_float32: Any, vad_filter: bool) -> str:
        if self._model is None:
            self.load_model()

        if audio_float32 is None or len(audio_float32) == 0:
            logger.info("Whisper transcribe skipped: empty audio buffer")
            return ""

        audio_input = audio_float32
        if np is not None:
            audio_input = np.asarray(audio_float32, dtype=np.float32).reshape(-1)

        segments, _info = self._model.transcribe(
            audio_input,
            language=self.whisper_config.language,
            beam_size=self.whisper_config.beam_size,
            condition_on_previous_text=bool(
                getattr(self.whisper_config, "condition_on_previous_text", False)
            ),
            vad_filter=vad_filter,
            vad_parameters={
                "min_silence_duration_ms": self.whisper_config.vad_min_silence_ms
            },
        )
        parts = [getattr(segment, "text", "").strip() for segment in segments]
        text = " ".join(part for part in parts if part).strip()
        if text:
            logger.info(
                "Whisper raw transcript (chars=%d, vad_filter=%s): %r",
                len(text),
                vad_filter,
                text,
            )
        else:
            logger.info(
                "Whisper raw transcript empty (samples=%d, vad_filter=%s)",
                len(audio_input),
                vad_filter,
            )
        return text

    def transcribe_audio(self, audio_float32: Any) -> str:
        """Transcribe a float32 mono audio buffer using the configured Whisper model."""
        return self._run_transcribe(
            audio_float32, vad_filter=bool(self.whisper_config.vad_filter)
        )

    def _log_utterance_levels(self, utterance: Any, source: str) -> None:
        rms, peak = _chunk_metrics(utterance)
        sample_rate = max(1, int(self.audio_config.sample_rate))
        duration_s = len(utterance) / float(sample_rate)
        logger.info(
            "Utterance detected (%s): samples=%d duration_s=%.2f rms=%.5f peak=%.5f",
            source,
            len(utterance),
            duration_s,
            rms,
            peak,
        )
        if peak < _LOW_PEAK_THRESHOLD:
            logger.warning(
                "Low audio level detected (peak=%.5f < %.2f): mic muted/low gain or wrong device_index=%s",
                peak,
                _LOW_PEAK_THRESHOLD,
                self.audio_config.device_index,
            )

    def _log_input_device_selection(self, sounddevice_mod: Any) -> None:
        configured_idx = self.audio_config.device_index
        default_input_idx: Any = None
        default_info: dict[str, Any] | None = None
        selected_info: dict[str, Any] | None = None

        try:
            default_pair = getattr(getattr(sounddevice_mod, "default", None), "device", None)
            if default_pair is not None:
                default_input_idx = default_pair[0]
        except Exception:
            logger.debug("Unable to read sounddevice.default.device", exc_info=True)

        try:
            queried = sounddevice_mod.query_devices(kind="input")
            if isinstance(queried, dict):
                default_info = queried
        except Exception:
            logger.warning("Unable to query default sounddevice input", exc_info=True)

        if configured_idx is None:
            selected_info = default_info
        else:
            try:
                queried = sounddevice_mod.query_devices(configured_idx, kind="input")
                if isinstance(queried, dict):
                    selected_info = queried
            except Exception:
                logger.warning(
                    "Configured input device_index=%s is invalid or unavailable",
                    configured_idx,
                    exc_info=True,
                )

        default_desc = (
            f"index={default_info.get('index', default_input_idx)} name={default_info.get('name')!r}"
            if default_info
            else f"index={default_input_idx}"
        )
        if selected_info:
            logger.info(
                "Opening InputStream: selected_device=(index=%s, name=%r, channels=%s, default_sr=%s) "
                "default_input=(%s) configured_device_index=%s requested_sr=%s",
                selected_info.get("index", configured_idx),
                selected_info.get("name"),
                selected_info.get("max_input_channels"),
                selected_info.get("default_samplerate"),
                default_desc,
                configured_idx,
                self.audio_config.sample_rate,
            )
            if (selected_info.get("max_input_channels") or 0) <= 0:
                logger.warning(
                    "Selected input device %r reports 0 input channels; wrong device_index=%s?",
                    selected_info.get("name"),
                    configured_idx,
                )
        else:
            logger.warning(
                "Opening InputStream with unknown device details: configured_device_index=%s default_input=(%s)",
                configured_idx,
                default_desc,
            )

    def _audio_callback(
        self, indata: Any, frames: int, time_info: Any, status: Any
    ) -> None:
        self._last_callback_ts = time.monotonic()
        if status:
            logger.warning("InputStream status: %s", status)
        with self._mute_lock:
            if self._muted:
                return
        chunk = _to_mono_float32(indata)
        with self._capture_lock:
            capture_queue = self._capture_queue
        if capture_queue is not None:
            capture_queue.put_nowait(chunk)
        else:
            self._audio_queue.put_nowait(chunk)

    def _worker_loop(self) -> None:
        last_idle_log = time.monotonic()
        running_max_rms = 0.0
        running_max_peak = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            if (
                self._listening
                and getattr(self, "_last_callback_ts", 0.0) > 0.0
                and (now - self._last_callback_ts) > 2.0
            ):
                logger.warning(
                    "Audio callback silent for %.2fs while listening is ON; reopening InputStream",
                    now - self._last_callback_ts,
                )
                self._reopen_input_stream()
            if now - last_idle_log >= _IDLE_RMS_LOG_INTERVAL_S:
                with self._mute_lock:
                    currently_muted = self._muted
                    was_muted = currently_muted or self._muted_during_idle_window
                    self._muted_during_idle_window = currently_muted
                if not self._segmenter.in_speech and not was_muted:
                    logger.info(
                        "Audio idle monitor (last %.1fs): max_rms=%.5f max_peak=%.5f threshold=%.5f",
                        now - last_idle_log,
                        running_max_rms,
                        running_max_peak,
                        self.audio_config.energy_threshold,
                    )
                    if running_max_peak == 0.0:
                        logger.warning(
                            "Audio idle monitor saw zero signal (max_peak=0.0) over last %.1fs; "
                            "mic may be muted or wrong device_index=%s",
                            now - last_idle_log,
                            self.audio_config.device_index,
                        )
                running_max_rms = 0.0
                running_max_peak = 0.0
                last_idle_log = now

            try:
                chunk = self._audio_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if chunk is None:
                break

            try:
                if self.is_muted:
                    continue

                chunk_rms, chunk_peak = _chunk_metrics(chunk)
                self._emit_level(chunk_rms, chunk_peak)
                if chunk_rms > running_max_rms:
                    running_max_rms = chunk_rms
                if chunk_peak > running_max_peak:
                    running_max_peak = chunk_peak

                with self._segmenter_lock:
                    if self.is_muted:
                        continue
                    utterance = self._segmenter.feed(chunk)
                    vad_wait_ms = self._segmenter.last_vad_wait_ms if utterance is not None else 0.0
                if utterance is None:
                    continue
                min_duration_s = max(
                    0.35, float(getattr(self.audio_config, "min_speech_duration_s", 0.35))
                )
                skip_audio, skip_reason = should_skip_utterance_audio(
                    utterance,
                    self.audio_config.sample_rate,
                    self.audio_config.energy_threshold,
                    min_duration_s=min_duration_s,
                )
                if skip_audio:
                    self._record_filtered(skip_reason)
                    logger.info(
                        "Filtered utterance before Whisper (reason=%s, samples=%d)",
                        skip_reason,
                        len(utterance) if utterance is not None else 0,
                    )
                    continue
                self._log_utterance_levels(utterance, source="continuous")
                whisper_t0 = time.perf_counter()
                text = self.transcribe_audio(utterance)
                whisper_ms = (time.perf_counter() - whisper_t0) * 1000.0
                with self._perf_lock:
                    self._last_perf = {
                        "vad_wait_ms": float(vad_wait_ms),
                        "whisper_ms": float(whisper_ms),
                    }
                drop_text, drop_reason = is_hallucination_or_empty_transcript(text)
                if drop_text:
                    self._record_filtered(drop_reason)
                    logger.info(
                        "Filtered Whisper transcript locally (reason=%s, text=%r)",
                        drop_reason,
                        text,
                    )
                    continue
                if self._on_transcript is not None:
                    self._on_transcript(text)
            except Exception as exc:
                logger.exception("Audio transcription worker error")
                self._emit_error(str(exc))

    def _open_input_stream(self, callback: Callable[..., None]) -> Any:
        sounddevice_mod = _resolve_sounddevice()
        self._log_input_device_selection(sounddevice_mod)
        blocksize = max(
            1,
            int(self.audio_config.sample_rate * self.audio_config.block_duration_ms / 1000),
        )
        return sounddevice_mod.InputStream(
            samplerate=self.audio_config.sample_rate,
            channels=self.audio_config.channels,
            blocksize=blocksize,
            dtype="float32",
            device=self.audio_config.device_index,
            callback=callback,
        )

    def _reopen_input_stream(self) -> None:
        """Close and reopen the active InputStream if the audio callback stalled."""
        with self._state_lock:
            if not self._listening or self._stop_event.is_set():
                return
            old_stream = self._stream
            self._stream = None
            if old_stream is not None:
                try:
                    old_stream.stop()
                except Exception:
                    logger.debug("Error stopping stalled input stream", exc_info=True)
                try:
                    old_stream.close()
                except Exception:
                    logger.debug("Error closing stalled input stream", exc_info=True)
            try:
                new_stream = self._open_input_stream(self._audio_callback)
                self._stream = new_stream
                self._last_callback_ts = time.monotonic()
                new_stream.start()
                logger.info("Reopened InputStream after callback stall")
            except Exception as exc:
                self._last_callback_ts = time.monotonic()
                logger.exception("Failed to reopen InputStream after callback stall")
                self._emit_error(f"Failed to reopen microphone stream: {exc}")

    def start_listening(self) -> None:
        """Open continuous microphone capture and begin transcribing utterances."""
        with self._state_lock:
            if self._listening:
                logger.debug("start_listening called while already listening")
                return
            if self._model is None:
                self.load_model()

            self._stop_event.clear()
            self._audio_queue = queue.Queue()
            with self._segmenter_lock:
                self._segmenter.reset()

            worker = threading.Thread(
                target=self._worker_loop,
                name="SmileyFoxAudioWorker",
                daemon=True,
            )
            stream = None
            try:
                stream = self._open_input_stream(self._audio_callback)
                self._stream = stream
                self._worker_thread = worker
                self._listening = True
                self._last_callback_ts = time.monotonic()
                worker.start()
                stream.start()
                logger.info("Continuous microphone listening started")
                self._emit_status("Listening")
            except Exception as exc:
                self._listening = False
                self._stop_event.set()
                self._audio_queue.put_nowait(None)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        logger.debug("Error closing failed input stream", exc_info=True)
                self._stream = None
                self._worker_thread = None
                logger.exception("Failed to start microphone stream")
                self._emit_error(f"Failed to start microphone stream: {exc}")
                raise

    def stop_listening(self) -> None:
        """Stop continuous microphone capture and worker processing cleanly."""
        with self._state_lock:
            was_listening = self._listening
            self._listening = False
            self._stop_event.set()
            stream = self._stream
            self._stream = None
            worker = self._worker_thread
            self._worker_thread = None
            self._audio_queue.put_nowait(None)
            with self._segmenter_lock:
                self._segmenter.reset()

        if stream is not None:
            try:
                stream.stop()
            except Exception:
                logger.debug("Error stopping input stream", exc_info=True)
            try:
                stream.close()
            except Exception:
                logger.debug("Error closing input stream", exc_info=True)

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)

        if was_listening:
            self._emit_level(0.0, 0.0)
            logger.info("Continuous microphone listening stopped")
            self._emit_status("Idle")

    def _collect_utterance(
        self, chunk_queue: queue.Queue[Any], timeout_seconds: float
    ) -> Any | None:
        segmenter = _UtteranceSegmenter(self.audio_config)
        deadline = time.monotonic() + max(0.1, float(timeout_seconds))
        while time.monotonic() < deadline:
            remaining = max(0.01, min(0.1, deadline - time.monotonic()))
            try:
                chunk = chunk_queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if chunk is None:
                break
            utterance = segmenter.feed(chunk)
            if utterance is not None:
                return utterance
        return segmenter.flush()

    def capture_single_utterance(self, timeout_seconds: float = 8.0) -> str:
        """Capture one spoken utterance and transcribe it with VAD filtering enabled."""
        logger.info(
            "capture_single_utterance enter (timeout_seconds=%.1f, is_listening=%s)",
            timeout_seconds,
            self._listening,
        )
        try:
            if self._model is None:
                self.load_model()

            with self._capture_op_lock:
                cap_queue: queue.Queue[Any] = queue.Queue()
                if self._listening:
                    with self._capture_lock:
                        self._capture_queue = cap_queue
                    try:
                        with self._segmenter_lock:
                            self._segmenter.reset()
                        utterance = self._collect_utterance(cap_queue, timeout_seconds)
                    finally:
                        with self._capture_lock:
                            self._capture_queue = None
                        with self._segmenter_lock:
                            self._segmenter.reset()
                else:
                    def _temp_callback(
                        indata: Any, frames: int, time_info: Any, status: Any
                    ) -> None:
                        if status:
                            logger.warning("Temporary InputStream status: %s", status)
                        cap_queue.put_nowait(_to_mono_float32(indata))

                    stream = self._open_input_stream(_temp_callback)
                    try:
                        stream.start()
                        utterance = self._collect_utterance(cap_queue, timeout_seconds)
                    finally:
                        try:
                            stream.stop()
                        except Exception:
                            logger.debug("Error stopping temporary stream", exc_info=True)
                        try:
                            stream.close()
                        except Exception:
                            logger.debug("Error closing temporary stream", exc_info=True)

                if utterance is None or len(utterance) == 0:
                    logger.info("capture_single_utterance exit (no speech captured)")
                    return ""

                self._log_utterance_levels(utterance, source="single_utterance")
                transcript = self._run_transcribe(utterance, vad_filter=True)
                logger.info("capture_single_utterance exit (transcript=%r)", transcript)
                return transcript
        except Exception as exc:
            logger.exception("capture_single_utterance failed")
            self._emit_error(str(exc))
            raise

    def shutdown(self) -> None:
        """Stop active streams and release audio worker resources."""
        logger.info("AudioEngine shutdown requested")
        self.stop_listening()
