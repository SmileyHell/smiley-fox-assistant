"""Local Piper neural text-to-speech playback for Smiley Fox Assistant."""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import re
import threading
from typing import Any, Callable

from smartflow.config import TTSConfig
from smartflow.paths import get_app_dir, get_resource_path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_WRITE_SLICE_SECONDS = 0.05
_SYNTH_QUEUE_MAXSIZE = 4
_END_OF_SPEECH = None
_SENTENCE_BOUNDARY_RE = re.compile(r'(?<=[.!?])(?:["\'\u201d\u2019\)\]]*)\s+')
_ABBREVIATION_END_RE = re.compile(
    r"(?:^|\s)(?:dr|mr|mrs|ms|prof|sr|jr|st|vs|etc|e\.g|i\.e|u\.s|u\.k|a\.m|p\.m|[a-z])\.$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split text into ordered speakable sentences without breaking abbreviations or decimals."""
    if not text or not text.strip():
        return []
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        parts = _SENTENCE_BOUNDARY_RE.split(line)
        buffer = ""
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                continue
            if buffer:
                if _ABBREVIATION_END_RE.search(buffer):
                    buffer = f"{buffer} {cleaned}"
                    continue
                sentences.append(buffer)
                buffer = cleaned
            else:
                buffer = cleaned
        if buffer:
            sentences.append(buffer)
    return sentences


def _import_piper_voice() -> Any:
    """Import PiperVoice, preferring the non-deprecated piper_tts package."""
    try:
        from piper_tts.voice import PiperVoice

        return PiperVoice
    except ImportError:
        from piper.voice import PiperVoice  # type: ignore[no-redef]

        return PiperVoice


def _import_synthesis_config() -> Any:
    """Import SynthesisConfig, preferring the non-deprecated piper_tts package."""
    try:
        from piper_tts.config import SynthesisConfig

        return SynthesisConfig
    except ImportError:
        from piper.config import SynthesisConfig  # type: ignore[no-redef]

        return SynthesisConfig


def _import_download_voice() -> Callable[..., Any]:
    """Import download_voice helper from piper_tts."""
    try:
        from piper_tts.download_voices import download_voice

        return download_voice
    except ImportError:
        from piper.download_voices import download_voice  # type: ignore[no-redef]

        return download_voice


def _resolve_sounddevice() -> Any:
    if sd is not None:
        return sd
    import sounddevice as imported_sd

    return imported_sd


def _resolve_numpy() -> Any:
    if np is not None:
        return np
    import numpy as imported_np

    return imported_np


def _invoke_callback(callback: Callable[[], None] | None, name: str) -> None:
    if callback is None:
        return
    try:
        callback()
    except Exception:
        logger.exception("PiperTTS %s callback failed", name)


def _invoke_audio_chunk(
    callback: Callable[[float], None] | None, rms: float
) -> None:
    if callback is None:
        return
    try:
        callback(float(rms))
    except Exception:
        logger.debug("PiperTTS on_audio_chunk callback failed", exc_info=True)


class PiperTTS:
    """Thread-safe local Piper TTS engine with interruptible streaming playback."""

    def __init__(
        self,
        config: TTSConfig | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.config = config if config is not None else TTSConfig()
        self._base_dir: Path | None = Path(base_dir) if base_dir is not None else None

        self._load_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._voice: Any = None
        self._generation = 0
        self._is_speaking = False
        self._cancel_event: threading.Event | None = None
        self._active_stream: Any = None
        self._active_thread: threading.Thread | None = None
        self._active_synth_thread: threading.Thread | None = None
        self._active_on_audio_chunk: Callable[[float], None] | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the Piper ONNX voice model is loaded in memory."""
        return self._voice is not None

    @property
    def is_speaking(self) -> bool:
        """Return True while audio synthesis or playback is active."""
        with self._state_lock:
            return self._is_speaking

    def _resolve_models_dir(self) -> Path:
        models_dir = Path(self.config.models_dir)
        if models_dir.is_absolute():
            return models_dir
        if self._base_dir is not None:
            base_candidate = self._base_dir / models_dir
            if base_candidate.is_dir():
                return base_candidate
        resource_dir = get_resource_path(models_dir)
        if resource_dir.is_dir():
            return resource_dir
        if self._base_dir is not None:
            return self._base_dir / models_dir
        return get_app_dir() / models_dir

    def _ensure_voice_files(self, models_dir: Path) -> tuple[Path, Path]:
        model_name = self.config.model_name
        onnx_path = models_dir / f"{model_name}.onnx"
        config_path = models_dir / f"{model_name}.onnx.json"

        if not (onnx_path.is_file() and config_path.is_file()):
            models_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading Piper voice %s into %s", model_name, models_dir)
            download_voice = _import_download_voice()
            download_voice(model_name, models_dir)

        return onnx_path, config_path

    def load_model(self) -> None:
        """Load the configured Piper voice model, downloading it if missing."""
        with self._load_lock:
            models_dir = self._resolve_models_dir()
            onnx_path, config_path = self._ensure_voice_files(models_dir)
            piper_voice_cls = _import_piper_voice()
            voice = piper_voice_cls.load(onnx_path, config_path=config_path)
            self._voice = voice
            logger.info("Piper TTS model loaded: %s", onnx_path)

    def _close_stream_safely(self, stream: Any, *, abort: bool = True) -> None:
        if stream is None:
            return
        try:
            if abort:
                stream.abort()
            else:
                stream.stop()
        except Exception:
            logger.debug("Error stopping Piper OutputStream", exc_info=True)
        try:
            stream.close()
        except Exception:
            logger.debug("Error closing Piper OutputStream", exc_info=True)

    def _put_queue_cancellable(
        self,
        chunk_queue: queue.Queue[Any],
        item: Any,
        cancel_event: threading.Event,
    ) -> bool:
        while not cancel_event.is_set():
            try:
                chunk_queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _playback_worker(
        self,
        generation: int,
        text: str,
        voice: Any,
        cancel_event: threading.Event,
        on_start: Callable[[], None] | None,
        on_audio_start: Callable[[], None] | None,
        on_finish: Callable[[], None] | None,
        on_audio_chunk: Callable[[float], None] | None = None,
    ) -> None:
        stream: Any = None
        synth_thread: threading.Thread | None = None
        audio_started = False
        try:
            if cancel_event.is_set():
                return

            _invoke_callback(on_start, "on_start")
            if cancel_event.is_set():
                return

            syn_config_cls = _import_synthesis_config()
            syn_config = syn_config_cls(length_scale=float(self.config.length_scale))
            sounddevice_mod = _resolve_sounddevice()
            numpy_mod = _resolve_numpy()

            sentences = split_sentences(text) or [text]
            chunk_queue: queue.Queue[Any] = queue.Queue(maxsize=_SYNTH_QUEUE_MAXSIZE)

            def _synth_producer() -> None:
                try:
                    for sentence in sentences:
                        if cancel_event.is_set():
                            break
                        for audio_chunk in voice.synthesize(sentence, syn_config=syn_config):
                            if cancel_event.is_set():
                                break
                            chunk_sr = int(getattr(audio_chunk, "sample_rate", 22050))
                            chunk_ch = max(1, int(getattr(audio_chunk, "sample_channels", 1)))
                            samples = numpy_mod.asarray(
                                audio_chunk.audio_float_array, dtype=numpy_mod.float32
                            )
                            if samples.size == 0:
                                continue
                            if not self._put_queue_cancellable(
                                chunk_queue, (chunk_sr, chunk_ch, samples), cancel_event
                            ):
                                break
                except Exception:
                    if not cancel_event.is_set():
                        logger.exception("Piper TTS synthesis producer failed")
                finally:
                    while True:
                        try:
                            chunk_queue.put_nowait(_END_OF_SPEECH)
                            break
                        except queue.Full:
                            if cancel_event.is_set():
                                try:
                                    chunk_queue.get_nowait()
                                except queue.Empty:
                                    break
                            else:
                                try:
                                    chunk_queue.put(_END_OF_SPEECH, timeout=0.05)
                                    break
                                except queue.Full:
                                    continue

            synth_thread = threading.Thread(
                target=_synth_producer,
                name="SmileyFoxPiperSynth",
                daemon=True,
            )
            with self._state_lock:
                if generation != self._generation or cancel_event.is_set():
                    return
                self._active_synth_thread = synth_thread
            synth_thread.start()

            sample_rate: int | None = None
            channels = 1

            while not cancel_event.is_set():
                try:
                    item = chunk_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is _END_OF_SPEECH:
                    break

                chunk_sr, chunk_ch, samples = item
                if stream is not None and (sample_rate != chunk_sr or channels != chunk_ch):
                    self._close_stream_safely(stream, abort=False)
                    with self._state_lock:
                        if generation == self._generation:
                            self._active_stream = None
                    stream = None

                if stream is None:
                    sample_rate = chunk_sr
                    channels = chunk_ch
                    new_stream = sounddevice_mod.OutputStream(
                        samplerate=sample_rate,
                        channels=channels,
                        dtype="float32",
                    )
                    new_stream.start()
                    with self._state_lock:
                        if generation != self._generation or cancel_event.is_set():
                            self._close_stream_safely(new_stream, abort=True)
                            break
                        self._active_stream = new_stream
                    stream = new_stream
                    if not audio_started:
                        audio_started = True
                        _invoke_callback(on_audio_start, "on_audio_start")

                if samples.ndim == 1:
                    frame_data = samples.reshape(-1, channels)
                else:
                    frame_data = samples

                slice_frames = max(1, int((sample_rate or chunk_sr) * _WRITE_SLICE_SECONDS))
                for start_idx in range(0, len(frame_data), slice_frames):
                    if cancel_event.is_set():
                        break
                    block = frame_data[start_idx : start_idx + slice_frames]
                    try:
                        stream.write(block)
                    except Exception:
                        if cancel_event.is_set():
                            break
                        raise
                    if on_audio_chunk is not None:
                        rms = (
                            float(numpy_mod.sqrt(numpy_mod.mean(numpy_mod.square(block))))
                            if block.size > 0
                            else 0.0
                        )
                        _invoke_audio_chunk(on_audio_chunk, rms)
        except Exception:
            if not cancel_event.is_set():
                logger.exception("Piper TTS playback failed")
        finally:
            if synth_thread is not None and synth_thread is not threading.current_thread():
                synth_thread.join(timeout=0.5 if not cancel_event.is_set() else 0.05)
            self._close_stream_safely(stream, abort=cancel_event.is_set())
            is_current = False
            with self._state_lock:
                if generation == self._generation:
                    self._active_stream = None
                    self._cancel_event = None
                    self._active_thread = None
                    self._active_synth_thread = None
                    self._active_on_audio_chunk = None
                    self._is_speaking = False
                    is_current = True
            if is_current:
                _invoke_audio_chunk(on_audio_chunk, 0.0)
            _invoke_callback(on_finish, "on_finish")

    def speak(
        self,
        text: str,
        on_start: Callable[[], None] | None = None,
        on_finish: Callable[[], None] | None = None,
        on_audio_start: Callable[[], None] | None = None,
        on_audio_chunk: Callable[[float], None] | None = None,
    ) -> None:
        """Synthesize and stream text aloud on a background daemon thread."""
        cleaned = text.strip() if text else ""
        if not cleaned:
            return

        voice = self._voice
        if voice is None:
            logger.warning("Piper TTS model is not loaded; skipping speak()")
            _invoke_callback(on_finish, "on_finish")
            return

        self.stop()

        with self._state_lock:
            self._generation += 1
            generation = self._generation
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._active_on_audio_chunk = on_audio_chunk
            self._is_speaking = True
            worker = threading.Thread(
                target=self._playback_worker,
                args=(
                    generation,
                    cleaned,
                    voice,
                    cancel_event,
                    on_start,
                    on_audio_start,
                    on_finish,
                    on_audio_chunk,
                ),
                name="SmileyFoxPiperTTS",
                daemon=True,
            )
            self._active_thread = worker

        worker.start()

    def stop(self) -> None:
        """Cancel and abort any active TTS synthesis or playback immediately."""
        with self._state_lock:
            self._generation += 1
            cancel_event = self._cancel_event
            stream = self._active_stream
            worker = self._active_thread
            synth_thread = self._active_synth_thread
            on_audio_chunk = self._active_on_audio_chunk
            self._cancel_event = None
            self._active_stream = None
            self._active_thread = None
            self._active_synth_thread = None
            self._active_on_audio_chunk = None
            self._is_speaking = False

        if cancel_event is not None:
            cancel_event.set()
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                logger.debug("Error aborting active Piper OutputStream", exc_info=True)
        if synth_thread is not None and synth_thread is not threading.current_thread():
            synth_thread.join(timeout=0.05)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=0.05)
        if stream is not None and (worker is None or not worker.is_alive()):
            try:
                stream.close()
            except Exception:
                logger.debug("Error closing active Piper OutputStream", exc_info=True)
        _invoke_audio_chunk(on_audio_chunk, 0.0)

    def shutdown(self) -> None:
        """Stop any active playback and release TTS resources."""
        self.stop()
