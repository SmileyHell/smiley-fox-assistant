"""Diagnostic script to inspect sounddevice microphones and test 5s audio capture."""

from __future__ import annotations

import sys

import numpy as np
import sounddevice as sd


def _resolve_default_input_index() -> int | None:
    try:
        default_pair = sd.default.device
        if default_pair is not None:
            idx = int(default_pair[0])
            if idx >= 0:
                return idx
    except Exception:
        pass
    try:
        info = sd.query_devices(kind="input")
        if isinstance(info, dict) and "index" in info:
            return int(info["index"])
    except Exception:
        pass
    return None


def main() -> int:
    default_input_idx = _resolve_default_input_index()
    print(f"sounddevice default.device: {sd.default.device}")

    try:
        default_input_info = sd.query_devices(kind="input")
        print(f"sounddevice default input device: {default_input_info}")
    except Exception as exc:
        print(f"sounddevice default input device: ERROR ({exc})")

    print("\nAvailable sounddevice input devices:")
    devices = sd.query_devices()
    input_count = 0
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        input_count += 1
        marker = " [DEFAULT]" if idx == default_input_idx else ""
        print(
            f"  [{idx}] {dev.get('name')} | channels={max_in} | "
            f"default_sr={dev.get('default_samplerate')}{marker}"
        )

    if input_count == 0 or default_input_idx is None:
        print("\nVERDICT: ERROR - No usable input microphone device found.")
        return 1

    sample_rate = 16000
    duration_s = 5
    print(f"\nRecording {duration_s}s from default input device (index={default_input_idx}) at {sample_rate} Hz...")
    try:
        recording = sd.rec(
            int(duration_s * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=default_input_idx,
        )
        sd.wait()
    except Exception as exc:
        fallback_sr = int(sd.query_devices(default_input_idx, kind="input").get("default_samplerate", 44100))
        print(f"16000 Hz failed ({exc}); retrying at device default_sr={fallback_sr} Hz...")
        sample_rate = fallback_sr
        recording = sd.rec(
            int(duration_s * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=default_input_idx,
        )
        sd.wait()

    mono = np.asarray(recording, dtype=np.float32).reshape(-1)
    overall_rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
    overall_peak = float(np.max(np.abs(mono))) if len(mono) else 0.0

    for sec in range(duration_s):
        start = sec * sample_rate
        end = min(len(mono), (sec + 1) * sample_rate)
        seg = mono[start:end]
        if len(seg) == 0:
            rms, peak = 0.0, 0.0
        else:
            rms = float(np.sqrt(np.mean(np.square(seg))))
            peak = float(np.max(np.abs(seg)))
        print(f"  Second {sec + 1}/{duration_s}: rms={rms:.6f} peak={peak:.6f}")

    print(f"\nOverall: rms={overall_rms:.6f} peak={overall_peak:.6f}")
    if overall_peak < 1e-6:
        print("VERDICT: DEAD/MUTED - Zero audio signal detected (mic muted, disabled, or wrong device).")
    elif overall_peak < 0.01:
        print("VERDICT: LOW GAIN / SILENT - Very weak signal (peak < 0.01). Speak closer or raise mic gain.")
    else:
        print("VERDICT: OK - Active microphone signal detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
