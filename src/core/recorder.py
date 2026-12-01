"""Microphone device enumeration and live audio recording with pause & phrase chunking."""

from __future__ import annotations

import math
import threading
from typing import Callable

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample 1D float32 audio from orig_sr to 16000 Hz."""
    if audio.size == 0 or orig_sr == TARGET_SAMPLE_RATE or orig_sr <= 0:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(TARGET_SAMPLE_RATE, int(orig_sr))
    up = TARGET_SAMPLE_RATE // g
    down = int(orig_sr) // g
    return resample_poly(audio, up, down).astype(np.float32, copy=False)


def list_input_devices() -> list[tuple[int, str]]:
    """Return a deduplicated list of (device_index, display_name) for system input devices."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    # Prefer WASAPI on Windows, then DirectSound, then MME to avoid duplicate listings
    preferred_order = ["Windows WASAPI", "Windows DirectSound", "MME"]
    selected_api_idx: int | None = None
    for pref in preferred_order:
        for idx, api in enumerate(hostapis):
            if api.get("name") == pref:
                has_in = any(
                    d.get("hostapi") == idx and d.get("max_input_channels", 0) > 0
                    for d in devices
                )
                if has_in:
                    selected_api_idx = idx
                    break
        if selected_api_idx is not None:
            break

    result: list[tuple[int, str]] = []
    seen_names: set[str] = set()
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) <= 0:
            continue
        if selected_api_idx is not None and dev.get("hostapi") != selected_api_idx:
            continue
        name = str(dev.get("name", f"Device {idx}")).strip()
        if name in seen_names:
            continue
        seen_names.add(name)
        result.append((idx, name))

    return result


class AudioRecorder:
    """Records microphone audio at native sample rate, resampled to 16kHz mono float32."""

    def __init__(
        self,
        level_callback: Callable[[float], None] | None = None,
        phrase_callback: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.level_callback = level_callback
        self.phrase_callback = phrase_callback

        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._all_frames: list[np.ndarray] = []
        self._phrase_frames: list[np.ndarray] = []
        self._is_recording = False
        self._is_paused = False
        self._speech_active = False
        self._silence_samples = 0
        self._phrase_samples = 0
        self._capture_sr = TARGET_SAMPLE_RATE

        # Phrase detection parameters (updated dynamically to match _capture_sr)
        self._rms_threshold = 0.015
        self._silence_trigger_samples = int(1.2 * TARGET_SAMPLE_RATE)
        self._max_phrase_samples = int(12.0 * TARGET_SAMPLE_RATE)

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._is_recording or self._is_paused:
            if self.level_callback:
                self.level_callback(0.0)
            return

        if indata.ndim == 2 and indata.shape[1] > 1:
            mono = indata.mean(axis=1).astype(np.float32, copy=True)
        else:
            mono = indata[:, 0].astype(np.float32, copy=True)

        rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
        if self.level_callback:
            self.level_callback(min(1.0, rms * 8.0))

        chunk_to_emit: np.ndarray | None = None
        with self._lock:
            self._all_frames.append(mono)

            if self.phrase_callback is not None:
                if rms >= self._rms_threshold:
                    self._speech_active = True
                    self._silence_samples = 0
                elif self._speech_active:
                    self._silence_samples += mono.size

                if self._speech_active:
                    self._phrase_frames.append(mono)
                    self._phrase_samples += mono.size

                    if (
                        self._silence_samples >= self._silence_trigger_samples
                        or self._phrase_samples >= self._max_phrase_samples
                    ):
                        chunk_to_emit = np.concatenate(self._phrase_frames, axis=0)
                        self._phrase_frames.clear()
                        self._phrase_samples = 0
                        self._silence_samples = 0
                        self._speech_active = False

        if chunk_to_emit is not None and self.phrase_callback is not None:
            self.phrase_callback(resample_to_16k(chunk_to_emit, self._capture_sr))

    def start(self, device_index: int | None = None) -> None:
        self.stop()
        with self._lock:
            self._all_frames.clear()
            self._phrase_frames.clear()
            self._speech_active = False
            self._silence_samples = 0
            self._phrase_samples = 0

        info = sd.query_devices(device_index, kind="input")
        default_sr = int(round(float(info.get("default_samplerate", 48000) or 48000)))
        max_ch = max(1, int(info.get("max_input_channels", 1) or 1))

        candidates: list[tuple[int, int]] = []
        for pair in (
            (default_sr, 1),
            (default_sr, min(2, max_ch)),
            (48000, 1),
            (44100, 1),
            (16000, 1),
        ):
            if pair[0] > 0 and pair[1] <= max_ch and pair not in candidates:
                candidates.append(pair)

        last_err: Exception | None = None
        stream: sd.InputStream | None = None
        chosen_sr = default_sr

        self._is_paused = False
        self._is_recording = True

        for sr, ch in candidates:
            try:
                self._capture_sr = sr
                self._silence_trigger_samples = int(1.2 * sr)
                self._max_phrase_samples = int(12.0 * sr)
                stream = sd.InputStream(
                    device=device_index,
                    samplerate=sr,
                    channels=ch,
                    dtype="float32",
                    blocksize=max(256, int(sr * 0.064)),
                    callback=self._audio_callback,
                )
                stream.start()
                chosen_sr = sr
                break
            except Exception as exc:
                last_err = exc
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                    stream = None

        if stream is None:
            self._is_recording = False
            raise last_err or RuntimeError("Could not open audio InputStream")

        self._capture_sr = chosen_sr
        self._stream = stream

    def pause(self) -> None:
        self._is_paused = True

    def resume(self) -> None:
        self._is_paused = False

    def stop(self) -> np.ndarray:
        self._is_recording = False
        self._is_paused = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self.level_callback:
            self.level_callback(0.0)

        with self._lock:
            if not self._all_frames:
                return np.zeros((0,), dtype=np.float32)
            audio = np.concatenate(self._all_frames, axis=0)
            self._all_frames.clear()
            self._phrase_frames.clear()
            return resample_to_16k(audio, self._capture_sr)
