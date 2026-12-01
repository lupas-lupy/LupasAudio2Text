"""Audio/video decoding and WAV/MP3 encoding using PyAV and SciPy."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import av
import numpy as np
from scipy.io import wavfile


@dataclass
class AudioTrackInfo:
    audio_index: int
    stream_index: int
    language: str
    title: str
    codec: str
    channels: int
    sample_rate: int

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".m4a",
    ".flac",
    ".opus",
    ".aac",
    ".wma",
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
}


def list_audio_tracks(path: str | Path) -> list[AudioTrackInfo]:
    """Return metadata for all audio streams in an audio or video file."""
    src = Path(path)
    tracks: list[AudioTrackInfo] = []
    with av.open(str(src)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        for audio_idx, stream in enumerate(audio_streams):
            meta = stream.metadata or {}
            lang = str(meta.get("language") or meta.get("LANGUAGE") or "").strip()
            title = str(
                meta.get("title")
                or meta.get("TITLE")
                or meta.get("handler_name")
                or ""
            ).strip()
            codec = str(getattr(stream.codec_context, "name", "") or "")
            channels = int(getattr(stream.codec_context, "channels", 0) or 0)
            sample_rate = int(getattr(stream.codec_context, "sample_rate", 0) or 0)
            tracks.append(
                AudioTrackInfo(
                    audio_index=audio_idx,
                    stream_index=int(stream.index),
                    language=lang,
                    title=title,
                    codec=codec,
                    channels=channels,
                    sample_rate=sample_rate,
                )
            )
    return tracks


def load_audio(
    path: str | Path,
    target_sr: int = 16000,
    mono: bool = True,
    audio_stream_index: int = 0,
) -> np.ndarray:
    """Decode any audio/video file to a float32 NumPy array in [-1.0, 1.0].

    Returns shape (num_samples,) when mono=True, or (2, num_samples) when mono=False.
    """
    path = Path(path)
    layout = "mono" if mono else "stereo"
    resampler = av.AudioResampler(format="flt", layout=layout, rate=target_sr)

    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {path.name}")
        if audio_stream_index < 0 or audio_stream_index >= len(audio_streams):
            raise ValueError(
                f"Audio track index {audio_stream_index} out of range (found {len(audio_streams)} tracks)"
            )
        stream = audio_streams[audio_stream_index]

        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                continue
            for frame in frames:
                resampled_frames = resampler.resample(frame)
                for rf in resampled_frames:
                    arr = rf.to_ndarray()
                    # av AudioFrame.to_ndarray() for packed 'flt' has shape (1, samples * channels)
                    # or (channels, samples) depending on planar vs packed.
                    if mono:
                        chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
                    else:
                        if arr.ndim == 2 and arr.shape[0] == 1:
                            # Packed stereo: [L0, R0, L1, R1, ...]
                            flat = arr.reshape(-1)
                            stereo = np.vstack([flat[0::2], flat[1::2]]).astype(np.float32, copy=False)
                            chunks.append(stereo)
                        elif arr.ndim == 2 and arr.shape[0] >= 2:
                            chunks.append(arr[:2].astype(np.float32, copy=False))
                        else:
                            flat = arr.reshape(-1).astype(np.float32, copy=False)
                            chunks.append(np.vstack([flat, flat]))

        # Flush resampler
        try:
            for rf in resampler.resample(None):
                arr = rf.to_ndarray()
                if mono:
                    chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
                else:
                    if arr.ndim == 2 and arr.shape[0] == 1:
                        flat = arr.reshape(-1)
                        chunks.append(np.vstack([flat[0::2], flat[1::2]]).astype(np.float32, copy=False))
                    elif arr.ndim == 2 and arr.shape[0] >= 2:
                        chunks.append(arr[:2].astype(np.float32, copy=False))
        except av.error.FFmpegError:
            pass

    if not chunks:
        return np.zeros((0,), dtype=np.float32) if mono else np.zeros((2, 0), dtype=np.float32)

    if mono:
        return np.concatenate(chunks, axis=0)
    return np.concatenate(chunks, axis=1)


def save_wav(path: str | Path, audio_np: np.ndarray, sr: int = 16000) -> Path:
    """Save float32 audio (shape (N,) or (2, N) or (N, 2)) to 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > 2:
        arr = arr.T  # Convert (channels, samples) -> (samples, channels)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), sr, pcm16)
    return out_path


def save_mp3(path: str | Path, audio_np: np.ndarray, sr: int = 44100) -> Path:
    """Save float32 audio to MP3 via PyAV (falls back to WAV if MP3 encoder unavailable)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.ndim == 1:
        layout = "mono"
        channels = 1
        arr_2d = arr.reshape(1, -1)
    else:
        if arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        layout = "stereo"
        channels = 2
        arr_2d = arr[:2]

    arr_2d = np.clip(arr_2d, -1.0, 1.0)

    try:
        with av.open(str(out_path), mode="w") as container:
            stream = container.add_stream("libmp3lame", rate=sr, layout=layout)
            stream.bit_rate = 192000
            frame_size = 1152
            total = arr_2d.shape[1]
            for start in range(0, total, frame_size):
                chunk = arr_2d[:, start : start + frame_size]
                frame = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(chunk, dtype=np.float32),
                    format="fltp",
                    layout=layout,
                )
                frame.sample_rate = sr
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
        return out_path
    except Exception:
        wav_fallback = out_path.with_suffix(".wav")
        return save_wav(wav_fallback, audio_np, sr=sr)


def ensure_playable_wav(
    path: str | Path, temp_dir: Path, audio_stream_index: int = 0
) -> Path:
    """Return a path playable by Qt QMediaPlayer (extracting selected track or converting when needed)."""
    src = Path(path)
    if audio_stream_index == 0 and src.suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".mp4"}:
        return src

    digest = hashlib.md5(
        f"{src.resolve()}_{src.stat().st_mtime_ns}_{audio_stream_index}".encode("utf-8")
    ).hexdigest()[:12]
    out_wav = temp_dir / f"preview_{digest}.wav"
    if not out_wav.exists():
        audio = load_audio(src, target_sr=44100, mono=False, audio_stream_index=audio_stream_index)
        save_wav(out_wav, audio, sr=44100)
    return out_wav
