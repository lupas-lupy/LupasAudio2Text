"""ONNX-based vocal separation (MDX-Net / Kim_Vocal_2) using pure NumPy + SciPy + ONNX Runtime."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from scipy.signal import windows

from src.config import get_models_dir, get_temp_dir
from src.core.audio_io import load_audio, save_wav

TARGET_SR = 44100
N_FFT = 7680
HOP_LENGTH = 1024
DEFAULT_DIM_F = 3072
DEFAULT_DIM_T = 256
COMPENSATE = 1.035


class VocalSeparator:
    """Separates vocals from music using bundled Kim_Vocal_2.onnx."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or (get_models_dir() / "Kim_Vocal_2.onnx")
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "input"
        self._output_name: str = "output"
        self._dim_f: int = DEFAULT_DIM_F
        self._dim_t: int = DEFAULT_DIM_T
        self._window = windows.hann(N_FFT, sym=False).astype(np.float32)

    def ensure_loaded(self) -> ort.InferenceSession:
        if self._session is not None:
            return self._session
        if not self.model_path.exists():
            raise FileNotFoundError(f"Vocal separation model not found: {self.model_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        if len(inp.shape) == 4:
            if isinstance(inp.shape[2], int):
                self._dim_f = inp.shape[2]
            if isinstance(inp.shape[3], int):
                self._dim_t = inp.shape[3]
        return self._session

    def _stft_channel(self, x: np.ndarray) -> np.ndarray:
        """Compute centered STFT returning complex array of shape (n_fft//2 + 1, n_frames)."""
        pad = N_FFT // 2
        padded = np.pad(x, (pad, pad), mode="reflect")
        n_frames = 1 + (padded.shape[0] - N_FFT) // HOP_LENGTH
        # Strided view for fast framing
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, N_FFT),
            strides=(HOP_LENGTH * stride, stride),
        )
        windowed = frames * self._window[None, :]
        spec = np.fft.rfft(windowed, n=N_FFT, axis=1)  # (n_frames, n_fft//2 + 1)
        return spec.T.astype(np.complex64)

    def _istft_channel(self, spec: np.ndarray, target_len: int) -> np.ndarray:
        """Invert centered STFT of shape (n_fft//2 + 1, n_frames) to 1D float32 array."""
        n_frames = spec.shape[1]
        time_frames = np.fft.irfft(spec.T, n=N_FFT, axis=1).astype(np.float32)
        windowed = time_frames * self._window[None, :]

        pad = N_FFT // 2
        out_len = (n_frames - 1) * HOP_LENGTH + N_FFT
        y = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)
        win_sq = self._window * self._window

        for i in range(n_frames):
            start = i * HOP_LENGTH
            y[start : start + N_FFT] += windowed[i]
            norm[start : start + N_FFT] += win_sq

        nz = norm > 1e-8
        y[nz] /= norm[nz]
        return y[pad : pad + target_len]

    def _run_chunk(self, sess: ort.InferenceSession, stereo_chunk: np.ndarray) -> np.ndarray:
        """Process stereo chunk of shape (2, chunk_len) -> vocals of shape (2, chunk_len)."""
        chunk_len = stereo_chunk.shape[1]
        spec_l = self._stft_channel(stereo_chunk[0])
        spec_r = self._stft_channel(stereo_chunk[1])

        n_bins = N_FFT // 2 + 1
        dim_f = min(self._dim_f, n_bins)
        dim_t = self._dim_t

        # Build [1, 4, dim_f, dim_t]
        x_in = np.zeros((1, 4, self._dim_f, dim_t), dtype=np.float32)
        t_avail = min(dim_t, spec_l.shape[1])
        x_in[0, 0, :dim_f, :t_avail] = spec_l[:dim_f, :t_avail].real
        x_in[0, 1, :dim_f, :t_avail] = spec_l[:dim_f, :t_avail].imag
        x_in[0, 2, :dim_f, :t_avail] = spec_r[:dim_f, :t_avail].real
        x_in[0, 3, :dim_f, :t_avail] = spec_r[:dim_f, :t_avail].imag

        pred = sess.run([self._output_name], {self._input_name: x_in})[0]

        out_l = np.zeros((n_bins, t_avail), dtype=np.complex64)
        out_r = np.zeros((n_bins, t_avail), dtype=np.complex64)
        out_l[:dim_f, :] = pred[0, 0, :dim_f, :t_avail] + 1j * pred[0, 1, :dim_f, :t_avail]
        out_r[:dim_f, :] = pred[0, 2, :dim_f, :t_avail] + 1j * pred[0, 3, :dim_f, :t_avail]

        wav_l = self._istft_channel(out_l, chunk_len)
        wav_r = self._istft_channel(out_r, chunk_len)
        return np.vstack([wav_l, wav_r]) * COMPENSATE

    def separate_array(
        self,
        stereo_audio: np.ndarray,
        progress_callback: Callable[[float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Separate vocals from stereo 44.1kHz float32 audio (2, N) -> (2, N)."""
        sess = self.ensure_loaded()
        if stereo_audio.ndim == 1:
            stereo_audio = np.vstack([stereo_audio, stereo_audio])
        total_samples = stereo_audio.shape[1]
        if total_samples == 0:
            return stereo_audio

        chunk_size = HOP_LENGTH * (self._dim_t - 1)
        margin = HOP_LENGTH * 16  # ~0.37s overlap margin on each side
        step = max(HOP_LENGTH, chunk_size - 2 * margin)

        padded = np.pad(stereo_audio, ((0, 0), (margin, margin + chunk_size)), mode="constant")
        out_buf = np.zeros((2, total_samples), dtype=np.float32)

        positions = list(range(0, total_samples, step))
        total_chunks = max(1, len(positions))

        for idx, pos in enumerate(positions):
            if cancel_check and cancel_check():
                raise InterruptedError("Vocal separation cancelled")

            chunk = padded[:, pos : pos + chunk_size]
            if chunk.shape[1] < chunk_size:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_size - chunk.shape[1])), mode="constant")

            vocals_chunk = self._run_chunk(sess, chunk)
            valid_start = margin
            valid_end = min(chunk_size - margin, valid_start + (total_samples - pos))
            write_len = valid_end - valid_start
            if write_len > 0:
                out_buf[:, pos : pos + write_len] = vocals_chunk[:, valid_start:valid_end]

            if progress_callback:
                progress_callback(min(1.0, (idx + 1) / total_chunks))

        return np.clip(out_buf, -1.0, 1.0)

    def separate_file(
        self,
        audio_path: str | Path,
        out_dir: Path | None = None,
        audio_stream_index: int = 0,
        progress_callback: Callable[[float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Path:
        """Separate vocals from an audio/video file and save as a WAV in out_dir."""
        src = Path(audio_path)
        target_dir = out_dir or get_temp_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        digest = hashlib.md5(
            f"{src.resolve()}_{src.stat().st_mtime_ns}_{audio_stream_index}".encode("utf-8")
        ).hexdigest()[:10]
        out_wav = target_dir / f"{src.stem}_vocals_{digest}.wav"

        stereo = load_audio(
            src,
            target_sr=TARGET_SR,
            mono=False,
            audio_stream_index=audio_stream_index,
        )
        vocals = self.separate_array(
            stereo,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        save_wav(out_wav, vocals, sr=TARGET_SR)
        return out_wav
