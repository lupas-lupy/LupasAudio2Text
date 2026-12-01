"""Offline speech transcription powered by whisper.cpp (CUDA / Vulkan / CPU)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import get_models_dir, get_temp_dir
from src.core.audio_io import load_audio, save_wav
from src.core.exporter import SegmentItem
from src.core.hardware import find_whisper_cli, resolve_backend

SUPPORTED_TRANSCRIPTION_LANGUAGES: list[tuple[str, str]] = [
    ("auto", "lang_auto"),
    ("es", "lang_es"),
    ("en", "lang_en"),
    ("fr", "lang_fr"),
    ("de", "lang_de"),
    ("pt", "lang_pt"),
    ("it", "lang_it"),
    ("ca", "lang_ca"),
    ("ja", "lang_ja"),
    ("zh", "lang_zh"),
]

_PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)%")


@dataclass
class TranscriptionResult:
    text: str
    segments: list[SegmentItem] = field(default_factory=list)
    detected_language: str = ""
    language_probability: float = 0.0
    duration: float = 0.0


class Transcriber:
    """Manages whisper.cpp GGML model resolution and subprocess execution."""

    def resolve_model_path(self, model_size: str = "small") -> Path:
        model_path = get_models_dir() / f"ggml-{model_size}.bin"
        if not model_path.exists():
            raise FileNotFoundError(f"Whisper GGML model not found: {model_path}")
        return model_path

    def _run_whisper_cli(
        self,
        wav_path: Path,
        model_size: str,
        language: str | None,
        vad_filter: bool,
        backend: str,
        progress_callback: Callable[[float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> TranscriptionResult:
        model_path = self.resolve_model_path(model_size)
        resolved_backend = resolve_backend(backend)
        cli_path = find_whisper_cli(resolved_backend)
        if cli_path is None:
            # Fallback to CPU if the requested backend binary is missing
            cli_path = find_whisper_cli("cpu")
            resolved_backend = "cpu"
        if cli_path is None:
            raise FileNotFoundError(f"whisper-cli.exe not found for backend '{resolved_backend}'")

        out_prefix = wav_path.with_suffix("")
        json_path = Path(f"{out_prefix}.json")
        lang_arg = "auto" if (not language or language == "auto") else language
        threads = max(1, min(8, (os.cpu_count() or 4)))

        cmd = [
            str(cli_path),
            "-m",
            str(model_path),
            "-f",
            str(wav_path),
            "-oj",
            "-of",
            str(out_prefix),
            "-pp",
            "-l",
            lang_arg,
            "-t",
            str(threads),
        ]
        if resolved_backend == "cpu":
            cmd.append("-ng")
        if not vad_filter:
            cmd.extend(["--no-speech-thold", "1.0"])

        creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        proc = subprocess.Popen(
            cmd,
            cwd=str(cli_path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )

        stderr_lines: list[str] = []
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                if cancel_check and cancel_check():
                    proc.terminate()
                    proc.wait(timeout=3)
                    raise InterruptedError("Transcription cancelled")
                m = _PROGRESS_RE.search(line)
                if m and progress_callback:
                    pct = min(100, max(0, int(m.group(1))))
                    progress_callback(pct / 100.0)

            ret = proc.wait()
            if ret != 0:
                tail = "".join(stderr_lines[-10:]).strip()
                raise RuntimeError(f"whisper.cpp ({resolved_backend}) exited with code {ret}: {tail}")

            if not json_path.exists():
                raise RuntimeError("whisper.cpp finished without generating output JSON")

            data = json.loads(json_path.read_text(encoding="utf-8"))
        finally:
            if proc.poll() is None:
                proc.kill()
            json_path.unlink(missing_ok=True)

        if progress_callback:
            progress_callback(1.0)

        detected_lang = str((data.get("result") or {}).get("language") or "")
        segments: list[SegmentItem] = []
        text_parts: list[str] = []
        max_end = 0.0

        for item in data.get("transcription") or []:
            txt = str(item.get("text") or "").strip()
            if not txt or txt == "[BLANK_AUDIO]":
                continue
            offsets = item.get("offsets") or {}
            start_s = float(offsets.get("from", 0)) / 1000.0
            end_s = float(offsets.get("to", 0)) / 1000.0
            max_end = max(max_end, end_s)
            segments.append(SegmentItem(start=start_s, end=end_s, text=txt))
            text_parts.append(txt)

        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            segments=segments,
            detected_language=detected_lang,
            language_probability=1.0 if detected_lang else 0.0,
            duration=max_end,
        )

    def transcribe(
        self,
        audio_path: str | Path,
        model_size: str = "small",
        language: str | None = None,
        vad_filter: bool = True,
        audio_stream_index: int = 0,
        backend: str = "auto",
        progress_callback: Callable[[float], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> TranscriptionResult:
        audio_16k = load_audio(
            audio_path,
            target_sr=16000,
            mono=True,
            audio_stream_index=audio_stream_index,
        )
        temp_wav = get_temp_dir() / f"wcpp_{uuid.uuid4().hex[:10]}.wav"
        try:
            save_wav(temp_wav, audio_16k, sr=16000)
            return self._run_whisper_cli(
                wav_path=temp_wav,
                model_size=model_size,
                language=language,
                vad_filter=vad_filter,
                backend=backend,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
        finally:
            temp_wav.unlink(missing_ok=True)

    def transcribe_array(
        self,
        audio_16k_mono: np.ndarray,
        model_size: str = "small",
        language: str | None = None,
        vad_filter: bool = True,
        backend: str = "auto",
    ) -> TranscriptionResult:
        """Transcribe an in-memory 16kHz mono float32 array (for live dictation chunks)."""
        if audio_16k_mono.size < 1600:
            return TranscriptionResult(text="")

        temp_wav = get_temp_dir() / f"wcpp_live_{uuid.uuid4().hex[:10]}.wav"
        try:
            save_wav(temp_wav, audio_16k_mono.astype(np.float32, copy=False), sr=16000)
            return self._run_whisper_cli(
                wav_path=temp_wav,
                model_size=model_size,
                language=language,
                vad_filter=vad_filter,
                backend=backend,
            )
        finally:
            temp_wav.unlink(missing_ok=True)
