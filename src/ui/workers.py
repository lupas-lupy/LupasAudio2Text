"""Background QThread workers for batch file transcription and live dictation chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from src.core.transcriber import Transcriber, TranscriptionResult
from src.core.vocal_separator import VocalSeparator


@dataclass
class FileJobResult:
    file_path: Path
    result: TranscriptionResult
    vocals_path: Path | None
    song_mode: bool
    audio_stream_index: int = 0


class BatchTranscriptionWorker(QThread):
    """Processes queued audio/video files sequentially without blocking the UI."""

    file_started = Signal(int)  # index
    file_status = Signal(int, str)  # index, status_key
    progress_changed = Signal(int, str)  # pct 0..100, status_msg_key
    file_finished = Signal(int, object)  # index, FileJobResult
    file_error = Signal(int, str)  # index, error_message
    all_finished = Signal(bool)  # cancelled

    def __init__(
        self,
        files: list[tuple[Path, int]],
        transcriber: Transcriber,
        separator: VocalSeparator,
        model_size: str,
        language: str,
        song_mode: bool,
        vad_filter: bool,
        backend: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.files = list(files)
        self.transcriber = transcriber
        self.separator = separator
        self.model_size = model_size
        self.language = language
        self.song_mode = song_mode
        self.vad_filter = vad_filter
        self.backend = backend
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        for idx, (file_path, audio_stream_index) in enumerate(self.files):
            if self._cancelled:
                self.all_finished.emit(True)
                return

            self.file_started.emit(idx)
            vocals_path: Path | None = None
            target_audio = file_path
            target_stream_idx = audio_stream_index

            try:
                if self.song_mode:
                    self.file_status.emit(idx, "status_separating")

                    def on_sep_progress(p: float) -> None:
                        pct = int(p * 45)
                        self.progress_changed.emit(pct, f"status_separating_progress:{pct}")

                    vocals_path = self.separator.separate_file(
                        file_path,
                        audio_stream_index=audio_stream_index,
                        progress_callback=on_sep_progress,
                        cancel_check=self._is_cancelled,
                    )
                    target_audio = vocals_path
                    target_stream_idx = 0

                if self._cancelled:
                    self.all_finished.emit(True)
                    return

                self.file_status.emit(idx, "status_transcribing")
                base_pct = 45 if self.song_mode else 0
                span_pct = 55 if self.song_mode else 100

                def on_trans_progress(p: float) -> None:
                    pct = min(100, base_pct + int(p * span_pct))
                    self.progress_changed.emit(pct, f"status_transcribing_progress:{pct}")

                res = self.transcriber.transcribe(
                    target_audio,
                    model_size=self.model_size,
                    language=self.language,
                    vad_filter=self.vad_filter,
                    audio_stream_index=target_stream_idx,
                    backend=self.backend,
                    progress_callback=on_trans_progress,
                    cancel_check=self._is_cancelled,
                )
                self.file_status.emit(idx, "status_done")
                self.file_finished.emit(
                    idx,
                    FileJobResult(
                        file_path=file_path,
                        result=res,
                        vocals_path=vocals_path,
                        song_mode=self.song_mode,
                        audio_stream_index=audio_stream_index,
                    ),
                )
            except InterruptedError:
                self.file_status.emit(idx, "status_cancelled")
                self.all_finished.emit(True)
                return
            except Exception as exc:
                self.file_status.emit(idx, "status_error")
                self.file_error.emit(idx, str(exc))

        self.all_finished.emit(self._cancelled)


class LiveChunkWorker(QThread):
    """Transcribes an in-memory 16kHz mono float32 audio array (dictation chunk or final pass)."""

    chunk_done = Signal(object, bool)  # TranscriptionResult, is_final
    chunk_error = Signal(str)

    def __init__(
        self,
        audio: np.ndarray,
        transcriber: Transcriber,
        model_size: str,
        language: str,
        vad_filter: bool,
        is_final: bool = False,
        backend: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.audio = audio
        self.transcriber = transcriber
        self.model_size = model_size
        self.language = language
        self.vad_filter = vad_filter
        self.is_final = is_final
        self.backend = backend

    def run(self) -> None:
        try:
            res = self.transcriber.transcribe_array(
                self.audio,
                model_size=self.model_size,
                language=self.language,
                vad_filter=self.vad_filter,
                backend=self.backend,
            )
            self.chunk_done.emit(res, self.is_final)
        except Exception as exc:
            self.chunk_error.emit(str(exc))
