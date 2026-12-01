"""Main application window for Audio2Text."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import SettingsManager, get_resource_path, get_temp_dir
from src.core.audio_io import save_wav
from src.core.exporter import (
    SegmentItem,
    export_transcription,
    format_segments_with_timestamps,
)
from src.core.hardware import detect_best_backend
from src.core.history import HistoryEntry, HistoryManager
from src.core.transcriber import (
    SUPPORTED_TRANSCRIPTION_LANGUAGES,
    Transcriber,
    TranscriptionResult,
)
from src.core.vocal_separator import VocalSeparator
from src.i18n import Translator
from src.ui.dictation_tab import DictationTab
from src.ui.file_tab import FileTab
from src.ui.history_panel import HistoryPanel
from src.ui.player_widget import MiniPlayerWidget
from src.ui.theme import detect_windows_dark_mode, get_stylesheet
from src.ui.workers import BatchTranscriptionWorker, FileJobResult, LiveChunkWorker

MODEL_OPTIONS: list[tuple[str, str]] = [
    ("model_base", "base"),
    ("model_small", "small"),
    ("model_medium", "medium"),
    ("model_large_v3_turbo", "large-v3-turbo"),
    ("model_large_v3", "large-v3"),
]


class MainWindow(QMainWindow):
    """Modern, clean main window combining File & Dictation inputs, Player, Output, and History."""

    def __init__(self) -> None:
        super().__init__()
        self.settings_mgr = SettingsManager()
        self.settings = self.settings_mgr.settings
        self.tr_mgr = Translator(self.settings.ui_language)
        self.history_mgr = HistoryManager()
        self.transcriber = Transcriber()
        self.separator = VocalSeparator()

        self._dark_mode = (
            detect_windows_dark_mode()
            if self.settings.theme == "auto"
            else (self.settings.theme == "dark")
        )
        self._batch_worker: BatchTranscriptionWorker | None = None
        self._live_workers: list[LiveChunkWorker] = []
        self._file_results: dict[int, FileJobResult] = {}
        self._current_segments: list[SegmentItem] = []
        self._current_plain_text: str = ""
        self._current_title: str = "Transcription"
        self._current_detected_lang: str = ""
        self._current_lang_prob: float = 0.0
        self._dictation_chunks_text: list[str] = []

        self.setMinimumSize(940, 720)
        self.resize(1060, 780)
        icon_path = get_resource_path(Path("assets") / "app_icon.ico")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._build_ui()
        self._apply_saved_settings()
        self._connect_signals()
        self._apply_theme()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("MainContainer")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(12)

        # Top Bar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        self.title_lbl = QLabel()
        self.title_lbl.setObjectName("TitleLabel")
        self.subtitle_lbl = QLabel()
        self.subtitle_lbl.setObjectName("MutedLabel")
        title_col.addWidget(self.title_lbl)
        title_col.addWidget(self.subtitle_lbl)
        top_layout.addLayout(title_col)
        top_layout.addStretch(1)

        self.history_toggle_btn = QPushButton()
        self.history_toggle_btn.setCheckable(True)
        top_layout.addWidget(self.history_toggle_btn)

        self.trans_lang_lbl = QLabel()
        self.trans_lang_combo = QComboBox()
        for code, key in SUPPORTED_TRANSCRIPTION_LANGUAGES:
            self.trans_lang_combo.addItem(key, code)
        top_layout.addWidget(self.trans_lang_lbl)
        top_layout.addWidget(self.trans_lang_combo)

        self.model_lbl = QLabel()
        self.model_combo = QComboBox()
        for key, model_id in MODEL_OPTIONS:
            self.model_combo.addItem(key, model_id)
        top_layout.addWidget(self.model_lbl)
        top_layout.addWidget(self.model_combo)

        self.backend_lbl = QLabel()
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("backend_auto", "auto")
        self.backend_combo.addItem("backend_cuda", "cuda")
        self.backend_combo.addItem("backend_vulkan", "vulkan")
        self.backend_combo.addItem("backend_cpu", "cpu")
        top_layout.addWidget(self.backend_lbl)
        top_layout.addWidget(self.backend_combo)

        self.ui_lang_lbl = QLabel()
        self.ui_lang_combo = QComboBox()
        self.ui_lang_combo.addItem("ES", "es")
        self.ui_lang_combo.addItem("EN", "en")
        top_layout.addWidget(self.ui_lang_lbl)
        top_layout.addWidget(self.ui_lang_combo)

        self.theme_btn = QPushButton()
        top_layout.addWidget(self.theme_btn)

        root_layout.addWidget(top_bar)

        # Body: Main column + collapsible History Panel
        body_row = QHBoxLayout()
        body_row.setSpacing(12)

        main_col = QVBoxLayout()
        main_col.setSpacing(10)

        # Input Tabs
        self.tabs = QTabWidget()
        self.file_tab = FileTab(self.tr_mgr)
        self.dictation_tab = DictationTab(self.tr_mgr)
        self.tabs.addTab(self.file_tab, "")
        self.tabs.addTab(self.dictation_tab, "")
        main_col.addWidget(self.tabs)

        # Progress & Status Row
        prog_row = QHBoxLayout()
        prog_row.setSpacing(10)
        self.status_lbl = QLabel()
        self.status_lbl.setObjectName("MutedLabel")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(220)
        prog_row.addWidget(self.status_lbl, 1)
        prog_row.addWidget(self.progress_bar)
        main_col.addLayout(prog_row)

        # Mini Player
        self.player = MiniPlayerWidget(self.tr_mgr)
        main_col.addWidget(self.player)

        # Output Card
        out_card = QFrame()
        out_card.setObjectName("Card")
        out_layout = QVBoxLayout(out_card)
        out_layout.setContentsMargins(14, 12, 14, 12)
        out_layout.setSpacing(8)

        out_header = QHBoxLayout()
        self.output_title_lbl = QLabel()
        self.output_title_lbl.setStyleSheet("font-weight: 700; font-size: 11pt;")
        self.lang_badge_lbl = QLabel()
        self.lang_badge_lbl.setObjectName("BadgeLabel")
        self.lang_badge_lbl.setVisible(False)
        self.timestamps_cb = QCheckBox()

        out_header.addWidget(self.output_title_lbl)
        out_header.addWidget(self.lang_badge_lbl)
        out_header.addStretch(1)
        out_header.addWidget(self.timestamps_cb)
        out_layout.addLayout(out_header)

        self.output_edit = QPlainTextEdit()
        self.output_edit.setMinimumHeight(200)
        out_layout.addWidget(self.output_edit, 1)

        out_footer = QHBoxLayout()
        self.counter_lbl = QLabel()
        self.counter_lbl.setObjectName("MutedLabel")
        out_footer.addWidget(self.counter_lbl)
        out_footer.addStretch(1)

        self.clear_text_btn = QPushButton()
        self.copy_btn = QPushButton()
        self.save_btn = QPushButton()
        self.save_btn.setObjectName("PrimaryBtn")
        out_footer.addWidget(self.clear_text_btn)
        out_footer.addWidget(self.copy_btn)
        out_footer.addWidget(self.save_btn)
        out_layout.addLayout(out_footer)

        main_col.addWidget(out_card, 1)
        body_row.addLayout(main_col, 1)

        # History Side Panel
        self.history_panel = HistoryPanel(self.tr_mgr, self.history_mgr)
        self.history_panel.setVisible(False)
        body_row.addWidget(self.history_panel)

        root_layout.addLayout(body_row, 1)

    def _apply_saved_settings(self) -> None:
        # UI language
        idx_ui = self.ui_lang_combo.findData(self.tr_mgr.language)
        if idx_ui >= 0:
            self.ui_lang_combo.setCurrentIndex(idx_ui)

        # Transcription language
        idx_tl = self.trans_lang_combo.findData(self.settings.transcription_language)
        if idx_tl >= 0:
            self.trans_lang_combo.setCurrentIndex(idx_tl)

        # Model
        idx_m = self.model_combo.findData(self.settings.model_size)
        if idx_m >= 0:
            self.model_combo.setCurrentIndex(idx_m)

        # Compute backend
        idx_b = self.backend_combo.findData(self.settings.compute_backend)
        if idx_b >= 0:
            self.backend_combo.setCurrentIndex(idx_b)

        self.file_tab.song_mode_cb.setChecked(self.settings.song_mode)
        self.file_tab.vad_cb.setChecked(self.settings.vad_filter)
        self.dictation_tab.vad_cb.setChecked(self.settings.vad_filter)
        self.dictation_tab.live_cb.setChecked(self.settings.live_dictation)
        self.timestamps_cb.setChecked(self.settings.show_timestamps)
        if self.settings.selected_mic_name:
            self.dictation_tab.refresh_devices(self.settings.selected_mic_name)

    def _connect_signals(self) -> None:
        self.ui_lang_combo.currentIndexChanged.connect(self._on_ui_lang_changed)
        self.trans_lang_combo.currentIndexChanged.connect(self._save_settings)
        self.model_combo.currentIndexChanged.connect(self._save_settings)
        self.backend_combo.currentIndexChanged.connect(self._save_settings)
        self.theme_btn.clicked.connect(self._toggle_theme)
        self.history_toggle_btn.toggled.connect(self.history_panel.setVisible)

        self.file_tab.transcribe_requested.connect(self._start_batch_transcription)
        self.file_tab.cancel_requested.connect(self._cancel_batch_transcription)
        self.file_tab.queue_item_selected.connect(self._on_queue_item_selected)
        self.file_tab.song_mode_cb.toggled.connect(self._save_settings)
        self.file_tab.vad_cb.toggled.connect(self._save_settings)

        self.dictation_tab.live_phrase_ready.connect(self._on_live_phrase)
        self.dictation_tab.recording_finished.connect(self._on_dictation_finished)
        self.dictation_tab.mic_error.connect(
            lambda err: QMessageBox.critical(
                self, self.tr_mgr.t("error_title"), self.tr_mgr.t("error_mic_open", err=err)
            )
        )
        self.dictation_tab.live_cb.toggled.connect(self._save_settings)
        self.dictation_tab.vad_cb.toggled.connect(self._save_settings)

        self.timestamps_cb.toggled.connect(self._on_timestamps_toggled)
        self.output_edit.textChanged.connect(self._update_counters)
        self.copy_btn.clicked.connect(self._copy_text)
        self.save_btn.clicked.connect(self._save_text)
        self.clear_text_btn.clicked.connect(self._clear_text)
        self.history_panel.entry_selected.connect(self._load_history_entry)

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_stylesheet(self._dark_mode))
        self.theme_btn.setText(
            self.tr_mgr.t("theme_light") if self._dark_mode else self.tr_mgr.t("theme_dark")
        )

    def _toggle_theme(self) -> None:
        self._dark_mode = not self._dark_mode
        self.settings.theme = "dark" if self._dark_mode else "light"
        self.settings_mgr.save()
        self._apply_theme()

    def _on_ui_lang_changed(self) -> None:
        lang = self.ui_lang_combo.currentData()
        if lang:
            self.tr_mgr.set_language(lang)
            self.settings.ui_language = lang
            self.settings_mgr.save()
            self.retranslate_ui()

    def _save_settings(self) -> None:
        self.settings.transcription_language = self.trans_lang_combo.currentData() or "auto"
        self.settings.model_size = self.model_combo.currentData() or "small"
        self.settings.compute_backend = self.backend_combo.currentData() or "auto"
        self.settings.song_mode = self.file_tab.song_mode_cb.isChecked()
        self.settings.vad_filter = self.file_tab.vad_cb.isChecked()
        self.settings.live_dictation = self.dictation_tab.live_cb.isChecked()
        self.settings.show_timestamps = self.timestamps_cb.isChecked()
        self.settings.selected_mic_name = self.dictation_tab.selected_mic_name()
        self.settings_mgr.save()

    def retranslate_ui(self) -> None:
        self.setWindowTitle(self.tr_mgr.t("app_title"))
        self.title_lbl.setText(self.tr_mgr.t("app_title"))
        self.subtitle_lbl.setText(self.tr_mgr.t("app_subtitle"))
        self.history_toggle_btn.setText(self.tr_mgr.t("history_btn"))
        self.trans_lang_lbl.setText(self.tr_mgr.t("language_label"))
        self.model_lbl.setText(self.tr_mgr.t("model_label"))
        self.backend_lbl.setText(self.tr_mgr.t("backend_label"))
        self.ui_lang_lbl.setText(self.tr_mgr.t("ui_lang_label"))
        self.theme_btn.setToolTip(self.tr_mgr.t("theme_tooltip"))
        self.theme_btn.setText(
            self.tr_mgr.t("theme_light") if self._dark_mode else self.tr_mgr.t("theme_dark")
        )

        for i, (_, key) in enumerate(SUPPORTED_TRANSCRIPTION_LANGUAGES):
            self.trans_lang_combo.setItemText(i, self.tr_mgr.t(key))
        for i, (key, _) in enumerate(MODEL_OPTIONS):
            self.model_combo.setItemText(i, self.tr_mgr.t(key))

        best = detect_best_backend()
        best_label = self.tr_mgr.t(f"backend_{best}")
        self.backend_combo.setItemText(0, self.tr_mgr.t("backend_auto", best=best_label))
        self.backend_combo.setItemText(1, self.tr_mgr.t("backend_cuda"))
        self.backend_combo.setItemText(2, self.tr_mgr.t("backend_vulkan"))
        self.backend_combo.setItemText(3, self.tr_mgr.t("backend_cpu"))

        self.tabs.setTabText(0, self.tr_mgr.t("tab_file"))
        self.tabs.setTabText(1, self.tr_mgr.t("tab_dictation"))

        self.file_tab.retranslate_ui()
        self.dictation_tab.retranslate_ui()
        self.player.retranslate_ui()
        self.history_panel.retranslate_ui()

        self.output_title_lbl.setText(self.tr_mgr.t("output_title"))
        self.timestamps_cb.setText(self.tr_mgr.t("timestamps_cb"))
        self.output_edit.setPlaceholderText(self.tr_mgr.t("output_placeholder"))
        self.copy_btn.setText(self.tr_mgr.t("copy_btn"))
        self.save_btn.setText(self.tr_mgr.t("save_btn"))
        self.clear_text_btn.setText(self.tr_mgr.t("clear_text_btn"))
        self.status_lbl.setText(self.tr_mgr.t("status_ready"))
        self._update_counters()
        self._update_lang_badge()

    def _update_counters(self) -> None:
        txt = self.output_edit.toPlainText()
        words = len(txt.split()) if txt.strip() else 0
        chars = len(txt)
        self.counter_lbl.setText(self.tr_mgr.t("words_chars", words=words, chars=chars))

    def _update_lang_badge(self) -> None:
        if self._current_detected_lang:
            prob_pct = int(round(self._current_lang_prob * 100))
            self.lang_badge_lbl.setText(
                self.tr_mgr.t(
                    "detected_lang_badge",
                    lang=self._current_detected_lang.upper(),
                    prob=prob_pct,
                )
            )
            self.lang_badge_lbl.setVisible(True)
        else:
            self.lang_badge_lbl.setVisible(False)

    def _display_transcription(
        self,
        text: str,
        segments: list[SegmentItem],
        title: str,
        detected_lang: str = "",
        lang_prob: float = 0.0,
    ) -> None:
        self._current_plain_text = text
        self._current_segments = segments
        self._current_title = title
        self._current_detected_lang = detected_lang
        self._current_lang_prob = lang_prob
        self._update_lang_badge()
        self._render_output_text()

    def _render_output_text(self) -> None:
        if self.timestamps_cb.isChecked() and self._current_segments:
            self.output_edit.setPlainText(format_segments_with_timestamps(self._current_segments))
        else:
            self.output_edit.setPlainText(self._current_plain_text)

    def _on_timestamps_toggled(self) -> None:
        self._save_settings()
        if self._current_segments:
            self._render_output_text()

    # --- Batch File Transcription ---

    def _start_batch_transcription(self, files: list[tuple[Path, int]]) -> None:
        if not files:
            QMessageBox.information(
                self, self.tr_mgr.t("app_title"), self.tr_mgr.t("error_no_files")
            )
            return

        self._save_settings()
        self._file_results.clear()
        self.player.release_media()
        self.file_tab.set_running(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText(
            self.tr_mgr.t("status_loading_model", model=self.settings.model_size)
        )

        self._batch_worker = BatchTranscriptionWorker(
            files=files,
            transcriber=self.transcriber,
            separator=self.separator,
            model_size=self.settings.model_size,
            language=self.settings.transcription_language,
            song_mode=self.file_tab.song_mode_cb.isChecked(),
            vad_filter=self.file_tab.vad_cb.isChecked(),
            backend=self.settings.compute_backend,
            parent=self,
        )
        self._batch_worker.file_status.connect(self.file_tab.set_file_status)
        self._batch_worker.progress_changed.connect(self._on_worker_progress)
        self._batch_worker.file_finished.connect(self._on_file_finished)
        self._batch_worker.file_error.connect(self._on_file_error)
        self._batch_worker.all_finished.connect(self._on_batch_finished)
        self._batch_worker.start()

    def _cancel_batch_transcription(self) -> None:
        if self._batch_worker is not None:
            self._batch_worker.cancel()

    def _on_worker_progress(self, pct: int, msg_key: str) -> None:
        self.progress_bar.setValue(pct)
        if ":" in msg_key:
            key, val = msg_key.split(":", 1)
            self.status_lbl.setText(self.tr_mgr.t(key, pct=val))
        else:
            self.status_lbl.setText(self.tr_mgr.t(msg_key))

    def _on_file_finished(self, idx: int, job: FileJobResult) -> None:
        self._file_results[idx] = job
        self._display_transcription(
            text=job.result.text,
            segments=job.result.segments,
            title=job.file_path.stem,
            detected_lang=job.result.detected_language,
            lang_prob=job.result.language_probability,
        )
        self.player.load_audio_files(
            job.file_path,
            job.vocals_path,
            audio_stream_index=job.audio_stream_index,
        )
        self.history_mgr.add_entry(
            source_name=job.file_path.name,
            source_type="file",
            language=job.result.detected_language,
            song_mode=job.song_mode,
            text=job.result.text,
            segments=[{"start": s.start, "end": s.end, "text": s.text} for s in job.result.segments],
        )
        self.history_panel.refresh()

    def _on_file_error(self, idx: int, err: str) -> None:
        QMessageBox.critical(
            self, self.tr_mgr.t("error_title"), self.tr_mgr.t("error_transcription", err=err)
        )

    def _on_batch_finished(self, cancelled: bool) -> None:
        self.file_tab.set_running(False)
        self.progress_bar.setValue(0 if cancelled else 100)
        self.status_lbl.setText(
            self.tr_mgr.t("status_cancelled_msg") if cancelled else self.tr_mgr.t("status_completed")
        )
        self._batch_worker = None

    def _on_queue_item_selected(self, idx: int) -> None:
        job = self._file_results.get(idx)
        if job is not None:
            self._display_transcription(
                text=job.result.text,
                segments=job.result.segments,
                title=job.file_path.stem,
                detected_lang=job.result.detected_language,
                lang_prob=job.result.language_probability,
            )
            self.player.load_audio_files(
            job.file_path,
            job.vocals_path,
            audio_stream_index=job.audio_stream_index,
        )

    # --- Voice Dictation ---

    def _on_live_phrase(self, audio_chunk) -> None:
        worker = LiveChunkWorker(
            audio=audio_chunk,
            transcriber=self.transcriber,
            model_size=self.model_combo.currentData() or "small",
            language=self.trans_lang_combo.currentData() or "auto",
            vad_filter=self.dictation_tab.vad_cb.isChecked(),
            is_final=False,
            backend=self.backend_combo.currentData() or "auto",
            parent=self,
        )
        worker.chunk_done.connect(self._on_live_chunk_done)
        worker.finished.connect(lambda w=worker: self._cleanup_live_worker(w))
        self._live_workers.append(worker)
        worker.start()

    def _on_dictation_finished(self, full_audio) -> None:
        self._save_settings()
        try:
            self.player.release_media()
            dict_wav = get_temp_dir() / "last_dictation.wav"
            save_wav(dict_wav, full_audio, sr=16000)
            self.player.load_audio_files(dict_wav, None)
        except Exception:
            pass
        self.status_lbl.setText(self.tr_mgr.t("dictation_processing"))
        self.progress_bar.setRange(0, 0)  # Indeterminate while finalizing
        worker = LiveChunkWorker(
            audio=full_audio,
            transcriber=self.transcriber,
            model_size=self.model_combo.currentData() or "small",
            language=self.trans_lang_combo.currentData() or "auto",
            vad_filter=self.dictation_tab.vad_cb.isChecked(),
            is_final=True,
            backend=self.backend_combo.currentData() or "auto",
            parent=self,
        )
        worker.chunk_done.connect(self._on_live_chunk_done)
        worker.chunk_error.connect(
            lambda err: (
                self.progress_bar.setRange(0, 100),
                QMessageBox.critical(
                    self,
                    self.tr_mgr.t("error_title"),
                    self.tr_mgr.t("error_transcription", err=err),
                ),
            )
        )
        worker.finished.connect(lambda w=worker: self._cleanup_live_worker(w))
        self._live_workers.append(worker)
        worker.start()

    def _on_live_chunk_done(self, res: TranscriptionResult, is_final: bool) -> None:
        if not is_final:
            if res.text:
                self._dictation_chunks_text.append(res.text)
                self._display_transcription(
                    text=" ".join(self._dictation_chunks_text),
                    segments=[],
                    title="Dictation",
                    detected_lang=res.detected_language,
                    lang_prob=res.language_probability,
                )
            return

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_lbl.setText(self.tr_mgr.t("status_completed"))
        self._dictation_chunks_text.clear()

        if res.text:
            self._display_transcription(
                text=res.text,
                segments=res.segments,
                title="Dictation",
                detected_lang=res.detected_language,
                lang_prob=res.language_probability,
            )
            self.history_mgr.add_entry(
                source_name="Dictation",
                source_type="dictation",
                language=res.detected_language,
                song_mode=False,
                text=res.text,
                segments=[{"start": s.start, "end": s.end, "text": s.text} for s in res.segments],
            )
            self.history_panel.refresh()

    def _cleanup_live_worker(self, worker: LiveChunkWorker) -> None:
        if worker in self._live_workers:
            self._live_workers.remove(worker)

    # --- Output Actions ---

    def _copy_text(self) -> None:
        txt = self.output_edit.toPlainText()
        if txt:
            QApplication.clipboard().setText(txt)
            self.status_lbl.setText(self.tr_mgr.t("copied_status"))

    def _save_text(self) -> None:
        txt = self.output_edit.toPlainText()
        default_name = f"{self._current_title or 'transcription'}.txt"
        dest, selected_filter = QFileDialog.getSaveFileName(
            self,
            self.tr_mgr.t("save_dialog_title"),
            default_name,
            self.tr_mgr.t("save_filters"),
        )
        if not dest:
            return
        try:
            saved = export_transcription(
                out_path=dest,
                text=txt,
                segments=self._current_segments,
                title=self._current_title or "Transcription",
                detected_language=self._current_detected_lang.upper(),
            )
            self.status_lbl.setText(self.tr_mgr.t("save_success", path=str(saved)))
        except Exception as exc:
            QMessageBox.critical(
                self,
                self.tr_mgr.t("error_title"),
                self.tr_mgr.t("save_error", err=str(exc)),
            )

    def _clear_text(self) -> None:
        self._current_plain_text = ""
        self._current_segments = []
        self._current_detected_lang = ""
        self._dictation_chunks_text.clear()
        self._update_lang_badge()
        self.output_edit.clear()

    def _load_history_entry(self, entry: HistoryEntry) -> None:
        segs = [SegmentItem(**s) for s in entry.segments]
        self._display_transcription(
            text=entry.text,
            segments=segs,
            title=Path(entry.source_name).stem,
            detected_lang=entry.language,
            lang_prob=1.0 if entry.language else 0.0,
        )

    def closeEvent(self, event) -> None:
        self.player.release_media()
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self._batch_worker.wait(2000)
        if self.dictation_tab._recorder.is_recording:
            self.dictation_tab.stop_recording()
        super().closeEvent(event)
