"""File input tab: Drag & Drop zone, batch queue, Song Mode & VAD toggles."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.audio_io import SUPPORTED_AUDIO_EXTENSIONS, AudioTrackInfo, list_audio_tracks
from src.i18n import Translator, format_track_language


class DropZoneFrame(QFrame):
    """Styled drag-and-drop area accepting audio/video files."""

    files_dropped = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setProperty("dragActive", False)

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(Path(u.toLocalFile()).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS for u in urls):
                event.acceptProposedAction()
                self._set_drag_active(True)
                return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_active(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        paths: list[Path] = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                paths.append(p)
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()


class AudioTrackDialog(QDialog):
    """Modal dialog allowing the user to pick one audio track from a multi-track file."""

    def __init__(
        self,
        file_name: str,
        tracks: list[AudioTrackInfo],
        translator: Translator,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.tr_mgr = translator
        self.tracks = tracks
        self.selected_index = 0

        self.setWindowTitle(self.tr_mgr.t("track_dialog_title"))
        self.setMinimumWidth(460)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        prompt = QLabel(self.tr_mgr.t("track_dialog_prompt", name=file_name))
        prompt.setWordWrap(True)
        layout.addWidget(prompt)

        self.list_widget = QListWidget()
        for track in tracks:
            lang_str = format_track_language(
                track.language,
                self.tr_mgr.language,
                self.tr_mgr.t("track_unknown_lang"),
            )
            parts = [f"{self.tr_mgr.t('track_label', num=track.audio_index + 1)} — {lang_str}"]
            if track.title:
                parts.append(track.title)
            tech = []
            if track.codec:
                tech.append(track.codec.upper())
            if track.channels:
                tech.append(f"{track.channels}ch")
            if track.sample_rate:
                tech.append(f"{track.sample_rate} Hz")
            if tech:
                parts.append(f"({', '.join(tech)})")
            item = QListWidgetItem(" · ".join(parts))
            item.setData(Qt.ItemDataRole.UserRole, track.audio_index)
            self.list_widget.addItem(item)

        self.list_widget.setCurrentRow(0)
        layout.addWidget(self.list_widget)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(self.tr_mgr.t("cancel_btn"))
        ok_btn = QPushButton(self.tr_mgr.t("ok_btn"))
        ok_btn.setObjectName("PrimaryBtn")
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

        ok_btn.clicked.connect(self._accept_selection)
        cancel_btn.clicked.connect(self.reject)
        self.list_widget.itemDoubleClicked.connect(lambda _: self._accept_selection())

    def _accept_selection(self) -> None:
        item = self.list_widget.currentItem()
        if item is not None:
            self.selected_index = int(item.data(Qt.ItemDataRole.UserRole))
        self.accept()


class FileTab(QWidget):
    """Tab for selecting, queuing, and transcribing audio/video files."""

    transcribe_requested = Signal(list)  # list[tuple[Path, int]]
    cancel_requested = Signal()
    queue_item_selected = Signal(int)  # index

    def __init__(self, translator: Translator, parent=None) -> None:
        super().__init__(parent)
        self.tr_mgr = translator
        self._files: list[tuple[Path, int, str]] = []  # (path, audio_stream_index, track_badge)
        self._statuses: list[str] = []
        self._is_running = False

        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        # Drag & Drop zone
        self.drop_zone = DropZoneFrame()
        dz_layout = QVBoxLayout(self.drop_zone)
        dz_layout.setContentsMargins(20, 20, 20, 20)
        dz_layout.setSpacing(6)
        dz_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.drop_title_lbl = QLabel()
        self.drop_title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_title_lbl.setStyleSheet("font-weight: 600; font-size: 10.5pt;")
        dz_layout.addWidget(self.drop_title_lbl)

        self.drop_sub_lbl = QLabel()
        self.drop_sub_lbl.setObjectName("MutedLabel")
        self.drop_sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dz_layout.addWidget(self.drop_sub_lbl)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.browse_btn = QPushButton()
        self.clear_queue_btn = QPushButton()
        btn_row.addWidget(self.browse_btn)
        btn_row.addWidget(self.clear_queue_btn)
        dz_layout.addLayout(btn_row)

        layout.addWidget(self.drop_zone)

        # Queue list
        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(130)
        layout.addWidget(self.queue_list)

        # Options row
        opts_row = QHBoxLayout()
        opts_row.setSpacing(18)
        self.song_mode_cb = QCheckBox()
        self.vad_cb = QCheckBox()
        self.vad_cb.setChecked(True)
        opts_row.addWidget(self.song_mode_cb)
        opts_row.addWidget(self.vad_cb)
        opts_row.addStretch(1)

        self.transcribe_btn = QPushButton()
        self.transcribe_btn.setObjectName("PrimaryBtn")
        self.transcribe_btn.setMinimumWidth(140)
        opts_row.addWidget(self.transcribe_btn)

        layout.addLayout(opts_row)

        # Connections
        self.drop_zone.files_dropped.connect(self.add_files)
        self.browse_btn.clicked.connect(self._browse_files)
        self.clear_queue_btn.clicked.connect(self.clear_queue)
        self.transcribe_btn.clicked.connect(self._on_action_clicked)
        self.queue_list.currentRowChanged.connect(self._on_row_selected)

    def retranslate_ui(self) -> None:
        self.drop_title_lbl.setText(self.tr_mgr.t("drop_title"))
        self.drop_sub_lbl.setText(self.tr_mgr.t("drop_subtitle"))
        self.browse_btn.setText(self.tr_mgr.t("select_files_btn"))
        self.clear_queue_btn.setText(self.tr_mgr.t("clear_queue_btn"))
        self.song_mode_cb.setText(self.tr_mgr.t("song_mode_cb"))
        self.song_mode_cb.setToolTip(self.tr_mgr.t("song_mode_tip"))
        self.vad_cb.setText(self.tr_mgr.t("vad_cb"))
        self.vad_cb.setToolTip(self.tr_mgr.t("vad_tip"))
        self.transcribe_btn.setText(
            self.tr_mgr.t("cancel_btn") if self._is_running else self.tr_mgr.t("transcribe_btn")
        )
        self._refresh_list()

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr_mgr.t("file_dialog_title"),
            "",
            self.tr_mgr.t("file_dialog_filter"),
        )
        if files:
            self.add_files([Path(f) for f in files])

    def add_files(self, paths: list[Path]) -> None:
        existing = {p.resolve() for p, _, _ in self._files}
        for p in paths:
            if p.resolve() in existing:
                continue

            stream_idx = 0
            track_badge = ""
            try:
                tracks = list_audio_tracks(p)
            except Exception:
                tracks = []

            if len(tracks) > 1:
                dlg = AudioTrackDialog(p.name, tracks, self.tr_mgr, parent=self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    continue
                stream_idx = dlg.selected_index
                chosen = tracks[stream_idx]
                lang_str = format_track_language(
                    chosen.language,
                    self.tr_mgr.language,
                    self.tr_mgr.t("track_unknown_lang"),
                )
                track_badge = f" [{self.tr_mgr.t('track_label', num=stream_idx + 1)}: {lang_str}]"

            self._files.append((p, stream_idx, track_badge))
            self._statuses.append("status_pending")
            existing.add(p.resolve())
        self._refresh_list()

    def clear_queue(self) -> None:
        if self._is_running:
            return
        self._files.clear()
        self._statuses.clear()
        self._refresh_list()

    def set_file_status(self, index: int, status_key: str) -> None:
        if 0 <= index < len(self._statuses):
            self._statuses[index] = status_key
            item = self.queue_list.item(index)
            if item is not None:
                path, _, track_badge = self._files[index]
                item.setText(f"{path.name}{track_badge}  ·  [{self.tr_mgr.t(status_key)}]")

    def set_running(self, running: bool) -> None:
        self._is_running = running
        self.browse_btn.setEnabled(not running)
        self.clear_queue_btn.setEnabled(not running)
        self.song_mode_cb.setEnabled(not running)
        self.vad_cb.setEnabled(not running)
        self.transcribe_btn.setObjectName("DangerBtn" if running else "PrimaryBtn")
        self.transcribe_btn.style().unpolish(self.transcribe_btn)
        self.transcribe_btn.style().polish(self.transcribe_btn)
        self.transcribe_btn.setText(
            self.tr_mgr.t("cancel_btn") if running else self.tr_mgr.t("transcribe_btn")
        )

    def _refresh_list(self) -> None:
        self.queue_list.clear()
        if not self._files:
            placeholder = QListWidgetItem(self.tr_mgr.t("queue_empty"))
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.queue_list.addItem(placeholder)
            return

        for (p, _, track_badge), status_key in zip(self._files, self._statuses):
            item = QListWidgetItem(f"{p.name}{track_badge}  ·  [{self.tr_mgr.t(status_key)}]")
            self.queue_list.addItem(item)

    def _on_action_clicked(self) -> None:
        if self._is_running:
            self.cancel_requested.emit()
        else:
            self.transcribe_requested.emit([(p, idx) for p, idx, _ in self._files])

    def _on_row_selected(self, row: int) -> None:
        if 0 <= row < len(self._files):
            self.queue_item_selected.emit(row)
