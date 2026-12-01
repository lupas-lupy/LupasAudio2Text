"""Voice dictation tab: Microphone selector, live VU meter, Record/Pause/Stop, and progressive chunks."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.exporter import format_timestamp_simple
from src.core.recorder import AudioRecorder, list_input_devices
from src.i18n import Translator


class DictationTab(QWidget):
    """Tab for live microphone dictation with VU meter and progressive transcription."""

    live_phrase_ready = Signal(object)  # np.ndarray
    recording_finished = Signal(object)  # np.ndarray
    mic_error = Signal(str)

    _vu_level_signal = Signal(float)
    _phrase_signal = Signal(object)

    def __init__(self, translator: Translator, parent=None) -> None:
        super().__init__(parent)
        self.tr_mgr = translator
        self._devices: list[tuple[int, str]] = []
        self._elapsed_seconds = 0

        self._recorder = AudioRecorder(
            level_callback=lambda lvl: self._vu_level_signal.emit(lvl),
            phrase_callback=self._on_recorder_phrase,
        )

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick_timer)

        self._build_ui()
        self._connect_signals()
        self.refresh_devices()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        # Mic selector row
        mic_row = QHBoxLayout()
        mic_row.setSpacing(8)
        self.mic_lbl = QLabel()
        self.mic_combo = QComboBox()
        self.mic_combo.setMinimumWidth(260)
        self.refresh_btn = QPushButton("↻")
        self.refresh_btn.setFixedWidth(36)
        mic_row.addWidget(self.mic_lbl)
        mic_row.addWidget(self.mic_combo, 1)
        mic_row.addWidget(self.refresh_btn)
        layout.addLayout(mic_row)

        # VU meter row
        vu_row = QHBoxLayout()
        vu_row.setSpacing(10)
        self.level_lbl = QLabel()
        self.vu_bar = QProgressBar()
        self.vu_bar.setObjectName("VuMeter")
        self.vu_bar.setRange(0, 100)
        self.vu_bar.setValue(0)
        self.vu_bar.setTextVisible(False)
        self.vu_bar.setFixedHeight(12)

        self.rec_time_lbl = QLabel("00:00")
        self.rec_time_lbl.setStyleSheet("font-weight: 700; font-variant-numeric: tabular-nums;")
        vu_row.addWidget(self.level_lbl)
        vu_row.addWidget(self.vu_bar, 1)
        vu_row.addWidget(self.rec_time_lbl)
        layout.addLayout(vu_row)

        # Options row
        opts_row = QHBoxLayout()
        opts_row.setSpacing(18)
        self.live_cb = QCheckBox()
        self.live_cb.setChecked(True)
        self.vad_cb = QCheckBox()
        self.vad_cb.setChecked(True)
        opts_row.addWidget(self.live_cb)
        opts_row.addWidget(self.vad_cb)
        opts_row.addStretch(1)
        layout.addLayout(opts_row)

        # Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)
        self.state_lbl = QLabel()
        self.state_lbl.setObjectName("MutedLabel")
        ctrl_row.addWidget(self.state_lbl)
        ctrl_row.addStretch(1)

        self.record_btn = QPushButton()
        self.record_btn.setObjectName("PrimaryBtn")
        self.pause_btn = QPushButton()
        self.stop_btn = QPushButton()
        self.stop_btn.setObjectName("DangerBtn")

        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

        ctrl_row.addWidget(self.record_btn)
        ctrl_row.addWidget(self.pause_btn)
        ctrl_row.addWidget(self.stop_btn)
        layout.addLayout(ctrl_row)
        layout.addStretch(1)

    def _connect_signals(self) -> None:
        self.refresh_btn.clicked.connect(self.refresh_devices)
        self.record_btn.clicked.connect(self.start_recording)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.stop_btn.clicked.connect(self.stop_recording)

        self._vu_level_signal.connect(self._update_vu, Qt.ConnectionType.QueuedConnection)
        self._phrase_signal.connect(self.live_phrase_ready.emit, Qt.ConnectionType.QueuedConnection)

    def _on_recorder_phrase(self, chunk) -> None:
        if self.live_cb.isChecked():
            self._phrase_signal.emit(chunk)

    def retranslate_ui(self) -> None:
        self.mic_lbl.setText(self.tr_mgr.t("mic_label"))
        self.refresh_btn.setToolTip(self.tr_mgr.t("mic_refresh_tip"))
        self.level_lbl.setText(self.tr_mgr.t("level_label"))
        self.live_cb.setText(self.tr_mgr.t("live_dictation_cb"))
        self.live_cb.setToolTip(self.tr_mgr.t("live_dictation_tip"))
        self.vad_cb.setText(self.tr_mgr.t("vad_cb"))
        self.vad_cb.setToolTip(self.tr_mgr.t("vad_tip"))
        self.record_btn.setText(self.tr_mgr.t("record_btn"))
        self.pause_btn.setText(
            self.tr_mgr.t("resume_btn") if self._recorder.is_paused else self.tr_mgr.t("pause_btn")
        )
        self.stop_btn.setText(self.tr_mgr.t("stop_btn"))
        if self._recorder.is_recording:
            self.state_lbl.setText(
                self.tr_mgr.t("dictation_paused")
                if self._recorder.is_paused
                else self.tr_mgr.t("dictation_recording")
            )
        else:
            self.state_lbl.setText(self.tr_mgr.t("dictation_ready"))

    def refresh_devices(self, preferred_name: str = "") -> None:
        current_name = preferred_name or self.mic_combo.currentText()
        self.mic_combo.clear()
        try:
            self._devices = list_input_devices()
        except Exception:
            self._devices = []

        if not self._devices:
            self.mic_combo.addItem(self.tr_mgr.t("no_mics_found"), None)
            self.record_btn.setEnabled(False)
            return

        self.record_btn.setEnabled(not self._recorder.is_recording)
        selected_idx = 0
        for i, (dev_idx, name) in enumerate(self._devices):
            self.mic_combo.addItem(name, dev_idx)
            if current_name and name == current_name:
                selected_idx = i
        self.mic_combo.setCurrentIndex(selected_idx)

    def selected_mic_name(self) -> str:
        return self.mic_combo.currentText()

    def start_recording(self) -> None:
        dev_idx = self.mic_combo.currentData()
        try:
            self._elapsed_seconds = 0
            self.rec_time_lbl.setText("00:00")
            self._recorder.start(device_index=dev_idx)
            self._timer.start()
            self.record_btn.setEnabled(False)
            self.mic_combo.setEnabled(False)
            self.refresh_btn.setEnabled(False)
            self.pause_btn.setEnabled(True)
            self.stop_btn.setEnabled(True)
            self.retranslate_ui()
        except Exception as exc:
            self.mic_error.emit(str(exc))

    def toggle_pause(self) -> None:
        if not self._recorder.is_recording:
            return
        if self._recorder.is_paused:
            self._recorder.resume()
            self._timer.start()
        else:
            self._recorder.pause()
            self._timer.stop()
        self.retranslate_ui()

    def stop_recording(self) -> None:
        self._timer.stop()
        audio = self._recorder.stop()
        self.record_btn.setEnabled(bool(self._devices))
        self.mic_combo.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.vu_bar.setValue(0)
        self.retranslate_ui()
        if audio.size > 0:
            self.recording_finished.emit(audio)

    def _tick_timer(self) -> None:
        self._elapsed_seconds += 1
        self.rec_time_lbl.setText(format_timestamp_simple(self._elapsed_seconds))

    def _update_vu(self, level: float) -> None:
        self.vu_bar.setValue(int(max(0.0, min(1.0, level)) * 100))
