"""Mini audio player widget with Original/Vocals toggle and Save Vocals button."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
)

from src.config import get_temp_dir
from src.core.audio_io import ensure_playable_wav, load_audio, save_mp3, save_wav
from src.core.exporter import format_timestamp_simple
from src.i18n import Translator


class MiniPlayerWidget(QFrame):
    """Compact audio player for reviewing original audio or isolated vocals."""

    def __init__(self, translator: Translator, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("PlayerCard")
        self.tr_mgr = translator

        self._original_path: Path | None = None
        self._vocals_path: Path | None = None
        self._original_stream_index: int = 0
        self._playing_vocals = False
        self._is_seeking = False

        self._player = QMediaPlayer(self)
        self._audio_out = QAudioOutput(self)
        self._audio_out.setVolume(0.9)
        self._player.setAudioOutput(self._audio_out)

        self._build_ui()
        self._connect_signals()
        self.retranslate_ui()
        self.setVisible(False)

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        self.play_btn = QPushButton()
        self.play_btn.setMinimumWidth(90)
        layout.addWidget(self.play_btn)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        layout.addWidget(self.slider, 1)

        self.time_lbl = QLabel("00:00 / 00:00")
        self.time_lbl.setObjectName("MutedLabel")
        layout.addWidget(self.time_lbl)

        self.track_toggle_btn = QPushButton()
        self.track_toggle_btn.setCheckable(True)
        self.track_toggle_btn.setVisible(False)
        layout.addWidget(self.track_toggle_btn)

        self.save_vocals_btn = QPushButton()
        self.save_vocals_btn.setVisible(False)
        layout.addWidget(self.save_vocals_btn)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self._toggle_play)
        self.track_toggle_btn.clicked.connect(self._toggle_track)
        self.save_vocals_btn.clicked.connect(self._save_vocals)

        self.slider.sliderPressed.connect(lambda: setattr(self, "_is_seeking", True))
        self.slider.sliderReleased.connect(self._on_seek_released)

        self._player.positionChanged.connect(self._on_position_changed)
        self._player.durationChanged.connect(self._on_duration_changed)
        self._player.playbackStateChanged.connect(self._update_play_button)

    def retranslate_ui(self) -> None:
        self._update_play_button()
        self.track_toggle_btn.setText(
            self.tr_mgr.t("player_vocals") if self._playing_vocals else self.tr_mgr.t("player_original")
        )
        self.save_vocals_btn.setText(self.tr_mgr.t("player_save_vocals"))

    def release_media(self) -> None:
        """Stop playback and release file handles so Windows does not lock temp WAVs."""
        self._player.stop()
        self._player.setSource(QUrl())

    def load_audio_files(
        self,
        original_path: Path | None,
        vocals_path: Path | None = None,
        audio_stream_index: int = 0,
    ) -> None:
        self.release_media()
        self._original_path = original_path
        self._vocals_path = vocals_path
        self._original_stream_index = audio_stream_index
        self._playing_vocals = vocals_path is not None

        has_any = original_path is not None or vocals_path is not None
        self.setVisible(has_any)
        if not has_any:
            return

        has_both = original_path is not None and vocals_path is not None
        self.track_toggle_btn.setVisible(has_both)
        self.track_toggle_btn.setChecked(self._playing_vocals)
        self.save_vocals_btn.setVisible(vocals_path is not None and vocals_path.exists())
        self.retranslate_ui()
        self._load_active_source()

    def _load_active_source(self) -> None:
        self.release_media()
        target = self._vocals_path if (self._playing_vocals and self._vocals_path) else self._original_path
        if target is None or not target.exists():
            return
        stream_idx = 0 if (self._playing_vocals and self._vocals_path) else self._original_stream_index
        try:
            playable = ensure_playable_wav(target, get_temp_dir(), audio_stream_index=stream_idx)
            self._player.setSource(QUrl.fromLocalFile(str(playable.resolve())))
        except Exception:
            self._player.setSource(QUrl.fromLocalFile(str(target.resolve())))

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _toggle_track(self) -> None:
        pos = self._player.position()
        was_playing = self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self._playing_vocals = not self._playing_vocals
        self.track_toggle_btn.setChecked(self._playing_vocals)
        self.retranslate_ui()
        self._load_active_source()
        self._player.setPosition(pos)
        if was_playing:
            self._player.play()

    def _on_seek_released(self) -> None:
        self._is_seeking = False
        self._player.setPosition(self.slider.value())

    def _on_position_changed(self, pos_ms: int) -> None:
        if not self._is_seeking:
            self.slider.setValue(pos_ms)
        dur_ms = max(0, self._player.duration())
        self.time_lbl.setText(
            f"{format_timestamp_simple(pos_ms / 1000.0)} / {format_timestamp_simple(dur_ms / 1000.0)}"
        )

    def _on_duration_changed(self, dur_ms: int) -> None:
        self.slider.setRange(0, max(0, dur_ms))

    def _update_play_button(self) -> None:
        playing = self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.play_btn.setText(self.tr_mgr.t("player_pause") if playing else self.tr_mgr.t("player_play"))

    def _save_vocals(self) -> None:
        if not self._vocals_path or not self._vocals_path.exists():
            return
        default_name = self._vocals_path.stem + ".wav"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            self.tr_mgr.t("player_save_vocals_title"),
            default_name,
            "WAV (*.wav);;MP3 (*.mp3)",
        )
        if not dest:
            return
        dest_path = Path(dest)
        try:
            audio = load_audio(self._vocals_path, target_sr=44100, mono=False)
            if dest_path.suffix.lower() == ".mp3":
                saved = save_mp3(dest_path, audio, sr=44100)
            else:
                saved = save_wav(dest_path, audio, sr=44100)
            QMessageBox.information(
                self,
                self.tr_mgr.t("app_title"),
                self.tr_mgr.t("player_vocals_saved", path=str(saved)),
            )
        except Exception as exc:
            QMessageBox.critical(self, self.tr_mgr.t("error_title"), str(exc))
