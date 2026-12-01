"""Automated unit & integration tests for Audio2Text."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.core.audio_io import list_audio_tracks, load_audio, save_mp3, save_wav
from src.core.exporter import SegmentItem, export_transcription
from src.core.hardware import detect_available_backends, detect_best_backend
from src.core.history import HistoryManager
from src.core.recorder import resample_to_16k
from src.core.transcriber import Transcriber
from src.core.vocal_separator import VocalSeparator
from src.i18n import Translator, detect_system_language


class TestAudio2Text(unittest.TestCase):
    def test_i18n_and_os_detection(self) -> None:
        detected = detect_system_language()
        self.assertIn(detected, ("es", "en"))

        tr = Translator("es")
        self.assertEqual(tr.t("tab_file"), "Archivo de audio")
        tr.set_language("en")
        self.assertEqual(tr.t("tab_file"), "Audio File")
        tr.set_language("fr")  # Unsupported UI language falls back to EN
        self.assertEqual(tr.language, "en")

    def test_audio_io_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 16000
            t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
            sine = 0.3 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

            wav_path = tmp_dir / "test.wav"
            save_wav(wav_path, sine, sr=sr)
            loaded = load_audio(wav_path, target_sr=sr, mono=True)
            self.assertEqual(loaded.ndim, 1)
            self.assertAlmostEqual(loaded.shape[0], sine.shape[0], delta=50)

            mp3_path = tmp_dir / "test.mp3"
            saved_mp3 = save_mp3(mp3_path, sine, sr=sr)
            self.assertTrue(saved_mp3.exists())
            loaded_mp3 = load_audio(saved_mp3, target_sr=16000, mono=True)
            self.assertGreater(loaded_mp3.shape[0], 7000)

    def test_mp3_with_corrupt_packet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 44100
            t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
            sine = 0.3 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

            mp3_path = tmp_dir / "corrupt.mp3"
            save_mp3(mp3_path, sine, sr=sr)
            raw = mp3_path.read_bytes()
            # Inject invalid frame bytes in the middle and at the end
            mid = len(raw) // 2
            mp3_path.write_bytes(raw[:mid] + (b"\xff\xfb\x90\x00" + b"\x00" * 64) + raw[mid:] + b"JUNKDATA12345")

            loaded = load_audio(mp3_path, target_sr=16000, mono=True)
            self.assertGreater(loaded.shape[0], 3000)

    def test_exporter_all_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            segs = [
                SegmentItem(0.0, 2.5, "Hola mundo."),
                SegmentItem(2.5, 5.0, "Hello world."),
            ]
            text = "Hola mundo. Hello world."

            for ext in (".txt", ".md", ".srt", ".vtt", ".docx"):
                out = export_transcription(tmp_dir / f"out{ext}", text, segs, title="Test", detected_language="ES")
                self.assertTrue(out.exists())
                self.assertGreater(out.stat().st_size, 0)

            srt_content = (tmp_dir / "out.srt").read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:02,500", srt_content)
            vtt_content = (tmp_dir / "out.vtt").read_text(encoding="utf-8")
            self.assertTrue(vtt_content.startswith("WEBVTT"))

    def test_history_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hm = HistoryManager(Path(tmp) / "history.json")
            e1 = hm.add_entry("song.mp3", "file", "es", True, "Letra de prueba")
            self.assertEqual(len(hm.list_entries()), 1)
            self.assertEqual(len(hm.list_entries("letra")), 1)
            self.assertEqual(len(hm.list_entries("inexistente")), 0)
            hm.delete_entry(e1.id)
            self.assertEqual(len(hm.list_entries()), 0)
            hm.add_entry("mic", "dictation", "en", False, "Hello")
            hm.clear_all()
            self.assertEqual(len(hm.list_entries()), 0)

    def test_vocal_separator_offline(self) -> None:
        sep = VocalSeparator()
        sr = 44100
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
        stereo = np.vstack([tone, tone])
        out = sep.separate_array(stereo)
        self.assertEqual(out.shape, stereo.shape)
        self.assertEqual(out.dtype, np.float32)

    def test_hardware_detection(self) -> None:
        avail = detect_available_backends()
        self.assertIn("cuda", avail)
        self.assertIn("vulkan", avail)
        self.assertIn("cpu", avail)
        self.assertTrue(avail["cpu"])
        best = detect_best_backend()
        self.assertIn(best, ("cuda", "vulkan", "cpu"))

    def test_transcriber_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_data_dir = os.environ.get("AUDIO2TEXT_DATA_DIR")
            os.environ["AUDIO2TEXT_DATA_DIR"] = tmp
            try:
                wav_path = Path(tmp) / "silence.wav"
                sr = 16000
                audio = np.zeros(sr, dtype=np.float32)
                save_wav(wav_path, audio, sr=sr)

                tr = Transcriber()
                for size in ("base", "small", "medium", "large-v3-turbo", "large-v3"):
                    p = tr.resolve_model_path(size)
                    self.assertTrue(p.exists(), f"Missing {p}")
                res = tr.transcribe(wav_path, model_size="base", language="es", vad_filter=True, backend="cpu")
                self.assertIsInstance(res.text, str)
                if detect_available_backends().get("vulkan"):
                    res_vk = tr.transcribe(wav_path, model_size="base", language="es", vad_filter=True, backend="vulkan")
                    self.assertIsInstance(res_vk.text, str)
            finally:
                if old_data_dir is None:
                    os.environ.pop("AUDIO2TEXT_DATA_DIR", None)
                else:
                    os.environ["AUDIO2TEXT_DATA_DIR"] = old_data_dir

    def test_recorder_resample_to_16k(self) -> None:
        audio_48k = np.zeros(48000, dtype=np.float32)
        out_48k = resample_to_16k(audio_48k, 48000)
        self.assertEqual(out_48k.dtype, np.float32)
        self.assertEqual(out_48k.shape[0], 16000)

        audio_44k = np.zeros(44100, dtype=np.float32)
        out_44k = resample_to_16k(audio_44k, 44100)
        self.assertEqual(out_44k.dtype, np.float32)
        self.assertAlmostEqual(out_44k.shape[0], 16000, delta=5)

    def test_multitrack_audio_selection(self) -> None:
        import av

        with tempfile.TemporaryDirectory() as tmp:
            mkv_path = Path(tmp) / "dual_audio.mkv"
            sr = 16000
            n_samples = 16000
            t = np.linspace(0, 1.0, n_samples, endpoint=False, dtype=np.float32)
            tone0 = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
            tone1 = (0.3 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)

            with av.open(str(mkv_path), mode="w") as container:
                s0 = container.add_stream("aac", rate=sr, layout="mono")
                s0.metadata["language"] = "spa"
                s1 = container.add_stream("aac", rate=sr, layout="mono")
                s1.metadata["language"] = "eng"

                for stream, tone in ((s0, tone0), (s1, tone1)):
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(tone.reshape(1, -1), dtype=np.float32),
                        format="fltp",
                        layout="mono",
                    )
                    frame.sample_rate = sr
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                for stream in (s0, s1):
                    for pkt in stream.encode(None):
                        container.mux(pkt)

            tracks = list_audio_tracks(mkv_path)
            self.assertEqual(len(tracks), 2)
            self.assertEqual(tracks[0].language, "spa")
            self.assertEqual(tracks[1].language, "eng")

            w0 = load_audio(mkv_path, target_sr=sr, mono=True, audio_stream_index=0)
            w1 = load_audio(mkv_path, target_sr=sr, mono=True, audio_stream_index=1)
            self.assertGreater(w0.size, 8000)
            self.assertGreater(w1.size, 8000)
            # 440 Hz and 880 Hz tones should not be identical
            min_len = min(w0.size, w1.size)
            self.assertGreater(float(np.mean(np.abs(w0[:min_len] - w1[:min_len]))), 0.05)

    def test_ui_smoke_offscreen(self) -> None:
        from PySide6.QtWidgets import QApplication
        from src.ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["AUDIO2TEXT_DATA_DIR"] = tmp
            app = QApplication.instance() or QApplication(sys.argv)
            win = MainWindow()
            win.ui_lang_combo.setCurrentIndex(win.ui_lang_combo.findData("es"))
            self.assertEqual(win.tabs.tabText(0), "Archivo de audio")
            win.ui_lang_combo.setCurrentIndex(win.ui_lang_combo.findData("en"))
            self.assertEqual(win.tabs.tabText(0), "Audio File")
            win._toggle_theme()
            win._toggle_theme()
            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
