"""Audio2Text application entry point."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

if "--self-test" in sys.argv:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.config import APP_NAME, get_models_dir
from src.core.hardware import find_whisper_cli
from src.core.transcriber import Transcriber
from src.core.vocal_separator import VocalSeparator
from src.ui.main_window import MainWindow


def _get_self_test_out_path() -> Path | None:
    if "--self-test-out" in sys.argv:
        idx = sys.argv.index("--self-test-out")
        if idx + 1 < len(sys.argv):
            return Path(sys.argv[idx + 1])
    return None


def run_self_test() -> int:
    """Verify bundled models and Qt UI initialization (used to test the packaged .exe)."""
    out_path = _get_self_test_out_path()

    def write_log(msg: str) -> None:
        print(msg, flush=True)
        if out_path is not None:
            out_path.write_text(msg + "\n", encoding="utf-8")

    try:
        models_dir = get_models_dir()
        for size in ("base", "small", "medium", "large-v3-turbo", "large-v3"):
            model_bin = models_dir / f"ggml-{size}.bin"
            if not model_bin.exists():
                write_log(f"FAIL: Missing ggml-{size}.bin at {model_bin}")
                return 2

        vocal_onnx = models_dir / "Kim_Vocal_2.onnx"
        if not vocal_onnx.exists():
            write_log(f"FAIL: Missing vocal model at {vocal_onnx}")
            return 3

        for backend_name in ("cpu", "vulkan", "cuda"):
            if find_whisper_cli(backend_name) is None:
                write_log(f"FAIL: Missing whisper-cli.exe for backend '{backend_name}'")
                return 4

        transcriber = Transcriber()
        transcriber.resolve_model_path("small")

        separator = VocalSeparator()
        separator.ensure_loaded()

        app = QApplication.instance() or QApplication(sys.argv)
        win = MainWindow()
        win.close()
        write_log("SELF_TEST_OK")
        if sys.stdout is not None:
            sys.stdout.flush()
        if sys.stderr is not None:
            sys.stderr.flush()
        os._exit(0)
    except Exception:
        write_log(f"SELF_TEST_FAIL:\n{traceback.format_exc()}")
        if sys.stdout is not None:
            sys.stdout.flush()
        if sys.stderr is not None:
            sys.stderr.flush()
        os._exit(1)


def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
