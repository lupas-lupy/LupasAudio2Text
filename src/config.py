"""Application paths and persistent settings management."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


APP_NAME = "Audio2Text"
APP_VERSION = "1.0.0"


def get_resource_path(rel_path: str | Path) -> Path:
    """Resolve a bundled resource path in both PyInstaller and development modes."""
    base = getattr(sys, "_MEIPASS", None)
    if base is not None:
        return Path(base) / rel_path
    return Path(__file__).resolve().parent.parent / rel_path


def get_app_dir() -> Path:
    """Return the directory containing the .exe (frozen) or project root (dev)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Return the models/ folder next to the .exe (with fallback to bundled resource path)."""
    external = get_app_dir() / "models"
    if external.exists():
        return external
    return get_resource_path("models")


def get_backends_dir() -> Path:
    """Return the backends/ folder next to the .exe (with fallback to bundled resource path)."""
    external = get_app_dir() / "backends"
    if external.exists():
        return external
    return get_resource_path("backends")


def get_app_data_dir() -> Path:
    """Return %LOCALAPPDATA%/Audio2Text (or AUDIO2TEXT_DATA_DIR override / temp fallback)."""
    override = os.environ.get("AUDIO2TEXT_DATA_DIR")
    if override:
        app_dir = Path(override)
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
    else:
        base = Path.home() / ".local" / "share"
    app_dir = base / APP_NAME
    try:
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir
    except PermissionError:
        import tempfile

        fallback = Path(tempfile.gettempdir()) / APP_NAME
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def get_models_cache_dir() -> Path:
    """Return directory for optional extra downloaded Whisper models."""
    d = get_app_data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_temp_dir() -> Path:
    """Return a workspace temp directory under %LOCALAPPDATA%/Audio2Text/tmp."""
    d = get_app_data_dir() / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class AppSettings:
    ui_language: str = "auto"  # "auto" | "es" | "en"
    theme: str = "auto"  # "auto" | "light" | "dark"
    transcription_language: str = "auto"  # "auto" | "es" | "en" | ...
    model_size: str = "small"  # "base" | "small" | "medium" | "large-v3-turbo" | "large-v3"
    compute_backend: str = "auto"  # "auto" | "cuda" | "vulkan" | "cpu"
    vad_filter: bool = True
    song_mode: bool = False
    show_timestamps: bool = False
    live_dictation: bool = True
    selected_mic_name: str = ""


class SettingsManager:
    """Loads and persists AppSettings to %LOCALAPPDATA%/Audio2Text/settings.json."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_app_data_dir() / "settings.json")
        self.settings = self._load()

    def _load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            defaults = asdict(AppSettings())
            defaults.update({k: v for k, v in raw.items() if k in defaults})
            return AppSettings(**defaults)
        except Exception:
            return AppSettings()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(asdict(self.settings), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
