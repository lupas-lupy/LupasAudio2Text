"""Local transcription history stored in %LOCALAPPDATA%/Audio2Text/history.json."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from src.config import get_app_data_dir


@dataclass
class HistoryEntry:
    id: str
    timestamp: str
    source_name: str
    source_type: str  # "file" | "dictation"
    language: str
    song_mode: bool
    text: str
    segments: list[dict] = field(default_factory=list)


class HistoryManager:
    """Manages up to 100 local transcription history entries."""

    MAX_ENTRIES = 100

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_app_data_dir() / "history.json")
        self._entries: list[HistoryEntry] = self._load()

    def _load(self) -> list[HistoryEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [HistoryEntry(**item) for item in raw if isinstance(item, dict)]
        except Exception:
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([asdict(e) for e in self._entries], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_entry(
        self,
        source_name: str,
        source_type: str,
        language: str,
        song_mode: bool,
        text: str,
        segments: list[dict] | None = None,
    ) -> HistoryEntry:
        entry = HistoryEntry(
            id=uuid.uuid4().hex[:12],
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
            source_name=source_name,
            source_type=source_type,
            language=language,
            song_mode=song_mode,
            text=text,
            segments=segments or [],
        )
        self._entries.insert(0, entry)
        self._entries = self._entries[: self.MAX_ENTRIES]
        self._save()
        return entry

    def list_entries(self, query: str = "") -> list[HistoryEntry]:
        q = query.strip().lower()
        if not q:
            return list(self._entries)
        return [
            e
            for e in self._entries
            if q in e.source_name.lower() or q in e.text.lower() or q in e.language.lower()
        ]

    def delete_entry(self, entry_id: str) -> None:
        self._entries = [e for e in self._entries if e.id != entry_id]
        self._save()

    def clear_all(self) -> None:
        self._entries = []
        self._save()
