"""Export transcriptions to TXT, MD, SRT, VTT, and DOCX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docx import Document


@dataclass
class SegmentItem:
    start: float
    end: float
    text: str


def format_timestamp_simple(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_timestamp_srt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def format_segments_with_timestamps(segments: Iterable[SegmentItem]) -> str:
    lines = []
    for seg in segments:
        txt = seg.text.strip()
        if txt:
            lines.append(f"[{format_timestamp_simple(seg.start)}] {txt}")
    return "\n".join(lines)


def _segments_or_fallback(text: str, segments: list[SegmentItem] | None) -> list[SegmentItem]:
    if segments:
        return [s for s in segments if s.text.strip()]
    clean = text.strip()
    if not clean:
        return []
    return [SegmentItem(start=0.0, end=5.0, text=clean)]


def export_transcription(
    out_path: str | Path,
    text: str,
    segments: list[SegmentItem] | None = None,
    title: str = "Transcription",
    detected_language: str = "",
) -> Path:
    """Export transcription to .txt, .md, .srt, .vtt, or .docx based on file extension."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()

    if ext == ".txt":
        path.write_text(text, encoding="utf-8")
    elif ext == ".md":
        header = f"# {title}\n\n"
        if detected_language:
            header += f"**Language:** {detected_language}\n\n"
        header += "---\n\n"
        path.write_text(header + text + "\n", encoding="utf-8")
    elif ext == ".srt":
        segs = _segments_or_fallback(text, segments)
        blocks = []
        for idx, seg in enumerate(segs, start=1):
            blocks.append(
                f"{idx}\n{format_timestamp_srt(seg.start)} --> {format_timestamp_srt(seg.end)}\n{seg.text.strip()}"
            )
        path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    elif ext == ".vtt":
        segs = _segments_or_fallback(text, segments)
        blocks = ["WEBVTT"]
        for seg in segs:
            blocks.append(
                f"{format_timestamp_vtt(seg.start)} --> {format_timestamp_vtt(seg.end)}\n{seg.text.strip()}"
            )
        path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    elif ext == ".docx":
        doc = Document()
        doc.add_heading(title, level=1)
        if detected_language:
            doc.add_paragraph(f"Language: {detected_language}")
        for paragraph in text.splitlines():
            doc.add_paragraph(paragraph)
        doc.save(str(path))
    else:
        path.write_text(text, encoding="utf-8")

    return path
