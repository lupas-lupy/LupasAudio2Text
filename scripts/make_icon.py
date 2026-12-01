"""Generate assets/app_icon.ico using PySide6 QPainter (no extra image dependencies)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT_DIR / "assets" / "app_icon.ico"


def create_icon() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    size = 256
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Rounded indigo gradient background
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#6366F1"))
    grad.setColorAt(1.0, QColor("#4338CA"))
    painter.setBrush(grad)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(QRectF(12, 12, size - 24, size - 24), 52, 52)

    # Stylized soundwave bars in white
    pen = QPen(QColor("#FFFFFF"))
    pen.setWidth(18)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)

    bars = [
        (72, 102, 154),
        (104, 72, 184),
        (136, 56, 200),
        (168, 82, 174),
        (196, 108, 148),
    ]
    for x, y1, y2 in bars:
        painter.drawLine(x, y1, x, y2)

    painter.end()

    ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    pixmap.save(str(ICON_PATH), "ICO")
    print(f"[OK] Icon generated at {ICON_PATH} ({ICON_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    create_icon()
