"""Modern Light and Dark QSS themes with Windows OS theme detection."""

from __future__ import annotations

import sys


def detect_windows_dark_mode() -> bool:
    """Return True if Windows AppsUseLightTheme is 0 (dark mode)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        )
        val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        winreg.CloseKey(key)
        return val == 0
    except Exception:
        return False


def get_stylesheet(dark: bool) -> str:
    if dark:
        p = {
            "bg": "#0F172A",
            "surface": "#1E293B",
            "surface_alt": "#263348",
            "border": "#334155",
            "text": "#F1F5F9",
            "text_muted": "#94A3B8",
            "accent": "#6366F1",
            "accent_hover": "#818CF8",
            "accent_pressed": "#4F46E5",
            "danger": "#EF4444",
            "danger_hover": "#F87171",
            "success": "#10B981",
            "drop_bg": "#172033",
            "drop_border": "#475569",
            "input_bg": "#0B1220",
        }
    else:
        p = {
            "bg": "#F8FAFC",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F5F9",
            "border": "#E2E8F0",
            "text": "#0F172A",
            "text_muted": "#64748B",
            "accent": "#4F46E5",
            "accent_hover": "#4338CA",
            "accent_pressed": "#3730A3",
            "danger": "#DC2626",
            "danger_hover": "#EF4444",
            "success": "#059669",
            "drop_bg": "#F8FAFF",
            "drop_border": "#CBD5E1",
            "input_bg": "#FFFFFF",
        }

    return f"""
    QMainWindow, QWidget#MainContainer {{
        background-color: {p["bg"]};
        color: {p["text"]};
        font-family: "Segoe UI", system-ui, sans-serif;
        font-size: 10pt;
    }}
    QWidget {{
        color: {p["text"]};
        font-family: "Segoe UI", system-ui, sans-serif;
    }}
    QFrame#TopBar, QFrame#Card, QFrame#PlayerCard, QFrame#HistoryPanel {{
        background-color: {p["surface"]};
        border: 1px solid {p["border"]};
        border-radius: 10px;
    }}
    QFrame#DropZone {{
        background-color: {p["drop_bg"]};
        border: 2px dashed {p["drop_border"]};
        border-radius: 12px;
    }}
    QFrame#DropZone[dragActive="true"] {{
        border: 2px dashed {p["accent"]};
        background-color: {p["surface_alt"]};
    }}
    QLabel#TitleLabel {{
        font-size: 14pt;
        font-weight: 700;
        color: {p["text"]};
    }}
    QLabel#MutedLabel {{
        color: {p["text_muted"]};
        font-size: 9pt;
    }}
    QLabel#BadgeLabel {{
        background-color: {p["surface_alt"]};
        border: 1px solid {p["border"]};
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 8.5pt;
        color: {p["text_muted"]};
    }}
    QPushButton {{
        background-color: {p["surface_alt"]};
        color: {p["text"]};
        border: 1px solid {p["border"]};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        border-color: {p["accent"]};
    }}
    QPushButton:disabled {{
        color: {p["text_muted"]};
        opacity: 0.6;
    }}
    QPushButton#PrimaryBtn {{
        background-color: {p["accent"]};
        color: #FFFFFF;
        border: none;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {p["accent_hover"]};
    }}
    QPushButton#PrimaryBtn:pressed {{
        background-color: {p["accent_pressed"]};
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: {p["border"]};
        color: {p["text_muted"]};
    }}
    QPushButton#DangerBtn {{
        background-color: {p["danger"]};
        color: #FFFFFF;
        border: none;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {p["danger_hover"]};
    }}
    QComboBox, QLineEdit {{
        background-color: {p["input_bg"]};
        color: {p["text"]};
        border: 1px solid {p["border"]};
        border-radius: 7px;
        padding: 5px 10px;
        min-height: 24px;
    }}
    QComboBox:hover, QLineEdit:hover {{
        border-color: {p["accent"]};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 22px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p["surface"]};
        color: {p["text"]};
        border: 1px solid {p["border"]};
        selection-background-color: {p["accent"]};
        selection-color: #FFFFFF;
    }}
    QPlainTextEdit {{
        background-color: {p["input_bg"]};
        color: {p["text"]};
        border: 1px solid {p["border"]};
        border-radius: 10px;
        padding: 12px;
        font-size: 10.5pt;
        line-height: 1.5;
    }}
    QListWidget {{
        background-color: {p["input_bg"]};
        color: {p["text"]};
        border: 1px solid {p["border"]};
        border-radius: 8px;
        padding: 4px;
    }}
    QListWidget::item {{
        border-radius: 6px;
        padding: 6px 8px;
        margin: 2px 0;
    }}
    QListWidget::item:selected {{
        background-color: {p["surface_alt"]};
        color: {p["text"]};
        border: 1px solid {p["accent"]};
    }}
    QTabWidget::pane {{
        border: 1px solid {p["border"]};
        border-radius: 10px;
        background-color: {p["surface"]};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {p["surface_alt"]};
        color: {p["text_muted"]};
        border: 1px solid {p["border"]};
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 8px 18px;
        margin-right: 4px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {p["surface"]};
        color: {p["accent"]};
        border-bottom: 2px solid {p["accent"]};
    }}
    QProgressBar {{
        background-color: {p["surface_alt"]};
        border: 1px solid {p["border"]};
        border-radius: 6px;
        text-align: center;
        height: 10px;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background-color: {p["accent"]};
        border-radius: 5px;
    }}
    QProgressBar#VuMeter::chunk {{
        background-color: {p["success"]};
        border-radius: 5px;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background: {p["surface_alt"]};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p["accent"]};
        width: 14px;
        height: 14px;
        margin: -4px 0;
        border-radius: 7px;
    }}
    QCheckBox {{
        spacing: 8px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p["border"]};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
