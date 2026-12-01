"""Collapsible local transcription history side panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from src.core.history import HistoryEntry, HistoryManager
from src.i18n import Translator


class HistoryPanel(QFrame):
    """Side panel displaying saved transcription history with search, load, and delete."""

    entry_selected = Signal(object)  # HistoryEntry

    def __init__(self, translator: Translator, history_mgr: HistoryManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("HistoryPanel")
        self.tr_mgr = translator
        self.history_mgr = history_mgr
        self._entries: list[HistoryEntry] = []

        self.setMinimumWidth(260)
        self.setMaximumWidth(320)
        self._build_ui()
        self.retranslate_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.title_lbl = QLabel()
        self.title_lbl.setStyleSheet("font-weight: 700; font-size: 11pt;")
        header.addWidget(self.title_lbl)
        header.addStretch(1)
        self.clear_all_btn = QPushButton()
        header.addWidget(self.clear_all_btn)
        layout.addLayout(header)

        self.search_input = QLineEdit()
        layout.addWidget(self.search_input)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        actions = QHBoxLayout()
        self.load_btn = QPushButton()
        self.load_btn.setObjectName("PrimaryBtn")
        self.delete_btn = QPushButton()
        actions.addWidget(self.load_btn, 1)
        actions.addWidget(self.delete_btn)
        layout.addLayout(actions)

        self.search_input.textChanged.connect(self.refresh)
        self.list_widget.itemDoubleClicked.connect(self._on_load_clicked)
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        self.clear_all_btn.clicked.connect(self._on_clear_all)

    def retranslate_ui(self) -> None:
        self.title_lbl.setText(self.tr_mgr.t("history_title"))
        self.search_input.setPlaceholderText(self.tr_mgr.t("history_search"))
        self.load_btn.setText(self.tr_mgr.t("history_load"))
        self.delete_btn.setText(self.tr_mgr.t("history_delete"))
        self.clear_all_btn.setText(self.tr_mgr.t("history_clear_all"))
        self.refresh()

    def refresh(self) -> None:
        self.list_widget.clear()
        self._entries = self.history_mgr.list_entries(self.search_input.text())
        if not self._entries:
            empty = QListWidgetItem(self.tr_mgr.t("history_empty"))
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_widget.addItem(empty)
            self.load_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            return

        self.load_btn.setEnabled(True)
        self.delete_btn.setEnabled(True)
        for entry in self._entries:
            src_label = (
                self.tr_mgr.t("history_source_file")
                if entry.source_type == "file"
                else self.tr_mgr.t("history_source_dictation")
            )
            preview = entry.text.replace("\n", " ")[:48]
            lang_part = f" [{entry.language.upper()}]" if entry.language else ""
            item = QListWidgetItem(f"{entry.source_name}{lang_part}\n{entry.timestamp} · {src_label}\n{preview}")
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            self.list_widget.addItem(item)

    def _selected_entry(self) -> HistoryEntry | None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def _on_load_clicked(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self.entry_selected.emit(entry)

    def _on_delete_clicked(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self.history_mgr.delete_entry(entry.id)
            self.refresh()

    def _on_clear_all(self) -> None:
        if not self._entries:
            return
        reply = QMessageBox.question(
            self,
            self.tr_mgr.t("history_clear_confirm_title"),
            self.tr_mgr.t("history_clear_confirm_msg"),
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.history_mgr.clear_all()
            self.refresh()
