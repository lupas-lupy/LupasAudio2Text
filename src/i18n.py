"""Internationalization (ES / EN) with Windows OS language auto-detection."""

from __future__ import annotations

import ctypes
import locale
import sys

TRANSLATIONS: dict[str, dict[str, str]] = {
    "es": {
        "app_title": "Audio2Text",
        "app_subtitle": "Transcripción de audio y voz offline",
        "history_btn": "Historial",
        "language_label": "Idioma del audio:",
        "model_label": "Modelo:",
        "backend_label": "Motor:",
        "backend_auto": "Auto ({best})",
        "backend_cuda": "NVIDIA (CUDA)",
        "backend_vulkan": "Vulkan (GPU)",
        "backend_cpu": "CPU",
        "ui_lang_label": "Interfaz:",
        "theme_light": "Claro",
        "theme_dark": "Oscuro",
        "theme_tooltip": "Cambiar tema claro/oscuro",
        # Tabs
        "tab_file": "Archivo de audio",
        "tab_dictation": "Dictado por voz",
        # Transcription languages
        "lang_auto": "Detectar automáticamente",
        "lang_es": "Castellano",
        "lang_en": "Inglés",
        "lang_fr": "Francés",
        "lang_de": "Alemán",
        "lang_pt": "Portugués",
        "lang_it": "Italiano",
        "lang_ca": "Catalán",
        "lang_ja": "Japonés",
        "lang_zh": "Chino",
        # Models
        "model_small": "Equilibrado (Small · Offline)",
        "model_base": "Rápido (Base · Offline)",
        "model_medium": "Alta precisión (Medium · Offline)",
        "model_large_v3_turbo": "Muy alta precisión (Large-v3-turbo · Offline)",
        "model_large_v3": "Máxima precisión (Large-v3 · Offline · Lento)",
        # File tab
        "drop_title": "Arrastra aquí tus archivos de audio o vídeo",
        "drop_subtitle": "Soporta WAV, MP3, OGG, M4A, FLAC, OPUS, MP4, MKV...",
        "select_files_btn": "Seleccionar archivos",
        "clear_queue_btn": "Limpiar cola",
        "queue_empty": "No hay archivos en cola",
        "song_mode_cb": "Modo canción (extraer solo la voz)",
        "song_mode_tip": "Separa la voz de la música de fondo antes de transcribir (ideal para canciones o vídeos con música)",
        "vad_cb": "Filtrar silencios (VAD)",
        "vad_tip": "Omite silencios largos para acelerar la transcripción y evitar texto inventado",
        "transcribe_btn": "Transcribir",
        "cancel_btn": "Cancelar",
        "remove_file_tip": "Quitar de la cola",
        "status_pending": "Pendiente",
        "status_separating": "Aislando voz...",
        "status_transcribing": "Transcribiendo...",
        "status_done": "Completado",
        "status_error": "Error",
        "status_cancelled": "Cancelado",
        # Dictation tab
        "mic_label": "Micrófono:",
        "mic_refresh_tip": "Actualizar lista de micrófonos",
        "no_mics_found": "No se encontraron micrófonos",
        "level_label": "Nivel:",
        "record_btn": "Grabar",
        "pause_btn": "Pausar",
        "resume_btn": "Reanudar",
        "stop_btn": "Detener",
        "live_dictation_cb": "Transcripción progresiva en vivo",
        "live_dictation_tip": "Transcribe cada frase automáticamente al hacer una pausa al hablar",
        "dictation_ready": "Listo para grabar",
        "dictation_recording": "Grabando...",
        "dictation_paused": "En pausa",
        "dictation_processing": "Procesando dictado final...",
        # Player
        "player_play": "Reproducir",
        "player_pause": "Pausar",
        "player_original": "Original",
        "player_vocals": "Solo voz",
        "player_save_vocals": "Guardar voz",
        "player_save_vocals_title": "Guardar pista vocal aislada",
        "player_vocals_saved": "Pista vocal guardada en {path}",
        # Output panel
        "output_title": "Transcripción",
        "timestamps_cb": "Mostrar marcas de tiempo",
        "words_chars": "{words} palabras · {chars} caracteres",
        "detected_lang_badge": "Idioma: {lang} ({prob}%)",
        "copy_btn": "Copiar",
        "copied_status": "Texto copiado al portapapeles",
        "save_btn": "Guardar como...",
        "clear_text_btn": "Limpiar",
        "output_placeholder": "Aquí aparecerá la transcripción. Puedes editar el texto antes de guardarlo...",
        "save_dialog_title": "Guardar transcripción",
        "save_success": "Archivo guardado en {path}",
        "save_error": "No se pudo guardar el archivo: {err}",
        # History panel
        "history_title": "Historial",
        "history_search": "Buscar en historial...",
        "history_empty": "Aún no hay transcripciones guardadas",
        "history_load": "Cargar",
        "history_delete": "Eliminar",
        "history_clear_all": "Borrar todo",
        "history_clear_confirm_title": "Borrar historial",
        "history_clear_confirm_msg": "¿Seguro que quieres eliminar todo el historial?",
        "history_source_file": "Archivo",
        "history_source_dictation": "Dictado",
        # Status / Errors
        "status_ready": "Listo",
        "status_loading_model": "Cargando modelo {model}...",
        "status_separating_progress": "Aislando voz ({pct}%)...",
        "status_transcribing_progress": "Transcribiendo ({pct}%)...",
        "status_completed": "Transcripción completada",
        "status_cancelled_msg": "Operación cancelada",
        "error_title": "Error",
        "error_no_files": "Añade al menos un archivo de audio primero.",
        "error_mic_open": "No se pudo abrir el micrófono: {err}",
        "error_transcription": "Error durante la transcripción: {err}",
        "file_dialog_title": "Seleccionar archivos de audio o vídeo",
        "file_dialog_filter": "Audio y Vídeo (*.wav *.mp3 *.ogg *.m4a *.flac *.opus *.aac *.wma *.mp4 *.mkv *.webm *.mov);;Todos los archivos (*.*)",
        "save_filters": "Texto plano (*.txt);;Subtítulos SubRip (*.srt);;Subtítulos WebVTT (*.vtt);;Documento Word (*.docx);;Markdown (*.md)",
        # Audio track selection
        "track_dialog_title": "Seleccionar pista de audio",
        "track_dialog_prompt": "El archivo «{name}» tiene varias pistas de audio. Elige la que quieres transcribir:",
        "track_label": "Pista {num}",
        "track_unknown_lang": "Idioma desconocido",
        "ok_btn": "Aceptar",
    },
    "en": {
        "app_title": "Audio2Text",
        "app_subtitle": "Offline audio & voice transcription",
        "history_btn": "History",
        "language_label": "Audio language:",
        "model_label": "Model:",
        "backend_label": "Engine:",
        "backend_auto": "Auto ({best})",
        "backend_cuda": "NVIDIA (CUDA)",
        "backend_vulkan": "Vulkan (GPU)",
        "backend_cpu": "CPU",
        "ui_lang_label": "UI:",
        "theme_light": "Light",
        "theme_dark": "Dark",
        "theme_tooltip": "Toggle light/dark theme",
        # Tabs
        "tab_file": "Audio File",
        "tab_dictation": "Voice Dictation",
        # Transcription languages
        "lang_auto": "Auto-detect",
        "lang_es": "Spanish",
        "lang_en": "English",
        "lang_fr": "French",
        "lang_de": "German",
        "lang_pt": "Portuguese",
        "lang_it": "Italian",
        "lang_ca": "Catalan",
        "lang_ja": "Japanese",
        "lang_zh": "Chinese",
        # Models
        "model_small": "Balanced (Small · Offline)",
        "model_base": "Fast (Base · Offline)",
        "model_medium": "High Accuracy (Medium · Offline)",
        "model_large_v3_turbo": "Very High Accuracy (Large-v3-turbo · Offline)",
        "model_large_v3": "Max Accuracy (Large-v3 · Offline · Slow)",
        # File tab
        "drop_title": "Drag & drop your audio or video files here",
        "drop_subtitle": "Supports WAV, MP3, OGG, M4A, FLAC, OPUS, MP4, MKV...",
        "select_files_btn": "Browse files",
        "clear_queue_btn": "Clear queue",
        "queue_empty": "No files in queue",
        "song_mode_cb": "Song mode (extract vocals only)",
        "song_mode_tip": "Separates vocals from background music before transcribing (ideal for songs or videos with music)",
        "vad_cb": "Silence filter (VAD)",
        "vad_tip": "Skips long silences to speed up transcription and prevent hallucinations",
        "transcribe_btn": "Transcribe",
        "cancel_btn": "Cancel",
        "remove_file_tip": "Remove from queue",
        "status_pending": "Pending",
        "status_separating": "Isolating vocals...",
        "status_transcribing": "Transcribing...",
        "status_done": "Done",
        "status_error": "Error",
        "status_cancelled": "Cancelled",
        # Dictation tab
        "mic_label": "Microphone:",
        "mic_refresh_tip": "Refresh microphone list",
        "no_mics_found": "No microphones found",
        "level_label": "Level:",
        "record_btn": "Record",
        "pause_btn": "Pause",
        "resume_btn": "Resume",
        "stop_btn": "Stop",
        "live_dictation_cb": "Live progressive transcription",
        "live_dictation_tip": "Automatically transcribes each phrase when you pause speaking",
        "dictation_ready": "Ready to record",
        "dictation_recording": "Recording...",
        "dictation_paused": "Paused",
        "dictation_processing": "Processing final dictation...",
        # Player
        "player_play": "Play",
        "player_pause": "Pause",
        "player_original": "Original",
        "player_vocals": "Vocals only",
        "player_save_vocals": "Save vocals",
        "player_save_vocals_title": "Save isolated vocal track",
        "player_vocals_saved": "Vocal track saved to {path}",
        # Output panel
        "output_title": "Transcription",
        "timestamps_cb": "Show timestamps",
        "words_chars": "{words} words · {chars} chars",
        "detected_lang_badge": "Language: {lang} ({prob}%)",
        "copy_btn": "Copy",
        "copied_status": "Text copied to clipboard",
        "save_btn": "Save as...",
        "clear_text_btn": "Clear",
        "output_placeholder": "Transcription will appear here. You can edit the text before saving...",
        "save_dialog_title": "Save transcription",
        "save_success": "File saved to {path}",
        "save_error": "Could not save file: {err}",
        # History panel
        "history_title": "History",
        "history_search": "Search history...",
        "history_empty": "No saved transcriptions yet",
        "history_load": "Load",
        "history_delete": "Delete",
        "history_clear_all": "Clear all",
        "history_clear_confirm_title": "Clear history",
        "history_clear_confirm_msg": "Are you sure you want to delete all history entries?",
        "history_source_file": "File",
        "history_source_dictation": "Dictation",
        # Status / Errors
        "status_ready": "Ready",
        "status_loading_model": "Loading {model} model...",
        "status_separating_progress": "Isolating vocals ({pct}%)...",
        "status_transcribing_progress": "Transcribing ({pct}%)...",
        "status_completed": "Transcription completed",
        "status_cancelled_msg": "Operation cancelled",
        "error_title": "Error",
        "error_no_files": "Please add at least one audio file first.",
        "error_mic_open": "Could not open microphone: {err}",
        "error_transcription": "Transcription error: {err}",
        "file_dialog_title": "Select audio or video files",
        "file_dialog_filter": "Audio & Video (*.wav *.mp3 *.ogg *.m4a *.flac *.opus *.aac *.wma *.mp4 *.mkv *.webm *.mov);;All files (*.*)",
        "save_filters": "Plain text (*.txt);;SubRip Subtitles (*.srt);;WebVTT Subtitles (*.vtt);;Word Document (*.docx);;Markdown (*.md)",
        # Audio track selection
        "track_dialog_title": "Select audio track",
        "track_dialog_prompt": "The file \"{name}\" has multiple audio tracks. Choose which one to transcribe:",
        "track_label": "Track {num}",
        "track_unknown_lang": "Unknown language",
        "ok_btn": "OK",
    },
}


TRACK_LANG_NAMES: dict[str, dict[str, str]] = {
    "es": {
        "es": "Castellano",
        "spa": "Castellano",
        "en": "Inglés",
        "eng": "Inglés",
        "fr": "Francés",
        "fra": "Francés",
        "fre": "Francés",
        "de": "Alemán",
        "deu": "Alemán",
        "ger": "Alemán",
        "pt": "Portugués",
        "por": "Portugués",
        "it": "Italiano",
        "ita": "Italiano",
        "ca": "Catalán",
        "cat": "Catalán",
        "ja": "Japonés",
        "jpn": "Japonés",
        "zh": "Chino",
        "zho": "Chino",
        "chi": "Chino",
        "ru": "Ruso",
        "rus": "Ruso",
        "ko": "Coreano",
        "kor": "Coreano",
        "ar": "Árabe",
        "ara": "Árabe",
    },
    "en": {
        "es": "Spanish",
        "spa": "Spanish",
        "en": "English",
        "eng": "English",
        "fr": "French",
        "fra": "French",
        "fre": "French",
        "de": "German",
        "deu": "German",
        "ger": "German",
        "pt": "Portuguese",
        "por": "Portuguese",
        "it": "Italian",
        "ita": "Italian",
        "ca": "Catalan",
        "cat": "Catalan",
        "ja": "Japanese",
        "jpn": "Japanese",
        "zh": "Chinese",
        "zho": "Chinese",
        "chi": "Chinese",
        "ru": "Russian",
        "rus": "Russian",
        "ko": "Korean",
        "kor": "Korean",
        "ar": "Arabic",
        "ara": "Arabic",
    },
}


def format_track_language(code: str, ui_lang: str, unknown_label: str) -> str:
    """Format an ISO 639-1/639-2 track language code into a human-readable label."""
    clean = (code or "").strip().lower()
    if not clean or clean == "und":
        return unknown_label
    base = clean.split("-")[0].split("_")[0]
    table = TRACK_LANG_NAMES.get(ui_lang, TRACK_LANG_NAMES["en"])
    name = table.get(clean) or table.get(base)
    if name:
        return f"{name} ({code})"
    return code.upper()


def detect_system_language() -> str:
    """Detect OS UI language: 'es' for Spanish, 'en' for English or any other language."""
    if sys.platform == "win32":
        try:
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            primary_lang = lang_id & 0x3FF
            if primary_lang == 0x0A:  # LANG_SPANISH
                return "es"
            if primary_lang == 0x09:  # LANG_ENGLISH
                return "en"
            return "en"
        except Exception:
            pass

    try:
        loc, _ = locale.getdefaultlocale()
        if loc and loc.lower().startswith("es"):
            return "es"
    except Exception:
        pass
    return "en"


class Translator:
    """Simple runtime translator supporting ES and EN."""

    def __init__(self, language: str = "auto") -> None:
        self.language = detect_system_language() if language == "auto" else language
        if self.language not in TRANSLATIONS:
            self.language = "en"

    def set_language(self, language: str) -> None:
        resolved = detect_system_language() if language == "auto" else language
        self.language = resolved if resolved in TRANSLATIONS else "en"

    def t(self, key: str, **kwargs: object) -> str:
        table = TRANSLATIONS.get(self.language, TRANSLATIONS["en"])
        text = table.get(key) or TRANSLATIONS["en"].get(key) or key
        if kwargs:
            try:
                return text.format(**kwargs)
            except Exception:
                return text
        return text
