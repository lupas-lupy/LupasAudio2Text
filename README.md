# Audio2Text

Aplicación de escritorio para Windows (desarrollada en Python con **PySide6** y **whisper.cpp**) que permite transcribir archivos de audio/vídeo y realizar dictado en vivo de forma **100 % local**, sin enviar datos a la nube.

---

## Características principales

- **Transcripción de archivos de audio y vídeo**: soporta `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`, `.opus`, `.aac`, `.wma`, `.mp4`, `.mkv`, `.webm` y `.mov` (con selección de pista de audio cuando el archivo contiene varias).
- **Dictado en vivo**: grabación y transcripción directa desde el micrófono.
- **Modo canción (separación vocal)**: usa el modelo `Kim_Vocal_2.onnx` para separar la voz de la música de fondo antes de transcribir.
- **Múltiples modelos Whisper (GGML)**: `base`, `small`, `medium`, `large-v3-turbo` y `large-v3`.
- **Aceleración por hardware**: soporte automático o manual para **CUDA**, **Vulkan** y **CPU** mediante binarios de `whisper.cpp`.
- **Opciones de transcripción**: filtro de actividad de voz (VAD), marcas de tiempo e historial de transcripciones.
- **Exportación**: guarda los resultados en **TXT**, **MD**, **SRT**, **VTT** y **DOCX**.
- **Interfaz**: tema claro/oscuro/automático e idioma español/inglés.

---

## Requisitos previos

- **Windows** (64 bits)
- **Python 3.12** instalado y añadido al `PATH`
- **Git**

---

## 1. Descargar el repositorio e instalar dependencias

Clona el repositorio, entra en la carpeta del proyecto, crea un entorno virtual e instala las dependencias:

```powershell
git clone https://github.com/lupas-lupy/LupasAudio2Text
cd Audio2Text

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## 2. Descargar los modelos y los backends

Por su tamaño, las carpetas `models/` y `backends/` no se incluyen en el repositorio. Para descargarlas automáticamente, ejecuta:

```powershell
python scripts/download_models.py
```

Este script descargará:
- **`models/`**: los modelos GGML de Whisper (`ggml-base.bin`, `ggml-small.bin`, `ggml-medium.bin`, `ggml-large-v3-turbo.bin`, `ggml-large-v3.bin`) y el modelo de separación vocal (`Kim_Vocal_2.onnx`).
- **`backends/`**: los ejecutables y librerías de `whisper.cpp` para Windows en sus variantes `cpu/`, `vulkan/` y `cuda/`.

> **Nota:** La descarga completa ocupa varios gigabytes, por lo que puede tardar unos minutos dependiendo de tu conexión.

---

## 3. Ejecutar en modo desarrollo

Con el entorno virtual activado y los modelos/backends descargados:

```powershell
python main.py
```

---

## 4. Compilar el ejecutable en `dist/`

Para generar el ejecutable portable de Windows (`dist/Audio2Text.exe`) junto con las carpetas `dist/models/` y `dist/backends/`:

```powershell
python build_exe.py
```

El script ejecuta **PyInstaller** y sincroniza automáticamente los modelos y backends necesarios dentro de `dist/`.

> Si `dist/Audio2Text.exe` se encuentra en uso en ese momento, el compilador generará la compilación en la carpeta `release/` como alternativa.
