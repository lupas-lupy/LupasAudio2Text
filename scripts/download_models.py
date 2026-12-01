"""Download GGML Whisper models, Kim_Vocal_2.onnx, and whisper.cpp Windows backends (CPU, Vulkan, CUDA)."""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
BACKENDS_DIR = ROOT_DIR / "backends"
VOCAL_MODEL_PATH = MODELS_DIR / "Kim_Vocal_2.onnx"

GGML_MODELS = {
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    "medium": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
    "large-v3-turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
    "large-v3": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
}

BACKEND_ZIPS = {
    "cpu": "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-x64.zip",
    "vulkan": "https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin/releases/download/v1.0.0/whisper.cpp-windows-vulkan.zip",
    "cuda": "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-win-cuda-12.4.0-x64.zip",
}

KIM_VOCAL_URLS = [
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
    "https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx",
]


def _download_file(url: str, dest: Path, label: str, min_bytes: int = 1_000_000) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[OK] {label} already present ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    def hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        if block_num % 400 == 0 or downloaded >= total_size:
            pct = downloaded * 100.0 / total_size
            print(
                f"  {label}: {pct:5.1f}% ({downloaded / (1024 * 1024):.1f} / {total_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )

    print(f"Downloading {label} from {url} ...")
    try:
        urllib.request.urlretrieve(url, str(tmp_path), reporthook=hook)
        if not tmp_path.exists() or tmp_path.stat().st_size < min_bytes:
            raise RuntimeError(f"Downloaded file {tmp_path} is too small or missing")
        os.replace(tmp_path, dest)
        print(f"[OK] {label} downloaded ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _find_cli_in_dir(root: Path) -> Path | None:
    for name in ("whisper-cli.exe", "main.exe"):
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    return None


def download_backend(name: str, url: str) -> None:
    target_dir = BACKENDS_DIR / name
    existing = _find_cli_in_dir(target_dir) if target_dir.exists() else None
    if existing is not None:
        print(f"[OK] Backend '{name}' already present ({existing})")
        return

    BACKENDS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = BACKENDS_DIR / f"{name}.zip"
    _download_file(url, zip_path, f"backend-{name}", min_bytes=500_000)

    extract_tmp = BACKENDS_DIR / f"_extract_{name}"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp, ignore_errors=True)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {zip_path.name} into {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_tmp)

    cli = _find_cli_in_dir(extract_tmp)
    if cli is None:
        raise RuntimeError(f"Could not find whisper-cli.exe or main.exe inside {zip_path.name}")

    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    # Move the folder containing whisper-cli.exe directly to backends/<name>/
    shutil.move(str(cli.parent), str(target_dir))
    shutil.rmtree(extract_tmp, ignore_errors=True)
    zip_path.unlink(missing_ok=True)
    print(f"[OK] Backend '{name}' ready at {target_dir}")


def download_kim_vocal() -> None:
    if VOCAL_MODEL_PATH.exists() and VOCAL_MODEL_PATH.stat().st_size > 10_000_000:
        print(f"[OK] Kim_Vocal_2.onnx already present ({VOCAL_MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB)")
        return
    last_err: Exception | None = None
    for url in KIM_VOCAL_URLS:
        try:
            _download_file(url, VOCAL_MODEL_PATH, "Kim_Vocal_2.onnx", min_bytes=10_000_000)
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download Kim_Vocal_2.onnx: {last_err}")


def cleanup_legacy_ct2_models() -> None:
    for legacy in MODELS_DIR.glob("whisper-*"):
        if legacy.is_dir():
            print(f"Removing legacy CTranslate2 folder {legacy} ...")
            shutil.rmtree(legacy, ignore_errors=True)


def main() -> int:
    cleanup_legacy_ct2_models()
    for size, url in GGML_MODELS.items():
        _download_file(url, MODELS_DIR / f"ggml-{size}.bin", f"ggml-{size}.bin", min_bytes=20_000_000)
    download_kim_vocal()
    for name, url in BACKEND_ZIPS.items():
        download_backend(name, url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
