"""Build standalone Windows executable dist/Audio2Text.exe with external models and whisper.cpp backends."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _sync_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dst)


def sync_models_to_dist(dist_models_dir: Path) -> None:
    src_models_dir = ROOT_DIR / "models"
    dist_models_dir.mkdir(parents=True, exist_ok=True)

    # Remove obsolete CTranslate2 folders in dist/models/
    for legacy in dist_models_dir.glob("whisper-*"):
        if legacy.is_dir():
            shutil.rmtree(legacy, ignore_errors=True)

    for size in ("base", "small", "medium", "large-v3-turbo", "large-v3"):
        src_bin = src_models_dir / f"ggml-{size}.bin"
        if not src_bin.exists():
            raise FileNotFoundError(f"Missing GGML model at {src_bin}")
        _sync_file(src_bin, dist_models_dir / f"ggml-{size}.bin")

    vocal_onnx = src_models_dir / "Kim_Vocal_2.onnx"
    if not vocal_onnx.exists():
        raise FileNotFoundError(f"Missing Vocal model at {vocal_onnx}")
    _sync_file(vocal_onnx, dist_models_dir / "Kim_Vocal_2.onnx")


def sync_backends_to_dist(dist_backends_dir: Path) -> None:
    src_backends_dir = ROOT_DIR / "backends"
    for name in ("cpu", "vulkan", "cuda"):
        src_dir = src_backends_dir / name
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing whisper.cpp backend folder at {src_dir}")
        dst_dir = dist_backends_dir / name
        for item in src_dir.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src_dir)
                _sync_file(item, dst_dir / rel)


def _choose_output_dir() -> Path:
    dist_dir = ROOT_DIR / "dist"
    exe_path = dist_dir / "Audio2Text.exe"
    if exe_path.exists():
        try:
            exe_path.unlink()
        except PermissionError:
            release_dir = ROOT_DIR / "release"
            print(f"[INFO] {exe_path} is currently in use; building to {release_dir} instead.")
            return release_dir
    return dist_dir


def main() -> int:
    icon_path = ROOT_DIR / "assets" / "app_icon.ico"
    if not icon_path.exists():
        raise FileNotFoundError(f"Missing icon at {icon_path}")

    out_dir = _choose_output_dir()

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--windowed",
        "--noupx",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(out_dir),
        "--name",
        "Audio2Text",
        "--icon",
        str(icon_path),
        "--add-data",
        f"{icon_path};assets",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "_sounddevice_data",
        "--collect-all",
        "av",
        "--hidden-import",
        "scipy.signal",
        "--hidden-import",
        "scipy.io.wavfile",
        str(ROOT_DIR / "main.py"),
    ]

    print("Running PyInstaller (whisper.cpp external backends & models):")
    print(" ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        return res.returncode

    exe_path = out_dir / "Audio2Text.exe"
    if not exe_path.exists():
        print(f"ERROR: {exe_path} was not created!", file=sys.stderr)
        return 1

    dist_models_dir = out_dir / "models"
    print(f"Syncing AI models into {dist_models_dir} ...")
    sync_models_to_dist(dist_models_dir)

    dist_backends_dir = out_dir / "backends"
    print(f"Syncing whisper.cpp backends into {dist_backends_dir} ...")
    sync_backends_to_dist(dist_backends_dir)

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Built {exe_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
