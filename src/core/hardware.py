"""Hardware detection for whisper.cpp compute backends (NVIDIA CUDA, Vulkan, CPU)."""

from __future__ import annotations

import ctypes
from pathlib import Path

from src.config import get_backends_dir


def find_whisper_cli(backend: str) -> Path | None:
    """Locate whisper-cli.exe (or main.exe) inside backends/<backend>/."""
    backend_dir = get_backends_dir() / backend
    if not backend_dir.exists():
        return None
    for exe_name in ("whisper-cli.exe", "main.exe"):
        direct = backend_dir / exe_name
        if direct.exists():
            return direct
        nested = list(backend_dir.rglob(exe_name))
        if nested:
            return nested[0]
    return None


def is_cuda_available() -> bool:
    """Return True if the CUDA backend binary exists and an NVIDIA CUDA GPU is accessible."""
    if find_whisper_cli("cuda") is None:
        return False
    try:
        nvcuda = ctypes.WinDLL("nvcuda.dll")
        if nvcuda.cuInit(0) != 0:
            return False
        count = ctypes.c_int(0)
        if nvcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return False
        return count.value > 0
    except Exception:
        return False


def is_vulkan_available() -> bool:
    """Return True if the Vulkan backend binary exists and vulkan-1.dll loads cleanly."""
    if find_whisper_cli("vulkan") is None:
        return False
    try:
        ctypes.WinDLL("vulkan-1.dll")
        return True
    except Exception:
        return False


def is_cpu_available() -> bool:
    """Return True if the CPU backend binary exists."""
    return find_whisper_cli("cpu") is not None


def detect_available_backends() -> dict[str, bool]:
    """Return availability map for cuda, vulkan, and cpu backends."""
    return {
        "cuda": is_cuda_available(),
        "vulkan": is_vulkan_available(),
        "cpu": is_cpu_available(),
    }


def detect_best_backend() -> str:
    """Pick the fastest available backend: cuda > vulkan > cpu."""
    avail = detect_available_backends()
    for name in ("cuda", "vulkan", "cpu"):
        if avail.get(name):
            return name
    return "cpu"


def resolve_backend(preferred: str = "auto") -> str:
    """Resolve 'auto' to the best available backend, or return the user's explicit choice."""
    if not preferred or preferred == "auto":
        return detect_best_backend()
    if preferred in ("cuda", "vulkan", "cpu"):
        return preferred
    return detect_best_backend()
