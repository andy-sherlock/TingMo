"""Hardware capability detection and transcription tier recommendation."""

import ctypes
from functools import lru_cache
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import NamedTuple

from backend.runtime_paths import bundle_root, is_frozen, subprocess_no_window_kwargs

_log = logging.getLogger("hardware_detector")

# Keep the CUDA DLLs outside ctranslate2/: that package eagerly opens every
# DLL in its directory, even for a CPU-only job.
WHISPER_CUDA_DIR = "whisper-cuda"
WHISPER_CUDA_DLLS = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")


def windows_cuda_device_identity() -> tuple[str, ...] | None:
    """检查当前 NVIDIA 设备及驱动身份，不加载 torch，也不在显卡上做运算。"""
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    program_files = Path(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", r"C:\Program Files"))
    locations = (system_root / "System32/nvidia-smi.exe",
                 program_files / "NVIDIA Corporation/NVSMI/nvidia-smi.exe")
    smi = next((path for path in locations if path.is_file()), None)
    if smi is None:
        return None
    try:
        result = subprocess.run(
            [str(smi), "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
            timeout=3, **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
    if result.returncode or not rows:
        return None
    for row in rows:
        fields = [field.strip() for field in row.split(",")]
        if (len(fields) != 3 or not fields[0].isdigit() or not fields[1].startswith("GPU-")
                or not fields[2][:1].isdigit()):
            return None
    return rows


class WhisperRuntime(NamedTuple):
    cpu_ready: bool
    cpu_error: str | None
    cuda_libraries_ready: bool | None
    cuda_error: str | None
    cuda_available: bool


@lru_cache(maxsize=1)
def _detect_nvidia_display() -> bool:
    """Windows PnP can see the PCI adapter even without a working CUDA driver."""
    powershell = (Path(os.environ.get("SystemRoot", r"C:\Windows"))
                  / "System32/WindowsPowerShell/v1.0/powershell.exe")
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command",
             "(Get-CimInstance Win32_VideoController).PNPDeviceID"],
            capture_output=True, text=True, errors="replace", timeout=5,
            **subprocess_no_window_kwargs(),
        )
        return result.returncode == 0 and "VEN_10DE" in result.stdout.upper()
    except (OSError, subprocess.TimeoutExpired) as exc:
        _log.debug("Windows NVIDIA 显卡探测失败：%s", exc)
        return False


@lru_cache(maxsize=1)
def _load_whisper_cuda_dlls():
    if is_frozen():
        directory = bundle_root() / WHISPER_CUDA_DIR
    elif os.environ.get("CUDA_PATH"):
        directory = Path(os.environ["CUDA_PATH"]) / "bin"
    else:
        directory = None
    libraries = []
    for name in WHISPER_CUDA_DLLS:
        path = directory / name if directory is not None else name
        if directory is not None and not path.is_file():
            raise FileNotFoundError(f"缺少 {path}")
        try:
            libraries.append(ctypes.WinDLL(str(path)))
        except OSError as exc:
            raise OSError(f"{name} 无法加载：{exc}") from exc
    # 保留句柄，使 CTranslate2 按 DLL 名称加载时能找到同一份库。
    return tuple(libraries)


def probe_whisper_runtime() -> WhisperRuntime:
    libraries_ready = None
    cuda_error = None
    try:
        import ctranslate2
        from faster_whisper import WhisperModel  # noqa: F401
        if not ctranslate2.get_supported_compute_types("cpu"):
            raise RuntimeError("CTranslate2 没有可用的 CPU 计算类型")
    except Exception as exc:
        return WhisperRuntime(False, str(exc), libraries_ready, None, False)

    if sys.platform == "win32":
        try:
            _load_whisper_cuda_dlls()
            libraries_ready = True
        except OSError as exc:
            return WhisperRuntime(True, None, False, str(exc), False)
    try:
        if not ctranslate2.get_cuda_device_count():
            cuda_error = "CTranslate2 未发现可用的 CUDA 设备"
        elif ctranslate2.get_supported_compute_types("cuda"):
            return WhisperRuntime(True, None, libraries_ready, None, True)
        else:
            cuda_error = "CTranslate2 没有可用的 CUDA 计算类型"
    except Exception as exc:
        cuda_error = str(exc)
    return WhisperRuntime(True, None, libraries_ready, cuda_error, False)


def torch_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception as exc:
        _log.debug("PyTorch CUDA 探测失败：%s", exc)
        return False


TIERS: dict[str, dict] = {
    "fast": {
        "label": "快速",
        "label_en": "Fast",
        "models": ["whisper"],
        "ram_needed_gb": 3,
    },
    "standard": {
        "label": "标准",
        "label_en": "Standard",
        "models": ["whisper", "sensevoice"],
        "ram_needed_gb": 4,
    },
    "precise": {
        "label": "精确",
        "label_en": "Precise",
        "models": ["whisper", "sensevoice", "qwen_asr"],
        "ram_needed_gb": 7,
    },
}

def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _detect_platform() -> str:
    if sys.platform == "darwin":
        return "mac_apple_silicon" if is_apple_silicon() else "mac_intel"
    if sys.platform == "win32":
        return "windows"
    return "linux"


def _detect_ram_gb() -> int | None:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass

    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                return round(int(r.stdout.strip()) / 1e9, 1)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
    elif sys.platform == "linux":
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / 1e6, 1)
        except (FileNotFoundError, ValueError, IndexError):
            pass

    return None


def recommend_tier(ram_gb: int | float | None) -> str:
    if ram_gb is None or ram_gb < 8:
        return "fast"
    if ram_gb < 16:
        return "standard"
    return "precise"


def bundled_whisper_cuda_files_ready() -> bool:
    folder = bundle_root() / WHISPER_CUDA_DIR
    return all((folder / name).is_file() for name in WHISPER_CUDA_DLLS)


def detect_hardware(*, desktop_cuda: bool | None = None) -> dict:
    platform_str = _detect_platform()
    apple_silicon = platform_str == "mac_apple_silicon"
    if desktop_cuda is None:
        torch_cuda = not apple_silicon and torch_cuda_available()
        whisper_cuda = not apple_silicon and probe_whisper_runtime().cuda_available
    else:
        # 桌面后台复用已验证的组件。Whisper 有独立的运行库，无外置 torch 也能用显卡。
        torch_cuda = desktop_cuda
        whisper_cuda = bundled_whisper_cuda_files_ready() and (torch_cuda or bool(windows_cuda_device_identity()))
    nvidia = (whisper_cuda or torch_cuda
              or (platform_str == "windows" and _detect_nvidia_display()))
    gpu_type = "mlx" if apple_silicon else "cuda" if whisper_cuda or torch_cuda else None
    has_gpu = gpu_type is not None
    ram_gb = _detect_ram_gb()
    tier = recommend_tier(ram_gb)

    _log.info(
        "硬件检测: platform=%s gpu=%s gpu_type=%s nvidia=%s whisper_cuda=%s "
        "torch_cuda=%s ram=%.1fGB tier=%s",
        platform_str, has_gpu, gpu_type, nvidia, whisper_cuda, torch_cuda,
        ram_gb if ram_gb is not None else 0, tier,
    )
    return {
        "platform": platform_str,
        "has_gpu": has_gpu,
        "gpu_type": gpu_type,
        "nvidia_detected": nvidia,
        "whisper_cuda_available": whisper_cuda,
        "torch_cuda_available": torch_cuda,
        "ram_gb": ram_gb,
        "recommended_tier": tier,
    }
