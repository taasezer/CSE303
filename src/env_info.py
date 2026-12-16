"""Collect and persist hardware, OS, Python, CUDA, and library environment metadata."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch

from src.config import ENV_INFO_PATH

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore[assignment]
    _PYNVML_AVAILABLE = False


def _get_windows_cpu_name() -> str:
    """Retrieve human-readable CPU brand string on Windows via registry, with fallback."""
    if platform.system() == "Windows":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _get_package_version(dist_name: str) -> str | None:
    """Return installed distribution version via importlib.metadata, or None if missing."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment_info() -> dict[str, Any]:
    """Collect hardware, OS, Python, CUDA, NVML, and library version metadata."""
    vm = psutil.virtual_memory()
    cpu_freq = psutil.cpu_freq()

    gpu_info: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "devices": [],
    }

    nvml_driver_version: str | None = None
    nvml_initialized = False
    if _PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            nvml_initialized = True
            drv = pynvml.nvmlSystemGetDriverVersion()
            nvml_driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
        except Exception:
            nvml_initialized = False

    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            dev_entry: dict[str, Any] = {
                "index": idx,
                "name": props.name,
                "total_vram_bytes": int(props.total_memory),
                "total_vram_mb": round(props.total_memory / (1024.0 * 1024.0), 2),
                "total_vram_gb": round(props.total_memory / (1024.0 ** 3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": int(props.multi_processor_count),
            }
            if nvml_initialized:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    dev_entry["nvml_total_vram_mb"] = round(
                        mem_info.total / (1024.0 * 1024.0), 2
                    )
                    try:
                        power_limit_mw = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)
                        dev_entry["power_limit_w"] = round(power_limit_mw / 1000.0, 2)
                    except Exception:
                        pass
                except Exception:
                    pass
            gpu_info["devices"].append(dev_entry)

    if nvml_initialized:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    gpu_info["nvidia_driver_version"] = nvml_driver_version

    packages_to_check = [
        "torch",
        "torchvision",
        "scikit-learn",
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scipy",
        "codecarbon",
        "psutil",
        "nvidia-ml-py",
        "python-docx",
        "reportlab",
        "PyMuPDF",
    ]
    libraries = {pkg: _get_package_version(pkg) for pkg in packages_to_check}

    info: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "cpu": {
            "name": _get_windows_cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "max_freq_mhz": round(cpu_freq.max, 2) if cpu_freq and cpu_freq.max else None,
        },
        "ram": {
            "total_bytes": int(vm.total),
            "total_mb": round(vm.total / (1024.0 * 1024.0), 2),
            "total_gb": round(vm.total / (1024.0 ** 3), 2),
        },
        "gpu": gpu_info,
        "libraries": libraries,
    }
    return info


def write_environment_info(output_path: Path | str = ENV_INFO_PATH) -> Path:
    """Collect environment metadata and write it to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = collect_environment_info()
    with path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return path


if __name__ == "__main__":
    out = write_environment_info()
    print(f"Environment info written to {out}")
