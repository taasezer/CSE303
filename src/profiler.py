"""Phase-level hardware, time, memory, NVML power/energy, and CodeCarbon profiling."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from src.config import COUNTRY_ISO_CODE

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore[assignment]
    _PYNVML_AVAILABLE = False

try:
    from codecarbon import OfflineEmissionsTracker

    _CODECARBON_AVAILABLE = True
except ImportError:  # pragma: no cover
    OfflineEmissionsTracker = None  # type: ignore[assignment]
    _CODECARBON_AVAILABLE = False


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Compatibility wrapper for trapezoidal integration across NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


@dataclass
class PhaseMetrics:
    """Structured telemetry metrics collected during a single profiled phase."""

    phase_name: str
    device: str
    wall_time_s: float = 0.0

    # Process RAM (psutil)
    baseline_ram_mb: float = 0.0
    peak_ram_mb: float = 0.0
    ram_delta_mb: float = 0.0

    # GPU VRAM (PyTorch CUDA + NVML)
    peak_vram_allocated_mb: float = 0.0
    peak_vram_reserved_mb: float = 0.0
    baseline_nvml_vram_mb: float = 0.0
    peak_nvml_vram_mb: float = 0.0
    nvml_vram_delta_mb: float = 0.0

    # NVML GPU power & energy
    nvml_sample_count: int = 0
    mean_power_w: float = 0.0
    time_weighted_power_w: float = 0.0
    peak_power_w: float = 0.0
    mean_gpu_util_pct: float = 0.0
    energy_nvml_j: float = 0.0
    energy_nvml_wh: float = 0.0
    p_avg_times_t_j: float = 0.0
    energy_validation_rel_diff_pct: float = 0.0

    # CodeCarbon energy & CO2eq
    codecarbon_energy_kwh: float = 0.0
    codecarbon_energy_wh: float = 0.0
    codecarbon_energy_j: float = 0.0
    codecarbon_co2_g: float = 0.0
    codecarbon_cpu_energy_kwh: float = 0.0
    codecarbon_gpu_energy_kwh: float = 0.0
    codecarbon_ram_energy_kwh: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return metrics as a plain dictionary."""
        return asdict(self)


@dataclass
class PhaseProfiler:
    """Reusable context manager for measuring Time, RAM, VRAM, NVML Energy, and CodeCarbon.

    Example:
        with PhaseProfiler("train_MediumCNN_n50000_s42", device) as prof:
            train(...)
        metrics = prof.metrics
        prof.save_power_trace("results/power_traces/trace.csv")
    """

    phase_name: str
    device: torch.device | str
    poll_interval_s: float = 0.03  # 30 ms (within 25-50 ms NVML / <= 50 ms RAM spec)
    country_iso_code: str = COUNTRY_ISO_CODE
    enable_codecarbon: bool = True

    metrics: PhaseMetrics = field(init=False)
    power_trace: list[dict[str, float]] = field(default_factory=list, init=False)

    _torch_device: torch.device = field(init=False)
    _is_cuda: bool = field(init=False)
    _cuda_index: int = field(init=False, default=0)
    _process: psutil.Process = field(init=False)
    _stop_event: threading.Event = field(init=False)
    _sampler_thread: threading.Thread | None = field(init=False, default=None)
    _nvml_initialized: bool = field(init=False, default=False)
    _nvml_handle: Any = field(init=False, default=None)
    _tracker: Any = field(init=False, default=None)
    _t_start: float = field(init=False, default=0.0)
    _trace_lock: threading.Lock = field(init=False)

    def __post_init__(self) -> None:
        self._torch_device = (
            self.device
            if isinstance(self.device, torch.device)
            else torch.device(self.device)
        )
        self._is_cuda = self._torch_device.type == "cuda" and torch.cuda.is_available()
        if self._is_cuda:
            self._cuda_index = (
                self._torch_device.index
                if self._torch_device.index is not None
                else torch.cuda.current_device()
            )
        self._process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._trace_lock = threading.Lock()
        self.metrics = PhaseMetrics(
            phase_name=self.phase_name,
            device=str(self._torch_device),
        )

    def _init_nvml(self) -> None:
        if not (self._is_cuda and _PYNVML_AVAILABLE):
            return
        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self._cuda_index)
        except Exception:
            self._nvml_initialized = False
            self._nvml_handle = None

    def _shutdown_nvml(self) -> None:
        if self._nvml_initialized and _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            finally:
                self._nvml_initialized = False
                self._nvml_handle = None

    def _read_sample(self, now: float) -> dict[str, float]:
        ram_mb = self._process.memory_info().rss / (1024.0 * 1024.0)
        sample: dict[str, float] = {
            "t_s": float(now - self._t_start),
            "ram_mb": float(ram_mb),
            "power_w": 0.0,
            "gpu_util_pct": 0.0,
            "mem_util_pct": 0.0,
            "vram_used_mb": 0.0,
        }
        if self._nvml_initialized and self._nvml_handle is not None:
            try:
                power_mw = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                sample["power_w"] = float(power_mw) / 1000.0
            except Exception:
                pass
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                sample["gpu_util_pct"] = float(util.gpu)
                sample["mem_util_pct"] = float(util.memory)
            except Exception:
                pass
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                sample["vram_used_mb"] = float(mem_info.used) / (1024.0 * 1024.0)
            except Exception:
                pass
        return sample

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            now = time.perf_counter()
            sample = self._read_sample(now)
            with self._trace_lock:
                self.power_trace.append(sample)

    def _start_codecarbon(self) -> None:
        if not (self.enable_codecarbon and _CODECARBON_AVAILABLE):
            return
        for kwargs in (
            {
                "project_name": self.phase_name,
                "country_iso_code": self.country_iso_code,
                "output_methods": [],
                "log_level": "error",
                "tracking_mode": "process",
                "allow_multiple_runs": True,
            },
            {
                "project_name": self.phase_name,
                "country_iso_code": self.country_iso_code,
                "save_to_file": False,
                "log_level": "error",
                "tracking_mode": "process",
            },
            {
                "project_name": self.phase_name,
                "country_iso_code": self.country_iso_code,
                "output_dir": tempfile.gettempdir(),
                "save_to_file": False,
                "log_level": "error",
            },
        ):
            try:
                self._tracker = OfflineEmissionsTracker(**kwargs)
                self._tracker.start()
                return
            except TypeError:
                self._tracker = None
                continue
            except Exception:
                self._tracker = None
                return

    def _stop_codecarbon(self) -> None:
        if self._tracker is None:
            return
        try:
            emissions_kg = self._tracker.stop()
            data = getattr(self._tracker, "final_emissions_data", None)
            if data is not None:
                energy_kwh = float(getattr(data, "energy_consumed", 0.0) or 0.0)
                co2_kg = float(getattr(data, "emissions", emissions_kg or 0.0) or 0.0)
                self.metrics.codecarbon_energy_kwh = energy_kwh
                self.metrics.codecarbon_energy_wh = energy_kwh * 1000.0
                self.metrics.codecarbon_energy_j = energy_kwh * 3_600_000.0
                self.metrics.codecarbon_co2_g = co2_kg * 1000.0
                self.metrics.codecarbon_cpu_energy_kwh = float(
                    getattr(data, "cpu_energy", 0.0) or 0.0
                )
                self.metrics.codecarbon_gpu_energy_kwh = float(
                    getattr(data, "gpu_energy", 0.0) or 0.0
                )
                self.metrics.codecarbon_ram_energy_kwh = float(
                    getattr(data, "ram_energy", 0.0) or 0.0
                )
            elif emissions_kg is not None:
                self.metrics.codecarbon_co2_g = float(emissions_kg) * 1000.0
        except Exception:
            pass
        finally:
            self._tracker = None

    def __enter__(self) -> PhaseProfiler:
        self.power_trace = []
        self._stop_event.clear()
        self._init_nvml()

        if self._is_cuda:
            torch.cuda.synchronize(self._torch_device)
            torch.cuda.reset_peak_memory_stats(self._torch_device)

        self._start_codecarbon()

        if self._is_cuda:
            torch.cuda.synchronize(self._torch_device)

        self._t_start = time.perf_counter()
        initial_sample = self._read_sample(self._t_start)
        self.metrics.baseline_ram_mb = initial_sample["ram_mb"]
        self.metrics.baseline_nvml_vram_mb = initial_sample["vram_used_mb"]
        with self._trace_lock:
            self.power_trace.append(initial_sample)

        self._sampler_thread = threading.Thread(
            target=self._sampler_loop,
            name=f"PhaseProfiler-{self.phase_name}",
            daemon=True,
        )
        self._sampler_thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._is_cuda:
                torch.cuda.synchronize(self._torch_device)
            t_end = time.perf_counter()

            self._stop_event.set()
            if self._sampler_thread is not None:
                self._sampler_thread.join(timeout=2.0)
                self._sampler_thread = None

            final_sample = self._read_sample(t_end)
            with self._trace_lock:
                # Ensure strictly non-decreasing timestamps for trapezoidal integration
                if self.power_trace and final_sample["t_s"] <= self.power_trace[-1]["t_s"]:
                    final_sample["t_s"] = self.power_trace[-1]["t_s"] + 1e-6
                self.power_trace.append(final_sample)

            self._stop_codecarbon()

            wall_time_s = max(float(t_end - self._t_start), 1e-9)
            self.metrics.wall_time_s = wall_time_s

            if self._is_cuda:
                self.metrics.peak_vram_allocated_mb = float(
                    torch.cuda.max_memory_allocated(self._torch_device)
                ) / (1024.0 * 1024.0)
                self.metrics.peak_vram_reserved_mb = float(
                    torch.cuda.max_memory_reserved(self._torch_device)
                ) / (1024.0 * 1024.0)

            with self._trace_lock:
                trace = list(self.power_trace)

            self.metrics.nvml_sample_count = len(trace)
            if trace:
                rams = np.array([s["ram_mb"] for s in trace], dtype=np.float64)
                self.metrics.peak_ram_mb = float(np.max(rams))
                self.metrics.ram_delta_mb = max(
                    0.0, self.metrics.peak_ram_mb - self.metrics.baseline_ram_mb
                )

                vrams = np.array([s["vram_used_mb"] for s in trace], dtype=np.float64)
                self.metrics.peak_nvml_vram_mb = float(np.max(vrams))
                self.metrics.nvml_vram_delta_mb = max(
                    0.0,
                    self.metrics.peak_nvml_vram_mb - self.metrics.baseline_nvml_vram_mb,
                )

                if self._nvml_initialized:
                    times = np.array([s["t_s"] for s in trace], dtype=np.float64)
                    powers = np.array([s["power_w"] for s in trace], dtype=np.float64)
                    utils = np.array([s["gpu_util_pct"] for s in trace], dtype=np.float64)

                    energy_j = _trapezoid(powers, times) if len(times) >= 2 else 0.0
                    mean_p = float(np.mean(powers))
                    tw_p = float(energy_j / wall_time_s)
                    p_avg_t = mean_p * wall_time_s
                    rel_diff = (
                        abs(energy_j - p_avg_t) / max(energy_j, 1e-12) * 100.0
                        if energy_j > 0.0
                        else 0.0
                    )

                    self.metrics.mean_power_w = mean_p
                    self.metrics.time_weighted_power_w = tw_p
                    self.metrics.peak_power_w = float(np.max(powers))
                    self.metrics.mean_gpu_util_pct = float(np.mean(utils))
                    self.metrics.energy_nvml_j = energy_j
                    self.metrics.energy_nvml_wh = energy_j / 3600.0
                    self.metrics.p_avg_times_t_j = p_avg_t
                    self.metrics.energy_validation_rel_diff_pct = rel_diff
        finally:
            self._shutdown_nvml()

    def save_power_trace(self, output_path: Path | str) -> Path:
        """Save collected power/memory trace samples to CSV or JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._trace_lock:
            trace = list(self.power_trace)

        if path.suffix.lower() == ".json":
            payload = {
                "phase_name": self.phase_name,
                "metrics": self.metrics.to_dict(),
                "samples": trace,
            }
            with path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        else:
            fieldnames = [
                "t_s",
                "power_w",
                "gpu_util_pct",
                "mem_util_pct",
                "vram_used_mb",
                "ram_mb",
            ]
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in trace:
                    writer.writerow({k: row.get(k, 0.0) for k in fieldnames})
        return path
