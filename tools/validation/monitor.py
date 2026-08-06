# Copyright 2026 Nathan Ray
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NVML-backed telemetry collection through a persistent ``nvidia-smi`` query."""

from __future__ import annotations

import math
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import IO, Any


NVML_FIELDS = (
    "timestamp",
    "power.draw",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "temperature.gpu",
)


def parse_nvml_line(line: str) -> dict[str, float | str]:
    """Parse one CSV row produced by :class:`NvmlSampler`."""

    parts = [part.strip() for part in line.strip().split(",")]
    if len(parts) != len(NVML_FIELDS):
        raise ValueError(f"expected {len(NVML_FIELDS)} NVML fields, received {len(parts)}")
    sample: dict[str, float | str] = {"timestamp": parts[0]}
    for field, raw in zip(NVML_FIELDS[1:], parts[1:], strict=True):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite NVML value for {field}")
        sample[field] = value
    return sample


@dataclass
class NvmlSummary:
    """Summary of power, memory, utilization, and temperature samples."""

    sample_count: int
    peak_power_w: float | None
    mean_power_w: float | None
    peak_memory_mib: float | None
    peak_gpu_utilization_pct: float | None
    peak_temperature_c: float | None

    def to_dict(self) -> dict[str, float | int | None]:
        """Return a JSON-serializable summary."""

        return {
            "sample_count": self.sample_count,
            "peak_power_w": self.peak_power_w,
            "mean_power_w": self.mean_power_w,
            "peak_memory_mib": self.peak_memory_mib,
            "peak_gpu_utilization_pct": self.peak_gpu_utilization_pct,
            "peak_temperature_c": self.peak_temperature_c,
        }


class NvmlSampler:
    """Collect GPU telemetry without importing a competitor into the harness.

    ``nvidia-smi`` is a client of NVIDIA's NVML library. Keeping one process
    alive avoids distorting short microbenchmarks with a process spawn for
    every sample.
    """

    def __init__(self, gpu_index: int, interval_ms: int = 50) -> None:
        self.gpu_index = gpu_index
        self.interval_ms = interval_ms
        self.samples: list[dict[str, float | str]] = []
        self.errors: list[str] = []
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the persistent NVML query."""

        if self._process is not None:
            raise RuntimeError("NVML sampler already started")
        query = ",".join(NVML_FIELDS)
        command = [
            "nvidia-smi",
            f"--id={self.gpu_index}",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self._process.stdout is None:
            raise RuntimeError("nvidia-smi did not expose stdout")
        self._thread = threading.Thread(target=self._read_samples, args=(self._process.stdout,), daemon=True)
        self._thread.start()
        time.sleep(min(self.interval_ms / 1000.0, 0.1))

    def _read_samples(self, stream: IO[str]) -> None:
        for line in iter(stream.readline, ""):
            try:
                self.samples.append(parse_nvml_line(line))
            except ValueError as error:
                self.errors.append(str(error))

    def stop(self) -> NvmlSummary:
        """Stop collection and return aggregate telemetry."""

        if self._process is None:
            return self.summary()
        self._process.terminate()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._process.stderr is not None:
            error_text = self._process.stderr.read().strip()
            if error_text:
                self.errors.append(error_text)
        self._process = None
        return self.summary()

    def summary(self) -> NvmlSummary:
        """Summarize samples collected so far."""

        if not self.samples:
            return NvmlSummary(0, None, None, None, None, None)
        power = [float(sample["power.draw"]) for sample in self.samples]
        return NvmlSummary(
            sample_count=len(self.samples),
            peak_power_w=max(power),
            mean_power_w=sum(power) / len(power),
            peak_memory_mib=max(float(sample["memory.used"]) for sample in self.samples),
            peak_gpu_utilization_pct=max(float(sample["utilization.gpu"]) for sample in self.samples),
            peak_temperature_c=max(float(sample["temperature.gpu"]) for sample in self.samples),
        )

    def receipt(self) -> dict[str, Any]:
        """Return summary, raw samples, and collection errors."""

        return {
            "source": "NVML via persistent nvidia-smi",
            "gpu_index": self.gpu_index,
            "interval_ms": self.interval_ms,
            "summary": self.summary().to_dict(),
            "samples": self.samples,
            "errors": self.errors,
        }
