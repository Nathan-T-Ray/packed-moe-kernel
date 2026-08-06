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

"""Utilities shared only by isolated competitor processes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, Iterable

import torch


def worker_arguments() -> argparse.Namespace:
    """Parse the common worker command line."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def atomic_result(path: str | Path, result: dict[str, Any]) -> None:
    """Atomically publish a worker result."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def tensor_fingerprint(
    items: Iterable[tuple[str, torch.Tensor]], metadata: dict[str, Any]
) -> str:
    """Hash a complete packed representation and its decoding metadata."""

    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    )
    for name, tensor in sorted(items, key=lambda item: item[0]):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        flat = tensor.detach().contiguous().view(torch.uint8).cpu()
        digest.update(flat.numpy().tobytes())
    return digest.hexdigest()


def operation_signature(payload: dict[str, Any]) -> str:
    """Hash the exact operation scope and geometry."""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Return relative L2 error with a stable zero-reference rule."""

    difference = torch.linalg.vector_norm(
        (actual.float() - reference.float()).reshape(-1)
    )
    denominator = torch.linalg.vector_norm(reference.float().reshape(-1))
    if denominator.item() == 0.0:
        return 0.0 if difference.item() == 0.0 else math.inf
    return float((difference / denominator).item())


def comparison(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Compute max absolute and relative-L2 error."""

    return {
        "max_abs": float((actual.float() - reference.float()).abs().max().item()),
        "relative_l2": relative_l2(actual, reference),
    }


def passes(metrics: dict[str, dict[str, float]], tolerances: dict[str, float]) -> bool:
    """Apply the shared forward and gradient tolerances."""

    forward = metrics["forward"]
    gradients = [value for key, value in metrics.items() if key != "forward"]
    forward_scale = max(metrics.get("forward_reference", {}).get("max_abs", 1.0), 1.0)
    forward_ok = forward["max_abs"] <= (
        float(tolerances["forward_atol"])
        + float(tolerances["forward_rtol"]) * forward_scale
    )
    gradient_ok = all(
        value["relative_l2"] <= float(tolerances["gradient_relative_l2"])
        for value in gradients
    )
    return forward_ok and gradient_ok


def benchmark_cuda(
    iteration: Any, warmup: int, timed: int
) -> tuple[list[float], dict[str, float | int]]:
    """Run synchronized CUDA-event timing and capture allocator peaks."""

    if warmup != 10 or timed != 50:
        raise ValueError("worker requires exactly 10 warmups and 50 timed iterations")
    for _ in range(warmup):
        iteration()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings: list[float] = []
    for _ in range(timed):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        iteration()
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))
    torch.cuda.synchronize()
    return timings, {
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def timing_summary(
    values: list[float], warmup: int, timed: int
) -> dict[str, float | int]:
    """Summarize the fixed publication timing protocol."""

    if warmup != 10 or timed != 50 or len(values) != timed:
        raise ValueError("invalid microbenchmark iteration counts")
    ordered = sorted(values)

    def quantile(probability: float) -> float:
        position = (len(ordered) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

    q1, q3 = quantile(0.25), quantile(0.75)
    return {
        "warmup_iterations": warmup,
        "timed_iterations": timed,
        "median_ms": quantile(0.5),
        "q1_ms": q1,
        "q3_ms": q3,
        "iqr_ms": q3 - q1,
        "min_ms": min(values),
        "max_ms": max(values),
    }


def environment_receipt(
    distributions: list[str], module_paths: dict[str, str]
) -> dict[str, Any]:
    """Capture import provenance and GPU/software versions."""

    versions: dict[str, str | None] = {}
    for distribution in distributions:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    compute_capability = getattr(properties, "compute_capability", None)
    if compute_capability is None:
        compute_capability = torch.cuda.get_device_capability(device)
    elif callable(compute_capability):
        compute_capability = compute_capability()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "compute_capability": [int(value) for value in compute_capability],
        "distributions": versions,
        "module_paths": module_paths,
    }
