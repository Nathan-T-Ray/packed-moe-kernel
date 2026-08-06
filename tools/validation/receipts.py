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

"""Receipt construction, comparison classification, and validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from tools.validation.metrics import summarize_timings


RECEIPT_SCHEMA = "packed_moe.validation_receipt.v1"
WORKER_RESULT_SCHEMA = "packed_moe.worker_result.v1"
CAMPAIGN_SCHEMA = "packed_moe.validation_campaign.v1"
COMPARISON_RECEIPT_SCHEMA = "packed_moe.comparison_receipt.v1"


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading it fully into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, value: dict[str, Any]) -> None:
    """Write canonical JSON through an atomic same-directory replacement."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def classify_comparison(
    left: dict[str, Any],
    right: dict[str, Any],
    requested_scope: str = "auto",
) -> dict[str, Any]:
    """Classify a pair without overstating cross-format timing results.

    A kernel-equivalent comparison requires matching quantization formats,
    full packed-representation fingerprints, and operation signatures. Any
    mismatch is a system comparison, even if both paths began from the same
    full-precision checkpoint.

    Args:
        left: Left implementation descriptor.
        right: Right implementation descriptor.
        requested_scope: ``auto``, ``kernel_equivalent``, or
            ``cross_format_system_comparison``.

    Returns:
        Comparison classification suitable for a receipt.

    Raises:
        ValueError: If kernel equivalence is requested without proof.
    """

    allowed = {"auto", "kernel_equivalent", "cross_format_system_comparison"}
    if requested_scope not in allowed:
        raise ValueError(f"requested_scope must be one of {sorted(allowed)}")
    required = (
        "quantization_format",
        "effective_weight_fingerprint",
        "operation_signature",
    )
    for side_name, side in (("left", left), ("right", right)):
        missing = [field for field in required if not side.get(field)]
        if missing:
            raise ValueError(f"{side_name} descriptor is missing {missing}")
    equivalent = all(left[field] == right[field] for field in required)
    if requested_scope == "kernel_equivalent" and not equivalent:
        raise ValueError(
            "kernel-equivalent timing is forbidden: quantization format, full effective-weight fingerprint, "
            "and operation signature must all match"
        )
    scope = (
        "kernel_equivalent"
        if equivalent and requested_scope != "cross_format_system_comparison"
        else ("cross_format_system_comparison")
    )
    return {
        "scope": scope,
        "equivalent_computation": scope == "kernel_equivalent",
        "left_quantization_format": left["quantization_format"],
        "right_quantization_format": right["quantization_format"],
        "same_effective_weight_fingerprint": (
            left["effective_weight_fingerprint"]
            == right["effective_weight_fingerprint"]
        ),
        "same_operation_signature": left["operation_signature"]
        == right["operation_signature"],
        "publication_label": (
            "equivalent-kernel comparison"
            if scope == "kernel_equivalent"
            else "cross-format system comparison (different effective quantized computation)"
        ),
    }


def _validate_benchmark_record(
    benchmark: dict[str, Any], *, label: str
) -> dict[str, float | int]:
    protocol = benchmark.get("protocol", {})
    if (
        protocol.get("warmup_iterations") != 10
        or protocol.get("timed_iterations") != 50
    ):
        raise ValueError(
            f"{label} does not use the 10-warmup/50-timed publication protocol"
        )
    timings = benchmark.get("timings_ms")
    if not isinstance(timings, list):
        raise ValueError(f"{label} is missing raw timing observations")
    recomputed = summarize_timings(timings, 10, 50)
    for field in ("median_ms", "iqr_ms"):
        value = protocol.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} protocol has invalid {field}")
        if not math.isclose(
            float(value), float(recomputed[field]), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(
                f"{label} protocol {field} does not match raw timing observations"
            )
    memory = benchmark.get("memory")
    if not isinstance(memory, dict):
        raise ValueError(f"{label} is missing allocator memory observations")
    for field in ("torch_peak_allocated_bytes", "torch_peak_reserved_bytes"):
        value = memory.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{label} has invalid allocator field {field}")
    return recomputed


def validate_worker_result(
    result: dict[str, Any], require_benchmark: bool = False
) -> None:
    """Validate an isolated worker result before it enters a receipt."""

    if result.get("schema") != WORKER_RESULT_SCHEMA:
        raise ValueError(f"unexpected worker schema: {result.get('schema')!r}")
    if result.get("status") not in {"pass", "fail"}:
        raise ValueError("worker status must be pass or fail")
    precheck = result.get("precheck")
    if (
        not isinstance(precheck, dict)
        or precheck.get("kind") != "internal_dequant_reference"
    ):
        raise ValueError("worker must report an internal dequant-reference precheck")
    if precheck.get("status") not in {"pass", "fail"}:
        raise ValueError("precheck status must be pass or fail")
    if result["status"] != precheck["status"]:
        raise ValueError("worker status must match its internal precheck status")
    if require_benchmark:
        if precheck["status"] != "pass":
            raise ValueError(
                "benchmark publication is forbidden when the internal precheck failed"
            )
        benchmark = result.get("benchmark")
        if not isinstance(benchmark, dict):
            raise ValueError("benchmark result is missing")
        production_summary = _validate_benchmark_record(benchmark, label="benchmark")
        reference = benchmark.get("reference")
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError("benchmark reference must be an object")
            if reference.get("scope") != "same-packed-forward-dequantize-in-backward":
                raise ValueError(
                    "benchmark reference has an unexpected computation scope"
                )
            reference_summary = _validate_benchmark_record(
                reference, label="benchmark reference"
            )
            comparison = benchmark.get("comparison")
            if not isinstance(comparison, dict):
                raise ValueError("dual benchmark is missing its computed comparison")
            expected_speedup = float(reference_summary["median_ms"]) / float(
                production_summary["median_ms"]
            )
            for field in (
                "packed_speedup_over_reference",
                "reference_over_packed_latency_ratio",
            ):
                value = comparison.get(field)
                if not isinstance(value, (int, float)) or not math.isclose(
                    float(value), expected_speedup, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(f"dual benchmark has invalid {field}")
            inverse_ratio = float(production_summary["median_ms"]) / float(
                reference_summary["median_ms"]
            )
            if not math.isclose(
                float(comparison.get("packed_over_reference_latency_ratio", math.nan)),
                inverse_ratio,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "dual benchmark has invalid packed_over_reference_latency_ratio"
                )
            production_memory = benchmark["memory"]
            reference_memory = reference["memory"]
            expected_deltas = {
                "packed_peak_allocated_savings_bytes": (
                    reference_memory["torch_peak_allocated_bytes"]
                    - production_memory["torch_peak_allocated_bytes"]
                ),
                "packed_peak_reserved_savings_bytes": (
                    reference_memory["torch_peak_reserved_bytes"]
                    - production_memory["torch_peak_reserved_bytes"]
                ),
                "packed_incremental_scratch_savings_bytes": (
                    reference_memory.get("torch_peak_incremental_allocated_bytes", 0)
                    - production_memory.get("torch_peak_incremental_allocated_bytes", 0)
                ),
            }
            for field, expected in expected_deltas.items():
                value = comparison.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value != expected
                ):
                    raise ValueError(f"dual benchmark has invalid {field}")
    for field in (
        "implementation",
        "quantization_format",
        "effective_weight_fingerprint",
        "operation_signature",
    ):
        if not result.get(field):
            raise ValueError(f"worker result is missing {field}")


def validate_receipt(receipt: dict[str, Any]) -> None:
    """Validate a publication receipt and its claim boundary."""

    if receipt.get("schema") != RECEIPT_SCHEMA:
        raise ValueError(f"unexpected receipt schema: {receipt.get('schema')!r}")
    for field in (
        "created_utc",
        "implementation",
        "case",
        "worker_result",
        "telemetry",
        "artifacts",
    ):
        if field not in receipt:
            raise ValueError(f"receipt is missing {field}")
    validate_worker_result(
        receipt["worker_result"],
        require_benchmark="benchmark" in receipt["worker_result"],
    )
    comparison = receipt.get("comparison")
    if comparison is not None:
        if comparison.get(
            "scope"
        ) == "cross_format_system_comparison" and comparison.get(
            "equivalent_computation"
        ):
            raise ValueError(
                "cross-format system comparison cannot claim equivalent computation"
            )
        if comparison.get("scope") == "kernel_equivalent" and not comparison.get(
            "equivalent_computation"
        ):
            raise ValueError(
                "kernel-equivalent comparison must assert equivalent computation"
            )


def validate_comparison_receipt(receipt: dict[str, Any]) -> None:
    """Validate a pairwise comparison receipt and its publication language."""

    if receipt.get("schema") != COMPARISON_RECEIPT_SCHEMA:
        raise ValueError(
            f"unexpected comparison receipt schema: {receipt.get('schema')!r}"
        )
    for field in (
        "created_utc",
        "case_id",
        "left",
        "right",
        "classification",
        "metrics",
    ):
        if field not in receipt:
            raise ValueError(f"comparison receipt is missing {field}")
    classification = receipt["classification"]
    scope = classification.get("scope")
    if scope not in {"kernel_equivalent", "cross_format_system_comparison"}:
        raise ValueError(f"invalid comparison scope: {scope!r}")
    if scope == "cross_format_system_comparison":
        if classification.get("equivalent_computation"):
            raise ValueError(
                "cross-format system comparison cannot claim equivalent computation"
            )
        if receipt["metrics"].get("publication_term") != "system latency ratio":
            raise ValueError(
                "cross-format receipt must use the term 'system latency ratio'"
            )
    elif receipt["metrics"].get("publication_term") != "equivalent-kernel speed ratio":
        raise ValueError(
            "kernel-equivalent receipt must use the term 'equivalent-kernel speed ratio'"
        )
    for side in ("left", "right"):
        descriptor = receipt[side]
        for field in ("implementation_id", "receipt_path", "receipt_sha256"):
            if not descriptor.get(field):
                raise ValueError(f"comparison {side} descriptor is missing {field}")
    for field in ("left_median_ms", "right_median_ms", "right_over_left_latency_ratio"):
        value = receipt["metrics"].get(field)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(f"comparison metrics have invalid {field}")
