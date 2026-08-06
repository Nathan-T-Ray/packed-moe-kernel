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

"""Tests for the neutral packed-MoE publication validation harness."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tools.validation.loss_overlay import (
    analyze_loss_overlay,
    publish_loss_overlay,
)
from tools.validation.metrics import paired_loss_metrics, summarize_timings
from tools.validation.monitor import NvmlSampler, parse_nvml_line
from tools.validation.provenance import E4B, WOCT
from tools.validation.receipts import (
    COMPARISON_RECEIPT_SCHEMA,
    classify_comparison,
    validate_comparison_receipt,
    validate_worker_result,
)
from tools.validation.runner import (
    _worker_environment,
    isolated_environment_plan,
    run_campaign,
)


def _worker_result(
    implementation: str = "implementation",
    quantization_format: str = "signed-w4",
    fingerprint: str = "f" * 64,
    signature: str = "s" * 64,
    latency_ms: float = 1.0,
) -> dict[str, Any]:
    timings = [latency_ms + index * 0.001 for index in range(50)]
    return {
        "schema": "packed_moe.worker_result.v1",
        "status": "pass",
        "implementation": implementation,
        "quantization_format": quantization_format,
        "effective_weight_fingerprint": fingerprint,
        "operation_signature": signature,
        "precheck": {
            "kind": "internal_dequant_reference",
            "status": "pass",
            "finite": True,
            "metrics": {},
        },
        "benchmark": {
            "protocol": summarize_timings(timings, 10, 50),
            "timings_ms": timings,
            "memory": {
                "torch_peak_allocated_bytes": 1234,
                "torch_peak_reserved_bytes": 2345,
            },
        },
    }


def test_exact_competitor_provenance_and_licenses() -> None:
    assert E4B.release == "0.6.3"
    assert E4B.source_revision == "4d0b0dbb8a8296f8d51e7f9bc3fe52514fab22da"
    assert (
        E4B.artifact_sha256
        == "b35b492676692e863453cfc6bc3ac539600f6af287e76995b3a6adaccffc7720"
    )
    assert E4B.license_expression == "MIT"
    assert WOCT.source_revision == "a087104e2f8912b7e5f4821fbe81495a3ef6c266"
    assert WOCT.release is None
    assert WOCT.license_expression == "Apache-2.0"
    assert WOCT.compatibility_requirements == (
        "transformers==4.54.1",
        "tokenizers==0.21.4",
        "huggingface-hub==0.34.4",
    )


def test_environment_plan_is_read_only(tmp_path: Path) -> None:
    destination = tmp_path / "environments"
    plan = isolated_environment_plan("e4b", destination)
    assert plan["root"] == str((destination / "e4b").resolve())
    assert plan["provenance"]["release"] == "0.6.3"
    assert not destination.exists()


def test_worker_environment_preserves_container_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/dev/shm/packed-moe-home")
    monkeypatch.setenv("USER", "nathan")
    monkeypatch.setenv("LOGNAME", "nathan")
    monkeypatch.setenv(
        "TORCHINDUCTOR_CACHE_DIR", "/dev/shm/inductor-qwen3-publication"
    )
    environment = _worker_environment({"CUDA_VISIBLE_DEVICES": "1"})
    assert environment["HOME"] == "/dev/shm/packed-moe-home"
    assert environment["USER"] == "nathan"
    assert environment["LOGNAME"] == "nathan"
    assert environment["CUDA_VISIBLE_DEVICES"] == "1"
    assert (
        environment["TORCHINDUCTOR_CACHE_DIR"]
        == "/dev/shm/inductor-qwen3-publication"
    )


def test_publication_timing_protocol_and_raw_validation() -> None:
    timings = [1.0 + index / 100.0 for index in range(50)]
    summary = summarize_timings(timings, 10, 50)
    assert summary["timed_iterations"] == 50
    assert summary["median_ms"] == pytest.approx(1.245)
    assert summary["iqr_ms"] > 0
    with pytest.raises(ValueError, match="exactly 10 warmups"):
        summarize_timings(timings, 9, 50)
    bad = _worker_result()
    bad["benchmark"]["timings_ms"][0] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        validate_worker_result(bad, require_benchmark=True)


def test_dual_benchmark_validates_reference_raw_timings_and_speedup() -> None:
    result = _worker_result(latency_ms=1.0)
    reference_timings = [2.0 + index * 0.001 for index in range(50)]
    reference_protocol = summarize_timings(reference_timings, 10, 50)
    result["benchmark"]["reference"] = {
        "scope": "same-packed-forward-dequantize-in-backward",
        "protocol": reference_protocol,
        "timings_ms": reference_timings,
        "memory": {
            "torch_peak_allocated_bytes": 3456,
            "torch_peak_reserved_bytes": 4567,
            "torch_peak_incremental_allocated_bytes": 2222,
        },
    }
    result["benchmark"]["memory"]["torch_peak_incremental_allocated_bytes"] = 1111
    speedup = (
        reference_protocol["median_ms"] / result["benchmark"]["protocol"]["median_ms"]
    )
    result["benchmark"]["comparison"] = {
        "packed_speedup_over_reference": speedup,
        "reference_over_packed_latency_ratio": speedup,
        "packed_over_reference_latency_ratio": 1.0 / speedup,
        "packed_peak_allocated_savings_bytes": 3456 - 1234,
        "packed_peak_reserved_savings_bytes": 4567 - 2345,
        "packed_incremental_scratch_savings_bytes": 2222 - 1111,
    }
    validate_worker_result(result, require_benchmark=True)

    corrupted = copy.deepcopy(result)
    corrupted["benchmark"]["reference"]["timings_ms"][0] = 7.0
    with pytest.raises(ValueError, match="reference protocol"):
        validate_worker_result(corrupted, require_benchmark=True)


def test_comparison_classification_fails_closed() -> None:
    left = _worker_result()
    same = _worker_result(implementation="same")
    equivalent = classify_comparison(left, same)
    assert equivalent["scope"] == "kernel_equivalent"

    nf4 = _worker_result(implementation="nf4", quantization_format="bnb-nf4")
    system = classify_comparison(left, nf4)
    assert system["scope"] == "cross_format_system_comparison"
    assert not system["equivalent_computation"]
    with pytest.raises(ValueError, match="kernel-equivalent timing is forbidden"):
        classify_comparison(left, nf4, requested_scope="kernel_equivalent")


def test_comparison_receipt_requires_honest_publication_term() -> None:
    receipt = {
        "schema": COMPARISON_RECEIPT_SCHEMA,
        "created_utc": "2026-07-23T00:00:00+00:00",
        "case_id": "case",
        "left": {
            "implementation_id": "ours",
            "receipt_path": "/left",
            "receipt_sha256": "a" * 64,
        },
        "right": {
            "implementation_id": "nf4",
            "receipt_path": "/right",
            "receipt_sha256": "b" * 64,
        },
        "classification": {
            "scope": "cross_format_system_comparison",
            "equivalent_computation": False,
        },
        "metrics": {
            "publication_term": "system latency ratio",
            "left_median_ms": 1.0,
            "right_median_ms": 2.0,
            "right_over_left_latency_ratio": 2.0,
        },
    }
    validate_comparison_receipt(receipt)
    receipt["metrics"]["publication_term"] = "speedup"
    with pytest.raises(ValueError, match="system latency ratio"):
        validate_comparison_receipt(receipt)


def test_nvml_parser_and_summary() -> None:
    sample = parse_nvml_line("2026/07/23 01:00:00.000, 312.5, 20000, 24564, 99, 71")
    assert sample["power.draw"] == 312.5
    sampler = NvmlSampler(gpu_index=0)
    sampler.samples = [
        sample,
        parse_nvml_line("2026/07/23 01:00:00.050, 300.0, 21000, 24564, 98, 72"),
    ]
    summary = sampler.summary()
    assert summary.sample_count == 2
    assert summary.mean_power_w == pytest.approx(306.25)
    assert summary.peak_memory_mib == 21000
    assert summary.peak_temperature_c == 72


def _write_loss(path: Path, values: list[float], *, seed: int = 42) -> None:
    rows = [
        {
            "step": index + 1,
            "loss": loss,
            "model_hash": "model",
            "data_hash": "data",
            "schedule_hash": "schedule",
            "lora_config_hash": "lora",
            "seed": seed,
        }
        for index, loss in enumerate(values)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_loss_overlay_requires_a_paired_contract_and_publishes_svg(
    tmp_path: Path,
) -> None:
    packed = tmp_path / "packed.jsonl"
    reference = tmp_path / "reference.jsonl"
    _write_loss(packed, [2.0, 1.5, 1.1])
    _write_loss(reference, [2.0, 1.49, 1.11])
    analysis = analyze_loss_overlay(packed, reference)
    assert analysis["metrics"]["points"] == 3
    assert paired_loss_metrics([2.0, 1.5], [2.0, 1.4])["final_delta"] == pytest.approx(
        0.1
    )
    output = tmp_path / "published"
    publish_loss_overlay(
        packed, reference, output, left_label="packed", right_label="reference"
    )
    assert (output / "loss-overlay.json").is_file()
    assert "<svg" in (output / "loss-overlay.svg").read_text(encoding="utf-8")
    _write_loss(reference, [2.0, 1.49, 1.11], seed=43)
    with pytest.raises(ValueError, match="not paired"):
        analyze_loss_overlay(packed, reference)


def test_campaign_runs_gpu_lanes_and_labels_cross_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = {
        "schema": "packed_moe.validation_campaign.v1",
        "seed": 42,
        "implementations": [
            {
                "id": "ours",
                "command": ["ours"],
                "gpu_index": 0,
                "packed_checkpoint": "/implementation/artifact",
                "layer": 7,
            },
            {"id": "nf4", "command": ["nf4"], "gpu_index": 1},
        ],
        "cases": [
            {
                "id": "tiny",
                "tokens": 4,
                "packed_checkpoint": "/case/artifact",
                "layer": 3,
            }
        ],
        "comparisons": [{"left": "ours", "right": "nf4", "scope": "auto"}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    observed_worker_environments: dict[str, dict[str, str]] = {}

    def fake_resolve(
        implementation: dict[str, Any],
        *,
        environment_root: Path,
        repository_root: Path,
        prepare: bool,
    ) -> list[str]:
        del environment_root, repository_root, prepare
        return list(implementation["command"])

    def fake_worker(
        command: list[str],
        request: dict[str, Any],
        output_directory: str | Path,
        *,
        gpu_index: int,
        timeout_seconds: int,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
        del gpu_index, timeout_seconds
        observed_worker_environments[command[0]] = dict(extra_env or {})
        output = Path(output_directory)
        output.mkdir(parents=True)
        artifacts = {}
        for name in ("request", "worker_result", "stdout", "stderr"):
            artifact = output / f"{name}.txt"
            artifact.write_text(name, encoding="utf-8")
            artifacts[name] = str(artifact)
        if command[0] == "ours":
            assert request["packed_checkpoint"] == "/implementation/artifact"
            assert request["layer"] == 7
            assert request["case"]["packed_checkpoint"] == "/case/artifact"
            result = _worker_result("ours", "signed-w4", "a" * 64, latency_ms=1.0)
        else:
            assert "packed_checkpoint" not in request
            assert request["case"]["packed_checkpoint"] == "/case/artifact"
            result = _worker_result("nf4", "bnb-nf4", "b" * 64, latency_ms=2.0)
        result["case"] = request["case"]
        return result, {"summary": {"peak_power_w": 300.0}}, artifacts

    monkeypatch.setattr(
        "tools.validation.runner._resolve_command", fake_resolve
    )
    monkeypatch.setattr(
        "tools.validation.runner.run_isolated_worker", fake_worker
    )
    monkeypatch.setattr(
        "tools.validation.runner._repository_state",
        lambda _: {"revision": "c" * 40, "dirty": False, "dirty_paths": []},
    )
    output = tmp_path / "output"
    completion = run_campaign(
        manifest_path,
        output,
        environment_root=tmp_path / "environments",
        repository_root=tmp_path,
    )
    assert completion["status"] == "complete"
    assert len(completion["receipts"]) == 2
    assert len(completion["comparison_receipts"]) == 1
    assert observed_worker_environments["ours"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert observed_worker_environments["nf4"]["CUDA_VISIBLE_DEVICES"] == "1"
    comparison = json.loads(
        Path(completion["comparison_receipts"][0]).read_text(encoding="utf-8")
    )
    assert comparison["classification"]["scope"] == "cross_format_system_comparison"
    assert comparison["metrics"]["publication_term"] == "system latency ratio"
    assert comparison["metrics"]["right_over_left_latency_ratio"] > 1.9
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        run_campaign(
            manifest_path,
            output,
            environment_root=tmp_path / "environments",
            repository_root=tmp_path,
        )
