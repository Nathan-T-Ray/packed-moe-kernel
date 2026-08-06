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

"""Isolated environment preparation and campaign orchestration."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.validation.monitor import NvmlSampler
from tools.validation.provenance import get_competitor
from tools.validation.receipts import (
    CAMPAIGN_SCHEMA,
    COMPARISON_RECEIPT_SCHEMA,
    RECEIPT_SCHEMA,
    atomic_write_json,
    classify_comparison,
    sha256_file,
    validate_comparison_receipt,
    validate_receipt,
    validate_worker_result,
)


LOGGER = logging.getLogger(__name__)


def _run_checked(
    command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None
) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.returncode != 0:
        rendered = " ".join(command)
        raise RuntimeError(
            f"command failed ({completed.returncode}): {rendered}\n{completed.stdout}"
        )
    return completed.stdout


def _venv_python(environment: Path) -> Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _repository_state(repository_root: Path) -> dict[str, Any]:
    """Capture the source revision and dirty state used by a campaign."""

    revision = _run_checked(["git", "rev-parse", "HEAD"], cwd=repository_root).strip()
    status = _run_checked(["git", "status", "--porcelain"], cwd=repository_root)
    return {
        "revision": revision,
        "dirty": bool(status.strip()),
        "dirty_paths": sorted(
            line[3:] for line in status.splitlines() if len(line) > 3
        ),
    }


def _download_verified(url: str, expected_sha256: str, destination: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, destination.open(
        "wb"
    ) as output:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
            output.write(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"artifact SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )


def prepare_competitor(
    identifier: str, root: str | Path, *, uv_executable: str = "uv"
) -> dict[str, Any]:
    """Create an isolated competitor environment at an exact upstream revision.

    Existing environments are never overwritten. A matching sealed receipt is
    reused; any other pre-existing directory fails closed.
    """

    provenance = get_competitor(identifier)
    base = Path(root).resolve() / identifier
    seal = base / "environment.json"
    if seal.exists():
        existing = json.loads(seal.read_text(encoding="utf-8"))
        if existing.get("provenance") != provenance.to_dict():
            raise RuntimeError(
                f"existing environment at {base} has different provenance"
            )
        return existing
    if base.exists():
        raise RuntimeError(f"refusing to modify unsealed existing environment: {base}")
    base.mkdir(parents=True)
    environment = base / "venv"
    _run_checked(
        [
            uv_executable,
            "venv",
            str(environment),
            "--python",
            sys.executable,
            "--system-site-packages",
        ]
    )
    python = _venv_python(environment)

    source_checkout: Path | None = None
    if identifier == "e4b":
        if provenance.artifact_url is None or provenance.artifact_sha256 is None:
            raise RuntimeError("e4b artifact provenance is incomplete")
        wheel = base / "experts4bit_qlora-0.6.3-py3-none-any.whl"
        _download_verified(provenance.artifact_url, provenance.artifact_sha256, wheel)
        requirement = f"experts4bit-qlora @ {wheel.as_uri()}"
        _run_checked(
            [uv_executable, "pip", "install", "--python", str(python), requirement]
        )
    elif identifier == "woct":
        source_checkout = base / "source"
        _run_checked(
            [
                "git",
                "clone",
                "--filter=blob:none",
                provenance.source_url,
                str(source_checkout),
            ]
        )
        _run_checked(
            ["git", "checkout", "--detach", provenance.source_revision],
            cwd=source_checkout,
        )
        actual_revision = _run_checked(
            ["git", "rev-parse", "HEAD"], cwd=source_checkout
        ).strip()
        if actual_revision != provenance.source_revision:
            raise RuntimeError(
                f"woct checkout mismatch: expected {provenance.source_revision}, got {actual_revision}"
            )
        if provenance.compatibility_requirements:
            _run_checked(
                [
                    uv_executable,
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    *provenance.compatibility_requirements,
                ]
            )
        smoke_environment = dict(os.environ)
        smoke_environment["PYTHONPATH"] = str(source_checkout)
        _run_checked(
            [
                str(python),
                "-c",
                (
                    "import bitsandbytes, torch, transformers, triton; "
                    "from qwen3_moe_fused.kernels.fast_lora import fast_lora; "
                    "assert fast_lora is not None"
                ),
            ],
            env=smoke_environment,
        )
    else:
        raise AssertionError(f"unhandled competitor: {identifier}")

    freeze = _run_checked([uv_executable, "pip", "freeze", "--python", str(python)])
    receipt: dict[str, Any] = {
        "schema": "packed_moe.competitor_environment.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "provenance": provenance.to_dict(),
        "python": str(python),
        "python_version": _run_checked([str(python), "--version"]).strip(),
        "resolved_packages": sorted(
            line for line in freeze.splitlines() if line.strip()
        ),
        "source_checkout": (
            str(source_checkout) if source_checkout is not None else None
        ),
        "compatibility_requirements": list(provenance.compatibility_requirements),
    }
    atomic_write_json(seal, receipt)
    return receipt


def built_in_worker_command(
    identifier: str, environment_root: str | Path, repository_root: str | Path
) -> list[str]:
    """Resolve the isolated Python and built-in worker for a competitor."""

    base = Path(environment_root).resolve() / identifier
    seal = base / "environment.json"
    if not seal.is_file():
        raise RuntimeError(f"competitor environment is not prepared: {seal}")
    environment = json.loads(seal.read_text(encoding="utf-8"))
    expected = get_competitor(identifier).to_dict()
    if environment.get("provenance") != expected:
        raise RuntimeError(f"competitor environment provenance mismatch: {seal}")
    worker = (
        Path(repository_root).resolve()
        / "tools"
        / "validation"
        / "competitor_workers"
        / f"{identifier}_worker.py"
    )
    if not worker.is_file():
        raise RuntimeError(f"built-in worker is missing: {worker}")
    return [environment["python"], str(worker)]


def _worker_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    allowed = {
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HOME",
        "LOGNAME",
        "PATH",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRANSFORMERS_CACHE",
        "TRITON_CACHE_DIR",
        "USER",
        "XDG_CACHE_HOME",
    }
    environment = {key: value for key, value in os.environ.items() if key in allowed}
    environment["PYTHONNOUSERSITE"] = "1"
    if extra:
        environment.update({str(key): str(value) for key, value in extra.items()})
    return environment


def run_isolated_worker(
    command: list[str],
    request: dict[str, Any],
    output_directory: str | Path,
    *,
    gpu_index: int,
    timeout_seconds: int,
    extra_env: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Run one worker process while collecting NVML telemetry and immutable logs."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    request_path = output / "request.json"
    result_path = output / "worker-result.json"
    stdout_path = output / "stdout.log"
    stderr_path = output / "stderr.log"
    atomic_write_json(request_path, request)

    sampler = NvmlSampler(gpu_index=gpu_index)
    sampler.start()
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            process = subprocess.run(
                [
                    *command,
                    "--request",
                    str(request_path),
                    "--output",
                    str(result_path),
                ],
                env=_worker_environment(extra_env),
                check=False,
                stdout=stdout,
                stderr=stderr,
                text=True,
                timeout=timeout_seconds,
            )
    finally:
        sampler.stop()
    if process.returncode != 0:
        raise RuntimeError(
            f"worker exited {process.returncode}; see {stdout_path} and {stderr_path}. "
            "No automatic retry was attempted."
        )
    if not result_path.is_file():
        raise RuntimeError(f"worker did not produce {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    validate_worker_result(
        result, require_benchmark=request.get("action") == "benchmark"
    )
    artifacts = {
        "request": str(request_path),
        "worker_result": str(result_path),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
    return result, sampler.receipt(), artifacts


def _resolve_command(
    implementation: dict[str, Any],
    *,
    environment_root: Path,
    repository_root: Path,
    prepare: bool,
) -> list[str]:
    command = implementation.get("command")
    competitor = implementation.get("competitor")
    if command and competitor:
        raise ValueError(
            "implementation must specify either command or competitor, not both"
        )
    if command:
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(item, str) for item in command)
        ):
            raise ValueError("implementation command must be a non-empty string list")
        return command
    if not isinstance(competitor, str):
        raise ValueError("implementation must provide command or competitor")
    if prepare:
        prepare_competitor(competitor, environment_root)
    command = built_in_worker_command(competitor, environment_root, repository_root)
    if competitor == "woct":
        seal = json.loads(
            (environment_root / competitor / "environment.json").read_text(
                encoding="utf-8"
            )
        )
        implementation.setdefault("env", {})["PYTHONPATH"] = seal["source_checkout"]
    return command


def run_campaign(
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    environment_root: str | Path,
    repository_root: str | Path,
    prepare: bool = False,
) -> dict[str, Any]:
    """Run manifest jobs concurrently across GPUs and publish sealed receipts."""

    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(f"unexpected campaign schema: {manifest.get('schema')!r}")
    implementations = manifest.get("implementations")
    cases = manifest.get("cases")
    if not isinstance(implementations, list) or not implementations:
        raise ValueError("campaign requires at least one implementation")
    if not isinstance(cases, list) or not cases:
        raise ValueError("campaign requires at least one case")

    output = Path(output_directory).resolve()
    if (output / "completion.json").exists():
        raise RuntimeError(f"refusing to overwrite a completed campaign: {output}")
    output.mkdir(parents=True, exist_ok=True)
    frozen_manifest = output / "manifest.json"
    atomic_write_json(frozen_manifest, manifest)
    environment_path = Path(environment_root).resolve()
    repository_path = Path(repository_root).resolve()

    resolved: list[tuple[dict[str, Any], list[str]]] = []
    implementation_ids: set[str] = set()
    for implementation in implementations:
        implementation_id = implementation.get("id")
        if not isinstance(implementation_id, str) or not implementation_id:
            raise ValueError("every implementation requires a non-empty id")
        if implementation_id in implementation_ids:
            raise ValueError(f"duplicate implementation id: {implementation_id}")
        implementation_ids.add(implementation_id)
        command = _resolve_command(
            implementation,
            environment_root=environment_path,
            repository_root=repository_path,
            prepare=prepare,
        )
        resolved.append((implementation, command))

    case_ids: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("every case requires a non-empty id")
        if case_id in case_ids:
            raise ValueError(f"duplicate case id: {case_id}")
        case_ids.add(case_id)

    def run_job(
        implementation: dict[str, Any],
        command: list[str],
        case: dict[str, Any],
    ) -> tuple[str, str, dict[str, Any], Path]:
        implementation_id = implementation["id"]
        case_id = case["id"]
        run_directory = output / implementation_id / case_id
        request = {
            "schema": "packed_moe.worker_request.v1",
            "action": "benchmark",
            "implementation": implementation_id,
            "case": case,
            "seed": int(manifest.get("seed", 42)),
            "warmup_iterations": 10,
            "timed_iterations": 50,
            "tolerances": manifest.get(
                "tolerances",
                {
                    "forward_atol": 0.05,
                    "forward_rtol": 0.02,
                    "gradient_relative_l2": 0.01,
                },
            ),
        }
        for field in ("packed_checkpoint", "layer"):
            if field in implementation:
                request[field] = implementation[field]
            elif field in manifest:
                request[field] = manifest[field]
        gpu_index = int(implementation.get("gpu_index", 0))
        declared_environment = {
            str(key): str(value) for key, value in implementation.get("env", {}).items()
        }
        declared_visible_devices = declared_environment.get("CUDA_VISIBLE_DEVICES")
        if declared_visible_devices is not None and declared_visible_devices != str(
            gpu_index
        ):
            raise ValueError(
                f"{implementation_id} declares CUDA_VISIBLE_DEVICES={declared_visible_devices}, "
                f"but gpu_index={gpu_index}"
            )
        worker_environment = {
            **declared_environment,
            "CUDA_VISIBLE_DEVICES": str(gpu_index),
        }
        result, telemetry, artifacts = run_isolated_worker(
            command,
            request,
            run_directory,
            gpu_index=gpu_index,
            timeout_seconds=int(implementation.get("timeout_seconds", 7200)),
            extra_env=worker_environment,
        )
        sealed_artifacts = {
            name: {"path": path, "sha256": sha256_file(path)}
            for name, path in artifacts.items()
        }
        if result["precheck"]["status"] != "pass":
            raise RuntimeError(
                f"{implementation_id}/{case_id} failed its internal equivalence precheck; benchmark rejected"
            )
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "implementation": {
                "id": implementation_id,
                "command": command,
                "declared_quantization_format": implementation.get(
                    "quantization_format"
                ),
                "competitor": implementation.get("competitor"),
            },
            "case": case,
            "worker_result": result,
            "telemetry": telemetry,
            "artifacts": sealed_artifacts,
            "host": {
                "platform": platform.platform(),
                "python": sys.version,
            },
        }
        validate_receipt(receipt)
        receipt_path = run_directory / "receipt.json"
        atomic_write_json(receipt_path, receipt)
        return implementation_id, case_id, result, receipt_path

    lanes: dict[int, list[tuple[dict[str, Any], list[str], dict[str, Any]]]] = (
        defaultdict(list)
    )
    for implementation, command in resolved:
        for case in cases:
            lanes[int(implementation.get("gpu_index", 0))].append(
                (implementation, command, case)
            )

    def run_lane(
        jobs: list[tuple[dict[str, Any], list[str], dict[str, Any]]],
    ) -> list[tuple[str, str, dict[str, Any], Path]]:
        return [
            run_job(implementation, command, case)
            for implementation, command, case in jobs
        ]

    completed: dict[tuple[str, str], tuple[dict[str, Any], Path]] = {}
    with ThreadPoolExecutor(
        max_workers=len(lanes), thread_name_prefix="packed-moe-gpu"
    ) as executor:
        futures = {
            executor.submit(run_lane, jobs): gpu_index
            for gpu_index, jobs in lanes.items()
        }
        for future in as_completed(futures):
            for implementation_id, case_id, result, receipt_path in future.result():
                completed[(implementation_id, case_id)] = (result, receipt_path)

    receipts = [str(value[1]) for _, value in sorted(completed.items())]
    comparison_paths: list[str] = []
    comparisons = manifest.get("comparisons", [])
    if not isinstance(comparisons, list):
        raise ValueError("manifest comparisons must be a list")
    for declared in comparisons:
        if not isinstance(declared, dict):
            raise ValueError("every comparison must be an object")
        left_id = declared.get("left")
        right_id = declared.get("right")
        if left_id not in implementation_ids or right_id not in implementation_ids:
            raise ValueError(
                f"comparison references unknown implementations: {left_id!r}, {right_id!r}"
            )
        for case in cases:
            case_id = case["id"]
            left_result, left_path = completed[(left_id, case_id)]
            right_result, right_path = completed[(right_id, case_id)]
            classification = classify_comparison(
                left_result,
                right_result,
                requested_scope=str(declared.get("scope", "auto")),
            )
            left_median = float(left_result["benchmark"]["protocol"]["median_ms"])
            right_median = float(right_result["benchmark"]["protocol"]["median_ms"])
            publication_term = (
                "equivalent-kernel speed ratio"
                if classification["scope"] == "kernel_equivalent"
                else "system latency ratio"
            )
            comparison_receipt = {
                "schema": COMPARISON_RECEIPT_SCHEMA,
                "created_utc": datetime.now(UTC).isoformat(),
                "case_id": case_id,
                "left": {
                    "implementation_id": left_id,
                    "receipt_path": str(left_path),
                    "receipt_sha256": sha256_file(left_path),
                },
                "right": {
                    "implementation_id": right_id,
                    "receipt_path": str(right_path),
                    "receipt_sha256": sha256_file(right_path),
                },
                "classification": classification,
                "metrics": {
                    "publication_term": publication_term,
                    "left_median_ms": left_median,
                    "right_median_ms": right_median,
                    "right_over_left_latency_ratio": right_median / left_median,
                    "left_over_right_latency_ratio": left_median / right_median,
                    "left_torch_peak_allocated_bytes": left_result["benchmark"][
                        "memory"
                    ]["torch_peak_allocated_bytes"],
                    "right_torch_peak_allocated_bytes": right_result["benchmark"][
                        "memory"
                    ]["torch_peak_allocated_bytes"],
                },
            }
            validate_comparison_receipt(comparison_receipt)
            comparison_path = (
                output / "comparisons" / f"{left_id}-vs-{right_id}" / f"{case_id}.json"
            )
            atomic_write_json(comparison_path, comparison_receipt)
            comparison_paths.append(str(comparison_path))

    summary = {
        "schema": "packed_moe.validation_campaign_completion.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "manifest": str(frozen_manifest),
        "source_manifest_sha256": sha256_file(manifest_file),
        "repository": _repository_state(repository_path),
        "receipts": receipts,
        "comparison_receipts": sorted(comparison_paths),
        "status": "complete",
    }
    atomic_write_json(output / "completion.json", summary)
    return summary


def isolated_environment_plan(identifier: str, root: str | Path) -> dict[str, Any]:
    """Return the exact environment target without changing the filesystem."""

    provenance = get_competitor(identifier)
    base = Path(root).resolve() / identifier
    return {
        "identifier": identifier,
        "root": str(base),
        "python": str(_venv_python(base / "venv")),
        "provenance": provenance.to_dict(),
        "available_uv": shutil.which("uv"),
        "available_git": shutil.which("git"),
    }
