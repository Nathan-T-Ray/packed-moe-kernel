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

"""Validation worker for the signed group-64 packed SwiGLU MoE path.

The numerical A/B deliberately shares the production packed forward.  Its
reference dequantizes the same stored W4 values only for the two backward
matmuls.  A separate fully dequantized forward remains as an independent
forward-parity check.  This separation prevents harmless Marlin-versus-BLAS
forward rounding from being misreported as a backward-kernel error.
"""

from __future__ import annotations

import importlib
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as torch_functional


if __package__ in {None, ""}:
    # Keep ``python /absolute/path/packed_worker.py`` usable as required by the
    # external-worker contract without relying on the caller's PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.validation.competitor_workers._worker_common import (  # noqa: E402
    atomic_result,
    benchmark_cuda,
    comparison,
    environment_receipt,
    operation_signature,
    tensor_fingerprint,
    timing_summary,
    worker_arguments,
)


WORKER_REQUEST_SCHEMA = "packed_moe.worker_request.v1"
WORKER_RESULT_SCHEMA = "packed_moe.worker_result.v1"
QUANTIZATION_FORMAT = "signed-symmetric-w4-group64"
IMPLEMENTATION = "nemo-automodel-packed-w4-swiglu"
GROUP_SIZE = 64
ACTIVATION = "swiglu"
PACKED_BUFFER_NAMES = ("w13_packed", "w2_packed", "w13_scales", "w2_scales")
PACKED_EXPERT_CONFIG = {
    "format_version": 1,
    "quant_type": "uint4b8",
    "group_size": 64,
    "activation": "swiglu",
    "scale_dtype": "bfloat16",
}
PACKED_KEY_RE = re.compile(
    r"(?:(?:model\.layers)|(?:model\.language_model\.layers)|(?:mtp\.layers))"
    r"\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<buffer>w13_packed|w2_packed|w13_scales|w2_scales)"
)
DENSE_EXPERT_RE = re.compile(
    r"(?:(?:model\.layers)|(?:model\.language_model\.layers)|(?:mtp\.layers))"
    r"\.\d+\.mlp\.experts\.(?:\d+\.)?"
    r"(?:gate_proj|up_proj|down_proj|gate_up_proj|gate_and_up_projs|down_projs)"
    r"(?:\.weight)?$"
)


def _validate_case(case: dict[str, Any]) -> dict[str, int | str]:
    """Normalize a case while retaining the Qwen3-MoE production defaults."""

    if not isinstance(case, dict):
        raise ValueError("worker case must be an object")
    normalized: dict[str, int | str] = {
        "tokens": int(case.get("tokens", 256)),
        "num_experts": int(case.get("num_experts", 128)),
        "hidden_size": int(case.get("hidden_size", 2048)),
        "intermediate_size": int(case.get("intermediate_size", 768)),
        "top_k": int(case.get("top_k", 8)),
        "routing": str(case.get("routing", "balanced")),
        "group_size": int(case.get("group_size", GROUP_SIZE)),
        "activation": str(case.get("activation", ACTIVATION)),
        "activation_dtype": str(case.get("activation_dtype", "bfloat16")),
    }
    integer_fields = (
        "tokens",
        "num_experts",
        "hidden_size",
        "intermediate_size",
        "top_k",
        "group_size",
    )
    for name in integer_fields:
        if int(normalized[name]) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(normalized["top_k"]) > int(normalized["num_experts"]):
        raise ValueError("top_k cannot exceed num_experts")
    if (
        int(normalized["hidden_size"]) <= GROUP_SIZE
        or int(normalized["intermediate_size"]) <= GROUP_SIZE
    ):
        raise ValueError("hidden and intermediate sizes must be greater than 64")
    if (
        int(normalized["hidden_size"]) % GROUP_SIZE
        or int(normalized["intermediate_size"]) % GROUP_SIZE
    ):
        raise ValueError(
            "signed group-64 W4 requires hidden and intermediate dimensions divisible by 64"
        )
    if int(normalized["group_size"]) != GROUP_SIZE:
        raise ValueError("the signed packed worker supports exactly group_size=64")
    if normalized["activation"] != ACTIVATION:
        raise ValueError("the Qwen packed worker supports exactly activation='swiglu'")
    if normalized["activation_dtype"] != "bfloat16":
        raise ValueError("the publication worker requires BF16 activations")
    if normalized["routing"] not in {"balanced", "skewed"}:
        raise ValueError("routing must be balanced or skewed")
    return normalized


def _validate_tolerances(value: Any) -> dict[str, float]:
    """Validate the registered forward and gradient gates."""

    if not isinstance(value, dict):
        raise ValueError("worker request tolerances must be an object")
    required = ("forward_atol", "forward_rtol", "gradient_relative_l2")
    missing = [name for name in required if name not in value]
    if missing:
        raise ValueError(f"worker request tolerances are missing {missing}")
    normalized: dict[str, float] = {}
    for name in required:
        number = float(value[name])
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        normalized[name] = number
    return normalized


def _resolve_artifact_request(
    request: dict[str, Any],
    case: dict[str, Any],
) -> tuple[Path | None, int | None, str]:
    """Resolve optional artifact fields, with request-level values taking precedence."""

    checkpoint_value = (
        request["packed_checkpoint"]
        if "packed_checkpoint" in request
        else case.get("packed_checkpoint")
    )
    layer_value = request["layer"] if "layer" in request else case.get("layer")
    component_value = (
        request["component"]
        if "component" in request
        else case.get("component", "decoder")
    )
    if checkpoint_value is None and layer_value is None:
        if "component" in request or "component" in case:
            raise ValueError("component requires packed_checkpoint and layer")
        return None, None, "decoder"
    if checkpoint_value is None or layer_value is None:
        raise ValueError("packed_checkpoint and layer must be provided together")
    if not isinstance(checkpoint_value, str) or not checkpoint_value.strip():
        raise ValueError("packed_checkpoint must be a non-empty absolute path")
    checkpoint = Path(checkpoint_value)
    if not checkpoint.is_absolute():
        raise ValueError("packed_checkpoint must be an absolute path")
    if (
        isinstance(layer_value, bool)
        or not isinstance(layer_value, int)
        or layer_value < 0
    ):
        raise ValueError("layer must be a non-negative integer")
    if component_value not in {"decoder", "mtp"}:
        raise ValueError("component must be decoder or mtp")
    return checkpoint, layer_value, component_value


def _load_json_object(path: Path) -> dict[str, Any]:
    """Load a JSON object with a path-specific error."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON object from {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_shapes(case: dict[str, int | str]) -> dict[str, tuple[int, int, int]]:
    experts = int(case["num_experts"])
    hidden = int(case["hidden_size"])
    intermediate = int(case["intermediate_size"])
    return {
        "w13_packed": (experts, hidden // 16, 4 * intermediate),
        "w2_packed": (experts, intermediate // 16, 2 * hidden),
        "w13_scales": (experts, hidden // GROUP_SIZE, 2 * intermediate),
        "w2_scales": (experts, intermediate // GROUP_SIZE, hidden),
    }


def _validate_manifest_contract(
    checkpoint: Path,
    case: dict[str, int | str],
    layer: int,
    component: str = "decoder",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], set[str]]:
    """Validate the converter receipt, index coverage, and selected artifact slice."""

    if component not in {"decoder", "mtp"}:
        raise ValueError("component must be decoder or mtp")
    try:
        root = checkpoint.resolve(strict=True)
    except OSError as error:
        raise FileNotFoundError(
            f"packed checkpoint does not exist: {checkpoint}"
        ) from error
    if not root.is_dir():
        raise NotADirectoryError(f"packed checkpoint is not a directory: {root}")
    manifest_path = root / "validation_manifest.json"
    index_path = root / "model.safetensors.index.json"
    config_path = root / "config.json"
    sidecar_path = root / "packed_experts_config.json"
    for required in (manifest_path, index_path, config_path, sidecar_path):
        if not required.is_file() or required.is_symlink():
            raise FileNotFoundError(
                f"packed checkpoint requires a regular {required.name}"
            )

    manifest = _load_json_object(manifest_path)
    manifest_schema = manifest.get("schema")
    supported_schemas = {
        "nemo_automodel.qwen3_moe_packed_experts.v1",
        "nemo_automodel.qwen3_5_moe_packed_experts.v1",
    }
    if manifest_schema not in supported_schemas:
        raise ValueError("unexpected packed checkpoint validation-manifest schema")
    is_qwen3_5 = manifest_schema == "nemo_automodel.qwen3_5_moe_packed_experts.v1"
    if manifest.get("manifest_version") != 1:
        raise ValueError("packed checkpoint validation manifest must have version 1")
    if manifest.get("tensor_validation", {}).get("status") != "passed":
        raise ValueError("packed checkpoint tensor validation did not pass")
    if manifest.get("key_counts", {}).get("forbidden_dense_experts") != 0:
        raise ValueError(
            "packed checkpoint manifest reports forbidden dense expert tensors"
        )
    converter_config = manifest.get("converter", {}).get("packed_experts")
    if converter_config != PACKED_EXPERT_CONFIG:
        raise ValueError(
            f"unexpected packed-expert converter ABI: {converter_config!r}"
        )

    geometry = manifest.get("geometry")
    if not isinstance(geometry, dict):
        raise ValueError("packed checkpoint manifest is missing geometry")
    expected_geometry = {
        "hidden_size": int(case["hidden_size"]),
        "moe_intermediate_size": int(case["intermediate_size"]),
        "num_experts": int(case["num_experts"]),
        "num_experts_per_tok": int(case["top_k"]),
    }
    for name, expected in expected_geometry.items():
        if geometry.get(name) != expected:
            raise ValueError(
                f"packed checkpoint {name}={geometry.get(name)!r} does not match requested {expected}"
            )
    layer_ids = geometry.get("decoder_layer_ids" if is_qwen3_5 else "moe_layer_ids")
    if (
        not isinstance(layer_ids, list)
        or not layer_ids
        or any(
            isinstance(value, bool) or not isinstance(value, int) for value in layer_ids
        )
    ):
        raise ValueError("packed checkpoint manifest has invalid moe_layer_ids")
    mtp_layer_ids = geometry.get("mtp_layer_ids", []) if is_qwen3_5 else []
    if (
        not isinstance(mtp_layer_ids, list)
        or any(isinstance(value, bool) or not isinstance(value, int) for value in mtp_layer_ids)
    ):
        raise ValueError("packed checkpoint manifest has invalid mtp_layer_ids")
    if component == "mtp" and not is_qwen3_5:
        raise ValueError("MTP artifact selection is only valid for Qwen3.5/3.6")
    requested_layer_ids = mtp_layer_ids if component == "mtp" else layer_ids
    if layer not in requested_layer_ids:
        raise ValueError(f"requested {component} layer {layer} is not a packed MoE layer")

    config = _load_json_object(config_path)
    if is_qwen3_5:
        if config.get("model_type") != "qwen3_5_moe":
            raise ValueError("Qwen3.5/3.6 packed config has an unexpected model_type")
        config_geometry = config.get("text_config")
        if not isinstance(config_geometry, dict):
            raise ValueError("Qwen3.5/3.6 packed config is missing text_config")
        site_prefixes = {
            **{
                ("decoder", layer_id): f"model.language_model.layers.{layer_id}"
                for layer_id in layer_ids
            },
            **{
                ("mtp", layer_id): f"mtp.layers.{layer_id}"
                for layer_id in mtp_layer_ids
            },
        }
        sidecar = _load_json_object(sidecar_path)
        sidecar_abi = sidecar.get("abi")
        if (
            sidecar.get("decoder_and_mtp") is not True
            or sidecar.get("shared_experts") != "preserved_dense"
            or sidecar.get("vision_tower") != "preserved_dense"
        ):
            raise ValueError("Qwen3.5/3.6 packed sidecar contract is incomplete")
        components = manifest.get("components", {})
        if (
            components.get("decoder_routed_experts") != "packed"
            or components.get("shared_experts") != "preserved_dense"
            or components.get("vision_tower") != "preserved_dense"
        ):
            raise ValueError("Qwen3.5/3.6 packed component contract is incomplete")
        if mtp_layer_ids and components.get("mtp_routed_experts") != "packed":
            raise ValueError("Qwen3.5/3.6 MTP routed experts were not validated as packed")
    else:
        if config.get("model_type") != "qwen3_moe":
            raise ValueError("Qwen3 packed config has an unexpected model_type")
        config_geometry = config
        site_prefixes = {
            ("decoder", layer_id): f"model.layers.{layer_id}"
            for layer_id in layer_ids
        }
        sidecar_abi = _load_json_object(sidecar_path)
    selected_prefix = site_prefixes[(component, layer)]

    if config_geometry.get("packed_experts") != PACKED_EXPERT_CONFIG:
        raise ValueError("config.json packed_experts does not match the validated ABI")
    for config_name, geometry_name in (
        ("hidden_size", "hidden_size"),
        ("moe_intermediate_size", "moe_intermediate_size"),
        ("num_experts", "num_experts"),
        ("num_experts_per_tok", "num_experts_per_tok"),
    ):
        if config_geometry.get(config_name) != geometry.get(geometry_name):
            raise ValueError(
                f"config.json {config_name} disagrees with validation manifest"
            )
    if sidecar_abi != PACKED_EXPERT_CONFIG:
        raise ValueError("packed_experts_config.json does not match the validated ABI")

    index = _load_json_object(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("safetensors index must contain a non-empty weight_map")
    if not all(
        isinstance(key, str) and isinstance(filename, str) and filename
        for key, filename in weight_map.items()
    ):
        raise ValueError("safetensors index weight_map must map strings to filenames")
    unsafe_filenames = sorted(
        {
            filename
            for filename in weight_map.values()
            if Path(filename).name != filename
        }
    )
    if unsafe_filenames:
        raise ValueError(
            f"safetensors index contains unsafe shard names: {unsafe_filenames}"
        )

    expected_packed_keys = {
        f"{prefix}.mlp.experts.{name}"
        for prefix in site_prefixes.values()
        for name in PACKED_BUFFER_NAMES
    }
    observed_packed_keys = {key for key in weight_map if PACKED_KEY_RE.fullmatch(key)}
    if observed_packed_keys != expected_packed_keys:
        raise ValueError(
            "packed tensor index coverage mismatch: "
            f"missing={sorted(expected_packed_keys - observed_packed_keys)}, "
            f"unexpected={sorted(observed_packed_keys - expected_packed_keys)}"
        )
    forbidden = sorted(key for key in weight_map if DENSE_EXPERT_RE.fullmatch(key))
    if forbidden:
        raise ValueError(
            f"safetensors index contains forbidden dense expert tensors: {forbidden[:3]}"
        )
    expected_selected = {
        name: f"{selected_prefix}.mlp.experts.{name}"
        for name in PACKED_BUFFER_NAMES
    }
    missing_selected = sorted(
        key for key in expected_selected.values() if key not in weight_map
    )
    if missing_selected:
        raise ValueError(
            f"selected layer is missing packed tensors: {missing_selected}"
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("packed checkpoint validation manifest is missing files")
    entries = files.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(
            "packed checkpoint validation manifest has invalid file entries"
        )
    if files.get("count") != len(entries):
        raise ValueError(
            "packed checkpoint validation manifest file count is inconsistent"
        )
    if (
        files.get("hash_scope")
        != "all regular artifact files except validation_manifest.json"
    ):
        raise ValueError(
            "packed checkpoint validation manifest has unexpected hash scope"
        )
    actual_files = {
        path.name
        for path in root.iterdir()
        if path.is_file()
        and not path.is_symlink()
        and path.name != "validation_manifest.json"
    }
    if actual_files != set(entries):
        raise ValueError(
            "packed checkpoint file set differs from validation manifest: "
            f"missing={sorted(set(entries) - actual_files)}, "
            f"unexpected={sorted(actual_files - set(entries))}"
        )

    selected_shards = {weight_map[key] for key in expected_selected.values()}
    verified_names = {
        "model.safetensors.index.json",
        "config.json",
        "packed_experts_config.json",
        *selected_shards,
    }
    verified_hashes: dict[str, str] = {}
    for name in sorted(verified_names):
        entry = entries.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"validation manifest has no file receipt for {name}")
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(
                f"validated artifact file is missing or unsafe: {name}"
            )
        if entry.get("bytes") != path.stat().st_size:
            raise ValueError(f"validated artifact byte count changed for {name}")
        observed_sha = _sha256_file(path)
        if entry.get("sha256") != observed_sha:
            raise ValueError(f"validated artifact SHA-256 changed for {name}")
        verified_hashes[name] = observed_sha
    artifact = {
        "mode": "packed_checkpoint",
        "model_family": "qwen3_5_moe" if is_qwen3_5 else "qwen3_moe",
        "path": str(root),
        "component": component,
        "layer": layer,
        "validation_manifest_sha256": _sha256_file(manifest_path),
        "verified_files": verified_hashes,
        "tensor_keys": expected_selected,
    }
    return artifact, index, expected_selected, selected_shards


def _load_artifact_tensors(
    checkpoint: Path,
    case: dict[str, int | str],
    layer: int,
    component: str = "decoder",
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], dict[str, Any]
]:
    """Load and validate one exact packed expert layer on CPU."""

    artifact, index, selected_keys, selected_shards = _validate_manifest_contract(
        checkpoint, case, layer, component
    )
    root = Path(artifact["path"])
    weight_map = index["weight_map"]
    from safetensors import safe_open

    loaded: dict[str, torch.Tensor] = {}
    for filename in sorted(selected_shards):
        keys_for_shard = {
            key for key, mapped in weight_map.items() if mapped == filename
        }
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            actual_keys = set(shard.keys())
            if actual_keys != keys_for_shard:
                raise ValueError(
                    f"safetensors index/shard mismatch for {filename}: "
                    f"missing={sorted(keys_for_shard - actual_keys)}, "
                    f"unexpected={sorted(actual_keys - keys_for_shard)}"
                )
            for name, key in selected_keys.items():
                if weight_map[key] == filename:
                    loaded[name] = shard.get_tensor(key)
    missing = sorted(set(PACKED_BUFFER_NAMES) - loaded.keys())
    if missing:
        raise ValueError(f"selected layer could not load packed tensors: {missing}")

    expected_shapes = _expected_shapes(case)
    for name, tensor in loaded.items():
        expected_dtype = torch.int32 if name.endswith("_packed") else torch.bfloat16
        if tuple(tensor.shape) != expected_shapes[name]:
            raise ValueError(
                f"layer {layer} {name} has shape {tuple(tensor.shape)}; "
                f"expected {expected_shapes[name]}"
            )
        if tensor.dtype != expected_dtype:
            raise TypeError(
                f"layer {layer} {name} has dtype {tensor.dtype}; expected {expected_dtype}"
            )
    tensors = tuple(loaded[name].contiguous() for name in PACKED_BUFFER_NAMES)
    return tensors, artifact


def _load_kernel_api() -> (
    tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Path]
):
    """Import the production kernel lazily so CPU contract tests can import this module."""

    module = importlib.import_module("packed_moe")
    return (
        module.pack_frozen_int4_moe,
        module.dequantize_marlin_weight,
        module.frozen_int4_moe,
        Path(module.__file__).resolve(),
    )


def _routes(
    case: dict[str, int | str],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Construct deterministic unique top-k routes and FP32 routing weights."""

    tokens = int(case["tokens"])
    experts = int(case["num_experts"])
    top_k = int(case["top_k"])
    if case["routing"] == "balanced":
        starts = torch.arange(tokens, device="cuda", dtype=torch.long).remainder(
            experts
        )
        offsets = torch.arange(top_k, device="cuda", dtype=torch.long)
        indices = (starts[:, None] + offsets[None, :]) % experts
    else:
        hot_experts = max(top_k, min(experts, 8))
        indices = torch.stack(
            [
                torch.randperm(hot_experts, device="cuda", generator=generator)[:top_k]
                for _ in range(tokens)
            ]
        )
    logits = torch.randn(
        tokens, top_k, device="cuda", dtype=torch.float32, generator=generator
    )
    weights = torch.softmax(logits, dim=-1).contiguous()
    indices = indices.to(torch.int32).contiguous()
    histogram = torch.bincount(indices.reshape(-1).long(), minlength=experts)
    route_diagnostics = {
        "nonempty_experts": int((histogram > 0).sum().item()),
        "minimum_routes_per_expert": int(histogram.min().item()),
        "maximum_routes_per_expert": int(histogram.max().item()),
        "total_routes": int(histogram.sum().item()),
        "routing_weight_row_sum_max_error": float(
            (weights.sum(dim=-1) - 1.0).abs().max().item()
        ),
    }
    return indices, weights, route_diagnostics


def _dequantize_stacks(
    dequantize: Callable[..., torch.Tensor],
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    experts: int,
    hidden: int,
    intermediate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode every expert from the exact stored Marlin representation."""

    with torch.no_grad():
        gate_up = torch.stack(
            [
                dequantize(
                    w13_packed[expert], w13_scales[expert], hidden, 2 * intermediate
                )
                for expert in range(experts)
            ]
        )
        down = torch.stack(
            [
                dequantize(w2_packed[expert], w2_scales[expert], intermediate, hidden)
                for expert in range(experts)
            ]
        )
    return gate_up, down


def _activation(preactivation: torch.Tensor, intermediate: int) -> torch.Tensor:
    """Apply the independent PyTorch SwiGLU reference."""

    gate = preactivation[..., :intermediate]
    up = preactivation[..., intermediate:]
    return torch_functional.silu(gate) * up


def _dequantized_forward(
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a grouped, fully dequantized BF16 forward for output parity."""

    tokens, hidden = hidden_states.shape
    top_k = expert_ids.shape[1]
    experts = gate_up.shape[0]
    intermediate = down.shape[1]
    flat_ids = expert_ids.reshape(-1).long()
    route_inputs = (
        hidden_states[:, None, :].expand(tokens, top_k, hidden).reshape(-1, hidden)
    )
    route_outputs = torch.empty_like(route_inputs)
    with torch.no_grad():
        for expert in range(experts):
            positions = torch.where(flat_ids == expert)[0]
            if positions.numel() == 0:
                continue
            projected = route_inputs.index_select(0, positions).matmul(gate_up[expert])
            activated = _activation(projected, intermediate)
            values = activated.matmul(down[expert])
            route_outputs.index_copy_(0, positions, values)
        output = (
            (
                route_outputs.reshape(tokens, top_k, hidden).float()
                * routing_weights.float().unsqueeze(-1)
            )
            .sum(dim=1)
            .to(hidden_states.dtype)
        )
    return output, route_outputs


def _production_evaluation(
    operation: Callable[..., torch.Tensor],
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_ids: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    upstream: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the signed packed path and retain immutable forward state."""

    w13_packed, w2_packed, w13_scales, w2_scales = packed
    hidden = hidden_states.detach().clone().requires_grad_(True)
    routing = routing_weights.detach().clone().requires_grad_(True)
    output = operation(
        hidden,
        w13_packed,
        w2_packed,
        w13_scales,
        w2_scales,
        routing,
        expert_ids,
        group_size=GROUP_SIZE,
        activation=ACTIVATION,
    )
    saved = output.grad_fn.saved_tensors
    if len(saved) < 2:
        raise RuntimeError(
            "packed autograd path did not expose its required forward intermediates"
        )
    packed_preactivation = saved[0].detach().clone()
    packed_expert_output = saved[1].detach().clone()
    hidden_gradient, routing_gradient = torch.autograd.grad(
        (output.float() * upstream.float()).sum(),
        (hidden, routing),
    )
    return {
        "output": output.detach(),
        "hidden_gradient": hidden_gradient.detach(),
        "routing_gradient": routing_gradient.detach(),
        "packed_preactivation": packed_preactivation,
        "packed_expert_output": packed_expert_output,
    }


def _dequantized_backward(
    packed_preactivation: torch.Tensor,
    packed_expert_output: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_ids: torch.Tensor,
    upstream: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate from the same packed forward while decoding weights in backward."""

    tokens, top_k = expert_ids.shape
    hidden = upstream.shape[-1]
    intermediate = down.shape[1]
    experts = gate_up.shape[0]
    flat_ids = expert_ids.reshape(-1).long()
    effective_upstream = upstream.to(packed_expert_output.dtype)
    reference_preactivation = packed_preactivation.detach().clone().requires_grad_(True)
    reference_route_outputs = torch.zeros(
        tokens * top_k,
        hidden,
        device=upstream.device,
        dtype=gate_up.dtype,
    )
    for expert in range(experts):
        positions = torch.where(flat_ids == expert)[0]
        if positions.numel() == 0:
            continue
        activated = _activation(
            reference_preactivation.index_select(0, positions), intermediate
        )
        values = activated.matmul(down[expert])
        reference_route_outputs = reference_route_outputs.index_copy(
            0, positions, values
        )
    reference_loss = (
        reference_route_outputs.reshape(tokens, top_k, hidden).float()
        * routing_weights.float().unsqueeze(-1)
        * effective_upstream.float().unsqueeze(1)
    ).sum()
    (grad_preactivation,) = torch.autograd.grad(reference_loss, reference_preactivation)

    grad_input_routes = torch.empty(
        tokens * top_k,
        hidden,
        device=upstream.device,
        dtype=gate_up.dtype,
    )
    with torch.no_grad():
        for expert in range(experts):
            positions = torch.where(flat_ids == expert)[0]
            if positions.numel() == 0:
                continue
            values = grad_preactivation.index_select(0, positions).matmul(
                gate_up[expert].T
            )
            grad_input_routes.index_copy_(0, positions, values)
        hidden_gradient = (
            grad_input_routes.reshape(tokens, top_k, hidden)
            .float()
            .sum(dim=1)
            .to(gate_up.dtype)
        )
        routing_gradient = (
            packed_expert_output.reshape(tokens, top_k, hidden).float()
            * effective_upstream.float().unsqueeze(1)
        ).sum(dim=-1)
    return hidden_gradient, routing_gradient, reference_route_outputs.detach()


def _route_groups(expert_ids: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    """Precompute immutable route positions for the reference expert loop."""

    flat_ids = expert_ids.reshape(-1).long()
    return tuple(
        (int(expert), torch.where(flat_ids == expert)[0])
        for expert in torch.unique(flat_ids, sorted=True).tolist()
    )


def _materializing_dequantized_backward(
    packed_preactivation: torch.Tensor,
    packed_expert_output: torch.Tensor,
    routing_weights: torch.Tensor,
    upstream: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dequantize: Callable[..., torch.Tensor],
    route_groups: tuple[tuple[int, torch.Tensor], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Faithful slow backward that materializes one stored expert at a time."""

    w13_packed, w2_packed, w13_scales, w2_scales = packed
    tokens, top_k = routing_weights.shape
    hidden = upstream.shape[-1]
    intermediate = packed_preactivation.shape[-1] // 2
    routes = tokens * top_k
    if packed_preactivation.shape != (routes, 2 * intermediate):
        raise ValueError("packed preactivation has incompatible route geometry")
    if packed_expert_output.shape != (routes, hidden):
        raise ValueError("packed expert output has incompatible route geometry")
    token_for_route = torch.arange(routes, device=upstream.device) // top_k
    effective_upstream = upstream.to(packed_expert_output.dtype)

    with torch.no_grad():
        grad_hidden = torch.empty(
            routes,
            intermediate,
            dtype=w13_scales.dtype,
            device=upstream.device,
        )
        for expert, route_ids in route_groups:
            dense_w2 = dequantize(
                w2_packed[expert],
                w2_scales[expert],
                intermediate,
                hidden,
                GROUP_SIZE,
            )
            values = (
                effective_upstream.index_select(0, token_for_route[route_ids])
                .to(dense_w2.dtype)
                .matmul(dense_w2.T)
            )
            grad_hidden.index_copy_(0, route_ids, values)
            del dense_w2

        gate = packed_preactivation[:, :intermediate].float()
        up = packed_preactivation[:, intermediate:].float()
        sigmoid = torch.sigmoid(gate)
        silu = gate * sigmoid
        silu_grad = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        weighted_grad = grad_hidden.float() * routing_weights.reshape(-1, 1).float()
        grad_preactivation = torch.cat(
            (weighted_grad * silu_grad * up, weighted_grad * silu),
            dim=-1,
        ).to(w13_scales.dtype)
        del grad_hidden, gate, up, sigmoid, silu, silu_grad, weighted_grad

        grad_input_routes = torch.empty(
            routes,
            hidden,
            dtype=w13_scales.dtype,
            device=upstream.device,
        )
        for expert, route_ids in route_groups:
            dense_w13 = dequantize(
                w13_packed[expert],
                w13_scales[expert],
                hidden,
                2 * intermediate,
                GROUP_SIZE,
            )
            values = grad_preactivation.index_select(0, route_ids).matmul(dense_w13.T)
            grad_input_routes.index_copy_(0, route_ids, values)
            del dense_w13
        hidden_gradient = (
            grad_input_routes.reshape(tokens, top_k, hidden)
            .float()
            .sum(dim=1)
            .to(w13_scales.dtype)
        )
        routing_gradient = (
            packed_expert_output.reshape(tokens, top_k, hidden).float()
            * effective_upstream.float().unsqueeze(1)
        ).sum(dim=-1)
    if not _all_finite((hidden_gradient, routing_gradient)):
        raise FloatingPointError(
            "dequantize-in-backward reference produced non-finite gradients"
        )
    return hidden_gradient, routing_gradient


def _all_finite(tensors: tuple[torch.Tensor, ...]) -> bool:
    return all(bool(torch.isfinite(tensor.float()).all().item()) for tensor in tensors)


def _complete_allocator_memory(memory: dict[str, float | int]) -> dict[str, int]:
    """Attach post-iteration baselines and incremental allocator peaks."""

    completed = {name: int(value) for name, value in memory.items()}
    current_allocated = int(torch.cuda.memory_allocated())
    current_reserved = int(torch.cuda.memory_reserved())
    completed.update(
        {
            "torch_post_benchmark_allocated_bytes": current_allocated,
            "torch_post_benchmark_reserved_bytes": current_reserved,
            "torch_peak_incremental_allocated_bytes": max(
                0,
                completed["torch_peak_allocated_bytes"] - current_allocated,
            ),
            "torch_peak_incremental_reserved_bytes": max(
                0,
                completed["torch_peak_reserved_bytes"] - current_reserved,
            ),
        }
    )
    return completed


def _main() -> None:
    args = worker_arguments()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if request.get("schema") != WORKER_REQUEST_SCHEMA:
        raise ValueError("unexpected worker request schema")
    if request.get("action") not in {"precheck", "benchmark"}:
        raise ValueError("worker action must be precheck or benchmark")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    raw_case = request.get("case")
    case = _validate_case(raw_case)
    packed_checkpoint, layer, component = _resolve_artifact_request(request, raw_case)
    tolerances = _validate_tolerances(request.get("tolerances"))
    seed = int(request.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pack, dequantize, operation, kernel_path = _load_kernel_api()

    experts = int(case["num_experts"])
    hidden_size = int(case["hidden_size"])
    intermediate = int(case["intermediate_size"])
    tokens = int(case["tokens"])
    dtype = torch.bfloat16

    if packed_checkpoint is not None:
        assert layer is not None
        cpu_packed, weight_source = _load_artifact_tensors(
            packed_checkpoint, case, layer, component
        )
        w13_packed, w2_packed, w13_scales, w2_scales = (
            tensor.to(device="cuda", non_blocking=False) for tensor in cpu_packed
        )
        del cpu_packed
    else:
        # Synthetic mode is retained for smoke tests and unit-sized validation.
        gate_up_float = (
            torch.randn(
                experts,
                hidden_size,
                2 * intermediate,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            * 0.02
        )
        down_float = (
            torch.randn(
                experts,
                intermediate,
                hidden_size,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            * 0.02
        )
        w13_packed, w2_packed, w13_scales, w2_scales = pack(gate_up_float, down_float)
        del gate_up_float, down_float
        weight_source = {"mode": "synthetic", "seed": seed}
    packed = (w13_packed, w2_packed, w13_scales, w2_scales)

    hidden_states = torch.randn(
        tokens,
        hidden_size,
        device="cuda",
        dtype=dtype,
        generator=generator,
    )
    expert_ids, routing_weights, route_diagnostics = _routes(case, generator)
    route_groups = _route_groups(expert_ids)
    upstream = torch.randn(
        tokens,
        hidden_size,
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )

    production = _production_evaluation(
        operation,
        hidden_states,
        routing_weights,
        expert_ids,
        packed,
        upstream,
    )
    gate_up, down = _dequantize_stacks(
        dequantize,
        *packed,
        experts=experts,
        hidden=hidden_size,
        intermediate=intermediate,
    )
    dequantized_output, dequantized_route_outputs = _dequantized_forward(
        hidden_states,
        routing_weights,
        expert_ids,
        gate_up,
        down,
    )
    autograd_hidden_gradient, autograd_routing_gradient, reference_route_outputs = (
        _dequantized_backward(
            production["packed_preactivation"],
            production["packed_expert_output"],
            routing_weights,
            expert_ids,
            upstream,
            gate_up,
            down,
        )
    )
    reference_hidden_gradient, reference_routing_gradient = (
        _materializing_dequantized_backward(
            production["packed_preactivation"],
            production["packed_expert_output"],
            routing_weights,
            upstream,
            packed,
            dequantize,
            route_groups,
        )
    )

    metrics = {
        "forward": comparison(production["output"], dequantized_output),
        "hidden_gradient": comparison(
            production["hidden_gradient"], reference_hidden_gradient
        ),
        "routing_gradient": comparison(
            production["routing_gradient"], reference_routing_gradient
        ),
    }
    diagnostic_metrics = {
        "packed_expert_output_vs_full_dequant_forward": comparison(
            production["packed_expert_output"],
            dequantized_route_outputs,
        ),
        "packed_expert_output_vs_same_forward_reference_replay": comparison(
            production["packed_expert_output"],
            reference_route_outputs,
        ),
        "materializing_vs_autograd_hidden_gradient": comparison(
            reference_hidden_gradient,
            autograd_hidden_gradient,
        ),
        "materializing_vs_autograd_routing_gradient": comparison(
            reference_routing_gradient,
            autograd_routing_gradient,
        ),
        "forward_reference_max_abs": float(
            dequantized_output.float().abs().max().item()
        ),
        "hidden_gradient_reference_max_abs": float(
            reference_hidden_gradient.float().abs().max().item()
        ),
        "routing_gradient_reference_max_abs": float(
            reference_routing_gradient.float().abs().max().item()
        ),
    }
    forward_ok = bool(
        torch.allclose(
            production["output"].float(),
            dequantized_output.float(),
            atol=tolerances["forward_atol"],
            rtol=tolerances["forward_rtol"],
        )
    )
    gradient_relative_l2_ok = all(
        metrics[name]["relative_l2"] <= tolerances["gradient_relative_l2"]
        for name in ("hidden_gradient", "routing_gradient")
    )
    gradient_elementwise_ok = all(
        torch.allclose(
            actual.float(),
            reference.float(),
            atol=tolerances["forward_atol"],
            rtol=tolerances["forward_rtol"],
        )
        for actual, reference in (
            (production["hidden_gradient"], reference_hidden_gradient),
            (production["routing_gradient"], reference_routing_gradient),
        )
    )
    gradient_ok = bool(gradient_relative_l2_ok and gradient_elementwise_ok)
    finite = _all_finite(
        (
            production["output"],
            production["hidden_gradient"],
            production["routing_gradient"],
            dequantized_output,
            reference_hidden_gradient,
            reference_routing_gradient,
            autograd_hidden_gradient,
            autograd_routing_gradient,
        )
    )
    precheck_ok = bool(forward_ok and gradient_ok and finite)

    fingerprint = tensor_fingerprint(
        (
            ("w13_packed", w13_packed),
            ("w2_packed", w2_packed),
            ("w13_scales", w13_scales),
            ("w2_scales", w2_scales),
        ),
        {
            "format": QUANTIZATION_FORMAT,
            "packing": "vllm-0.20-marlin-uint4b8",
            "code_domain": [-8, 7],
            "group_size": GROUP_SIZE,
            "scale_dtype": str(w13_scales.dtype),
            "gate_up_shape": [experts, hidden_size, 2 * intermediate],
            "down_shape": [experts, intermediate, hidden_size],
        },
    )
    signature = operation_signature(
        {
            "operation": "routed-swiglu-expert-forward-backward",
            "forward": True,
            "gradients": ["hidden_states", "routing_weights"],
            "geometry": case,
            "activation": "silu(gate) * up",
            "activation_dtype": "bfloat16",
            "routing_weight_dtype": "float32",
            "routing_reduction": "fp32-weighted-sum",
            "frozen_expert_weights": True,
        }
    )
    result: dict[str, Any] = {
        "schema": WORKER_RESULT_SCHEMA,
        "status": "pass" if precheck_ok else "fail",
        "implementation": IMPLEMENTATION,
        "quantization_format": QUANTIZATION_FORMAT,
        "effective_weight_fingerprint": fingerprint,
        "operation_signature": signature,
        "case": case,
        "weight_source": weight_source,
        "precheck": {
            "kind": "internal_dequant_reference",
            "status": "pass" if precheck_ok else "fail",
            "finite": finite,
            "metrics": metrics,
            "diagnostics": {
                "reference_contract": "same-packed-forward-dequantize-in-backward",
                "independent_forward_reference": "fully-dequantized-bfloat16",
                "forward_elementwise_close": forward_ok,
                "gradient_relative_l2_close": gradient_relative_l2_ok,
                "gradient_elementwise_close": gradient_elementwise_ok,
                "route_distribution": route_diagnostics,
                **diagnostic_metrics,
            },
            "tolerances": tolerances,
        },
        "environment": environment_receipt(
            ["torch", "triton", "vllm"],
            {"frozen_int4_moe": str(kernel_path)},
        ),
    }

    if request.get("action") == "benchmark" and precheck_ok:
        del (
            gate_up,
            down,
            dequantized_output,
            dequantized_route_outputs,
            autograd_hidden_gradient,
            autograd_routing_gradient,
            reference_hidden_gradient,
            reference_routing_gradient,
            reference_route_outputs,
            production,
        )
        torch.cuda.empty_cache()
        production_hidden = hidden_states.detach().clone().requires_grad_(True)
        production_routing = routing_weights.detach().clone().requires_grad_(True)

        def production_iteration() -> None:
            output = operation(
                production_hidden,
                w13_packed,
                w2_packed,
                w13_scales,
                w2_scales,
                production_routing,
                expert_ids,
                group_size=GROUP_SIZE,
                activation=ACTIVATION,
            )
            torch.autograd.grad(
                (output.float() * upstream).sum(),
                (production_hidden, production_routing),
                retain_graph=False,
                create_graph=False,
            )

        warmup = int(request["warmup_iterations"])
        timed = int(request["timed_iterations"])
        timings, raw_memory = benchmark_cuda(production_iteration, warmup, timed)
        memory = _complete_allocator_memory(raw_memory)
        production_protocol = timing_summary(timings, warmup, timed)

        del production_hidden, production_routing
        torch.cuda.empty_cache()
        reference_hidden = hidden_states.detach().clone().requires_grad_(True)
        reference_routing = routing_weights.detach().clone().requires_grad_(True)

        def reference_iteration() -> None:
            output = operation(
                reference_hidden,
                w13_packed,
                w2_packed,
                w13_scales,
                w2_scales,
                reference_routing,
                expert_ids,
                group_size=GROUP_SIZE,
                activation=ACTIVATION,
            )
            saved = output.grad_fn.saved_tensors
            if len(saved) < 2:
                raise RuntimeError(
                    "packed forward did not retain reference intermediates"
                )
            _materializing_dequantized_backward(
                saved[0],
                saved[1],
                reference_routing,
                upstream,
                packed,
                dequantize,
                route_groups,
            )

        reference_timings, reference_raw_memory = benchmark_cuda(
            reference_iteration, warmup, timed
        )
        reference_memory = _complete_allocator_memory(reference_raw_memory)
        reference_protocol = timing_summary(reference_timings, warmup, timed)
        packed_median = float(production_protocol["median_ms"])
        reference_median = float(reference_protocol["median_ms"])
        result["benchmark"] = {
            "scope": "full-routed-expert-forward-backward",
            "protocol": production_protocol,
            "timings_ms": timings,
            "memory": memory,
            "reference": {
                "scope": "same-packed-forward-dequantize-in-backward",
                "protocol": reference_protocol,
                "timings_ms": reference_timings,
                "memory": reference_memory,
            },
            "comparison": {
                "packed_speedup_over_reference": reference_median / packed_median,
                "reference_over_packed_latency_ratio": reference_median / packed_median,
                "packed_over_reference_latency_ratio": packed_median / reference_median,
                "packed_peak_allocated_savings_bytes": (
                    reference_memory["torch_peak_allocated_bytes"]
                    - memory["torch_peak_allocated_bytes"]
                ),
                "packed_peak_reserved_savings_bytes": (
                    reference_memory["torch_peak_reserved_bytes"]
                    - memory["torch_peak_reserved_bytes"]
                ),
                "packed_incremental_scratch_savings_bytes": (
                    reference_memory["torch_peak_incremental_allocated_bytes"]
                    - memory["torch_peak_incremental_allocated_bytes"]
                ),
            },
        }
    atomic_result(args.output, result)


if __name__ == "__main__":
    _main()
