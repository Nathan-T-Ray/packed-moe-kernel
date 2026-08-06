#!/usr/bin/env python3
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

"""One-GPU Qwen3 packed-MoE LoRA fit gate.

The gate loads the native packed artifact through NeMo AutoModel's ordinary
checkpoint loader. A temporary constructor tripwire makes an accidental dense
MoE allocation fail before the expert bank can consume device memory. Only
rank-16 q/k/v/o LoRA parameters are optimized; packed experts and the complete
base model remain frozen.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as torch_functional

from tools.validation.receipts import atomic_write_json, sha256_file

QWEN_FIT_GATE_SCHEMA = "packed_moe.qwen3_fit_gate_receipt.v1"
PACKED_ARTIFACT_SCHEMA = "nemo_automodel.qwen3_moe_packed_experts.v1"
PACKED_BUFFER_NAMES = ("w13_packed", "w2_packed", "w13_scales", "w2_scales")
LORA_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_RANK = 16
LORA_ALPHA = 32
DEFAULT_SEED = 42
DEFAULT_SEQUENCE_LENGTH = 1024
DEFAULT_VRAM_LIMIT_BYTES = 24 * 1024**3
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_EXPERT_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)\.mlp\.experts\.")
_PACKED_EXPERT_RE = re.compile(
    r"(?:^|\.)layers\.(?P<layer>\d+)\.mlp\.experts\." r"(?P<buffer>w13_packed|w2_packed|w13_scales|w2_scales)$"
)
_PACKED_MODULE_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)\.mlp\.experts$")
_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class FitGateFailure(RuntimeError):
    """Expected gate failure with a stable stage and machine-readable kind."""

    def __init__(
        self,
        stage: str,
        kind: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.kind = kind
        self.details = dict(details or {})


class DenseExpertAllocationAttempt(FitGateFailure):
    """Raised if the ordinary dense MoE constructor runs during packed load."""

    def __init__(self) -> None:
        super().__init__(
            "model_load",
            "dense_expert_allocation_attempt",
            "Dense MoE construction was attempted while loading a packed checkpoint.",
        )


@dataclass(frozen=True)
class PackedArtifactIdentity:
    """Validated identity and geometry for one immutable packed artifact."""

    checkpoint: str
    artifact_set_sha256: str
    validation_manifest_sha256: str
    config_sha256: str
    weight_index_sha256: str
    source: dict[str, Any]
    packed_experts: dict[str, Any]
    geometry: dict[str, Any]
    file_count: int
    indexed_tensor_bytes: int
    full_rehash: bool

    def to_receipt(self) -> dict[str, Any]:
        """Return the JSON-safe artifact section used by the gate receipt."""

        return {
            "checkpoint": self.checkpoint,
            "artifact_set_sha256": self.artifact_set_sha256,
            "validation_manifest_sha256": self.validation_manifest_sha256,
            "config_sha256": self.config_sha256,
            "weight_index_sha256": self.weight_index_sha256,
            "source": self.source,
            "packed_experts": self.packed_experts,
            "geometry": self.geometry,
            "file_count": self.file_count,
            "indexed_tensor_bytes": self.indexed_tensor_bytes,
            "full_rehash": self.full_rehash,
            "validated": True,
        }


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"required packed artifact file is missing: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"malformed JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_sha256(name: str, value: Any) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA256 digest")
    return value


def _moe_layer_ids(config: Mapping[str, Any]) -> list[int]:
    num_layers = int(config["num_hidden_layers"])
    num_experts = int(config["num_experts"])
    sparse_step = int(config.get("decoder_sparse_step", 1))
    mlp_only = {int(value) for value in config.get("mlp_only_layers", [])}
    return [
        layer
        for layer in range(num_layers)
        if layer not in mlp_only and num_experts > 0 and (layer + 1) % sparse_step == 0
    ]


def _expected_packed_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, int, int]]:
    hidden = int(config["hidden_size"])
    intermediate = int(config["moe_intermediate_size"])
    experts = int(config["num_experts"])
    group_size = int(config["packed_experts"]["group_size"])
    if min(hidden, intermediate, experts) <= 0:
        raise ValueError("packed Qwen geometry must be positive")
    if hidden % 16 or intermediate % 16 or hidden % group_size or intermediate % group_size:
        raise ValueError("packed Qwen geometry is incompatible with group-64 Marlin storage")
    return {
        "w13_packed": (experts, hidden // 16, 4 * intermediate),
        "w2_packed": (experts, intermediate // 16, 2 * hidden),
        "w13_scales": (experts, hidden // group_size, 2 * intermediate),
        "w2_scales": (experts, intermediate // group_size, hidden),
    }


def validate_packed_artifact(
    checkpoint: str | Path,
    *,
    full_rehash: bool = True,
) -> PackedArtifactIdentity:
    """Validate a packed checkpoint without mutating it or loading tensor data.

    Safetensors metadata is checked against the index and the packed geometry.
    With ``full_rehash=True`` (the publication default), every immutable
    artifact file is also rehashed.
    """

    root = Path(checkpoint).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"packed checkpoint is not a directory: {root}")
    manifest_path = root / "validation_manifest.json"
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    manifest = _load_json_object(manifest_path)
    config = _load_json_object(config_path)
    index = _load_json_object(index_path)

    if manifest.get("schema") != PACKED_ARTIFACT_SCHEMA or manifest.get("manifest_version") != 1:
        raise ValueError("unsupported packed Qwen validation manifest")
    if config.get("model_type") != "qwen3_moe":
        raise ValueError(f"expected model_type='qwen3_moe', got {config.get('model_type')!r}")
    packed = config.get("packed_experts")
    expected_packed_config = {
        "format_version": 1,
        "quant_type": "uint4b8",
        "group_size": 64,
        "activation": "swiglu",
        "scale_dtype": "bfloat16",
    }
    if packed != expected_packed_config:
        raise ValueError(f"unsupported packed_experts ABI: {packed!r}")
    if manifest.get("converter", {}).get("packed_experts") != packed:
        raise ValueError("config and validation manifest disagree on the packed-expert ABI")
    if manifest.get("tensor_validation", {}).get("status") != "passed":
        raise ValueError("packed artifact does not carry a passed tensor-validation receipt")

    layers = _moe_layer_ids(config)
    geometry = {
        "hidden_size": int(config["hidden_size"]),
        "moe_intermediate_size": int(config["moe_intermediate_size"]),
        "num_experts": int(config["num_experts"]),
        "num_experts_per_tok": int(config["num_experts_per_tok"]),
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "moe_layer_ids": layers,
    }
    manifest_geometry = manifest.get("geometry")
    if not isinstance(manifest_geometry, dict):
        raise ValueError("validation manifest is missing geometry")
    for key in ("hidden_size", "moe_intermediate_size", "num_experts", "num_experts_per_tok", "moe_layer_ids"):
        if manifest_geometry.get(key) != geometry[key]:
            raise ValueError(f"config and validation manifest geometry disagree at {key}")

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("packed checkpoint index has no weight_map")
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in weight_map.items()):
        raise TypeError("packed checkpoint weight_map must contain string keys and filenames")
    shapes = _expected_packed_shapes(config)
    expected_expert_keys = {
        f"model.layers.{layer}.mlp.experts.{buffer_name}" for layer in layers for buffer_name in PACKED_BUFFER_NAMES
    }
    observed_expert_keys = {key for key in weight_map if _EXPERT_PREFIX_RE.search(key)}
    if observed_expert_keys != expected_expert_keys:
        missing = sorted(expected_expert_keys - observed_expert_keys)
        unexpected = sorted(observed_expert_keys - expected_expert_keys)
        raise ValueError(
            "packed expert key coverage mismatch: " f"missing={missing[:4]}, unexpected/dense={unexpected[:4]}"
        )
    key_counts = manifest.get("key_counts", {})
    if (
        key_counts.get("total") != len(weight_map)
        or key_counts.get("packed") != len(expected_expert_keys)
        or key_counts.get("forbidden_dense_experts") != 0
    ):
        raise ValueError("packed artifact key counts disagree with the weight index")

    file_section = manifest.get("files")
    entries = file_section.get("entries") if isinstance(file_section, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError("validation manifest has no immutable file inventory")
    if file_section.get("count") != len(entries):
        raise ValueError("validation manifest file count is inconsistent")
    actual_files = {path.name for path in root.iterdir() if path.is_file() and path.name != manifest_path.name}
    if actual_files != set(entries):
        raise ValueError(
            "packed artifact file inventory changed: "
            f"missing={sorted(set(entries) - actual_files)}, added={sorted(actual_files - set(entries))}"
        )
    for filename, descriptor in entries.items():
        if Path(filename).name != filename or not isinstance(descriptor, dict):
            raise ValueError(f"unsafe or malformed artifact file entry: {filename!r}")
        path = root / filename
        if descriptor.get("bytes") != path.stat().st_size:
            raise ValueError(f"artifact size mismatch for {filename}")
        expected_hash = _require_sha256(f"files.entries.{filename}.sha256", descriptor.get("sha256"))
        if full_rehash and sha256_file(path) != expected_hash:
            raise ValueError(f"artifact SHA256 mismatch for {filename}")

    referenced_shards = set(weight_map.values())
    for filename in referenced_shards:
        if Path(filename).name != filename or filename not in entries:
            raise ValueError(f"weight index references an uninventoried shard: {filename!r}")

    from safetensors import safe_open

    keys_by_shard: dict[str, set[str]] = {}
    for key, filename in weight_map.items():
        keys_by_shard.setdefault(filename, set()).add(key)
    tensor_bytes = 0
    for filename, expected_keys in sorted(keys_by_shard.items()):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            actual_keys = set(shard.keys())
            if actual_keys != expected_keys:
                raise ValueError(f"index/safetensors key mismatch for {filename}")
            for key in sorted(actual_keys):
                tensor_slice = shard.get_slice(key)
                shape = tuple(tensor_slice.get_shape())
                dtype = str(tensor_slice.get_dtype())
                if dtype not in _DTYPE_BYTES:
                    raise TypeError(f"unsupported safetensors dtype {dtype!r} for {key}")
                tensor_bytes += math.prod(shape) * _DTYPE_BYTES[dtype]
                match = _PACKED_EXPERT_RE.search(key)
                if match is None:
                    continue
                buffer_name = match.group("buffer")
                expected_dtype = "I32" if buffer_name.endswith("_packed") else "BF16"
                if shape != shapes[buffer_name] or dtype != expected_dtype:
                    raise ValueError(
                        f"invalid packed tensor {key}: {dtype} {shape}; "
                        f"expected {expected_dtype} {shapes[buffer_name]}"
                    )
    indexed_bytes = int(index.get("metadata", {}).get("total_size", -1))
    if indexed_bytes != tensor_bytes:
        raise ValueError(f"weight index total_size={indexed_bytes} but tensor metadata totals {tensor_bytes}")
    if manifest.get("tensor_validation", {}).get("indexed_tensor_bytes") != tensor_bytes:
        raise ValueError("validation manifest tensor byte count disagrees with safetensors metadata")

    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("validation manifest is missing source identity")
    for name in ("source_config_sha256", "weight_index_sha256"):
        _require_sha256(f"source.{name}", source.get(name))
    artifact_set_sha256 = _canonical_json_sha256(
        {
            "schema": PACKED_ARTIFACT_SCHEMA,
            "entries": entries,
        }
    )
    return PackedArtifactIdentity(
        checkpoint=str(root),
        artifact_set_sha256=artifact_set_sha256,
        validation_manifest_sha256=sha256_file(manifest_path),
        config_sha256=sha256_file(config_path),
        weight_index_sha256=sha256_file(index_path),
        source=dict(source),
        packed_experts=dict(packed),
        geometry=geometry,
        file_count=len(entries),
        indexed_tensor_bytes=tensor_bytes,
        full_rehash=full_rehash,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_receipt_path(output: str | Path) -> Path:
    path = Path(output).expanduser().resolve()
    return path if path.suffix.lower() == ".json" else path / "qwen-fit-gate-receipt.json"


def _is_finite_number(value: Any, *, nonnegative: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and (not nonnegative or number >= 0.0)


def validate_qwen_fit_gate_receipt(receipt: Mapping[str, Any]) -> None:
    """Fail closed on malformed fit-gate receipts."""

    if receipt.get("schema") != QWEN_FIT_GATE_SCHEMA:
        raise ValueError(f"unexpected Qwen fit-gate schema: {receipt.get('schema')!r}")
    status = receipt.get("status")
    if status not in {"pass", "fail"}:
        raise ValueError("fit-gate status must be pass or fail")
    for field in ("created_utc", "checkpoint", "seed", "sequence_length", "vram_limit_bytes", "gate_source"):
        if field not in receipt:
            raise ValueError(f"fit-gate receipt is missing {field}")
    if not isinstance(receipt["seed"], int) or receipt["seed"] < 0:
        raise ValueError("fit-gate seed must be a non-negative integer")
    if not isinstance(receipt["sequence_length"], int) or receipt["sequence_length"] < 2:
        raise ValueError("fit-gate sequence_length must be an integer >= 2")
    if not isinstance(receipt["vram_limit_bytes"], int) or receipt["vram_limit_bytes"] <= 0:
        raise ValueError("fit-gate vram_limit_bytes must be positive")
    gate_source = receipt.get("gate_source")
    if not isinstance(gate_source, dict):
        raise ValueError("fit-gate gate_source must be an object")
    _require_sha256("gate_source.sha256", gate_source.get("sha256"))

    if status == "fail":
        error = receipt.get("error")
        if not isinstance(error, dict):
            raise ValueError("failed fit-gate receipt must contain an error object")
        for field in ("stage", "kind", "type", "message"):
            if not isinstance(error.get(field), str) or not error[field]:
                raise ValueError(f"failed fit-gate error is missing {field}")
        return

    artifact = receipt.get("artifact")
    model = receipt.get("model_validation")
    training = receipt.get("training")
    memory = receipt.get("memory")
    runtime = receipt.get("runtime")
    for name, value in (
        ("artifact", artifact),
        ("model_validation", model),
        ("training", training),
        ("memory", memory),
        ("runtime", runtime),
    ):
        if not isinstance(value, dict):
            raise ValueError(f"passed fit-gate receipt is missing {name}")

    if artifact.get("validated") is not True or artifact.get("packed_experts", {}).get("activation") != "swiglu":
        raise ValueError("passed fit gate requires a validated packed SwiGLU artifact")
    for field in (
        "artifact_set_sha256",
        "validation_manifest_sha256",
        "config_sha256",
        "weight_index_sha256",
    ):
        _require_sha256(f"artifact.{field}", artifact.get(field))
    source = artifact.get("source")
    if not isinstance(source, dict):
        raise ValueError("passed fit gate is missing packed-artifact source hashes")
    for field in ("source_config_sha256", "weight_index_sha256"):
        _require_sha256(f"artifact.source.{field}", source.get(field))
    if model.get("dense_constructor_guard_armed") is not True:
        raise ValueError("passed fit gate must arm the dense-constructor guard")
    if model.get("dense_expert_parameter_count") != 0 or model.get("unexpected_expert_modules"):
        raise ValueError("passed fit gate contains dense or unexpected expert state")
    if model.get("packed_expert_modules") != model.get("expected_packed_expert_modules"):
        raise ValueError("passed fit gate has incomplete packed-expert module coverage")
    if model.get("packed_expert_modules", 0) <= 0:
        raise ValueError("passed fit gate must load at least one packed-expert module")
    activation_checkpointing = model.get("activation_checkpointing")
    if (
        not isinstance(activation_checkpointing, dict)
        or activation_checkpointing.get("enabled") is not True
        or activation_checkpointing.get("checkpointed_blocks", 0) <= 0
    ):
        raise ValueError("passed fit gate must record per-block activation checkpointing")

    if training.get("lora_rank") != LORA_RANK or training.get("target_projections") != list(LORA_PROJECTIONS):
        raise ValueError("passed fit gate must use rank-16 q/k/v/o LoRA")
    if not isinstance(training.get("trainable_parameter_count"), int) or training["trainable_parameter_count"] <= 0:
        raise ValueError("passed fit gate has no trainable parameters")
    for field in (
        "finite_loss",
        "finite_gradients",
        "finite_parameters_after_step",
        "optimizer_step_applied",
    ):
        if training.get(field) is not True:
            raise ValueError(f"passed fit gate requires training.{field}=true")
    if training.get("parameters_with_nonzero_grad", 0) <= 0:
        raise ValueError("passed fit gate has no non-zero gradients")
    if training.get("parameter_sha256_before") == training.get("parameter_sha256_after"):
        raise ValueError("passed fit gate did not update the LoRA parameters")
    for field in ("parameter_sha256_before", "parameter_sha256_after", "input_ids_sha256"):
        _require_sha256(f"training.{field}", training.get(field))
    for field in ("loss", "grad_l2_norm"):
        if not _is_finite_number(training.get(field), nonnegative=True):
            raise ValueError(f"passed fit gate has invalid training.{field}")

    limit = receipt["vram_limit_bytes"]
    for field in ("resident_after_load_allocated_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
        value = memory.get(field)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"passed fit gate has invalid memory.{field}")
        if value > limit:
            raise ValueError(f"passed fit gate exceeded its VRAM limit at memory.{field}")
    if memory.get("device_total_bytes", 0) <= 0:
        raise ValueError("passed fit gate has invalid device memory capacity")


def _memory_snapshot() -> dict[str, int]:
    device = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "device_free_bytes": int(free_bytes),
        "device_total_bytes": int(total_bytes),
    }


def _enforce_vram_limit(stage: str, limit_bytes: int) -> dict[str, int]:
    memory = _memory_snapshot()
    observed = max(memory["peak_allocated_bytes"], memory["peak_reserved_bytes"])
    if observed > limit_bytes:
        raise FitGateFailure(
            stage,
            "vram_limit_exceeded",
            f"{stage} used {observed} bytes, above the {limit_bytes}-byte fit limit",
            details={"memory": memory},
        )
    return memory


def _is_cuda_oom(error: BaseException) -> bool:
    if isinstance(error, torch.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _configure_determinism(seed: int) -> dict[str, Any]:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "seed": seed,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


@contextmanager
def _reject_dense_moe_construction() -> Iterator[tuple[type[torch.nn.Module], type[torch.nn.Module]]]:
    """Arm a constructor tripwire while the existing NeMo loader builds Qwen."""

    packed_module = importlib.import_module("nemo_automodel.components.models.qwen3_moe.packed_experts")
    dense_moe_type = packed_module.MoE
    packed_expert_type = packed_module.Qwen3FrozenInt4Experts
    original_init = dense_moe_type.__init__

    def reject(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise DenseExpertAllocationAttempt()

    dense_moe_type.__init__ = reject
    try:
        yield packed_expert_type, packed_module.Qwen3FrozenInt4MoE
    finally:
        dense_moe_type.__init__ = original_init


def _lora_config() -> Any:
    from nemo_automodel.components._peft.lora import PeftConfig

    return PeftConfig(
        match_all_linear=False,
        target_modules=[f"*{projection}" for projection in LORA_PROJECTIONS],
        dim=LORA_RANK,
        alpha=LORA_ALPHA,
        dropout=0.0,
        lora_dtype=torch.bfloat16,
        use_memory_efficient_lora=True,
        use_triton=False,
    )


def _load_model(checkpoint: Path) -> tuple[torch.nn.Module, type[torch.nn.Module], type[torch.nn.Module]]:
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components.models.common import BackendConfig

    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=True,
        enable_fsdp_optimizations=True,
    )
    with _reject_dense_moe_construction() as packed_types:
        model = NeMoAutoModelForCausalLM.from_pretrained(
            str(checkpoint),
            trust_remote_code=False,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            backend=backend,
            peft_config=_lora_config(),
        )
    return model, packed_types[0], packed_types[1]


def _validate_loaded_model(
    model: torch.nn.Module,
    artifact: PackedArtifactIdentity,
    packed_expert_type: type[torch.nn.Module],
) -> dict[str, Any]:
    expected_layers = {int(layer) for layer in artifact.geometry["moe_layer_ids"]}
    observed_layers: set[int] = set()
    unexpected_expert_modules: list[str] = []
    packed_buffer_bytes = 0
    packed_modules = 0
    for name, module in model.named_modules():
        match = _PACKED_MODULE_RE.search(name)
        if match is None:
            continue
        if not isinstance(module, packed_expert_type):
            unexpected_expert_modules.append(f"{name}:{type(module).__module__}.{type(module).__qualname__}")
            continue
        module.validate_loaded_buffers()
        layer = int(match.group("layer"))
        observed_layers.add(layer)
        packed_modules += 1
        if dict(module.named_parameters(recurse=True)):
            raise FitGateFailure(
                "model_validation",
                "trainable_or_dense_packed_experts",
                f"packed expert module {name} unexpectedly owns parameters",
            )
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer_name not in PACKED_BUFFER_NAMES:
                raise FitGateFailure(
                    "model_validation",
                    "unexpected_packed_buffer",
                    f"packed expert module {name} contains unexpected buffer {buffer_name}",
                )
            if buffer.device.type != "cuda":
                raise FitGateFailure(
                    "model_validation",
                    "packed_buffer_off_device",
                    f"packed expert buffer {name}.{buffer_name} is on {buffer.device}",
                )
            packed_buffer_bytes += buffer.numel() * buffer.element_size()
    if observed_layers != expected_layers or unexpected_expert_modules:
        raise FitGateFailure(
            "model_validation",
            "packed_module_coverage",
            "loaded expert modules do not exactly match the packed artifact",
            details={
                "missing_layers": sorted(expected_layers - observed_layers),
                "unexpected_layers": sorted(observed_layers - expected_layers),
                "unexpected_expert_modules": unexpected_expert_modules,
            },
        )

    dense_expert_parameters = [
        name for name, parameter in model.named_parameters() if _EXPERT_PREFIX_RE.search(name) and parameter.numel() > 0
    ]
    if dense_expert_parameters:
        raise FitGateFailure(
            "model_validation",
            "dense_expert_parameters",
            f"loaded model contains dense expert parameters: {dense_expert_parameters[:4]}",
        )
    first_parameter = next(model.parameters(), None)
    if first_parameter is None or first_parameter.device.type != "cuda":
        raise FitGateFailure("model_validation", "model_off_device", "loaded Qwen model is not resident on CUDA")
    return {
        "dense_constructor_guard_armed": True,
        "dense_constructor_guard_triggered": False,
        "dense_expert_parameter_count": 0,
        "expected_packed_expert_modules": len(expected_layers),
        "packed_expert_modules": packed_modules,
        "packed_expert_layer_ids": sorted(observed_layers),
        "packed_buffer_bytes": packed_buffer_bytes,
        "unexpected_expert_modules": unexpected_expert_modules,
    }


def _validate_attention_lora(
    model: torch.nn.Module,
    *,
    expected_attention_layers: int,
) -> tuple[list[tuple[str, torch.nn.Parameter]], dict[str, Any]]:
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    projection_counts = {projection: 0 for projection in LORA_PROJECTIONS}
    trainable_names: list[str] = []
    for name, parameter in trainable:
        trainable_names.append(name)
        if not (name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")):
            raise FitGateFailure(
                "lora_validation",
                "non_lora_trainable_parameter",
                f"base or unsupported parameter remained trainable: {name}",
            )
        matches = [projection for projection in LORA_PROJECTIONS if f".{projection}." in f".{name}"]
        if len(matches) != 1 or ".mlp.experts." in f".{name}":
            raise FitGateFailure(
                "lora_validation",
                "unsupported_lora_target",
                f"LoRA parameter is outside q/k/v/o attention projections: {name}",
            )
        if LORA_RANK not in parameter.shape:
            raise FitGateFailure(
                "lora_validation",
                "lora_rank_mismatch",
                f"LoRA parameter {name} does not contain rank dimension {LORA_RANK}: {tuple(parameter.shape)}",
            )
        projection_counts[matches[0]] += 1
    expected_tensors_per_projection = 2 * expected_attention_layers
    if not trainable or any(count != expected_tensors_per_projection for count in projection_counts.values()):
        raise FitGateFailure(
            "lora_validation",
            "incomplete_lora_coverage",
            f"q/k/v/o LoRA tensor coverage is incomplete: {projection_counts}",
        )
    name_hash = hashlib.sha256("\n".join(trainable_names).encode("utf-8")).hexdigest()
    return trainable, {
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "target_projections": list(LORA_PROJECTIONS),
        "projection_tensor_counts": projection_counts,
        "trainable_tensor_count": len(trainable),
        "trainable_parameter_count": sum(parameter.numel() for _, parameter in trainable),
        "trainable_parameter_names_sha256": name_hash,
        "experts_frozen": True,
        "base_frozen": True,
    }


def _enable_activation_checkpointing(
    model: torch.nn.Module,
    *,
    block_type: type[torch.nn.Module] | None = None,
) -> int:
    """Apply the same non-reentrant per-block recomputation used by training."""

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )

    if block_type is None:
        from nemo_automodel.components.models.qwen3_moe.model import Block

        block_type = Block

    blocks = sum(isinstance(module, block_type) for module in model.modules())
    if blocks <= 0:
        raise FitGateFailure(
            "activation_checkpointing",
            "missing_qwen_blocks",
            "loaded Qwen model exposes no decoder blocks for activation checkpointing",
        )
    wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=wrapper,
        check_fn=lambda module: isinstance(module, block_type),
    )
    return blocks


def _tensor_sha256(tensor: torch.Tensor) -> str:
    local = tensor.detach()
    if hasattr(local, "to_local"):
        local = local.to_local()
    payload = local.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _parameter_sha256(parameters: Sequence[tuple[str, torch.nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(f"{name}:{parameter.dtype}:{tuple(parameter.shape)}\n".encode("utf-8"))
        local = parameter.detach()
        if hasattr(local, "to_local"):
            local = local.to_local()
        digest.update(local.contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        logits = output.logits
        if isinstance(logits, torch.Tensor):
            return logits
    if isinstance(output, Mapping) and isinstance(output.get("logits"), torch.Tensor):
        return output["logits"]
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Qwen forward returned no logits tensor: {type(output)!r}")


def _deterministic_inputs(
    artifact: PackedArtifactIdentity,
    *,
    sequence_length: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    config = _load_json_object(Path(artifact.checkpoint) / "config.json")
    vocab_size = int(config["vocab_size"])
    if vocab_size < 4:
        raise ValueError("Qwen vocabulary must contain at least four tokens")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    input_ids = torch.randint(3, vocab_size, (1, sequence_length), generator=generator, dtype=torch.long)
    bos_token_id = config.get("bos_token_id")
    if isinstance(bos_token_id, int) and 0 <= bos_token_id < vocab_size:
        input_ids[0, 0] = bos_token_id
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    return input_ids.to("cuda"), attention_mask.to("cuda")


def _gradient_summary(parameters: Sequence[tuple[str, torch.nn.Parameter]]) -> dict[str, Any]:
    missing: list[str] = []
    nonfinite: list[str] = []
    nonzero = 0
    squared_norm = 0.0
    for name, parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            missing.append(name)
            continue
        if not bool(torch.isfinite(gradient).all().item()):
            nonfinite.append(name)
            continue
        local_norm = float(torch.linalg.vector_norm(gradient.float()).item())
        squared_norm += local_norm * local_norm
        if bool(torch.count_nonzero(gradient).item()):
            nonzero += 1
    finite = not missing and not nonfinite and math.isfinite(squared_norm)
    return {
        "finite": finite,
        "grad_l2_norm": math.sqrt(squared_norm) if math.isfinite(squared_norm) else None,
        "parameters_with_grad": len(parameters) - len(missing),
        "parameters_with_nonzero_grad": nonzero,
        "missing_gradient_names": missing,
        "nonfinite_gradient_names": nonfinite,
    }


def _optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total


def _all_parameters_finite(parameters: Sequence[tuple[str, torch.nn.Parameter]]) -> bool:
    return all(bool(torch.isfinite(parameter).all().item()) for _, parameter in parameters)


def _module_source_hash(module_name: str) -> dict[str, str]:
    module = importlib.import_module(module_name)
    source = Path(module.__file__).resolve(strict=True)
    return {"path": str(source), "sha256": sha256_file(source)}


def _runtime_identity() -> dict[str, Any]:
    source_modules = (
        "nemo_automodel.components.models.qwen3_moe.model",
        "nemo_automodel.components.models.qwen3_moe.packed_experts",
        "nemo_automodel.components.models.qwen3_moe.state_dict_adapter",
        "packed_moe",
        "packed_moe.triton_kernels",
    )
    sources = {name: _module_source_hash(name) for name in source_modules}
    try:
        nemo_version = importlib.metadata.version("nemo-automodel")
    except importlib.metadata.PackageNotFoundError:
        nemo_version = None
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "nemo_automodel": nemo_version,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "source_files": sources,
    }


def _run_gpu_fit(
    artifact: PackedArtifactIdentity,
    *,
    seed: int,
    sequence_length: int,
    vram_limit_bytes: int,
) -> dict[str, Any]:
    stage = "runtime_setup"
    model: torch.nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise FitGateFailure(
            stage,
            "cuda_visibility",
            f"Qwen fit gate requires exactly one visible CUDA GPU; found {torch.cuda.device_count()}",
        )
    try:
        torch.cuda.set_device(0)
        determinism = _configure_determinism(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        stage = "model_load"
        model, packed_expert_type, _ = _load_model(Path(artifact.checkpoint))
        model.train()
        torch.cuda.synchronize()
        load_memory = _enforce_vram_limit(stage, vram_limit_bytes)

        stage = "model_validation"
        model_validation = _validate_loaded_model(model, artifact, packed_expert_type)
        trainable, lora_validation = _validate_attention_lora(
            model,
            expected_attention_layers=int(artifact.geometry["num_hidden_layers"]),
        )
        stage = "activation_checkpointing"
        checkpointed_blocks = _enable_activation_checkpointing(model)
        model_validation["activation_checkpointing"] = {
            "enabled": True,
            "implementation": "torch_non_reentrant_per_qwen_block",
            "checkpointed_blocks": checkpointed_blocks,
        }
        parameter_before = _parameter_sha256(trainable)

        stage = "optimizer_setup"
        optimizer = torch.optim.AdamW(
            [parameter for _, parameter in trainable],
            lr=2.0e-4,
            weight_decay=0.0,
            betas=(0.9, 0.999),
            eps=1.0e-8,
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer_memory = _enforce_vram_limit(stage, vram_limit_bytes)

        stage = "optimizer_step"
        input_ids, attention_mask = _deterministic_inputs(
            artifact,
            sequence_length=sequence_length,
            seed=seed,
        )
        input_hash = _tensor_sha256(input_ids)
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = _extract_logits(output)
        if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, sequence_length):
            raise FitGateFailure(
                stage,
                "logit_shape",
                f"expected logits [1, {sequence_length}, vocab], got {tuple(logits.shape)}",
            )
        loss = torch_functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
        )
        finite_loss = bool(torch.isfinite(loss).item())
        if not finite_loss:
            raise FitGateFailure(stage, "nonfinite_loss", f"optimizer gate produced loss={loss.item()!r}")
        loss.backward()
        gradients = _gradient_summary(trainable)
        if not gradients["finite"] or gradients["parameters_with_nonzero_grad"] <= 0:
            raise FitGateFailure(
                stage,
                "invalid_gradients",
                "optimizer gate produced missing, non-finite, or entirely zero LoRA gradients",
                details={"gradients": gradients},
            )
        optimizer.step()
        torch.cuda.synchronize()
        parameter_after = _parameter_sha256(trainable)
        finite_after = _all_parameters_finite(trainable)
        update_applied = parameter_before != parameter_after
        if not finite_after or not update_applied:
            raise FitGateFailure(
                stage,
                "invalid_update",
                "optimizer step did not produce a finite, observable LoRA parameter update",
            )
        final_memory = _enforce_vram_limit(stage, vram_limit_bytes)
        training = {
            **lora_validation,
            "sequence_length": sequence_length,
            "batch_size": 1,
            "supervised_next_tokens": sequence_length - 1,
            "input_ids_sha256": input_hash,
            "loss": float(loss.detach().float().item()),
            "finite_loss": finite_loss,
            "finite_gradients": gradients["finite"],
            "grad_l2_norm": gradients["grad_l2_norm"],
            "parameters_with_grad": gradients["parameters_with_grad"],
            "parameters_with_nonzero_grad": gradients["parameters_with_nonzero_grad"],
            "finite_parameters_after_step": finite_after,
            "optimizer_step_applied": update_applied,
            "parameter_sha256_before": parameter_before,
            "parameter_sha256_after": parameter_after,
            "optimizer": {
                "name": "torch.optim.AdamW",
                "lr": 2.0e-4,
                "weight_decay": 0.0,
                "betas": [0.9, 0.999],
                "eps": 1.0e-8,
                "state_bytes": _optimizer_state_bytes(optimizer),
            },
        }
        memory = {
            "vram_limit_bytes": vram_limit_bytes,
            "resident_after_load_allocated_bytes": load_memory["allocated_bytes"],
            "resident_after_load_reserved_bytes": load_memory["reserved_bytes"],
            "resident_after_optimizer_allocated_bytes": optimizer_memory["allocated_bytes"],
            "resident_after_optimizer_reserved_bytes": optimizer_memory["reserved_bytes"],
            "resident_after_step_allocated_bytes": final_memory["allocated_bytes"],
            "resident_after_step_reserved_bytes": final_memory["reserved_bytes"],
            "peak_allocated_bytes": final_memory["peak_allocated_bytes"],
            "peak_reserved_bytes": final_memory["peak_reserved_bytes"],
            "device_free_bytes_after_step": final_memory["device_free_bytes"],
            "device_total_bytes": final_memory["device_total_bytes"],
        }
        stage = "runtime_receipt"
        return {
            "determinism": determinism,
            "model_validation": model_validation,
            "training": training,
            "memory": memory,
            "runtime": _runtime_identity(),
        }
    except FitGateFailure:
        raise
    except Exception as error:
        memory: dict[str, Any] = {}
        if torch.cuda.is_available():
            try:
                memory = _memory_snapshot()
            except Exception:
                memory = {}
        if _is_cuda_oom(error):
            raise FitGateFailure(
                stage,
                "cuda_out_of_memory",
                f"Qwen fit gate exceeded available VRAM during {stage}: {error}",
                details={"memory": memory},
            ) from error
        raise FitGateFailure(
            stage,
            "runtime_error",
            f"{type(error).__name__}: {error}",
            details={"memory": memory},
        ) from error
    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        del optimizer, model
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def _gate_source_identity() -> dict[str, str]:
    path = Path(__file__).resolve(strict=True)
    return {"path": str(path), "sha256": sha256_file(path)}


def run_fit_gate(
    checkpoint: str | Path,
    output: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    vram_limit_bytes: int = DEFAULT_VRAM_LIMIT_BYTES,
    full_rehash: bool = True,
) -> dict[str, Any]:
    """Run the packed Qwen fit gate and always publish a validated receipt."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least two")
    if vram_limit_bytes <= 0:
        raise ValueError("vram_limit_bytes must be positive")
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    receipt_path = _resolve_receipt_path(output)
    try:
        receipt_path.relative_to(checkpoint_path)
    except ValueError:
        pass
    else:
        raise ValueError("fit-gate output must not be written inside the immutable packed checkpoint")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)

    common = {
        "schema": QWEN_FIT_GATE_SCHEMA,
        "created_utc": _utc_now(),
        "checkpoint": str(checkpoint_path),
        "seed": seed,
        "sequence_length": sequence_length,
        "vram_limit_bytes": vram_limit_bytes,
        "gate_source": _gate_source_identity(),
        "claim_boundary": (
            "This receipt proves one deterministic rank-16 attention-LoRA optimizer step fits and remains "
            "finite with native packed Qwen3 experts. It does not establish task quality or loss-curve parity."
        ),
    }
    artifact: PackedArtifactIdentity | None = None
    try:
        artifact = validate_packed_artifact(checkpoint_path, full_rehash=full_rehash)
        result = _run_gpu_fit(
            artifact,
            seed=seed,
            sequence_length=sequence_length,
            vram_limit_bytes=vram_limit_bytes,
        )
        receipt = {
            **common,
            "status": "pass",
            "artifact": artifact.to_receipt(),
            **result,
            "error": None,
        }
    except Exception as error:
        if isinstance(error, FitGateFailure):
            stage = error.stage
            kind = error.kind
            details = error.details
        else:
            stage = "artifact_validation" if artifact is None else "gpu_fit"
            kind = "cuda_out_of_memory" if _is_cuda_oom(error) else "validation_or_runtime_error"
            details = {}
        receipt = {
            **common,
            "status": "fail",
            "artifact": None if artifact is None else artifact.to_receipt(),
            "error": {
                "stage": stage,
                "kind": kind,
                "type": type(error).__name__,
                "message": str(error),
                "details": details,
            },
        }
    validate_qwen_fit_gate_receipt(receipt)
    atomic_write_json(receipt_path, dict(receipt))
    return receipt


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Completed native packed Qwen checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Receipt JSON path, or a directory receiving qwen-fit-gate-receipt.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    """Run the command-line fit gate."""

    args = _build_parser().parse_args(argv)
    receipt = run_fit_gate(
        args.checkpoint,
        args.output,
        seed=args.seed,
        sequence_length=args.sequence_length,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0 if receipt["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
