# Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0

"""One-GPU Qwen3.6-35B packed-MoE rank-16 attention-LoRA fit gate."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
from functools import partial
from pathlib import Path
from typing import Any, Iterator, Mapping

import torch

from tools.validation import qwen_fit_gate as base


SCHEMA = "packed_moe.qwen36_fit_gate_receipt.v1"
ARTIFACT_SCHEMA = "nemo_automodel.qwen3_5_moe_packed_experts.v1"


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain an object")
    return value


def validate_artifact(
    checkpoint: str | Path,
    *,
    full_rehash: bool = True,
) -> base.PackedArtifactIdentity:
    root = Path(checkpoint).expanduser().resolve(strict=True)
    manifest_path = root / "validation_manifest.json"
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    sidecar_path = root / "packed_experts_config.json"
    manifest = _load_object(manifest_path)
    config = _load_object(config_path)
    index = _load_object(index_path)
    sidecar = _load_object(sidecar_path)
    if manifest.get("schema") != ARTIFACT_SCHEMA or manifest.get("manifest_version") != 1:
        raise ValueError("unsupported Qwen3.6 packed validation manifest")
    if config.get("model_type") != "qwen3_5_moe":
        raise ValueError("Qwen3.6 packed artifact has the wrong outer model_type")
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "qwen3_5_moe_text":
        raise ValueError("Qwen3.6 packed artifact has an invalid text_config")
    packed = text.get("packed_experts")
    if not isinstance(packed, dict) or packed.get("activation") != "swiglu":
        raise ValueError("Qwen3.6 text_config lacks the packed SwiGLU ABI")
    if manifest.get("converter", {}).get("packed_experts") != packed:
        raise ValueError("manifest and text_config disagree on the packed ABI")
    if sidecar.get("abi") != packed:
        raise ValueError("packed sidecar and text_config disagree")
    if manifest.get("tensor_validation", {}).get("status") != "passed":
        raise ValueError("Qwen3.6 artifact lacks passed tensor validation")
    components = manifest.get("components", {})
    if (
        components.get("decoder_routed_experts") != "packed"
        or components.get("mtp_routed_experts") != "packed"
        or components.get("vision_tower") != "preserved_dense"
        or components.get("shared_experts") != "preserved_dense"
    ):
        raise ValueError("Qwen3.6 artifact component coverage is incomplete")

    entries = manifest.get("files", {}).get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Qwen3.6 manifest lacks a file inventory")
    actual_files = {
        path.name for path in root.iterdir() if path.is_file() and path.name != "validation_manifest.json"
    }
    if actual_files != set(entries):
        raise ValueError("Qwen3.6 artifact file set differs from its manifest")
    for name, receipt in entries.items():
        path = root / name
        if path.stat().st_size != int(receipt["bytes"]):
            raise ValueError(f"Qwen3.6 artifact byte count changed for {name}")
        if full_rehash and base.sha256_file(path) != receipt["sha256"]:
            raise ValueError(f"Qwen3.6 artifact hash changed for {name}")

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Qwen3.6 weight index is empty")
    indexed_bytes = int(index.get("metadata", {}).get("total_size", -1))
    if indexed_bytes != manifest.get("tensor_validation", {}).get("indexed_tensor_bytes"):
        raise ValueError("Qwen3.6 index and manifest byte totals differ")
    geometry_manifest = manifest.get("geometry")
    if not isinstance(geometry_manifest, dict):
        raise ValueError("Qwen3.6 manifest lacks geometry")
    decoder_layers = [int(value) for value in geometry_manifest.get("decoder_layer_ids", [])]
    mtp_layers = [int(value) for value in geometry_manifest.get("mtp_layer_ids", [])]
    if decoder_layers != list(range(int(text["num_hidden_layers"]))) or len(mtp_layers) != int(
        text.get("mtp_num_hidden_layers", 0)
    ):
        raise ValueError("Qwen3.6 decoder/MTP packed coverage is incomplete")
    geometry = {
        "hidden_size": int(text["hidden_size"]),
        "moe_intermediate_size": int(text["moe_intermediate_size"]),
        "num_experts": int(text["num_experts"]),
        "num_experts_per_tok": int(text["num_experts_per_tok"]),
        "num_hidden_layers": int(text["num_hidden_layers"]),
        "moe_layer_ids": decoder_layers,
        "mtp_layer_ids": mtp_layers,
        "expected_packed_expert_modules": len(decoder_layers) + len(mtp_layers),
        "full_attention_layers": sum(
            layer_type == "full_attention" for layer_type in text.get("layer_types", [])
        ),
    }
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("Qwen3.6 manifest lacks pinned source identity")
    for field in ("source_config_sha256", "weight_index_sha256"):
        base._require_sha256(f"source.{field}", source.get(field))
    artifact_set = {
        "entries": {name: entries[name]["sha256"] for name in sorted(entries)},
        "validation_manifest_sha256": base.sha256_file(manifest_path),
    }
    return base.PackedArtifactIdentity(
        checkpoint=str(root),
        artifact_set_sha256=base._canonical_json_sha256(artifact_set),
        validation_manifest_sha256=base.sha256_file(manifest_path),
        config_sha256=base.sha256_file(config_path),
        weight_index_sha256=base.sha256_file(index_path),
        source=dict(source),
        packed_experts=dict(packed),
        geometry=geometry,
        file_count=len(entries),
        indexed_tensor_bytes=indexed_bytes,
        full_rehash=full_rehash,
    )


@contextlib.contextmanager
def reject_dense_moe() -> Iterator[tuple[type[torch.nn.Module], type[torch.nn.Module]]]:
    packed_module = importlib.import_module(
        "nemo_automodel.components.models.qwen3_5_moe.packed_experts"
    )
    dense_type = packed_module.MoE
    expert_type = packed_module.Qwen3FrozenInt4Experts
    original_init = dense_type.__init__

    def reject(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise base.DenseExpertAllocationAttempt()

    dense_type.__init__ = reject
    try:
        yield expert_type, packed_module.Qwen3_5FrozenInt4MoE
    finally:
        dense_type.__init__ = original_init


def lora_config() -> Any:
    from nemo_automodel.components._peft.lora import PeftConfig

    return PeftConfig(
        match_all_linear=False,
        # ModuleMatcher deliberately makes target_modules and exclude_modules
        # mutually exclusive.  Match only the decoder language-model attention
        # path so the preserved vision tower and MTP path cannot be selected.
        target_modules=[
            "*language_model.layers.*.self_attn.q_proj",
            "*language_model.layers.*.self_attn.k_proj",
            "*language_model.layers.*.self_attn.v_proj",
            "*language_model.layers.*.self_attn.o_proj",
        ],
        dim=16,
        alpha=32,
        dropout=0.0,
        lora_dtype=torch.bfloat16,
        use_memory_efficient_lora=True,
        use_triton=False,
    )


def load_model(checkpoint: Path) -> tuple[torch.nn.Module, type[torch.nn.Module], type[torch.nn.Module]]:
    from nemo_automodel import NeMoAutoModelForImageTextToText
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
    with reject_dense_moe() as packed_types:
        model = NeMoAutoModelForImageTextToText.from_pretrained(
            str(checkpoint),
            trust_remote_code=False,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            backend=backend,
            peft_config=lora_config(),
        )
    return model, packed_types[0], packed_types[1]


def validate_loaded_model(
    model: torch.nn.Module,
    artifact: base.PackedArtifactIdentity,
    packed_expert_type: type[torch.nn.Module],
) -> dict[str, Any]:
    packed_modules = []
    packed_buffer_bytes = 0
    unexpected = []
    for name, module in model.named_modules():
        if not name.endswith(".mlp.experts"):
            continue
        if not isinstance(module, packed_expert_type):
            unexpected.append(f"{name}:{type(module).__module__}.{type(module).__qualname__}")
            continue
        module.validate_loaded_buffers()
        packed_modules.append(name)
        if dict(module.named_parameters(recurse=True)):
            raise base.FitGateFailure(
                "model_validation",
                "trainable_or_dense_packed_experts",
                f"packed expert module {name} unexpectedly owns parameters",
            )
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer_name not in base.PACKED_BUFFER_NAMES or buffer.device.type != "cuda":
                raise base.FitGateFailure(
                    "model_validation",
                    "invalid_packed_buffer",
                    f"invalid packed buffer {name}.{buffer_name} on {buffer.device}",
                )
            packed_buffer_bytes += buffer.numel() * buffer.element_size()
    expected = int(artifact.geometry["expected_packed_expert_modules"])
    if len(packed_modules) != expected or unexpected:
        raise base.FitGateFailure(
            "model_validation",
            "packed_module_coverage",
            f"expected {expected} packed modules, found {len(packed_modules)}",
            details={"modules": packed_modules, "unexpected": unexpected},
        )
    dense_experts = [
        name
        for name, parameter in model.named_parameters()
        if ".mlp.experts." in f".{name}" and parameter.numel() > 0
    ]
    if dense_experts:
        raise base.FitGateFailure(
            "model_validation",
            "dense_expert_parameters",
            f"dense routed-expert parameters survived: {dense_experts[:4]}",
        )
    first = next(model.parameters(), None)
    if first is None or first.device.type != "cuda":
        raise base.FitGateFailure("model_validation", "model_off_device", "model is not CUDA resident")
    return {
        "dense_constructor_guard_armed": True,
        "dense_constructor_guard_triggered": False,
        "dense_expert_parameter_count": 0,
        "expected_packed_expert_modules": expected,
        "packed_expert_modules": len(packed_modules),
        "packed_expert_module_names": packed_modules,
        "packed_buffer_bytes": packed_buffer_bytes,
        "unexpected_expert_modules": unexpected,
        "vision_tower_preserved_frozen": True,
        "shared_experts_preserved_frozen": True,
    }


def validate_lora(
    model: torch.nn.Module,
    *,
    expected_attention_layers: int,
) -> tuple[list[tuple[str, torch.nn.Parameter]], dict[str, Any]]:
    del expected_attention_layers
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    counts = {projection: 0 for projection in base.LORA_PROJECTIONS}
    names = []
    for name, parameter in trainable:
        names.append(name)
        if not (name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")):
            raise base.FitGateFailure(
                "lora_validation", "non_lora_trainable_parameter", f"unexpected trainable {name}"
            )
        if any(fragment in name for fragment in ("visual", "vision", "lm_head", ".mlp.")):
            raise base.FitGateFailure(
                "lora_validation", "unsupported_lora_target", f"LoRA target outside language attention: {name}"
            )
        matched = [projection for projection in counts if f".{projection}." in f".{name}"]
        if len(matched) != 1 or 16 not in parameter.shape:
            raise base.FitGateFailure(
                "lora_validation", "lora_shape_or_target", f"invalid rank-16 target {name}: {tuple(parameter.shape)}"
            )
        counts[matched[0]] += 1
    if not trainable or len(set(counts.values())) != 1 or next(iter(counts.values())) < 20:
        raise base.FitGateFailure(
            "lora_validation", "incomplete_lora_coverage", f"q/k/v/o coverage is incomplete: {counts}"
        )
    return trainable, {
        "lora_rank": 16,
        "lora_alpha": 32,
        "target_projections": list(base.LORA_PROJECTIONS),
        "projection_tensor_counts": counts,
        "trainable_tensor_count": len(trainable),
        "trainable_parameter_count": sum(parameter.numel() for _, parameter in trainable),
        "trainable_parameter_names_sha256": base.hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "experts_frozen": True,
        "base_frozen": True,
        "linear_attention_lora": False,
        "vision_lora": False,
    }


def enable_checkpointing(
    model: torch.nn.Module,
    *,
    block_type: type[torch.nn.Module] | None = None,
) -> int:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )
    from nemo_automodel.components.models.qwen3_5_moe.model import Qwen3_5MoeBlock

    expected_type = block_type or Qwen3_5MoeBlock
    wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

    # torch.distributed.apply_activation_checkpointing performs an unrestricted
    # recursive walk.  The composite Qwen3.6 VL object graph contains aliases
    # that overflow that walker.  The model's trainable text path has two
    # explicit block containers, so wrap those exact children without walking
    # through the preserved vision/state-adapter graph.
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    language_layers = getattr(language_model, "layers", None)
    if not isinstance(language_layers, torch.nn.ModuleDict):
        raise base.FitGateFailure(
            "activation_checkpointing",
            "missing_language_layers",
            "Qwen3.6 model exposes no language-model ModuleDict",
        )
    expected_language_keys = [str(index) for index in range(40)]
    if list(language_layers.keys()) != expected_language_keys:
        raise base.FitGateFailure(
            "activation_checkpointing",
            "unexpected_language_layer_keys",
            "Qwen3.6 language-layer keys do not match the expected 0..39 order",
            details={
                "expected": expected_language_keys,
                "actual": list(language_layers.keys()),
            },
        )

    checkpointed = 0
    for key, layer in list(language_layers.items()):
        if not isinstance(layer, expected_type):
            raise base.FitGateFailure(
                "activation_checkpointing",
                "unexpected_language_block",
                f"language layer {key} is {type(layer)!r}, expected {expected_type!r}",
            )
        language_layers[key] = wrapper(layer)
        checkpointed += 1

    mtp = getattr(model, "mtp", None)
    mtp_layers = getattr(mtp, "layers", None)
    if mtp_layers is not None:
        if not isinstance(mtp_layers, torch.nn.ModuleList):
            raise base.FitGateFailure(
                "activation_checkpointing",
                "invalid_mtp_layers",
                "Qwen3.6 MTP layers are not a ModuleList",
            )
        for index, layer in enumerate(list(mtp_layers)):
            if not isinstance(layer, expected_type):
                raise base.FitGateFailure(
                    "activation_checkpointing",
                    "unexpected_mtp_block",
                    f"MTP layer {index} is {type(layer)!r}, expected {expected_type!r}",
                )
            mtp_layers[index] = wrapper(layer)
            checkpointed += 1

    expected = 41
    if checkpointed != expected:
        raise base.FitGateFailure(
            "activation_checkpointing",
            "incomplete_checkpoint_coverage",
            f"expected {expected} Qwen3.6 blocks, wrapped {checkpointed}",
        )
    return checkpointed


def deterministic_inputs(
    artifact: base.PackedArtifactIdentity,
    *,
    sequence_length: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    config = _load_object(Path(artifact.checkpoint) / "config.json")
    text = config["text_config"]
    vocab_size = int(text["vocab_size"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(3, vocab_size, (1, sequence_length), generator=generator)
    bos = text.get("bos_token_id")
    if isinstance(bos, int):
        input_ids[0, 0] = bos
    return input_ids.cuda(), torch.ones_like(input_ids, dtype=torch.bool).cuda()


def runtime_identity() -> dict[str, Any]:
    original = base._runtime_identity
    modules = (
        "nemo_automodel.components.models.qwen3_5_moe.model",
        "nemo_automodel.components.models.qwen3_5_moe.packed_experts",
        "nemo_automodel.components.models.qwen3_5_moe.state_dict_adapter",
        "packed_moe",
        "packed_moe.triton_kernels",
    )
    del original
    return {
        "python": base.sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "source_files": {name: base._module_source_hash(name) for name in modules},
    }


def gate_source_identity() -> dict[str, str]:
    path = Path(__file__).resolve(strict=True)
    return {"path": str(path), "sha256": base.sha256_file(path)}


def install_overrides() -> None:
    base.QWEN_FIT_GATE_SCHEMA = SCHEMA
    base.PACKED_ARTIFACT_SCHEMA = ARTIFACT_SCHEMA
    base.validate_packed_artifact = validate_artifact
    base._reject_dense_moe_construction = reject_dense_moe
    base._lora_config = lora_config
    base._load_model = load_model
    base._validate_loaded_model = validate_loaded_model
    base._validate_attention_lora = validate_lora
    base._enable_activation_checkpointing = enable_checkpointing
    base._deterministic_inputs = deterministic_inputs
    base._runtime_identity = runtime_identity
    base._gate_source_identity = gate_source_identity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=512)
    args = parser.parse_args()
    install_overrides()
    receipt = base.run_fit_gate(
        args.checkpoint,
        args.output,
        seed=args.seed,
        sequence_length=args.sequence_length,
    )
    # The shared implementation deliberately performs identical receipt
    # mechanics; replace only its model-specific explanatory boundary.
    receipt["claim_boundary"] = (
        "This receipt proves one deterministic rank-16 q/k/v/o language-attention LoRA optimizer "
        "step fits and remains finite with the full packed Qwen3.6 artifact. Linear-attention "
        "projections and the preserved vision tower are frozen. It does not establish task quality."
    )
    receipt_path = base._resolve_receipt_path(args.output)
    base.atomic_write_json(receipt_path, dict(receipt))
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
