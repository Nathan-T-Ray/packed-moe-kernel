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

"""CPU contract tests for the Qwen3 one-GPU fit gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from tools.validation import qwen_fit_gate
from tools.validation.qwen_fit_gate import (
    FitGateFailure,
    PackedArtifactIdentity,
    _build_parser,
    _enable_activation_checkpointing,
    _validate_attention_lora,
    run_fit_gate,
    validate_packed_artifact,
    validate_qwen_fit_gate_receipt,
)
from tools.validation.receipts import sha256_file


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tiny_packed_artifact(root: Path) -> None:
    root.mkdir()
    config = {
        "model_type": "qwen3_moe",
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "intermediate_size": 128,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 1,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "vocab_size": 128,
        "bos_token_id": 1,
        "packed_experts": {
            "format_version": 1,
            "quant_type": "uint4b8",
            "group_size": 64,
            "activation": "swiglu",
            "scale_dtype": "bfloat16",
        },
    }
    _write_json(root / "config.json", config)
    prefix = "model.layers.0.mlp.experts"
    tensors = {
        "model.embed_tokens.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        f"{prefix}.w13_packed": torch.zeros(2, 4, 256, dtype=torch.int32),
        f"{prefix}.w2_packed": torch.zeros(2, 4, 128, dtype=torch.int32),
        f"{prefix}.w13_scales": torch.ones(2, 1, 128, dtype=torch.bfloat16),
        f"{prefix}.w2_scales": torch.ones(2, 1, 64, dtype=torch.bfloat16),
    }
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, root / shard_name)
    total_size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    weight_map = {key: shard_name for key in tensors}
    _write_json(
        root / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": weight_map},
    )
    entries = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(root.iterdir())
        if path.is_file()
    }
    manifest = {
        "schema": "nemo_automodel.qwen3_moe_packed_experts.v1",
        "manifest_version": 1,
        "source": {
            "repo_id": "Qwen/Qwen3-30B-A3B",
            "requested_revision": "a" * 40,
            "resolved_commit": "a" * 40,
            "source_config_sha256": "b" * 64,
            "weight_index_sha256": "c" * 64,
        },
        "converter": {
            "packed_experts": config["packed_experts"],
        },
        "geometry": {
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_layer_ids": [0],
        },
        "key_counts": {
            "total": len(weight_map),
            "packed": 4,
            "nonexpert": 1,
            "forbidden_dense_experts": 0,
        },
        "tensor_validation": {
            "status": "passed",
            "dtype_counts": {"BF16": 3, "I32": 2},
            "indexed_tensor_bytes": total_size,
        },
        "files": {
            "hash_scope": "all regular artifact files except validation_manifest.json",
            "count": len(entries),
            "entries": entries,
        },
    }
    _write_json(root / "validation_manifest.json", manifest)


def _identity(checkpoint: Path) -> PackedArtifactIdentity:
    return PackedArtifactIdentity(
        checkpoint=str(checkpoint),
        artifact_set_sha256="a" * 64,
        validation_manifest_sha256="b" * 64,
        config_sha256="c" * 64,
        weight_index_sha256="d" * 64,
        source={
            "source_config_sha256": "e" * 64,
            "weight_index_sha256": "f" * 64,
        },
        packed_experts={
            "format_version": 1,
            "quant_type": "uint4b8",
            "group_size": 64,
            "activation": "swiglu",
            "scale_dtype": "bfloat16",
        },
        geometry={
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "num_hidden_layers": 1,
            "moe_layer_ids": [0],
        },
        file_count=3,
        indexed_tensor_bytes=123,
        full_rehash=True,
    )


def test_validates_immutable_packed_artifact_and_detects_hash_change(tmp_path: Path) -> None:
    checkpoint = tmp_path / "packed"
    _tiny_packed_artifact(checkpoint)

    identity = validate_packed_artifact(checkpoint)

    assert identity.geometry["moe_layer_ids"] == [0]
    assert identity.packed_experts["activation"] == "swiglu"
    assert identity.full_rehash

    config_path = checkpoint / "config.json"
    config_path.write_text(config_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="size mismatch|SHA256 mismatch"):
        validate_packed_artifact(checkpoint)


def test_artifact_rejects_dense_expert_keys_before_load(tmp_path: Path) -> None:
    checkpoint = tmp_path / "packed"
    _tiny_packed_artifact(checkpoint)
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["weight_map"]["model.layers.0.mlp.experts.0.gate_proj.weight"] = "model-00001-of-00001.safetensors"
    _write_json(index_path, index)

    with pytest.raises(ValueError, match="unexpected/dense"):
        validate_packed_artifact(checkpoint, full_rehash=False)


class _LoRAProjection(nn.Module):
    def __init__(self, *, extra_trainable: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(32, 32), requires_grad=extra_trainable)
        self.lora_A = nn.Linear(32, 16, bias=False)
        self.lora_B = nn.Linear(16, 32, bias=False)


class _AttentionLoRAModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, projection, _LoRAProjection())
            self.layers.append(layer)


def test_lora_validation_requires_only_rank16_qkvo_parameters() -> None:
    model = _AttentionLoRAModel()

    trainable, report = _validate_attention_lora(model, expected_attention_layers=2)

    assert len(trainable) == 16
    assert report["projection_tensor_counts"] == {
        "q_proj": 4,
        "k_proj": 4,
        "v_proj": 4,
        "o_proj": 4,
    }
    assert report["trainable_parameter_count"] > 0

    model.layers[0].self_attn.q_proj.weight.requires_grad_(True)
    with pytest.raises(FitGateFailure, match="remained trainable"):
        _validate_attention_lora(model, expected_attention_layers=2)


class _CheckpointBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(value))


def test_activation_checkpointing_wraps_each_qwen_style_block() -> None:
    model = nn.Sequential(_CheckpointBlock(), _CheckpointBlock())

    count = _enable_activation_checkpointing(model, block_type=_CheckpointBlock)
    output = model(torch.randn(2, 4, requires_grad=True)).sum()
    output.backward()

    assert count == 2
    assert all(parameter.grad is not None for parameter in model.parameters())


def _passed_receipt() -> dict[str, object]:
    return {
        "schema": "packed_moe.qwen3_fit_gate_receipt.v1",
        "status": "pass",
        "created_utc": "2026-07-23T00:00:00+00:00",
        "checkpoint": "/model",
        "seed": 42,
        "sequence_length": 1024,
        "vram_limit_bytes": 24 * 1024**3,
        "gate_source": {"path": "/source.py", "sha256": "1" * 64},
        "artifact": {
            "validated": True,
            "artifact_set_sha256": "2" * 64,
            "validation_manifest_sha256": "3" * 64,
            "config_sha256": "4" * 64,
            "weight_index_sha256": "5" * 64,
            "packed_experts": {"activation": "swiglu"},
            "source": {
                "source_config_sha256": "9" * 64,
                "weight_index_sha256": "a" * 64,
            },
        },
        "model_validation": {
            "dense_constructor_guard_armed": True,
            "dense_expert_parameter_count": 0,
            "packed_expert_modules": 48,
            "expected_packed_expert_modules": 48,
            "unexpected_expert_modules": [],
            "activation_checkpointing": {
                "enabled": True,
                "checkpointed_blocks": 48,
            },
        },
        "training": {
            "lora_rank": 16,
            "target_projections": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "trainable_parameter_count": 1,
            "finite_loss": True,
            "finite_gradients": True,
            "finite_parameters_after_step": True,
            "optimizer_step_applied": True,
            "parameters_with_nonzero_grad": 1,
            "parameter_sha256_before": "6" * 64,
            "parameter_sha256_after": "7" * 64,
            "input_ids_sha256": "8" * 64,
            "loss": 1.0,
            "grad_l2_norm": 2.0,
        },
        "memory": {
            "resident_after_load_allocated_bytes": 10,
            "peak_allocated_bytes": 20,
            "peak_reserved_bytes": 30,
            "device_total_bytes": 40,
        },
        "runtime": {},
    }


def test_receipt_contract_fails_closed_on_vram_and_update_claims() -> None:
    receipt = _passed_receipt()
    validate_qwen_fit_gate_receipt(receipt)

    receipt["memory"]["peak_reserved_bytes"] = 25 * 1024**3
    with pytest.raises(ValueError, match="exceeded"):
        validate_qwen_fit_gate_receipt(receipt)
    receipt["memory"]["peak_reserved_bytes"] = 30
    receipt["training"]["parameter_sha256_after"] = receipt["training"]["parameter_sha256_before"]
    with pytest.raises(ValueError, match="did not update"):
        validate_qwen_fit_gate_receipt(receipt)
    receipt["training"]["parameter_sha256_after"] = "7" * 64
    receipt["training"]["loss"] = float("nan")
    with pytest.raises(ValueError, match="invalid training.loss"):
        validate_qwen_fit_gate_receipt(receipt)


def test_cuda_oom_publishes_a_clean_failure_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "receipt.json"
    monkeypatch.setattr(qwen_fit_gate, "validate_packed_artifact", lambda *args, **kwargs: _identity(checkpoint))

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("synthetic allocation failure")

    monkeypatch.setattr(qwen_fit_gate, "_run_gpu_fit", oom)

    receipt = run_fit_gate(checkpoint, output)

    assert receipt["status"] == "fail"
    assert receipt["error"]["kind"] == "cuda_out_of_memory"
    assert receipt["error"]["stage"] == "gpu_fit"
    assert json.loads(output.read_text(encoding="utf-8")) == receipt
    validate_qwen_fit_gate_receipt(receipt)


def test_cli_exposes_only_the_fit_contract_arguments() -> None:
    args = _build_parser().parse_args(
        [
            "--checkpoint",
            "/model",
            "--output",
            "/receipt",
            "--seed",
            "7",
            "--sequence-length",
            "512",
        ]
    )
    assert args.checkpoint == Path("/model")
    assert args.output == Path("/receipt")
    assert args.seed == 7
    assert args.sequence_length == 512
