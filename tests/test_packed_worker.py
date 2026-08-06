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

"""Focused CPU tests for the project packed-MoE worker contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

from tools.validation.packed_worker import (  # noqa: E402
    PACKED_BUFFER_NAMES,
    PACKED_EXPERT_CONFIG,
    _dequantized_backward,
    _dequantized_forward,
    _load_artifact_tensors,
    _materializing_dequantized_backward,
    _resolve_artifact_request,
    _route_groups,
    _validate_case,
    _validate_tolerances,
)
from tools.validation.competitor_workers._worker_common import (
    environment_receipt,
)  # noqa: E402


def test_packed_worker_qwen_case_and_tolerance_contract() -> None:
    balanced = _validate_case({})
    assert balanced == {
        "tokens": 256,
        "num_experts": 128,
        "hidden_size": 2048,
        "intermediate_size": 768,
        "top_k": 8,
        "routing": "balanced",
        "group_size": 64,
        "activation": "swiglu",
        "activation_dtype": "bfloat16",
    }
    assert _validate_case({"routing": "skewed"})["routing"] == "skewed"
    with pytest.raises(ValueError, match="divisible by 64"):
        _validate_case({"hidden_size": 2016})
    with pytest.raises(ValueError, match="exactly group_size=64"):
        _validate_case({"group_size": 128})
    with pytest.raises(ValueError, match="exactly activation='swiglu'"):
        _validate_case({"activation": "geglu_tanh"})
    with pytest.raises(ValueError, match="missing"):
        _validate_tolerances({"forward_atol": 0.05})
    assert _validate_tolerances(
        {"forward_atol": 0.05, "forward_rtol": 0.02, "gradient_relative_l2": 0.01}
    ) == {"forward_atol": 0.05, "forward_rtol": 0.02, "gradient_relative_l2": 0.01}


def test_packed_worker_resolves_artifact_fields_from_case_or_request(
    tmp_path: Path,
) -> None:
    case_path = (tmp_path / "case").resolve()
    request_path = (tmp_path / "request").resolve()
    assert _resolve_artifact_request(
        {},
        {"packed_checkpoint": str(case_path), "layer": 3},
    ) == (case_path, 3, "decoder")
    assert _resolve_artifact_request(
        {"packed_checkpoint": str(request_path), "layer": 7},
        {"packed_checkpoint": str(case_path), "layer": 3},
    ) == (request_path, 7, "decoder")
    assert _resolve_artifact_request(
        {
            "packed_checkpoint": str(request_path),
            "layer": 0,
            "component": "mtp",
        },
        {},
    ) == (request_path, 0, "mtp")
    with pytest.raises(ValueError, match="provided together"):
        _resolve_artifact_request({"packed_checkpoint": str(request_path)}, {})
    with pytest.raises(ValueError, match="absolute path"):
        _resolve_artifact_request({"packed_checkpoint": "relative", "layer": 0}, {})
    with pytest.raises(ValueError, match="non-negative integer"):
        _resolve_artifact_request(
            {"packed_checkpoint": str(request_path), "layer": True}, {}
        )


def test_packed_worker_reference_reuses_forward_state_and_dequantizes_only_backward() -> (
    None
):
    torch.manual_seed(7)
    tokens, experts, hidden, intermediate, top_k = 2, 2, 4, 3, 2
    base_hidden = torch.randn(tokens, hidden)
    base_routing = torch.softmax(torch.randn(tokens, top_k), dim=-1)
    expert_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    gate_up = torch.randn(experts, hidden, 2 * intermediate)
    down = torch.randn(experts, intermediate, hidden)
    upstream = torch.randn(tokens, hidden)

    hidden_states = base_hidden.clone().requires_grad_(True)
    routing_weights = base_routing.clone().requires_grad_(True)
    preactivation_rows = []
    expert_output_rows = []
    for token in range(tokens):
        token_preactivations = []
        token_outputs = []
        for route in range(top_k):
            expert = int(expert_ids[token, route])
            preactivation = hidden_states[token].matmul(gate_up[expert])
            gate, up = preactivation.chunk(2)
            expert_output = (torch.nn.functional.silu(gate) * up).matmul(down[expert])
            token_preactivations.append(preactivation)
            token_outputs.append(expert_output)
        preactivation_rows.append(torch.stack(token_preactivations))
        expert_output_rows.append(torch.stack(token_outputs))
    packed_preactivation = torch.stack(preactivation_rows)
    packed_expert_output = torch.stack(expert_output_rows)
    output = (packed_expert_output * routing_weights.unsqueeze(-1)).sum(dim=1)
    expected_hidden, expected_routing = torch.autograd.grad(
        (output * upstream).sum(),
        (hidden_states, routing_weights),
    )

    dequantized_output, dequantized_routes = _dequantized_forward(
        base_hidden,
        base_routing,
        expert_ids,
        gate_up,
        down,
    )
    actual_hidden, actual_routing, replayed_routes = _dequantized_backward(
        packed_preactivation.detach().reshape(tokens * top_k, 2 * intermediate),
        packed_expert_output.detach().reshape(tokens * top_k, hidden),
        base_routing,
        expert_ids,
        upstream,
        gate_up,
        down,
    )

    torch.testing.assert_close(dequantized_output, output.detach())
    torch.testing.assert_close(
        dequantized_routes, packed_expert_output.detach().reshape(-1, hidden)
    )
    torch.testing.assert_close(
        replayed_routes, packed_expert_output.detach().reshape(-1, hidden)
    )
    torch.testing.assert_close(actual_hidden, expected_hidden)
    torch.testing.assert_close(actual_routing, expected_routing)

    w13_stub = torch.arange(experts, dtype=torch.int32).reshape(experts, 1, 1)
    w2_stub = (100 + torch.arange(experts, dtype=torch.int32)).reshape(experts, 1, 1)
    scale_stub = torch.ones(experts, 1, 1)

    def fake_dequantizer(packed, _scales, size_k, size_n, group_size):
        assert group_size == 64
        value = int(packed.item())
        if size_k == intermediate and size_n == hidden:
            return down[value - 100]
        assert size_k == hidden and size_n == 2 * intermediate
        return gate_up[value]

    materialized_hidden, materialized_routing = _materializing_dequantized_backward(
        packed_preactivation.detach().reshape(tokens * top_k, 2 * intermediate),
        packed_expert_output.detach().reshape(tokens * top_k, hidden),
        base_routing,
        upstream,
        (w13_stub, w2_stub, scale_stub, scale_stub),
        fake_dequantizer,
        _route_groups(expert_ids),
    )
    torch.testing.assert_close(materialized_hidden, expected_hidden)
    torch.testing.assert_close(materialized_routing, expected_routing)


def test_environment_receipt_uses_supported_compute_capability_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Properties:
        name = "test-gpu"
        total_memory = 24

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _device: Properties()
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 6))
    receipt = environment_receipt([], {})
    assert receipt["compute_capability"] == [8, 6]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_packed_artifact(path: Path, *, scale_dtype=None) -> dict[str, torch.Tensor]:
    from safetensors.torch import save_file

    path.mkdir()
    layer = 0
    experts, hidden, intermediate, top_k = 2, 128, 128, 2
    prefix = f"model.layers.{layer}.mlp.experts"
    tensors = {
        f"{prefix}.w13_packed": torch.zeros(
            experts, hidden // 16, 4 * intermediate, dtype=torch.int32
        ),
        f"{prefix}.w2_packed": torch.zeros(
            experts, intermediate // 16, 2 * hidden, dtype=torch.int32
        ),
        f"{prefix}.w13_scales": torch.ones(
            experts,
            hidden // 64,
            2 * intermediate,
            dtype=scale_dtype or torch.bfloat16,
        ),
        f"{prefix}.w2_scales": torch.ones(
            experts,
            intermediate // 64,
            hidden,
            dtype=scale_dtype or torch.bfloat16,
        ),
    }
    shard_name = "model-packed-experts-00000.safetensors"
    save_file(tensors, path / shard_name)
    weight_map = {key: shard_name for key in tensors}
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    config = {
        "model_type": "qwen3_moe",
        "hidden_size": hidden,
        "moe_intermediate_size": intermediate,
        "num_experts": experts,
        "num_experts_per_tok": top_k,
        "packed_experts": PACKED_EXPERT_CONFIG,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "packed_experts_config.json").write_text(
        json.dumps(PACKED_EXPERT_CONFIG),
        encoding="utf-8",
    )
    artifact_paths = sorted(child for child in path.iterdir() if child.is_file())
    entries = {
        child.name: {"bytes": child.stat().st_size, "sha256": _sha256(child)}
        for child in artifact_paths
    }
    manifest = {
        "schema": "nemo_automodel.qwen3_moe_packed_experts.v1",
        "manifest_version": 1,
        "converter": {"packed_experts": PACKED_EXPERT_CONFIG},
        "geometry": {
            "hidden_size": hidden,
            "moe_intermediate_size": intermediate,
            "num_experts": experts,
            "num_experts_per_tok": top_k,
            "moe_layer_ids": [layer],
        },
        "key_counts": {
            "total": len(weight_map),
            "packed": len(weight_map),
            "nonexpert": 0,
            "forbidden_dense_experts": 0,
        },
        "tensor_validation": {"status": "passed"},
        "files": {
            "hash_scope": "all regular artifact files except validation_manifest.json",
            "count": len(entries),
            "entries": entries,
        },
    }
    (path / "validation_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return tensors


def _artifact_case() -> dict[str, int | str]:
    return _validate_case(
        {
            "tokens": 4,
            "num_experts": 2,
            "hidden_size": 128,
            "intermediate_size": 128,
            "top_k": 2,
            "routing": "balanced",
        }
    )


def test_packed_worker_resolves_and_validates_real_safetensors_layer(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "packed"
    expected = _write_packed_artifact(checkpoint)
    loaded, artifact = _load_artifact_tensors(checkpoint, _artifact_case(), 0)
    assert artifact["mode"] == "packed_checkpoint"
    assert artifact["layer"] == 0
    assert set(artifact["tensor_keys"]) == set(PACKED_BUFFER_NAMES)
    for name, tensor in zip(PACKED_BUFFER_NAMES, loaded, strict=True):
        torch.testing.assert_close(
            tensor,
            expected[f"model.layers.0.mlp.experts.{name}"],
        )


def test_packed_worker_rejects_missing_or_forbidden_index_tensors(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing"
    _write_packed_artifact(missing)
    missing_index = json.loads((missing / "model.safetensors.index.json").read_text())
    del missing_index["weight_map"]["model.layers.0.mlp.experts.w2_scales"]
    (missing / "model.safetensors.index.json").write_text(json.dumps(missing_index))
    with pytest.raises(ValueError, match="index coverage mismatch"):
        _load_artifact_tensors(missing, _artifact_case(), 0)

    forbidden = tmp_path / "forbidden"
    _write_packed_artifact(forbidden)
    forbidden_index = json.loads(
        (forbidden / "model.safetensors.index.json").read_text()
    )
    forbidden_index["weight_map"][
        "model.layers.0.mlp.experts.0.gate_proj.weight"
    ] = "model-packed-experts-00000.safetensors"
    (forbidden / "model.safetensors.index.json").write_text(json.dumps(forbidden_index))
    with pytest.raises(ValueError, match="forbidden dense expert"):
        _load_artifact_tensors(forbidden, _artifact_case(), 0)


def test_packed_worker_rejects_manifest_or_tensor_dtype_mismatch(
    tmp_path: Path,
) -> None:
    invalid_manifest = tmp_path / "manifest"
    _write_packed_artifact(invalid_manifest)
    manifest_path = invalid_manifest / "validation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensor_validation"]["status"] = "failed"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation did not pass"):
        _load_artifact_tensors(invalid_manifest, _artifact_case(), 0)

    invalid_dtype = tmp_path / "dtype"
    _write_packed_artifact(invalid_dtype, scale_dtype=torch.float16)
    with pytest.raises(TypeError, match="expected torch.bfloat16"):
        _load_artifact_tensors(invalid_dtype, _artifact_case(), 0)


def _write_qwen36_packed_artifact(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import save_file

    path.mkdir()
    experts, hidden, intermediate, top_k = 2, 128, 128, 2
    tensors = {}
    for prefix in (
        "model.language_model.layers.0.mlp.experts",
        "mtp.layers.0.mlp.experts",
    ):
        tensors.update(
            {
                f"{prefix}.w13_packed": torch.zeros(
                    experts, hidden // 16, 4 * intermediate, dtype=torch.int32
                ),
                f"{prefix}.w2_packed": torch.zeros(
                    experts, intermediate // 16, 2 * hidden, dtype=torch.int32
                ),
                f"{prefix}.w13_scales": torch.ones(
                    experts, hidden // 64, 2 * intermediate, dtype=torch.bfloat16
                ),
                f"{prefix}.w2_scales": torch.ones(
                    experts, intermediate // 64, hidden, dtype=torch.bfloat16
                ),
            }
        )
    tensors["model.visual.blocks.0.norm.weight"] = torch.ones(4)

    shard_name = "model-qwen36-packed.safetensors"
    save_file(tensors, path / shard_name)
    weight_map = {key: shard_name for key in tensors}
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": hidden,
                    "moe_intermediate_size": intermediate,
                    "num_experts": experts,
                    "num_experts_per_tok": top_k,
                    "packed_experts": PACKED_EXPERT_CONFIG,
                },
                "vision_config": {"model_type": "qwen3_5_moe"},
            }
        ),
        encoding="utf-8",
    )
    (path / "packed_experts_config.json").write_text(
        json.dumps(
            {
                "scope": "text_config.routed_experts",
                "decoder_and_mtp": True,
                "shared_experts": "preserved_dense",
                "vision_tower": "preserved_dense",
                "abi": PACKED_EXPERT_CONFIG,
            }
        ),
        encoding="utf-8",
    )
    artifact_paths = sorted(child for child in path.iterdir() if child.is_file())
    entries = {
        child.name: {"bytes": child.stat().st_size, "sha256": _sha256(child)}
        for child in artifact_paths
    }
    (path / "validation_manifest.json").write_text(
        json.dumps(
            {
                "schema": "nemo_automodel.qwen3_5_moe_packed_experts.v1",
                "manifest_version": 1,
                "converter": {"packed_experts": PACKED_EXPERT_CONFIG},
                "geometry": {
                    "hidden_size": hidden,
                    "moe_intermediate_size": intermediate,
                    "num_experts": experts,
                    "num_experts_per_tok": top_k,
                    "decoder_layer_ids": [0],
                    "mtp_layer_ids": [0],
                },
                "components": {
                    "decoder_routed_experts": "packed",
                    "mtp_routed_experts": "packed",
                    "shared_experts": "preserved_dense",
                    "vision_tower": "preserved_dense",
                },
                "key_counts": {
                    "total": len(weight_map),
                    "packed": 8,
                    "nonexpert": 1,
                    "forbidden_dense_experts": 0,
                },
                "tensor_validation": {"status": "passed"},
                "files": {
                    "hash_scope": "all regular artifact files except validation_manifest.json",
                    "count": len(entries),
                    "entries": entries,
                },
            }
        ),
        encoding="utf-8",
    )
    return tensors


def test_packed_worker_accepts_qwen36_decoder_and_mtp(tmp_path: Path) -> None:
    checkpoint = tmp_path / "qwen36-packed"
    expected = _write_qwen36_packed_artifact(checkpoint)
    loaded, artifact = _load_artifact_tensors(checkpoint, _artifact_case(), 0)
    assert artifact["model_family"] == "qwen3_5_moe"
    assert artifact["component"] == "decoder"
    for name, tensor in zip(PACKED_BUFFER_NAMES, loaded, strict=True):
        torch.testing.assert_close(
            tensor,
            expected[f"model.language_model.layers.0.mlp.experts.{name}"],
        )

    mtp_loaded, mtp_artifact = _load_artifact_tensors(
        checkpoint, _artifact_case(), 0, "mtp"
    )
    assert mtp_artifact["component"] == "mtp"
    for name, tensor in zip(PACKED_BUFFER_NAMES, mtp_loaded, strict=True):
        torch.testing.assert_close(
            tensor,
            expected[f"mtp.layers.0.mlp.experts.{name}"],
        )
