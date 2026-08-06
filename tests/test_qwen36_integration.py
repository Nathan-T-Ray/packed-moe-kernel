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

"""CPU structural and streaming-converter tests for Qwen3.6 packed experts."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("nemo_automodel")
from safetensors import safe_open
from safetensors.torch import save_file

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5_moe import packed_experts as packed_module
from nemo_automodel.components.models.qwen3_5_moe.packed_experts import (
    Qwen3_5FrozenInt4ExpertsConfig,
    Qwen3_5FrozenInt4MoE,
    build_qwen3_5_moe,
)
from nemo_automodel.components.models.qwen3_5_moe.state_dict_adapter import (
    Qwen3_5MoeStateDictAdapter,
)
from nemo_automodel.components.utils.model_utils import init_empty_weights
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MLP
from tools.converters import pack_qwen3_5_moe_experts as pack_tool


def _packed_config() -> Qwen3_5FrozenInt4ExpertsConfig:
    return Qwen3_5FrozenInt4ExpertsConfig()


def _model_config(
    *,
    num_hidden_layers: int = 1,
    mtp_num_hidden_layers: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=64,
        moe_intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        mtp_num_hidden_layers=mtp_num_hidden_layers,
        num_nextn_predict_layers=mtp_num_hidden_layers,
    )


def _moe_config() -> MoEConfig:
    return MoEConfig(
        dim=64,
        inter_dim=64,
        moe_inter_dim=64,
        n_routed_experts=2,
        n_shared_experts=1,
        n_activated_experts=1,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.001,
        score_func="softmax",
        route_scale=1.0,
        norm_topk_prob=True,
        expert_activation="swiglu",
        softmax_before_topk=True,
        shared_expert_gate=True,
        shared_expert_inter_dim=64,
        dtype=torch.bfloat16,
    )


def _packed_tensors(prefix: str) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.w13_packed": torch.zeros(2, 4, 256, dtype=torch.int32),
        f"{prefix}.w2_packed": torch.zeros(2, 4, 128, dtype=torch.int32),
        f"{prefix}.w13_scales": torch.ones(2, 1, 128, dtype=torch.bfloat16),
        f"{prefix}.w2_scales": torch.ones(2, 1, 64, dtype=torch.bfloat16),
    }


def test_official_qwen36_geometry_and_exact_packed_routed_bytes():
    config = _packed_config()
    expected_shapes = config.expected_buffer_shapes(
        hidden_size=2048,
        intermediate_size=512,
        num_experts=256,
    )
    assert expected_shapes == {
        "w13_packed": (256, 128, 2048),
        "w2_packed": (256, 32, 4096),
        "w13_scales": (256, 32, 1024),
        "w2_scales": (256, 8, 2048),
    }

    bytes_per_bank = (
        torch.tensor(expected_shapes["w13_packed"]).prod().item() * 4
        + torch.tensor(expected_shapes["w2_packed"]).prod().item() * 4
        + torch.tensor(expected_shapes["w13_scales"]).prod().item() * 2
        + torch.tensor(expected_shapes["w2_scales"]).prod().item() * 2
    )
    assert bytes_per_bank == 427_819_008
    assert bytes_per_bank * 41 == 17_540_579_328


def test_packed_moe_bypasses_dense_routed_bank_but_keeps_shared_path(monkeypatch):
    def reject_dense_allocation(*args, **kwargs):
        raise AssertionError("dense MoE constructor was called")

    monkeypatch.setattr(packed_module.MoE, "__init__", reject_dense_allocation)
    moe = build_qwen3_5_moe(
        _moe_config(),
        BackendConfig(),
        packed_experts=_packed_config(),
    )

    assert isinstance(moe, Qwen3_5FrozenInt4MoE)
    assert dict(moe.experts.named_parameters()) == {}
    assert isinstance(moe.shared_experts, MLP)
    assert moe.shared_expert_gate is not None
    assert moe.shared_experts.gate_proj.weight.shape == (64, 64)
    assert moe.shared_experts.up_proj.weight.shape == (64, 64)
    assert moe.shared_experts.down_proj.weight.shape == (64, 64)


def test_packed_buffers_follow_meta_parameters_during_empty_init():
    with init_empty_weights():
        moe = build_qwen3_5_moe(
            _moe_config(),
            BackendConfig(),
            packed_experts=_packed_config(),
        )

    assert all(tensor.is_meta for tensor in moe.experts.buffers())
    assert all(parameter.is_meta for parameter in moe.shared_experts.parameters())


def test_fake_balanced_router_infers_packed_device_from_shared_expert():
    backend = BackendConfig()
    backend.fake_balanced_gate = True
    with init_empty_weights():
        moe = build_qwen3_5_moe(
            _moe_config(),
            backend,
            packed_experts=_packed_config(),
        )

    assert all(tensor.is_meta for tensor in moe.experts.buffers())
    assert dict(moe.gate.named_parameters()) == {}


def _write_source_snapshot(path, *, split_mtp: bool = False):
    path.mkdir()
    config = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "num_hidden_layers": 1,
            "mtp_num_hidden_layers": 1,
        },
        "vision_config": {"model_type": "qwen3_5_moe"},
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    decoder_gate_up = torch.empty(2, 128, 64)
    decoder_gate_up[0, :64].fill_(1.0)
    decoder_gate_up[0, 64:].fill_(2.0)
    decoder_gate_up[1, :64].fill_(4.0)
    decoder_gate_up[1, 64:].fill_(5.0)
    decoder_down = torch.stack(
        (
            torch.full((64, 64), 3.0),
            torch.full((64, 64), 6.0),
        )
    )
    mtp_gate_up = torch.empty(2, 128, 64)
    mtp_gate_up[0, :64].fill_(11.0)
    mtp_gate_up[0, 64:].fill_(12.0)
    mtp_gate_up[1, :64].fill_(14.0)
    mtp_gate_up[1, 64:].fill_(15.0)
    mtp_down = torch.stack(
        (
            torch.full((64, 64), 13.0),
            torch.full((64, 64), 16.0),
        )
    )

    shard_a = {
        "model.language_model.embed_tokens.weight": torch.randn(8, 64),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": decoder_gate_up,
        "model.language_model.layers.0.mlp.experts.down_proj": decoder_down,
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(2, 64),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(
            64, 64
        ),
    }
    shard_b = {
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(4, 4),
        "mtp.layers.0.eh_proj.weight": torch.randn(64, 128),
    }
    if split_mtp:
        shard_b.update(
            {
                "mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64),
                "mtp.layers.0.mlp.experts.0.up_proj.weight": torch.randn(64, 64),
                "mtp.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 64),
            }
        )
    else:
        shard_b.update(
            {
                "mtp.layers.0.mlp.experts.gate_up_proj": mtp_gate_up,
                "mtp.layers.0.mlp.experts.down_proj": mtp_down,
            }
        )

    save_file(shard_a, path / "model-00001-of-00002.safetensors")
    save_file(shard_b, path / "model-00002-of-00002.safetensors")
    weight_map = {key: "model-00001-of-00002.safetensors" for key in shard_a} | {
        key: "model-00002-of-00002.safetensors" for key in shard_b
    }
    total_size = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (*shard_a.values(), *shard_b.values())
    )
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def test_streaming_packer_covers_decoder_mtp_vision_and_gate_up_order(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "source"
    output = tmp_path / "packed"
    _write_source_snapshot(source)
    logical_matrices = []

    def fake_pack(matrix, group_size):
        assert group_size == 64
        logical_matrices.append(matrix.cpu().clone())
        rows, columns = matrix.shape
        return (
            torch.zeros(rows // 16, 2 * columns, dtype=torch.int32),
            torch.ones(rows // group_size, columns, dtype=torch.float32),
        )

    monkeypatch.setattr(pack_tool, "pack_marlin_weight", fake_pack)
    manifest = pack_tool.pack_local_snapshot(
        source,
        output,
        source_identity={
            "repo_id": pack_tool.DEFAULT_REPO_ID,
            "requested_revision": pack_tool.DEFAULT_REVISION,
            "resolved_commit": pack_tool.DEFAULT_REVISION,
        },
    )

    assert len(logical_matrices) == 8
    assert torch.equal(logical_matrices[0][:, :64], torch.full((64, 64), 1.0))
    assert torch.equal(logical_matrices[0][:, 64:], torch.full((64, 64), 2.0))
    assert torch.equal(logical_matrices[1], torch.full((64, 64), 3.0))
    assert torch.equal(logical_matrices[2][:, :64], torch.full((64, 64), 4.0))
    assert torch.equal(logical_matrices[2][:, 64:], torch.full((64, 64), 5.0))
    assert torch.equal(logical_matrices[3], torch.full((64, 64), 6.0))
    assert torch.equal(logical_matrices[4][:, :64], torch.full((64, 64), 11.0))
    assert torch.equal(logical_matrices[4][:, 64:], torch.full((64, 64), 12.0))
    assert torch.equal(logical_matrices[5], torch.full((64, 64), 13.0))

    index = json.loads((output / "model.safetensors.index.json").read_text())
    decoder_key = "model.language_model.layers.0.mlp.experts.w13_packed"
    mtp_key = "mtp.layers.0.mlp.experts.w13_packed"
    assert decoder_key in index["weight_map"]
    assert mtp_key in index["weight_map"]
    assert "model.visual.blocks.0.attn.qkv.weight" in index["weight_map"]
    with safe_open(
        output / index["weight_map"][decoder_key],
        framework="pt",
        device="cpu",
    ) as packed:
        assert packed.get_tensor(decoder_key).shape == (2, 4, 256)

    packed_config = json.loads((output / "config.json").read_text())["text_config"][
        "packed_experts"
    ]
    assert packed_config["activation"] == "swiglu"
    assert packed_config["group_size"] == 64
    assert manifest["components"] == {
        "decoder_routed_experts": "packed",
        "mtp_routed_experts": "packed",
        "shared_experts": "preserved_dense",
        "vision_tower": "preserved_dense",
        "vision_tensor_count": 1,
    }
    assert manifest["key_counts"]["forbidden_dense_experts"] == 0
    assert manifest["converter"]["expert_order"]["w13"] == ["gate", "up"]
    assert manifest["tensor_validation"]["status"] == "passed"
    assert (source / "model-00001-of-00002.safetensors").is_file()
    assert (source / "model-00002-of-00002.safetensors").is_file()


def test_streaming_packer_rejects_split_mtp_and_leaves_no_partial_output(
    tmp_path,
):
    source = tmp_path / "source"
    output = tmp_path / "packed"
    _write_source_snapshot(source, split_mtp=True)

    with pytest.raises(RuntimeError, match="not split per-expert tensors"):
        pack_tool.pack_local_snapshot(source, output)
    assert not output.exists()
    assert list(tmp_path.glob(".packed.tmp-*")) == []


def test_state_adapter_accepts_complete_decoder_and_mtp_packed_base():
    adapter = Qwen3_5MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_packed_config(),
    )
    packed = {
        **_packed_tensors("model.language_model.layers.0.mlp.experts"),
        **_packed_tensors("mtp.layers.0.mlp.experts"),
    }
    state = {
        "model.language_model.embed_tokens.weight": torch.randn(8, 64),
        **packed,
    }
    converted = adapter.from_hf(dict(state))
    for key, tensor in packed.items():
        assert converted[key] is tensor
    exported = adapter.to_hf(packed)
    for key, tensor in packed.items():
        assert exported[key] is tensor


def test_state_adapter_rejects_dense_incomplete_or_distributed_packed_input():
    adapter = Qwen3_5MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_packed_config(),
    )
    with pytest.raises(RuntimeError, match="Dense Qwen3.5/3.6 routed experts"):
        adapter.from_hf(
            {
                "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(
                    2, 128, 64
                )
            }
        )
    incomplete = {
        "model.language_model.embed_tokens.weight": torch.randn(8, 64),
        "model.language_model.layers.0.mlp.experts.w13_packed": torch.zeros(
            2, 4, 256, dtype=torch.int32
        ),
    }
    with pytest.raises(RuntimeError, match="coverage mismatch|Incomplete"):
        adapter.from_hf(incomplete)
    with pytest.raises(NotImplementedError, match="single-device"):
        adapter.from_hf(
            {
                **_packed_tensors("model.language_model.layers.0.mlp.experts"),
                **_packed_tensors("mtp.layers.0.mlp.experts"),
            },
            device_mesh=object(),
        )


def test_state_adapter_allows_attention_lora_but_rejects_expert_lora():
    adapter = Qwen3_5MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_packed_config(),
    )
    attention_lora = {
        "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            4, 64
        ),
        "model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            64, 4
        ),
    }
    assert adapter.from_hf(dict(attention_lora)).keys() == attention_lora.keys()

    with pytest.raises(NotImplementedError, match="frozen routed expert"):
        adapter.from_hf(
            {
                "model.language_model.layers.0.mlp.experts.lora_gate_and_up_A": torch.randn(
                    1
                )
            }
        )
