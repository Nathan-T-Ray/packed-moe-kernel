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

"""CPU structural and converter tests for Qwen3-MoE packed experts."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")
pytest.importorskip("safetensors")
pytest.importorskip("nemo_automodel")
from safetensors import safe_open
from safetensors.torch import save_file

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_moe import model as model_module
from nemo_automodel.components.models.qwen3_moe import packed_experts as packed_module
from nemo_automodel.components.models.qwen3_moe.packed_experts import (
    Qwen3FrozenInt4Experts,
    Qwen3FrozenInt4ExpertsConfig,
    Qwen3FrozenInt4MoE,
    build_qwen3_moe,
)
from nemo_automodel.components.models.qwen3_moe.state_dict_adapter import (
    Qwen3MoeStateDictAdapter,
)
from nemo_automodel.components.moe.config import MoEConfig
from tools.converters import pack_qwen3_moe_experts as pack_tool


def _config() -> Qwen3FrozenInt4ExpertsConfig:
    return Qwen3FrozenInt4ExpertsConfig()


def _model_config(num_hidden_layers: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=64,
        moe_intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )


def _moe_config() -> MoEConfig:
    return MoEConfig(
        dim=64,
        inter_dim=128,
        moe_inter_dim=64,
        n_routed_experts=2,
        n_activated_experts=1,
        n_shared_experts=0,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=False,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        norm_topk_prob=True,
        expert_activation="swiglu",
    )


def _packed_tensors(layer: int = 0) -> dict[str, torch.Tensor]:
    prefix = f"model.layers.{layer}.mlp.experts"
    return {
        f"{prefix}.w13_packed": torch.zeros(2, 4, 256, dtype=torch.int32),
        f"{prefix}.w2_packed": torch.zeros(2, 4, 128, dtype=torch.int32),
        f"{prefix}.w13_scales": torch.ones(2, 1, 128, dtype=torch.bfloat16),
        f"{prefix}.w2_scales": torch.ones(2, 1, 64, dtype=torch.bfloat16),
    }


def test_config_uses_swiglu_and_matches_qwen30_geometry():
    config = _config()
    assert Qwen3FrozenInt4ExpertsConfig.from_dict(config.to_dict()) == config
    assert config.activation == "swiglu"
    assert config.expected_buffer_shapes(
        hidden_size=2048,
        intermediate_size=768,
        num_experts=128,
    ) == {
        "w13_packed": (128, 128, 3072),
        "w2_packed": (128, 48, 4096),
        "w13_scales": (128, 32, 1536),
        "w2_scales": (128, 12, 2048),
    }

    with pytest.raises(ValueError, match="activation"):
        Qwen3FrozenInt4ExpertsConfig(activation="geglu_tanh")


def test_packed_module_has_buffers_only_and_calls_swiglu_backend():
    captured = {}

    def backend(hidden, w13, w2, s13, s2, weights, ids, **kwargs):
        captured["activation"] = kwargs["activation"]
        captured["weights"] = weights
        return hidden * weights.sum(dim=-1, keepdim=True).to(hidden.dtype)

    experts = Qwen3FrozenInt4Experts(
        hidden_size=64,
        intermediate_size=64,
        num_experts=2,
        config=_config(),
        backend=backend,
    )
    assert dict(experts.named_parameters()) == {}
    assert set(dict(experts.named_buffers())) == {
        "w13_packed",
        "w2_packed",
        "w13_scales",
        "w2_scales",
    }
    experts.to(torch.float32)
    assert experts.w13_scales.dtype == torch.bfloat16
    hidden = torch.randn(2, 64, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.ones(2, 1, dtype=torch.bfloat16, requires_grad=True)
    output = experts(hidden, torch.tensor([True, False]), weights, torch.tensor([[0], [1]]))
    output.sum().backward()
    assert captured["activation"] == "swiglu"
    assert captured["weights"].dtype == torch.float32
    assert captured["weights"][1].count_nonzero() == 0
    assert hidden.grad is not None
    assert weights.grad is not None


def test_factory_bypasses_dense_moe_constructor(monkeypatch):
    def reject_dense_allocation(*args, **kwargs):
        raise AssertionError("dense expert constructor was called")

    monkeypatch.setattr(packed_module.MoE, "__init__", reject_dense_allocation)
    moe = build_qwen3_moe(_moe_config(), BackendConfig(), packed_experts=_config())
    assert isinstance(moe, Qwen3FrozenInt4MoE)
    assert dict(moe.experts.named_parameters()) == {}


@pytest.mark.parametrize(
    ("packed_config", "expected_skip"),
    [(_config(), ("experts",)), (None, ())],
)
def test_initialize_weights_skips_packed_experts_during_dtype_cast(
    monkeypatch,
    packed_config,
    expected_skip,
):
    captured = {}

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.packed_experts = packed_config
            self.rotary_emb = SimpleNamespace(device=None)

        def init_weights(self, buffer_device):
            captured["buffer_device"] = buffer_device

    model = model_module.Qwen3MoeForCausalLM.__new__(model_module.Qwen3MoeForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=64)
    model.model = FakeModel()
    model.lm_head = None

    def fake_cast(module, dtype, skip_modules=()):
        captured["cast"] = (module, dtype, skip_modules)

    monkeypatch.setattr(model_module, "cast_model_to_dtype", fake_cast)
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

    assert captured["cast"] == (model, torch.float32, expected_skip)


def test_adapter_accepts_native_packed_base_and_attention_lora():
    adapter = Qwen3MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_config(),
    )
    packed = _packed_tensors()
    state = {"model.embed_tokens.weight": torch.randn(8, 64), **packed}
    converted = adapter.from_hf(dict(state))
    for key, tensor in packed.items():
        assert converted[key] is tensor
    exported = adapter.to_hf(packed)
    for key, tensor in packed.items():
        assert exported[key] is tensor

    attention_lora = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 64),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 4),
    }
    converted_lora = adapter.from_hf(dict(attention_lora))
    assert converted_lora.keys() == attention_lora.keys()


@pytest.mark.parametrize(
    "expert_key",
    [
        "model.layers.0.mlp.experts.0.gate_proj.lora_A.weight",
        "model.layers.0.mlp.experts.base_layer.lora_A.weight",
        "model.layers.0.mlp.experts.lora_gate_and_up_A",
    ],
)
def test_adapter_explicitly_rejects_expert_lora(expert_key):
    adapter = Qwen3MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_config(),
    )
    with pytest.raises(NotImplementedError, match="attention, router, or dense trunk"):
        adapter.from_hf({expert_key: torch.randn(1)})


def test_adapter_rejects_dense_or_incomplete_packed_experts():
    adapter = Qwen3MoeStateDictAdapter(
        config=_model_config(),
        moe_config=_moe_config(),
        backend=BackendConfig(),
        packed_experts=_config(),
    )
    with pytest.raises(RuntimeError, match="Dense Qwen expert tensors"):
        adapter.from_hf(
            {
                "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64),
            }
        )
    incomplete = {
        "model.embed_tokens.weight": torch.randn(8, 64),
        "model.layers.0.mlp.experts.w13_packed": torch.zeros(2, 4, 256, dtype=torch.int32),
    }
    with pytest.raises(RuntimeError, match="Incomplete packed expert buffers"):
        adapter.from_hf(incomplete)


def _write_source_snapshot(path):
    path.mkdir()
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
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shard_a = {
        "model.embed_tokens.weight": torch.randn(8, 64),
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.full((64, 64), 1.0),
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.full((64, 64), 2.0),
        "model.layers.0.mlp.experts.1.gate_proj.weight": torch.full((64, 64), 4.0),
    }
    shard_b = {
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.full((64, 64), 3.0),
        "model.layers.0.mlp.experts.1.up_proj.weight": torch.full((64, 64), 5.0),
        "model.layers.0.mlp.experts.1.down_proj.weight": torch.full((64, 64), 6.0),
        "model.layers.0.mlp.gate.weight": torch.randn(2, 64),
    }
    save_file(shard_a, path / "model-00001-of-00002.safetensors")
    save_file(shard_b, path / "model-00002-of-00002.safetensors")
    weight_map = {
        key: "model-00001-of-00002.safetensors" for key in shard_a
    } | {key: "model-00002-of-00002.safetensors" for key in shard_b}
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def test_streaming_packer_preserves_gate_up_order_and_validates_manifest(tmp_path, monkeypatch):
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
            "repo_id": "Qwen/Qwen3-30B-A3B",
            "requested_revision": pack_tool.DEFAULT_REVISION,
            "resolved_commit": pack_tool.DEFAULT_REVISION,
        },
    )

    assert len(logical_matrices) == 4
    assert torch.equal(logical_matrices[0][:, :64], torch.ones(64, 64))
    assert torch.equal(logical_matrices[0][:, 64:], torch.full((64, 64), 2.0))
    assert torch.equal(logical_matrices[1], torch.full((64, 64), 3.0))
    assert torch.equal(logical_matrices[2][:, :64], torch.full((64, 64), 4.0))
    assert torch.equal(logical_matrices[2][:, 64:], torch.full((64, 64), 5.0))
    assert torch.equal(logical_matrices[3], torch.full((64, 64), 6.0))

    index = json.loads((output / "model.safetensors.index.json").read_text())
    packed_name = index["weight_map"]["model.layers.0.mlp.experts.w13_packed"]
    with safe_open(output / packed_name, framework="pt", device="cpu") as packed:
        assert packed.get_tensor("model.layers.0.mlp.experts.w13_packed").shape == (2, 4, 256)
        assert packed.get_tensor("model.layers.0.mlp.experts.w2_packed").shape == (2, 4, 128)
        assert packed.get_tensor("model.layers.0.mlp.experts.w13_scales").dtype == torch.bfloat16
    assert manifest["tensor_validation"]["status"] == "passed"
    assert manifest["key_counts"]["forbidden_dense_experts"] == 0
    assert manifest["converter"]["expert_order"]["w13"] == ["gate_proj", "up_proj"]
    assert (output / "validation_manifest.json").is_file()
    assert (source / "model-00001-of-00002.safetensors").is_file()
    assert (source / "model-00002-of-00002.safetensors").is_file()


def test_cli_parser_makes_local_and_hub_sources_mutually_exclusive():
    parser = pack_tool._build_parser()
    local = parser.parse_args(["output", "--input-dir", "source"])
    assert local.input_dir.name == "source"
    with pytest.raises(SystemExit):
        parser.parse_args(["output", "--input-dir", "source", "--repo-id", pack_tool.DEFAULT_REPO_ID])


def test_packer_rejects_missing_projection_without_publishing(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "packed"
    _write_source_snapshot(source)
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    del index["weight_map"]["model.layers.0.mlp.experts.1.down_proj.weight"]
    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(RuntimeError, match="missing"):
        pack_tool.pack_local_snapshot(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".packed.tmp-*"))
