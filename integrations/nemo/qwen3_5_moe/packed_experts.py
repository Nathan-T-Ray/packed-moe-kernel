# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Modifications Copyright 2026 Nathan Ray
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

"""Frozen routed INT4 experts for Qwen3.5/Qwen3.6 MoE.

Qwen3.6 uses the same mathematical routed-expert epilogue as Qwen3-MoE:

``down(silu(gate(x)) * up(x))``.

The signed group-64 Marlin buffers and CUDA backend can therefore be reused
without changing their ABI.  The surrounding MoE cannot be reused unchanged:
Qwen3.6 has a dense BF16 shared expert and sigmoid shared-expert gate on every
decoder/MTP layer.  This module replaces only the routed expert bank and keeps
that always-on path dense.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
)
from nemo_automodel.components.models.qwen3_moe.packed_experts import (
    PACKED_BUFFER_NAMES as PACKED_BUFFER_NAMES,
    Qwen3FrozenInt4Experts,
    Qwen3FrozenInt4ExpertsConfig,
    normalize_qwen3_frozen_int4_config,
)
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import FakeBalancedGate, Gate, MLP, MoE

Qwen3_5FrozenInt4ExpertsConfig = Qwen3FrozenInt4ExpertsConfig


def normalize_qwen3_5_frozen_int4_config(
    config: Qwen3_5FrozenInt4ExpertsConfig | dict[str, Any] | None,
) -> Qwen3_5FrozenInt4ExpertsConfig | None:
    """Normalize Qwen3.5 metadata through the shared routed-expert ABI."""

    return normalize_qwen3_frozen_int4_config(config)


class Qwen3_5FrozenInt4MoE(MoE):
    """Qwen3.5/3.6 router + packed routed experts + dense shared expert.

    ``MoE.__init__`` is deliberately bypassed because it constructs the full
    BF16 routed expert bank before it can be replaced.  The implementation
    mirrors the non-routed portions of ``MoE.__init__`` so that the inherited
    ``MoE.forward`` remains the single source of truth for router and shared
    expert semantics.
    """

    def __init__(
        self,
        moe_config: MoEConfig,
        backend: BackendConfig,
        packed_config: Qwen3_5FrozenInt4ExpertsConfig,
    ) -> None:
        nn.Module.__init__(self)
        self.backend = backend
        self.dim = moe_config.dim
        self.n_routed_experts = moe_config.n_routed_experts
        self.n_activated_experts = moe_config.n_activated_experts

        if moe_config.expert_activation != "swiglu":
            raise ValueError(
                "Qwen3.5 packed routed experts require expert_activation='swiglu', "
                f"got {moe_config.expert_activation!r}."
            )
        if backend.fake_balanced_gate:
            self.gate = FakeBalancedGate(moe_config, noise=backend.fake_gate_noise)
        else:
            self.gate = Gate(moe_config, gate_precision=backend.gate_precision)

        if moe_config.n_shared_experts > 0:
            shared_intermediate = moe_config.n_shared_experts * (
                moe_config.shared_expert_inter_dim or moe_config.moe_inter_dim
            )
            self.shared_experts = MLP(
                moe_config.dim,
                shared_intermediate,
                backend.linear,
                dtype=moe_config.dtype,
                activation=moe_config.shared_expert_activation,
                bias=moe_config.expert_bias,
                swiglu_limit=moe_config.swiglu_limit,
            )
            self.shared_expert_gate = (
                initialize_linear_module(backend.linear, moe_config.dim, 1, False)
                if moe_config.shared_expert_gate
                else None
            )
        else:
            self.shared_experts = None
            self.shared_expert_gate = None

        storage_parameter = next(self.parameters(), None)
        if storage_parameter is None:
            raise RuntimeError(
                "Packed experts need a router or shared-expert parameter to infer "
                "their initialization device."
            )
        self.experts = Qwen3FrozenInt4Experts(
            hidden_size=moe_config.dim,
            intermediate_size=moe_config.moe_inter_dim,
            num_experts=moe_config.n_routed_experts,
            config=packed_config,
            device=storage_parameter.device,
        )

        if moe_config.moe_latent_size is not None:
            self.fc1_latent_proj = initialize_linear_module(
                backend.linear,
                moe_config.dim,
                moe_config.moe_latent_size,
                bias=moe_config.expert_bias,
                dtype=moe_config.dtype,
            )
            self.fc2_latent_proj = initialize_linear_module(
                backend.linear,
                moe_config.moe_latent_size,
                moe_config.dim,
                bias=moe_config.expert_bias,
                dtype=moe_config.dtype,
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_latent_proj = None

        self.cp_mesh = None


def build_qwen3_5_moe(
    moe_config: MoEConfig,
    backend: BackendConfig,
    packed_experts: Qwen3_5FrozenInt4ExpertsConfig | dict[str, Any] | None = None,
) -> MoE:
    """Build the ordinary dense MoE or the single-device packed variant."""

    packed_config = normalize_qwen3_5_frozen_int4_config(packed_experts)
    if packed_config is None:
        return MoE(moe_config, backend)
    return Qwen3_5FrozenInt4MoE(moe_config, backend, packed_config)
