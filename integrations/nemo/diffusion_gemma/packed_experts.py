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

"""Frozen packed-INT4 experts for DiffusionGemma.

The packed path owns buffers rather than parameters. Constructing it never
creates the dense BF16 expert projections, and FSDP leaves the frozen packed
buffers replicated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.gemma4_moe.model import Gemma4Gate, Gemma4MoE
from nemo_automodel.components.moe.config import MoEConfig

FrozenInt4Backend = Callable[..., torch.Tensor]
PACKED_BUFFER_NAMES = ("w13_packed", "w2_packed", "w13_scales", "w2_scales")


@dataclass(kw_only=True)
class FrozenInt4ExpertsConfig:
    """Configuration for native DiffusionGemma frozen INT4 experts."""

    format_version: int = 1
    quant_type: str = "uint4b8"
    group_size: int = 64
    activation: str = "geglu_tanh"
    scale_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.format_version != 1:
            raise ValueError(f"Unsupported packed-expert format_version={self.format_version}; expected 1.")
        if self.quant_type != "uint4b8":
            raise ValueError(f"Unsupported packed-expert quant_type={self.quant_type!r}; expected 'uint4b8'.")
        if self.group_size != 64:
            raise ValueError(f"Unsupported packed-expert group_size={self.group_size}; expected 64.")
        if self.activation != "geglu_tanh":
            raise ValueError(f"Unsupported packed-expert activation={self.activation!r}; expected 'geglu_tanh'.")
        if self.scale_dtype != "bfloat16":
            raise ValueError(f"Unsupported packed-expert scale_dtype={self.scale_dtype!r}; expected 'bfloat16'.")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FrozenInt4ExpertsConfig":
        """Construct and validate a packed-expert config from YAML-style data."""
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-safe configuration dictionary."""
        return asdict(self)

    @property
    def torch_scale_dtype(self) -> torch.dtype:
        """Return the runtime dtype declared by the packed artifact metadata."""
        return torch.bfloat16

    def expected_buffer_shapes(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ) -> dict[str, tuple[int, int, int]]:
        """Return the exact native buffer geometry for this model."""
        self.validate_geometry(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
        )
        return {
            "w13_packed": (num_experts, hidden_size // 16, 4 * intermediate_size),
            "w2_packed": (num_experts, intermediate_size // 16, 2 * hidden_size),
            "w13_scales": (num_experts, hidden_size // self.group_size, 2 * intermediate_size),
            "w2_scales": (num_experts, intermediate_size // self.group_size, hidden_size),
        }

    def validate_geometry(self, *, hidden_size: int, intermediate_size: int, num_experts: int) -> None:
        """Validate that model dimensions are representable by the packed ABI."""
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}.")
        if hidden_size <= 0 or hidden_size % 16:
            raise ValueError(f"hidden_size must be positive and divisible by 16, got {hidden_size}.")
        if intermediate_size <= 0 or intermediate_size % 16:
            raise ValueError(f"moe_intermediate_size must be positive and divisible by 16, got {intermediate_size}.")
        if hidden_size % self.group_size:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by group_size={self.group_size}.")
        if intermediate_size % self.group_size:
            raise ValueError(
                f"moe_intermediate_size={intermediate_size} must be divisible by group_size={self.group_size}."
            )


def normalize_frozen_int4_config(
    config: FrozenInt4ExpertsConfig | dict[str, Any] | None,
) -> FrozenInt4ExpertsConfig | None:
    """Normalize an optional YAML dictionary into the typed packed config."""
    if config is None or isinstance(config, FrozenInt4ExpertsConfig):
        return config
    if isinstance(config, dict):
        return FrozenInt4ExpertsConfig.from_dict(config)
    raise TypeError(f"packed_experts must be a FrozenInt4ExpertsConfig, dict, or None; got {type(config)!r}.")


def _load_frozen_int4_backend() -> FrozenInt4Backend:
    """Resolve the optional CUDA backend only when the packed path executes."""
    try:
        from packed_moe import frozen_int4_moe
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "Frozen INT4 experts require the packed_moe package. "
            "Install PackedMoE before enabling packed experts."
        ) from error
    return frozen_int4_moe


class FrozenInt4Experts(nn.Module):
    """Native Marlin-packed, frozen DiffusionGemma experts."""

    _fsdp_skip = True

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        config: FrozenInt4ExpertsConfig,
        backend: FrozenInt4Backend | None = None,
    ) -> None:
        super().__init__()
        config.validate_geometry(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
        )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.config = config
        self._backend = backend

        # vLLM/Marlin uint4b8 geometry. torch.empty honors the active device
        # construction context used by the HF checkpoint loader.
        self.register_buffer(
            "w13_packed",
            torch.empty(num_experts, hidden_size // 16, 2 * intermediate_size * 2, dtype=torch.int32),
        )
        self.register_buffer(
            "w2_packed",
            torch.empty(num_experts, intermediate_size // 16, hidden_size * 2, dtype=torch.int32),
        )
        self.register_buffer(
            "w13_scales",
            torch.empty(
                num_experts,
                hidden_size // config.group_size,
                2 * intermediate_size,
                dtype=config.torch_scale_dtype,
            ),
        )
        self.register_buffer(
            "w2_scales",
            torch.empty(
                num_experts,
                intermediate_size // config.group_size,
                hidden_size,
                dtype=config.torch_scale_dtype,
            ),
        )

    def _apply(self, fn, recurse: bool = True):
        """Move packed buffers without allowing whole-model casts to widen scales."""
        scale_dtypes = {name: getattr(self, name).dtype for name in ("w13_scales", "w2_scales")}
        result = super()._apply(fn, recurse=recurse)
        for name, dtype in scale_dtypes.items():
            scale = getattr(self, name)
            if scale.dtype != dtype:
                self._buffers[name] = scale.to(dtype=dtype)
        return result

    def validate_loaded_buffers(self) -> None:
        """Validate names, dtypes, and geometry after a native checkpoint load."""
        expected = self.config.expected_buffer_shapes(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_experts=self.num_experts,
        )
        for name in PACKED_BUFFER_NAMES:
            tensor = getattr(self, name)
            if tuple(tensor.shape) != expected[name]:
                raise ValueError(f"Invalid {name} shape {tuple(tensor.shape)}; expected {expected[name]}.")
        if self.w13_packed.dtype != torch.int32 or self.w2_packed.dtype != torch.int32:
            raise TypeError("Packed expert weights must use torch.int32 Marlin storage.")
        expected_scale_dtype = self.config.torch_scale_dtype
        if self.w13_scales.dtype != expected_scale_dtype:
            raise TypeError(f"w13_scales must be {expected_scale_dtype}, got {self.w13_scales.dtype}.")
        if self.w2_scales.dtype != expected_scale_dtype:
            raise TypeError(f"w2_scales must be {expected_scale_dtype}, got {self.w2_scales.dtype}.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_mask: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the fused frozen-expert backend."""
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"hidden_states must have shape [tokens, {self.hidden_size}], got {tuple(hidden_states.shape)}."
            )
        if hidden_states.dtype != self.config.torch_scale_dtype:
            raise TypeError(
                "hidden_states must match the packed scale dtype "
                f"{self.config.torch_scale_dtype}, got {hidden_states.dtype}."
            )
        if topk_weights.shape != topk_ids.shape or topk_weights.shape[0] != hidden_states.shape[0]:
            raise ValueError("topk_weights/topk_ids must have matching [tokens, top_k] shapes.")
        if token_mask.shape != (hidden_states.shape[0],):
            raise ValueError(f"token_mask must have shape {(hidden_states.shape[0],)}, got {tuple(token_mask.shape)}.")
        self.validate_loaded_buffers()

        # The fused kernel has no padding-mask argument. Zero routing weights for
        # padded tokens so their weighted expert sum is exactly zero.
        topk_weights = topk_weights.to(torch.float32) * token_mask.to(torch.float32).unsqueeze(-1)
        if topk_ids.dtype not in (torch.int32, torch.int64):
            topk_ids = topk_ids.to(torch.int32)
        backend = self._backend or _load_frozen_int4_backend()
        return backend(
            hidden_states,
            self.w13_packed,
            self.w2_packed,
            self.w13_scales,
            self.w2_scales,
            topk_weights,
            topk_ids,
            group_size=self.config.group_size,
            activation=self.config.activation,
        )


class DiffusionGemmaFrozenInt4MoE(Gemma4MoE):
    """Gemma4 router plus packed frozen experts, without dense allocation."""

    def __init__(
        self,
        moe_config: MoEConfig,
        backend: BackendConfig,
        text_config: Any,
        packed_config: FrozenInt4ExpertsConfig,
        *,
        kernel_backend: FrozenInt4Backend | None = None,
    ) -> None:
        # Deliberately bypass Gemma4MoE/MoE.__init__: both allocate dense expert
        # parameters before they could be replaced.
        nn.Module.__init__(self)
        self.backend = backend
        self.dim = moe_config.dim
        self.n_routed_experts = moe_config.n_routed_experts
        self.n_activated_experts = moe_config.n_activated_experts
        self.gate = Gemma4Gate(text_config, enable_routing_replay=moe_config.enable_routing_replay)
        self.experts = FrozenInt4Experts(
            hidden_size=moe_config.expert_dim,
            intermediate_size=moe_config.moe_inter_dim,
            num_experts=moe_config.n_routed_experts,
            config=packed_config,
            backend=kernel_backend,
        )
        self.shared_experts = None
        self.shared_expert_gate = None
        self.fc1_latent_proj = None
        self.fc2_latent_proj = None
        self.cp_mesh = None


def build_diffusion_gemma_moe(
    moe_config: MoEConfig,
    backend: BackendConfig,
    text_config: Any,
    packed_experts: FrozenInt4ExpertsConfig | dict[str, Any] | None = None,
) -> Gemma4MoE:
    """Build trainable dense experts or native frozen INT4 experts."""
    packed_config = normalize_frozen_int4_config(packed_experts)
    if packed_config is None:
        return Gemma4MoE(moe_config, backend, text_config)
    return DiffusionGemmaFrozenInt4MoE(moe_config, backend, text_config, packed_config)
