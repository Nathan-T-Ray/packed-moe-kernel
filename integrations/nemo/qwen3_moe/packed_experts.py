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

"""Frozen Marlin-packed INT4 experts for Qwen3-MoE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import FakeBalancedGate, Gate, MoE

FrozenInt4Backend = Callable[..., torch.Tensor]
PACKED_BUFFER_NAMES = ("w13_packed", "w2_packed", "w13_scales", "w2_scales")


@dataclass(kw_only=True)
class Qwen3FrozenInt4ExpertsConfig:
    """Serialized ABI for native Qwen3-MoE packed experts."""

    format_version: int = 1
    quant_type: str = "uint4b8"
    group_size: int = 64
    activation: str = "swiglu"
    scale_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.format_version != 1:
            raise ValueError(f"Unsupported packed-expert format_version={self.format_version}; expected 1.")
        if self.quant_type != "uint4b8":
            raise ValueError(f"Unsupported packed-expert quant_type={self.quant_type!r}; expected 'uint4b8'.")
        if self.group_size != 64:
            raise ValueError(f"Unsupported packed-expert group_size={self.group_size}; expected 64.")
        if self.activation != "swiglu":
            raise ValueError(f"Unsupported packed-expert activation={self.activation!r}; expected 'swiglu'.")
        if self.scale_dtype != "bfloat16":
            raise ValueError(f"Unsupported packed-expert scale_dtype={self.scale_dtype!r}; expected 'bfloat16'.")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Qwen3FrozenInt4ExpertsConfig":
        """Construct and validate the packed-expert config."""
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable packed-expert metadata."""
        return asdict(self)

    @property
    def torch_scale_dtype(self) -> torch.dtype:
        """Return the scale dtype required by the packed ABI."""
        return torch.bfloat16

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

    def expected_buffer_shapes(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ) -> dict[str, tuple[int, int, int]]:
        """Return exact Marlin buffer shapes for one MoE layer."""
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


def normalize_qwen3_frozen_int4_config(
    config: Qwen3FrozenInt4ExpertsConfig | dict[str, Any] | None,
) -> Qwen3FrozenInt4ExpertsConfig | None:
    """Normalize optional config metadata into the typed packed ABI."""
    if config is None or isinstance(config, Qwen3FrozenInt4ExpertsConfig):
        return config
    if isinstance(config, dict):
        return Qwen3FrozenInt4ExpertsConfig.from_dict(config)
    raise TypeError(
        "packed_experts must be a Qwen3FrozenInt4ExpertsConfig, dict, or None; "
        f"got {type(config)!r}."
    )


def _load_frozen_int4_backend() -> FrozenInt4Backend:
    """Resolve the optional CUDA backend only when packed experts execute."""
    try:
        from packed_moe import frozen_int4_moe
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "Frozen INT4 experts require the packed-moe package. "
            "Install this repository in the active NeMo AutoModel environment."
        ) from error
    return frozen_int4_moe


class Qwen3FrozenInt4Experts(nn.Module):
    """Native Marlin-packed, frozen Qwen3 SwiGLU experts."""

    _fsdp_skip = True

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        config: Qwen3FrozenInt4ExpertsConfig,
        backend: FrozenInt4Backend | None = None,
        device: torch.device | str | None = None,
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

        self.register_buffer(
            "w13_packed",
            torch.empty(
                num_experts,
                hidden_size // 16,
                4 * intermediate_size,
                dtype=torch.int32,
                device=device,
            ),
        )
        self.register_buffer(
            "w2_packed",
            torch.empty(
                num_experts,
                intermediate_size // 16,
                2 * hidden_size,
                dtype=torch.int32,
                device=device,
            ),
        )
        self.register_buffer(
            "w13_scales",
            torch.empty(
                num_experts,
                hidden_size // config.group_size,
                2 * intermediate_size,
                dtype=config.torch_scale_dtype,
                device=device,
            ),
        )
        self.register_buffer(
            "w2_scales",
            torch.empty(
                num_experts,
                intermediate_size // config.group_size,
                hidden_size,
                dtype=config.torch_scale_dtype,
                device=device,
            ),
        )

    def _apply(self, fn, recurse: bool = True):
        """Move packed buffers without widening BF16 scales on model casts."""
        scale_dtypes = {name: getattr(self, name).dtype for name in ("w13_scales", "w2_scales")}
        result = super()._apply(fn, recurse=recurse)
        for name, dtype in scale_dtypes.items():
            scale = getattr(self, name)
            if scale.dtype != dtype:
                self._buffers[name] = scale.to(dtype=dtype)
        return result

    def validate_loaded_buffers(self) -> None:
        """Validate names, dtypes, and geometry after checkpoint loading."""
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
        for name in ("w13_scales", "w2_scales"):
            scale = getattr(self, name)
            if scale.dtype != expected_scale_dtype:
                raise TypeError(f"{name} must be {expected_scale_dtype}, got {scale.dtype}.")

    def set_kernel_backend(self, backend: FrozenInt4Backend | None) -> None:
        """Select a compatible backend callable; ``None`` restores production."""
        self._backend = backend

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_mask: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute routed SwiGLU experts without materializing dense weights."""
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

        weights = topk_weights.to(torch.float32) * token_mask.to(torch.float32).unsqueeze(-1)
        if topk_ids.dtype not in (torch.int32, torch.int64):
            topk_ids = topk_ids.to(torch.int32)
        backend = self._backend or _load_frozen_int4_backend()
        return backend(
            hidden_states,
            self.w13_packed,
            self.w2_packed,
            self.w13_scales,
            self.w2_scales,
            weights,
            topk_ids,
            group_size=self.config.group_size,
            activation=self.config.activation,
        )


class Qwen3FrozenInt4MoE(MoE):
    """Qwen router plus packed frozen experts, without dense allocation."""

    def __init__(
        self,
        moe_config: MoEConfig,
        backend: BackendConfig,
        packed_config: Qwen3FrozenInt4ExpertsConfig,
        *,
        kernel_backend: FrozenInt4Backend | None = None,
    ) -> None:
        # Deliberately bypass MoE.__init__, which would allocate the full BF16
        # expert bank before it could be replaced.
        nn.Module.__init__(self)
        self.backend = backend
        self.dim = moe_config.dim
        self.n_routed_experts = moe_config.n_routed_experts
        self.n_activated_experts = moe_config.n_activated_experts
        if backend.fake_balanced_gate:
            self.gate = FakeBalancedGate(moe_config, noise=backend.fake_gate_noise)
        else:
            self.gate = Gate(moe_config, gate_precision=backend.gate_precision)
        gate_parameter = next(self.gate.parameters(), None)
        if gate_parameter is None:
            raise NotImplementedError(
                "Packed Qwen3 experts require the real parameterized router; "
                "fake_balanced_gate is not supported."
            )
        self.experts = Qwen3FrozenInt4Experts(
            hidden_size=moe_config.dim,
            intermediate_size=moe_config.moe_inter_dim,
            num_experts=moe_config.n_routed_experts,
            config=packed_config,
            backend=kernel_backend,
            device=gate_parameter.device,
        )
        self.shared_experts = None
        self.shared_expert_gate = None
        self.fc1_latent_proj = None
        self.fc2_latent_proj = None
        self.cp_mesh = None


def build_qwen3_moe(
    moe_config: MoEConfig,
    backend: BackendConfig,
    packed_experts: Qwen3FrozenInt4ExpertsConfig | dict[str, Any] | None = None,
) -> MoE:
    """Build dense trainable experts or frozen native INT4 experts."""
    packed_config = normalize_qwen3_frozen_int4_config(packed_experts)
    if packed_config is None:
        return MoE(moe_config, backend)
    return Qwen3FrozenInt4MoE(moe_config, backend, packed_config)
