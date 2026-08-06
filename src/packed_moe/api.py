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

"""Autograd wrapper around vLLM 0.20 Marlin and the frozen-weight backward."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch

from .alignment import deterministic_moe_align_block_size
from .packing import marlin_inverse_permutations

_SUPPORTED_ACTIVATIONS = frozenset(("geglu_tanh", "swiglu"))


def _validate_inputs(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int,
    activation: str,
) -> tuple[int, int, int, int]:
    if activation not in _SUPPORTED_ACTIVATIONS:
        supported = ", ".join(sorted(_SUPPORTED_ACTIVATIONS))
        raise ValueError(f"activation must be one of {{{supported}}}, got {activation!r}")
    if group_size != 64:
        raise ValueError(f"Gate-A supports group_size=64, got {group_size}")
    if not hidden_states.is_cuda or hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("hidden_states must be a CUDA fp16 or bf16 tensor")
    if hidden_states.ndim != 2 or not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous with shape [M, K]")
    kernel_tensors = (w13_packed, w2_packed, w13_scales, w2_scales, topk_weights, topk_ids)
    if any(not tensor.is_cuda for tensor in kernel_tensors):
        raise ValueError("packed weights, scales, and routing tensors must be CUDA tensors")
    if any(tensor.device != hidden_states.device for tensor in kernel_tensors):
        raise ValueError("all frozen_int4_moe tensors must be on the same CUDA device")
    if w13_scales.dtype != hidden_states.dtype or w2_scales.dtype != hidden_states.dtype:
        raise ValueError("Marlin scales must match the hidden_states dtype")
    if w13_packed.dtype != torch.int32 or w2_packed.dtype != torch.int32:
        raise ValueError("Marlin packed weights must have dtype int32")
    if w13_packed.ndim != 3 or w2_packed.ndim != 3:
        raise ValueError("Marlin expert weights must be rank-three tensors")
    tokens, hidden = hidden_states.shape
    experts = w13_packed.shape[0]
    intermediate = w2_packed.shape[1] * 16
    if hidden <= group_size or intermediate <= group_size:
        raise ValueError("frozen_int4_moe requires hidden and intermediate sizes greater than group_size")
    if hidden % 64 != 0 or intermediate % 64 != 0:
        raise ValueError(f"hidden and intermediate sizes must be divisible by 64, got {hidden} and {intermediate}")
    if experts <= 0:
        raise ValueError("frozen_int4_moe requires at least one expert")
    if w13_packed.shape != (experts, hidden // 16, intermediate * 4):
        raise ValueError(f"invalid w13 Marlin shape {tuple(w13_packed.shape)}")
    if w2_packed.shape != (experts, intermediate // 16, hidden * 2):
        raise ValueError(f"invalid w2 Marlin shape {tuple(w2_packed.shape)}")
    if w13_scales.shape != (experts, hidden // group_size, 2 * intermediate):
        raise ValueError(f"invalid w13 scale shape {tuple(w13_scales.shape)}")
    if w2_scales.shape != (experts, intermediate // group_size, hidden):
        raise ValueError(f"invalid w2 scale shape {tuple(w2_scales.shape)}")
    if topk_weights.shape != topk_ids.shape or topk_weights.shape[0] != tokens:
        raise ValueError("topk_weights and topk_ids must have matching [M, topk] shapes")
    if topk_weights.ndim != 2 or topk_weights.shape[1] == 0:
        raise ValueError("routing tensors must have shape [M, topk] with topk > 0")
    if topk_weights.shape[1] > experts:
        raise ValueError(f"topk cannot exceed the expert count, got topk={topk_weights.shape[1]}, experts={experts}")
    if topk_weights.dtype != torch.float32:
        raise ValueError("topk_weights must have dtype float32")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must have dtype int32 or int64")
    if w13_scales.requires_grad or w2_scales.requires_grad:
        raise ValueError("frozen expert scales cannot require gradients")
    if any(not tensor.is_contiguous() for tensor in kernel_tensors):
        raise ValueError("all packed weights, scales, and routing tensors must be contiguous")
    return tokens, hidden, intermediate, experts


@lru_cache(maxsize=1)
def _require_vllm_020() -> None:
    try:
        installed = version("vllm")
    except PackageNotFoundError as error:
        raise RuntimeError("frozen_int4_moe requires vLLM 0.20.x with CUDA Marlin kernels") from error
    if not installed.startswith("0.20."):
        raise RuntimeError(f"frozen_int4_moe is pinned to the vLLM 0.20 Marlin ABI, found {installed}")


def _align_routes(
    topk_ids: torch.Tensor,
    block_size: int,
    experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select canonical alignment whenever deterministic execution is required."""

    if torch.are_deterministic_algorithms_enabled():
        return deterministic_moe_align_block_size(topk_ids, block_size, experts)

    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    return moe_align_block_size(
        topk_ids,
        block_size,
        experts,
        None,
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )


class _FrozenInt4MoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        w13_packed: torch.Tensor,
        w2_packed: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        group_size: int,
        activation: str,
    ) -> torch.Tensor:
        _require_vllm_020()
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        from vllm.scalar_type import scalar_types

        from .triton_kernels import gated_activation_forward, weighted_reduce

        tokens, hidden, intermediate, experts = _validate_inputs(
            hidden_states,
            w13_packed,
            w2_packed,
            w13_scales,
            w2_scales,
            topk_weights,
            topk_ids,
            group_size,
            activation,
        )
        topk = topk_ids.shape[1]
        for block_size in (8, 16, 32, 48, 64):
            if tokens * topk / experts / block_size < 0.9:
                break
        sorted_routes, block_experts, padded_routes = _align_routes(topk_ids, block_size, experts)
        # Triton dot tiles require power-of-two row extents; Marlin may pick 48.
        backward_block_size = 64 if block_size == 48 else block_size
        average_routes_per_expert = tokens * topk / experts
        for candidate in (128, 256):
            if average_routes_per_expert / candidate < 0.9:
                break
            backward_block_size = candidate
        if backward_block_size != block_size:
            backward_routes, backward_experts, _ = _align_routes(topk_ids, backward_block_size, experts)
        else:
            backward_routes = sorted_routes
            backward_experts = block_experts
        workspace = marlin_make_workspace_new(hidden_states.device, 4)
        preactivation = torch.empty(
            (tokens * topk, 2 * intermediate),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        activated = torch.empty(
            (tokens * topk, intermediate),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        expert_output = torch.empty(
            (tokens * topk, hidden),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        ops.moe_wna16_marlin_gemm(
            hidden_states,
            preactivation,
            w13_packed,
            None,
            w13_scales,
            None,
            None,
            None,
            None,
            None,
            workspace,
            sorted_routes,
            block_experts,
            padded_routes,
            topk_weights,
            moe_block_size=block_size,
            top_k=topk,
            mul_topk_weights=False,
            b_q_type=scalar_types.uint4b8,
            size_m=tokens,
            size_n=2 * intermediate,
            size_k=hidden,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        gated_activation_forward(preactivation, activated, activation)
        ops.moe_wna16_marlin_gemm(
            activated,
            expert_output,
            w2_packed,
            None,
            w2_scales,
            None,
            None,
            None,
            None,
            None,
            workspace,
            sorted_routes,
            block_experts,
            padded_routes,
            topk_weights,
            moe_block_size=block_size,
            top_k=1,
            mul_topk_weights=False,
            b_q_type=scalar_types.uint4b8,
            size_m=tokens * topk,
            size_n=hidden,
            size_k=intermediate,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        output = torch.empty_like(hidden_states)
        weighted_reduce(expert_output, topk_weights, output)

        inverse_weight, inverse_scale = marlin_inverse_permutations(hidden_states.device)
        ctx.save_for_backward(
            preactivation,
            expert_output,
            w13_packed,
            w2_packed,
            w13_scales,
            w2_scales,
            topk_weights,
            backward_routes,
            backward_experts,
            inverse_weight,
            inverse_scale,
        )
        ctx.block_size = backward_block_size
        ctx.activation = activation
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        from .triton_kernels import frozen_moe_backward

        (
            preactivation,
            expert_output,
            w13_packed,
            w2_packed,
            w13_scales,
            w2_scales,
            topk_weights,
            sorted_routes,
            block_experts,
            inverse_weight,
            inverse_scale,
        ) = ctx.saved_tensors
        grad_input, grad_routing = frozen_moe_backward(
            grad_output.contiguous(),
            preactivation,
            expert_output,
            w13_packed,
            w2_packed,
            w13_scales,
            w2_scales,
            topk_weights,
            sorted_routes,
            block_experts,
            inverse_weight,
            inverse_scale,
            ctx.block_size,
            ctx.activation,
        )
        return grad_input, None, None, None, None, grad_routing, None, None, None


def frozen_int4_moe(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int = 64,
    activation: str = "geglu_tanh",
) -> torch.Tensor:
    """Run a frozen W4A16 MoE with gradients for inputs and routing weights.

    The function reuses vLLM 0.20 Marlin for both forward projections. Its
    custom backward reads that same native Marlin representation directly and
    returns no weight or scale gradients.
    """

    _validate_inputs(
        hidden_states,
        w13_packed,
        w2_packed,
        w13_scales,
        w2_scales,
        topk_weights,
        topk_ids,
        group_size,
        activation,
    )
    return _FrozenInt4MoEFunction.apply(
        hidden_states,
        w13_packed,
        w2_packed,
        w13_scales,
        w2_scales,
        topk_weights,
        topk_ids,
        group_size,
        activation,
    )
