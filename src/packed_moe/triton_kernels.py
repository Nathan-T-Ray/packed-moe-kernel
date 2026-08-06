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

"""Triton activation and frozen-weight backward kernels for Marlin MoE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _load_marlin_weight(
    weight,
    scales,
    inverse_weight,
    inverse_scale,
    expert,
    input_offsets,
    output_offsets,
    input_mask,
    output_mask,
    stride_weight_expert: tl.constexpr,
    stride_weight_input_tile: tl.constexpr,
    stride_scale_expert: tl.constexpr,
    size_n: tl.constexpr,
):
    logical_offset = (output_offsets // 16) * 256 + (input_offsets % 16) * 16 + output_offsets % 16
    local_offset = logical_offset % 1024
    quotient = local_offset // 8
    inverse_offset = (
        (local_offset % 8) * 128
        + (quotient % 4) * 2
        + ((quotient // 4) % 4) * 32
        + ((quotient // 16) % 2)
        + (quotient // 32) * 8
    )
    permuted_offset = (logical_offset // 1024) * 1024 + inverse_offset
    packed_column = permuted_offset // 8
    shift = (permuted_offset % 8) * 4
    packed = tl.load(
        weight + expert * stride_weight_expert + (input_offsets // 16) * stride_weight_input_tile + packed_column,
        mask=input_mask & output_mask,
        other=0,
    )
    quantized = ((packed >> shift) & 0xF) - 8

    scale_offset = (input_offsets // 64) * size_n + output_offsets
    local_scale = scale_offset % 64
    inverse_scale_offset = (local_scale % 8) * 8 + local_scale // 8
    scale_offset = (scale_offset // 64) * 64 + inverse_scale_offset
    scale = tl.load(
        scales + expert * stride_scale_expert + scale_offset,
        mask=input_mask & output_mask,
        other=0.0,
    )
    return quantized * scale


@triton.jit
def _geglu_tanh_forward_kernel(
    source,
    output,
    elements: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    column = offsets % intermediate
    row = offsets // intermediate
    gate = tl.load(source + row * (2 * intermediate) + column, mask=mask)
    up = tl.load(source + row * (2 * intermediate) + intermediate + column, mask=mask)
    gate_f32 = gate.to(tl.float32)
    inner = 0.7978845608028654 * (gate_f32 + 0.044715 * gate_f32 * gate_f32 * gate_f32)
    gelu = 0.5 * gate_f32 * (1.0 + libdevice.tanh(inner))
    tl.store(output + offsets, gelu * up, mask=mask)


@triton.jit
def _swiglu_forward_kernel(
    source,
    output,
    elements: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    column = offsets % intermediate
    row = offsets // intermediate
    gate = tl.load(source + row * (2 * intermediate) + column, mask=mask).to(tl.float32)
    up = tl.load(source + row * (2 * intermediate) + intermediate + column, mask=mask).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    tl.store(output + offsets, silu * up, mask=mask)


@triton.jit
def _weighted_reduce_kernel(
    expert_output,
    routing,
    output,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < K
    accumulator = tl.zeros((BLOCK,), dtype=tl.float32)
    for route in range(TOPK):
        weight = tl.load(routing + token * TOPK + route)
        value = tl.load(expert_output + (token * TOPK + route) * K + columns, mask=mask, other=0.0)
        accumulator += weight * value
    tl.store(output + token * K + columns, accumulator, mask=mask)


@triton.jit
def _routing_grad_kernel(
    expert_output,
    grad_output,
    grad_routing,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    route = tl.program_id(0)
    token = route // TOPK
    accumulator = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for start in range(0, K, BLOCK_K):
        columns = start + tl.arange(0, BLOCK_K)
        mask = columns < K
        expert_value = tl.load(expert_output + route * K + columns, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_output + token * K + columns, mask=mask, other=0.0).to(tl.float32)
        accumulator += expert_value * grad
    tl.store(grad_routing + route, tl.sum(accumulator, axis=0))


@triton.jit
def _down_backward_kernel(
    grad_output,
    weight,
    scales,
    sorted_routes,
    block_experts,
    inverse_weight,
    inverse_scale,
    grad_hidden,
    routes: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    stride_weight_expert: tl.constexpr,
    stride_weight_input_tile: tl.constexpr,
    stride_scale_expert: tl.constexpr,
):
    split_block = tl.program_id(0)
    route_block = split_block // SPLITS
    route_split = split_block % SPLITS
    n_block = tl.program_id(1)
    route_offsets = route_block * GROUP_M + route_split * BLOCK_M + tl.arange(0, BLOCK_M)
    route_ids = tl.load(sorted_routes + route_offsets)
    expert = tl.load(block_experts + route_block)
    valid_routes = (route_ids < routes) & (expert >= 0)
    token_ids = route_ids // TOPK
    n_offsets = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, K, BLOCK_K):
        k_offsets = start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        grad = tl.load(
            grad_output + token_ids[:, None] * K + k_offsets[None, :],
            mask=valid_routes[:, None] & k_mask[None, :],
            other=0.0,
        )
        weight_tile = _load_marlin_weight(
            weight,
            scales,
            inverse_weight,
            inverse_scale,
            expert,
            n_offsets[:, None],
            k_offsets[None, :],
            n_mask[:, None] & (expert >= 0),
            k_mask[None, :],
            stride_weight_expert,
            stride_weight_input_tile,
            stride_scale_expert,
            K,
        )
        weight_tile = weight_tile.to(grad.dtype)
        accumulator += tl.dot(grad, tl.trans(weight_tile))
    tl.store(
        grad_hidden + route_ids[:, None] * N + n_offsets[None, :],
        accumulator,
        mask=valid_routes[:, None] & n_mask[None, :],
    )


@triton.jit
def _geglu_tanh_backward_kernel(
    grad_hidden,
    preactivation,
    routing,
    grad_preactivation,
    elements: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    column = offsets % intermediate
    route = offsets // intermediate
    gate = tl.load(preactivation + route * (2 * intermediate) + column, mask=mask).to(tl.float32)
    up = tl.load(preactivation + route * (2 * intermediate) + intermediate + column, mask=mask).to(tl.float32)
    grad = tl.load(grad_hidden + offsets, mask=mask).to(tl.float32)
    route_weight = tl.load(routing + route, mask=mask).to(tl.float32)
    inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
    tanh_inner = libdevice.tanh(inner)
    gelu = 0.5 * gate * (1.0 + tanh_inner)
    inner_grad = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * gate * gate)
    gelu_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
    weighted_grad = grad * route_weight
    tl.store(grad_preactivation + route * (2 * intermediate) + column, weighted_grad * gelu_grad * up, mask=mask)
    tl.store(
        grad_preactivation + route * (2 * intermediate) + intermediate + column,
        weighted_grad * gelu,
        mask=mask,
    )


@triton.jit
def _swiglu_backward_kernel(
    grad_hidden,
    preactivation,
    routing,
    grad_preactivation,
    elements: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    column = offsets % intermediate
    route = offsets // intermediate
    gate = tl.load(preactivation + route * (2 * intermediate) + column, mask=mask).to(tl.float32)
    up = tl.load(preactivation + route * (2 * intermediate) + intermediate + column, mask=mask).to(tl.float32)
    grad = tl.load(grad_hidden + offsets, mask=mask).to(tl.float32)
    route_weight = tl.load(routing + route, mask=mask).to(tl.float32)

    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    silu_grad = sigmoid * (1.0 + gate * (1.0 - sigmoid))
    weighted_grad = grad * route_weight

    tl.store(
        grad_preactivation + route * (2 * intermediate) + column,
        weighted_grad * silu_grad * up,
        mask=mask,
    )
    tl.store(
        grad_preactivation + route * (2 * intermediate) + intermediate + column,
        weighted_grad * silu,
        mask=mask,
    )


@triton.jit
def _gate_up_backward_kernel(
    grad_preactivation,
    weight,
    scales,
    sorted_routes,
    block_experts,
    inverse_weight,
    inverse_scale,
    grad_input,
    routes: tl.constexpr,
    K: tl.constexpr,
    TWO_N: tl.constexpr,
    TOPK: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    stride_weight_expert: tl.constexpr,
    stride_weight_input_tile: tl.constexpr,
    stride_scale_expert: tl.constexpr,
):
    split_block = tl.program_id(0)
    route_block = split_block // SPLITS
    route_split = split_block % SPLITS
    output_block = tl.program_id(1)
    route_offsets = route_block * GROUP_M + route_split * BLOCK_M + tl.arange(0, BLOCK_M)
    route_ids = tl.load(sorted_routes + route_offsets)
    expert = tl.load(block_experts + route_block)
    valid_routes = (route_ids < routes) & (expert >= 0)
    route_ids // TOPK
    output_offsets = output_block * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    output_mask = output_offsets < K
    accumulator = tl.zeros((BLOCK_M, BLOCK_OUT), dtype=tl.float32)
    for start in range(0, TWO_N, BLOCK_REDUCE):
        reduce_offsets = start + tl.arange(0, BLOCK_REDUCE)
        reduce_mask = reduce_offsets < TWO_N
        grad = tl.load(
            grad_preactivation + route_ids[:, None] * TWO_N + reduce_offsets[None, :],
            mask=valid_routes[:, None] & reduce_mask[None, :],
            other=0.0,
        )
        weight_tile = _load_marlin_weight(
            weight,
            scales,
            inverse_weight,
            inverse_scale,
            expert,
            output_offsets[:, None],
            reduce_offsets[None, :],
            output_mask[:, None] & (expert >= 0),
            reduce_mask[None, :],
            stride_weight_expert,
            stride_weight_input_tile,
            stride_scale_expert,
            TWO_N,
        )
        weight_tile = weight_tile.to(grad.dtype)
        accumulator += tl.dot(grad, tl.trans(weight_tile))
    tl.store(
        grad_input + route_ids[:, None] * K + output_offsets[None, :],
        accumulator,
        mask=valid_routes[:, None] & output_mask[None, :],
    )


@triton.jit
def _route_sum_kernel(
    grad_routes,
    grad_input,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < K
    accumulator = tl.zeros((BLOCK,), dtype=tl.float32)
    for route in range(TOPK):
        value = tl.load(grad_routes + (token * TOPK + route) * K + columns, mask=mask, other=0.0)
        accumulator += value
    tl.store(grad_input + token * K + columns, accumulator, mask=mask)


def geglu_tanh_forward(source: torch.Tensor, output: torch.Tensor) -> None:
    """Apply exact Gemma GEGLU-tanh into a caller-owned output buffer."""

    intermediate = output.shape[-1]
    elements = output.numel()
    _geglu_tanh_forward_kernel[(triton.cdiv(elements, 256),)](source, output, elements, intermediate, BLOCK=256)


def swiglu_forward(source: torch.Tensor, output: torch.Tensor) -> None:
    """Apply exact SiLU-gated SwiGLU into a caller-owned output buffer."""

    intermediate = output.shape[-1]
    elements = output.numel()
    _swiglu_forward_kernel[(triton.cdiv(elements, 256),)](source, output, elements, intermediate, BLOCK=256)


def gated_activation_forward(source: torch.Tensor, output: torch.Tensor, activation: str) -> None:
    """Dispatch a supported gated-expert activation into ``output``."""

    if activation == "geglu_tanh":
        geglu_tanh_forward(source, output)
    elif activation == "swiglu":
        swiglu_forward(source, output)
    else:
        raise ValueError(f"unsupported gated activation {activation!r}")


def gated_activation_backward(
    grad_hidden: torch.Tensor,
    preactivation: torch.Tensor,
    routing: torch.Tensor,
    grad_preactivation: torch.Tensor,
    activation: str,
) -> None:
    """Apply a supported gated-expert derivative into ``grad_preactivation``."""

    intermediate = grad_hidden.shape[-1]
    elements = grad_hidden.numel()
    if activation == "geglu_tanh":
        kernel = _geglu_tanh_backward_kernel
    elif activation == "swiglu":
        kernel = _swiglu_backward_kernel
    else:
        raise ValueError(f"unsupported gated activation {activation!r}")
    kernel[(triton.cdiv(elements, 256),)](
        grad_hidden,
        preactivation,
        routing,
        grad_preactivation,
        elements,
        intermediate,
        BLOCK=256,
    )


def weighted_reduce(expert_output: torch.Tensor, routing: torch.Tensor, output: torch.Tensor) -> None:
    """Weight top-k expert outputs and reduce them by token."""

    tokens, topk = routing.shape
    hidden = output.shape[-1]
    _weighted_reduce_kernel[(tokens, triton.cdiv(hidden, 256))](
        expert_output,
        routing,
        output,
        hidden,
        topk,
        BLOCK=256,
    )


def frozen_moe_backward(
    grad_output: torch.Tensor,
    preactivation: torch.Tensor,
    expert_output: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    routing: torch.Tensor,
    sorted_routes: torch.Tensor,
    block_experts: torch.Tensor,
    inverse_weight: torch.Tensor,
    inverse_scale: torch.Tensor,
    block_size: int,
    activation: str = "geglu_tanh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute input and selected-routing gradients without weight gradients."""

    tokens, topk = routing.shape
    routes = tokens * topk
    hidden = grad_output.shape[-1]
    intermediate = preactivation.shape[-1] // 2
    grad_routing = torch.empty_like(routing)
    _routing_grad_kernel[(routes,)](
        expert_output,
        grad_output,
        grad_routing,
        hidden,
        topk,
        BLOCK_K=512,
    )

    route_blocks = sorted_routes.numel() // block_size
    backward_block_m = block_size
    route_splits = 1
    backward_block_n = 128 if block_size >= 128 else 64
    backward_num_warps = 8 if block_size >= 128 else 4
    grad_hidden = torch.empty((routes, intermediate), dtype=grad_output.dtype, device=grad_output.device)
    _down_backward_kernel[(route_blocks * route_splits, triton.cdiv(intermediate, backward_block_n))](
        grad_output,
        w2_packed,
        w2_scales,
        sorted_routes,
        block_experts,
        inverse_weight,
        inverse_scale,
        grad_hidden,
        routes,
        hidden,
        intermediate,
        topk,
        GROUP_M=block_size,
        SPLITS=route_splits,
        BLOCK_M=backward_block_m,
        BLOCK_N=backward_block_n,
        BLOCK_K=64,
        stride_weight_expert=w2_packed.stride(0),
        stride_weight_input_tile=w2_packed.stride(1),
        stride_scale_expert=w2_scales.stride(0),
        num_warps=backward_num_warps,
        num_stages=1,
    )

    # Both buffers are private forward intermediates and dead after their
    # respective gradient reductions, so reuse them to cap backward scratch.
    grad_preactivation = preactivation
    gated_activation_backward(grad_hidden, preactivation, routing, grad_preactivation, activation)
    del grad_hidden

    grad_input_routes = expert_output
    _gate_up_backward_kernel[(route_blocks * route_splits, triton.cdiv(hidden, backward_block_n))](
        grad_preactivation,
        w13_packed,
        w13_scales,
        sorted_routes,
        block_experts,
        inverse_weight,
        inverse_scale,
        grad_input_routes,
        routes,
        hidden,
        2 * intermediate,
        topk,
        GROUP_M=block_size,
        SPLITS=route_splits,
        BLOCK_M=backward_block_m,
        BLOCK_OUT=backward_block_n,
        BLOCK_REDUCE=64,
        stride_weight_expert=w13_packed.stride(0),
        stride_weight_input_tile=w13_packed.stride(1),
        stride_scale_expert=w13_scales.stride(0),
        num_warps=backward_num_warps,
        num_stages=1,
    )
    grad_input = torch.empty((tokens, hidden), dtype=grad_output.dtype, device=grad_output.device)
    _route_sum_kernel[(tokens, triton.cdiv(hidden, 256))](
        grad_input_routes,
        grad_input,
        hidden,
        topk,
        BLOCK=256,
    )
    return grad_input, grad_routing
