# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modifications Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0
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

"""Packing helpers for symmetric uint4b8 Marlin weights.

The packed tensor is the only weight representation needed at runtime. The
helpers intentionally operate one expert at a time so converting a checkpoint
does not materialize another complete expert bank.
"""

from __future__ import annotations

from functools import lru_cache

import torch


def _weight_permutation(device: torch.device) -> torch.Tensor:
    permutation: list[int] = []
    for index in range(32):
        block_permutation = []
        column = index // 4
        for block in (0, 1):
            for row in (
                2 * (index % 4),
                2 * (index % 4) + 1,
                2 * (index % 4 + 4),
                2 * (index % 4 + 4) + 1,
            ):
                block_permutation.append(16 * row + column + 8 * block)
        for offset in range(4):
            permutation.extend(value + 256 * offset for value in block_permutation)
    interleave = (0, 2, 4, 6, 1, 3, 5, 7)
    permutation_tensor = torch.tensor(permutation, dtype=torch.long, device=device).view(-1, 8)
    return permutation_tensor[:, interleave].reshape(-1)


def _scale_permutation(device: torch.device, single_group: bool = False) -> torch.Tensor:
    if single_group:
        permutation = [2 * index + offset for index in range(4) for offset in (0, 1, 8, 9, 16, 17, 24, 25)]
    else:
        permutation = [row + 8 * column for row in range(8) for column in range(8)]
    return torch.tensor(permutation, dtype=torch.long, device=device)


@lru_cache(maxsize=None)
def marlin_inverse_permutations(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inverse weight and group-64 scale permutations for backward kernels."""

    return torch.argsort(_weight_permutation(device)).to(torch.int32), torch.argsort(_scale_permutation(device)).to(
        torch.int32
    )


def pack_marlin_weight(weight: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and pack one logical [K, N] weight for Marlin.

    Args:
        weight: Floating-point matrix whose first dimension is the GEMM input dimension.
        group_size: Symmetric quantization group size. Gate-A supports exactly 64.

    Returns:
        The Marlin-packed int32 weight and permuted scales.
    """

    if weight.ndim != 2:
        raise ValueError(f"weight must have shape [K, N], got {tuple(weight.shape)}")
    if group_size != 64:
        raise ValueError(f"Gate-A supports group_size=64, got {group_size}")
    size_k, size_n = weight.shape
    if size_k % 64 != 0 or size_k % 16 != 0 or size_n % 64 != 0:
        raise ValueError(f"Marlin requires K divisible by 64 and N divisible by 64, got K={size_k}, N={size_n}")

    grouped = weight.float().view(size_k // group_size, group_size, size_n)
    maximum = grouped.amax(dim=1)
    minimum = grouped.amin(dim=1)
    scales = torch.maximum(maximum.abs() / 7.0, minimum.abs() / 8.0).clamp_min_(torch.finfo(torch.float32).eps)
    quantized = torch.round(grouped / scales[:, None, :]).clamp_(-8, 7).to(torch.int32).add_(8)
    quantized = quantized.view(size_k, size_n)

    tiled = quantized.view(size_k // 16, 16, size_n // 16, 16).permute(0, 2, 1, 3)
    tiled = tiled.reshape(size_k // 16, size_n * 16)
    tiled = tiled.view(size_k // 16, -1, 1024)[..., _weight_permutation(weight.device)].reshape(
        size_k // 16, size_n * 16
    )
    shifts = torch.arange(8, dtype=torch.int32, device=weight.device).mul_(4)
    packed = torch.sum(tiled.view(size_k // 16, size_n * 2, 8) << shifts, dim=-1, dtype=torch.int32)

    scale_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float16
    scale_width = 32 if size_k == group_size else 64
    scale_permutation = _scale_permutation(weight.device, single_group=size_k == group_size)
    scales = scales.reshape(-1, scale_width)[:, scale_permutation].reshape(size_k // group_size, size_n)
    return packed.contiguous(), scales.to(scale_dtype).contiguous()


def pack_frozen_int4_moe(
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a frozen dense expert bank without retaining dense transposes.

    Args:
        gate_up_weights: Logical [E, K, 2N] gate/up weights.
        down_weights: Logical [E, N, K] down weights.
        group_size: Symmetric quantization group size.

    Returns:
        w13_packed, w2_packed, w13_scales, and w2_scales.
    """

    if gate_up_weights.ndim != 3 or down_weights.ndim != 3:
        raise ValueError("expert weights must be rank-three tensors")
    experts, hidden_size, twice_intermediate = gate_up_weights.shape
    down_experts, intermediate_size, down_hidden = down_weights.shape
    if (down_experts, down_hidden, twice_intermediate) != (experts, hidden_size, 2 * intermediate_size):
        raise ValueError(
            f"incompatible expert shapes: gate_up={tuple(gate_up_weights.shape)}, down={tuple(down_weights.shape)}"
        )

    first_w13, first_s13 = pack_marlin_weight(gate_up_weights[0], group_size)
    first_w2, first_s2 = pack_marlin_weight(down_weights[0], group_size)
    w13 = torch.empty((experts, *first_w13.shape), dtype=torch.int32, device=gate_up_weights.device)
    w2 = torch.empty((experts, *first_w2.shape), dtype=torch.int32, device=down_weights.device)
    s13 = torch.empty((experts, *first_s13.shape), dtype=first_s13.dtype, device=gate_up_weights.device)
    s2 = torch.empty((experts, *first_s2.shape), dtype=first_s2.dtype, device=down_weights.device)
    w13[0], w2[0], s13[0], s2[0] = first_w13, first_w2, first_s13, first_s2
    for expert in range(1, experts):
        w13[expert], s13[expert] = pack_marlin_weight(gate_up_weights[expert], group_size)
        w2[expert], s2[expert] = pack_marlin_weight(down_weights[expert], group_size)
    return w13, w2, s13, s2


def dequantize_marlin_weight(
    packed_weight: torch.Tensor,
    packed_scales: torch.Tensor,
    size_k: int,
    size_n: int,
    group_size: int = 64,
) -> torch.Tensor:
    """Materialize a dense quantized-weight oracle for tests and conversion checks."""

    if group_size != 64:
        raise ValueError(f"Gate-A supports group_size=64, got {group_size}")
    if packed_weight.shape != (size_k // 16, size_n * 2):
        raise ValueError(f"packed weight shape must be {(size_k // 16, size_n * 2)}, got {tuple(packed_weight.shape)}")
    shifts = torch.arange(8, dtype=torch.int32, device=packed_weight.device).mul_(4)
    unpacked = ((packed_weight.unsqueeze(-1) >> shifts) & 0xF).reshape(size_k // 16, size_n * 16)
    inverse_weight = torch.argsort(_weight_permutation(packed_weight.device))
    unpacked = unpacked.view(size_k // 16, -1, 1024)[..., inverse_weight].reshape(size_k // 16, size_n // 16, 16, 16)
    quantized = unpacked.permute(0, 2, 1, 3).reshape(size_k, size_n).sub_(8)

    scale_width = 32 if size_k == group_size else 64
    inverse_scale = torch.argsort(_scale_permutation(packed_scales.device, single_group=size_k == group_size))
    scales = packed_scales.reshape(-1, scale_width)[:, inverse_scale].reshape(size_k // group_size, size_n)
    return quantized.to(packed_scales.dtype) * scales.repeat_interleave(group_size, dim=0)
