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

"""Deterministic route alignment for packed frozen MoE experts."""

from __future__ import annotations

import torch


def _round_up(value: int, divisor: int) -> int:
    return ((value + divisor - 1) // divisor) * divisor


def deterministic_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flattened routes canonically and pad every expert to a block.

    This is a deterministic replacement for vLLM 0.20's atomic route
    placement. Valid routes are ordered by ``(expert_id, route_id)``, where
    ``route_id`` is the row-major index into ``topk_ids``. Negative and
    out-of-range expert IDs are ignored. Padding and unused capacity in the
    route buffer contain the sentinel ``topk_ids.numel()``; unused expert
    blocks contain ``-1``.

    The output capacity matches ``moe_align_block_size(...,
    pad_sorted_ids=True)``. All returned tensors are int32 and stay on the
    input device. No data-dependent value is transferred to the host.

    Args:
        topk_ids: Integer tensor with shape ``[tokens, topk]``.
        block_size: Positive route block size expected by the MoE GEMM.
        num_experts: Positive number of logical experts.

    Returns:
        ``(sorted_route_ids, block_expert_ids, num_routes_post_pad)``.
        The first tensor has fixed block-divisible capacity, the second has
        one entry per capacity block, and the final tensor has shape ``[1]``.
    """

    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must have shape [tokens, topk], got rank {topk_ids.ndim}")
    if topk_ids.shape[1] == 0:
        raise ValueError("topk_ids must have topk > 0")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_ids must have dtype int32 or int64, got {topk_ids.dtype}")
    if topk_ids.device.type not in ("cpu", "cuda"):
        raise ValueError(f"topk_ids must be on CPU or CUDA, got {topk_ids.device.type}")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts <= 0:
        raise ValueError(f"num_experts must be a positive integer, got {num_experts!r}")

    routes = topk_ids.numel()
    capacity = _round_up(routes + num_experts * (block_size - 1), block_size)
    if routes < num_experts:
        capacity = min(routes * block_size, capacity)
    if capacity > torch.iinfo(torch.int32).max:
        raise ValueError(f"aligned route capacity exceeds int32: {capacity}")
    if num_experts > (torch.iinfo(torch.int64).max - routes) // (routes + 1):
        raise ValueError("(expert_id, route_id) sort keys would exceed int64")

    device = topk_ids.device
    if routes == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )

    route_ids = torch.arange(routes, dtype=torch.int64, device=device)
    flattened_experts = topk_ids.reshape(-1).to(torch.int64)
    valid_experts = (flattened_experts >= 0) & (flattened_experts < num_experts)
    # Invalid IDs sort after every valid expert but retain unique keys. This
    # keeps all intermediate shapes independent of the number of valid routes.
    sortable_experts = torch.where(valid_experts, flattened_experts, num_experts)
    sort_keys = sortable_experts * (routes + 1) + route_ids
    permutation = torch.argsort(sort_keys)
    ordered_experts = sortable_experts[permutation]
    ordered_routes = route_ids[permutation]

    expert_range = torch.arange(num_experts, dtype=torch.int64, device=device)
    route_starts = torch.searchsorted(ordered_experts, expert_range, right=False)
    route_ends = torch.searchsorted(ordered_experts, expert_range, right=True)
    route_counts = route_ends - route_starts
    padded_counts = torch.div(route_counts + block_size - 1, block_size, rounding_mode="floor") * block_size
    padded_ends = torch.cumsum(padded_counts, dim=0)
    padded_starts = torch.cat((torch.zeros((1,), dtype=torch.int64, device=device), padded_ends[:-1]))
    num_routes_post_pad = padded_ends[-1]

    positions = torch.arange(capacity, dtype=torch.int64, device=device)
    position_experts = torch.searchsorted(padded_ends, positions, right=True)
    safe_position_experts = position_experts.clamp(max=num_experts - 1)
    local_positions = positions - padded_starts[safe_position_experts]
    source_positions = (route_starts[safe_position_experts] + local_positions).clamp(max=routes - 1)
    is_real_route = (
        (position_experts < num_experts)
        & (positions < num_routes_post_pad)
        & (local_positions < route_counts[safe_position_experts])
    )
    sorted_route_ids = torch.where(
        is_real_route,
        ordered_routes[source_positions],
        torch.full_like(positions, routes),
    ).to(torch.int32)

    block_positions = torch.arange(0, capacity, block_size, dtype=torch.int64, device=device)
    block_experts = torch.searchsorted(padded_ends, block_positions, right=True)
    active_blocks = (block_experts < num_experts) & (block_positions < num_routes_post_pad)
    block_expert_ids = torch.where(active_blocks, block_experts, torch.full_like(block_experts, -1)).to(torch.int32)

    return sorted_route_ids, block_expert_ids, num_routes_post_pad.to(torch.int32).reshape(1)
