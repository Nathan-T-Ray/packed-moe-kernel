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

"""Isolated woct0rdho fast-LoRA validation worker."""

from __future__ import annotations

import importlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as torch_functional
from bitsandbytes.functional import dequantize_4bit, quantize_4bit
from qwen3_moe_fused.kernels.fast_lora import fast_lora
from qwen3_moe_fused.kernels.indexing import get_expert_offsets_and_idx

from _worker_common import (
    atomic_result,
    benchmark_cuda,
    comparison,
    environment_receipt,
    operation_signature,
    tensor_fingerprint,
    timing_summary,
    worker_arguments,
)


PINNED_REVISION = "a087104e2f8912b7e5f4821fbe81495a3ef6c266"
_FULL_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def _validate_case(case: dict[str, Any]) -> dict[str, int | float | str]:
    """Normalize a benchmark case and enforce supported geometry."""

    normalized: dict[str, int | float | str] = {
        "tokens": int(case.get("tokens", 256)),
        "num_experts": int(case.get("num_experts", 128)),
        "hidden_size": int(case.get("hidden_size", 2048)),
        "intermediate_size": int(case.get("intermediate_size", 768)),
        "top_k": int(case.get("top_k", 8)),
        "lora_rank": int(case.get("lora_rank", 4)),
        "lora_scale": float(case.get("lora_scale", 0.5)),
        "routing": str(case.get("routing", "balanced")),
    }
    for name in ("tokens", "num_experts", "hidden_size", "intermediate_size", "top_k", "lora_rank"):
        if int(normalized[name]) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(normalized["top_k"]) > int(normalized["num_experts"]):
        raise ValueError("top_k cannot exceed num_experts")
    if int(normalized["hidden_size"]) % 64 or int(normalized["intermediate_size"]) % 64:
        raise ValueError("NF4 group-64 requires hidden and intermediate dimensions divisible by 64")
    if normalized["routing"] not in {"balanced", "skewed"}:
        raise ValueError("routing must be balanced or skewed")
    return normalized


def _routes(
    case: dict[str, int | float | str],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct deterministic unique routes and normalized routing weights."""

    tokens = int(case["tokens"])
    experts = int(case["num_experts"])
    top_k = int(case["top_k"])
    if case["routing"] == "balanced":
        starts = torch.arange(tokens, device="cuda", dtype=torch.long).remainder(experts)
        offsets = torch.arange(top_k, device="cuda", dtype=torch.long)
        indices = (starts[:, None] + offsets[None, :]) % experts
    else:
        hot = max(top_k, min(experts, 8))
        indices = torch.stack(
            [torch.randperm(hot, device="cuda", generator=generator)[:top_k] for _ in range(tokens)]
        )
    logits = torch.randn(tokens, top_k, device="cuda", dtype=torch.float32, generator=generator)
    return indices, torch.softmax(logits, dim=-1).to(torch.bfloat16)


def _quantize(weight: torch.Tensor) -> tuple[torch.Tensor, Any]:
    """Quantize one complete expert stack with woct's bitsandbytes format."""

    return quantize_4bit(
        weight.contiguous(),
        blocksize=64,
        compress_statistics=False,
        quant_type="nf4",
    )


def _reference(
    hidden: torch.Tensor,
    packed: tuple[torch.Tensor, Any, torch.Tensor, Any, torch.Tensor, Any],
    adapters: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    scales: tuple[float, float, float],
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Faithfully dequantize woct's base stacks and evaluate each sorted expert segment."""

    gate_q, gate_state, up_q, up_state, down_q, down_state = packed
    gate_a, gate_b, up_a, up_b, down_a, down_b = adapters
    gate = dequantize_4bit(gate_q, gate_state).to(hidden.dtype)
    up = dequantize_4bit(up_q, up_state).to(hidden.dtype)
    down = dequantize_4bit(down_q, down_state).to(hidden.dtype)
    output = torch.empty(hidden.shape[0], hidden.shape[1], device=hidden.device, dtype=hidden.dtype)
    start = 0
    for expert, end_tensor in enumerate(offsets):
        end = int(end_tensor.item())
        if end == start:
            continue
        current = hidden[start:end]
        gate_value = torch_functional.linear(current, gate[expert])
        gate_value = gate_value + torch_functional.linear(
            torch_functional.linear(current, gate_a[expert]),
            gate_b[expert],
        ) * scales[0]
        up_value = torch_functional.linear(current, up[expert])
        up_value = up_value + torch_functional.linear(
            torch_functional.linear(current, up_a[expert]),
            up_b[expert],
        ) * scales[1]
        activated = torch_functional.silu(gate_value) * up_value
        expert_output = torch_functional.linear(activated, down[expert])
        expert_output = expert_output + torch_functional.linear(
            torch_functional.linear(activated, down_a[expert]),
            down_b[expert],
        ) * scales[2]
        output[start:end] = expert_output
        start = end
    return output


def _evaluate(
    operation: Any,
    hidden: torch.Tensor,
    routing_weights: torch.Tensor,
    adapters: tuple[torch.Tensor, ...],
    upstream: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Run a path and return output, hidden/route gradients, and six adapter gradients."""

    x = hidden.detach().clone().requires_grad_(True)
    route = routing_weights.detach().clone().requires_grad_(True)
    trainable = tuple(value.detach().clone().requires_grad_(True) for value in adapters)
    output = operation(x, route, trainable)
    gradients = torch.autograd.grad((output.float() * upstream).sum(), (x, route, *trainable))
    return (output.detach(), *(gradient.detach() for gradient in gradients))


def _main() -> None:
    args = worker_arguments()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if request.get("schema") != "packed_moe.worker_request.v1":
        raise ValueError("unexpected worker request schema")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    module_path = Path(importlib.import_module("qwen3_moe_fused").__file__).resolve()
    source_root = module_path.parent.parent
    # The validation image intentionally contains no Git executable. A detached
    # checkout stores the exact object ID directly in .git/HEAD, so validate it
    # without modifying the pinned competitor source. Symbolic HEADs still use
    # Git's canonical resolver when available.
    head = (source_root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    if _FULL_COMMIT_RE.fullmatch(head):
        revision = head
    else:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    if revision != PINNED_REVISION:
        raise RuntimeError(f"expected woct revision {PINNED_REVISION}, found {revision}")

    case = _validate_case(request["case"])
    seed = int(request.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    experts = int(case["num_experts"])
    hidden_size = int(case["hidden_size"])
    intermediate = int(case["intermediate_size"])
    rank = int(case["lora_rank"])
    tokens = int(case["tokens"])
    top_k = int(case["top_k"])
    top_k_index, routing_weights = _routes(case, generator)
    offsets, sort_index, inverse_sort_index = get_expert_offsets_and_idx(
        top_k_index.reshape(-1),
        experts,
    )

    gate_q, gate_state = _quantize(
        torch.randn(
            experts,
            intermediate,
            hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.02
    )
    up_q, up_state = _quantize(
        torch.randn(
            experts,
            intermediate,
            hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.02
    )
    down_q, down_state = _quantize(
        torch.randn(
            experts,
            hidden_size,
            intermediate,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.02
    )
    packed = (gate_q, gate_state, up_q, up_state, down_q, down_state)
    adapter_shapes = (
        (experts, rank, hidden_size),
        (experts, intermediate, rank),
        (experts, rank, hidden_size),
        (experts, intermediate, rank),
        (experts, rank, intermediate),
        (experts, hidden_size, rank),
    )
    adapters = tuple(
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.01
        for shape in adapter_shapes
    )
    scale_value = float(case["lora_scale"])
    scales = (scale_value, scale_value, scale_value)
    hidden = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=generator)
    upstream = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.float32, generator=generator)

    def actual_operation(
        x: torch.Tensor,
        route: torch.Tensor,
        values: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        gate_a, gate_b, up_a, up_b, down_a, down_b = values
        expanded = x[:, None, :].expand(tokens, top_k, hidden_size).reshape(tokens * top_k, hidden_size)
        sorted_hidden = expanded[sort_index]
        sorted_output = fast_lora(
            sorted_hidden,
            gate_q,
            gate_state,
            gate_a,
            gate_b,
            scales[0],
            up_q,
            up_state,
            up_a,
            up_b,
            scales[1],
            down_q,
            down_state,
            down_a,
            down_b,
            scales[2],
            offsets,
        )
        routed_output = sorted_output[inverse_sort_index].view(tokens, top_k, hidden_size)
        return torch.einsum("tkh,tk->th", routed_output, route)

    def reference_operation(
        x: torch.Tensor,
        route: torch.Tensor,
        values: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        expanded = x[:, None, :].expand(tokens, top_k, hidden_size).reshape(tokens * top_k, hidden_size)
        sorted_hidden = expanded[sort_index]
        sorted_output = _reference(sorted_hidden, packed, values, scales, offsets)
        routed_output = sorted_output[inverse_sort_index].view(tokens, top_k, hidden_size)
        return torch.einsum("tkh,tk->th", routed_output, route)

    actual = _evaluate(actual_operation, hidden, routing_weights, adapters, upstream)
    reference = _evaluate(reference_operation, hidden, routing_weights, adapters, upstream)
    names = (
        "forward",
        "hidden_gradient",
        "routing_gradient",
        "gate_a_gradient",
        "gate_b_gradient",
        "up_a_gradient",
        "up_b_gradient",
        "down_a_gradient",
        "down_b_gradient",
    )
    metrics = {name: comparison(got, expected) for name, got, expected in zip(names, actual, reference, strict=True)}
    tolerances = request["tolerances"]
    forward_ok = torch.allclose(
        actual[0].float(),
        reference[0].float(),
        atol=float(tolerances["forward_atol"]),
        rtol=float(tolerances["forward_rtol"]),
    )
    gradient_ok = all(
        metrics[name]["relative_l2"] <= float(tolerances["gradient_relative_l2"]) for name in names[1:]
    )
    finite = all(torch.isfinite(tensor.float()).all().item() for tensor in (*actual, *reference))
    precheck_ok = bool(forward_ok and gradient_ok and finite)

    state_tensors: list[tuple[str, torch.Tensor]] = [
        ("gate_codes", gate_q),
        ("gate_absmax", gate_state.absmax),
        ("gate_codebook", gate_state.code),
        ("up_codes", up_q),
        ("up_absmax", up_state.absmax),
        ("up_codebook", up_state.code),
        ("down_codes", down_q),
        ("down_absmax", down_state.absmax),
        ("down_codebook", down_state.code),
    ]
    state_tensors.extend((f"adapter_{index}", value) for index, value in enumerate(adapters))
    fingerprint = tensor_fingerprint(
        state_tensors,
        {
            "format": "bitsandbytes-nf4",
            "blocksize": 64,
            "compress_statistics": False,
            "gate_shape": list(gate_state.shape),
            "up_shape": list(up_state.shape),
            "down_shape": list(down_state.shape),
            "lora_scale": scale_value,
        },
    )
    signature = operation_signature(
        {
            "operation": "sorted-swiglu-fast-lora-forward-backward",
            "forward": True,
            "gradients": ["hidden_states", "routing_weights", "six_lora_matrices"],
            "geometry": case,
            "routing_aggregation": True,
            "upstream_revision": PINNED_REVISION,
        }
    )
    result: dict[str, Any] = {
        "schema": "packed_moe.worker_result.v1",
        "status": "pass" if precheck_ok else "fail",
        "implementation": f"woct0rdho-fast-lora@{PINNED_REVISION}",
        "quantization_format": "bitsandbytes-nf4-block64",
        "effective_weight_fingerprint": fingerprint,
        "operation_signature": signature,
        "case": case,
        "precheck": {
            "kind": "internal_dequant_reference",
            "status": "pass" if precheck_ok else "fail",
            "finite": finite,
            "metrics": metrics,
            "tolerances": tolerances,
        },
        "environment": environment_receipt(
            ["bitsandbytes", "torch", "triton"],
            {
                "qwen3_moe_fused": str(Path(importlib.import_module("qwen3_moe_fused").__file__).resolve()),
            },
        ),
    }
    result["environment"]["upstream_revision"] = revision

    if request.get("action") == "benchmark" and precheck_ok:
        benchmark_hidden = hidden.detach().clone().requires_grad_(True)
        benchmark_route = routing_weights.detach().clone().requires_grad_(True)
        benchmark_adapters = tuple(value.detach().clone().requires_grad_(True) for value in adapters)

        def iteration() -> None:
            output = actual_operation(benchmark_hidden, benchmark_route, benchmark_adapters)
            torch.autograd.grad(
                (output.float() * upstream).sum(),
                (benchmark_hidden, benchmark_route, *benchmark_adapters),
                retain_graph=False,
                create_graph=False,
            )

        warmup = int(request["warmup_iterations"])
        timed = int(request["timed_iterations"])
        timings, memory = benchmark_cuda(iteration, warmup, timed)
        result["benchmark"] = {
            "scope": "full-routed-expert-forward-backward",
            "protocol": timing_summary(timings, warmup, timed),
            "timings_ms": timings,
            "memory": memory,
        }
    atomic_result(args.output, result)


if __name__ == "__main__":
    _main()
