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

"""Isolated experts4bit-qlora 0.6.3 validation worker."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as torch_functional
from experts4bit_qlora import Experts4bit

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


EXPECTED_VERSION = "0.6.3"


def _validate_case(case: dict[str, Any]) -> dict[str, int | str]:
    """Normalize a benchmark case and enforce Qwen-compatible geometry."""

    normalized: dict[str, int | str] = {
        "tokens": int(case.get("tokens", 256)),
        "num_experts": int(case.get("num_experts", 128)),
        "hidden_size": int(case.get("hidden_size", 2048)),
        "intermediate_size": int(case.get("intermediate_size", 768)),
        "top_k": int(case.get("top_k", 8)),
        "routing": str(case.get("routing", "balanced")),
    }
    for name in ("tokens", "num_experts", "hidden_size", "intermediate_size", "top_k"):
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
    tokens: int,
    experts: int,
    top_k: int,
    routing: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic unique top-k assignments and normalized route weights."""

    if routing == "balanced":
        starts = torch.arange(tokens, device="cuda", dtype=torch.long).remainder(experts)
        offsets = torch.arange(top_k, device="cuda", dtype=torch.long)
        indices = (starts[:, None] + offsets[None, :]) % experts
    else:
        hot_experts = max(top_k, min(experts, 8))
        indices = torch.stack(
            [torch.randperm(hot_experts, device="cuda", generator=generator)[:top_k] for _ in range(tokens)]
        )
    logits = torch.randn(tokens, top_k, device="cuda", dtype=torch.float32, generator=generator)
    weights = torch.softmax(logits, dim=-1).to(torch.bfloat16)
    return indices, weights


def _reference(
    module: Experts4bit,
    hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Faithfully execute e4b's dequantize-to-BF16 expert loop."""

    output = torch.zeros_like(hidden, dtype=torch.float32)
    for expert_idx in range(module.num_experts):
        token_idx, top_k_pos = torch.where(top_k_index == expert_idx)
        if token_idx.numel() == 0:
            continue
        gate_up = module._dequantize_expert(
            module.gate_up_proj,
            module.gate_up_absmax,
            module._gate_up_shape,
            expert_idx,
            torch.bfloat16,
        )
        down = module._dequantize_expert(
            module.down_proj,
            module.down_absmax,
            module._down_shape,
            expert_idx,
            torch.bfloat16,
        )
        projected = torch_functional.linear(hidden[token_idx], gate_up)
        gate, up = projected.chunk(2, dim=-1)
        expert_output = torch_functional.linear(torch_functional.silu(gate) * up, down)
        weighted = expert_output * top_k_weights[token_idx, top_k_pos, None]
        output.index_add_(0, token_idx, weighted.to(torch.float32))
    return output.to(hidden.dtype)


def _evaluate(
    implementation: Any,
    hidden: torch.Tensor,
    weights: torch.Tensor,
    upstream: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one path and return output, hidden gradient, and routing gradient."""

    x = hidden.detach().clone().requires_grad_(True)
    route = weights.detach().clone().requires_grad_(True)
    output = implementation(x, route)
    hidden_gradient, route_gradient = torch.autograd.grad((output.float() * upstream).sum(), (x, route))
    return output.detach(), hidden_gradient.detach(), route_gradient.detach()


def _main() -> None:
    args = worker_arguments()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if request.get("schema") != "packed_moe.worker_request.v1":
        raise ValueError("unexpected worker request schema")
    installed = importlib.metadata.version("experts4bit-qlora")
    if installed != EXPECTED_VERSION:
        raise RuntimeError(f"expected experts4bit-qlora {EXPECTED_VERSION}, found {installed}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    case = _validate_case(request["case"])
    seed = int(request.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    experts = int(case["num_experts"])
    hidden_size = int(case["hidden_size"])
    intermediate = int(case["intermediate_size"])
    tokens = int(case["tokens"])
    top_k = int(case["top_k"])

    gate_up = torch.randn(
        experts,
        2 * intermediate,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ) * 0.02
    down = torch.randn(
        experts,
        hidden_size,
        intermediate,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ) * 0.02
    module = Experts4bit.from_float(
        gate_up,
        down,
        compute_dtype=torch.bfloat16,
        quant_type="nf4",
        blocksize=64,
    )
    del gate_up, down
    hidden = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=generator)
    top_k_index, top_k_weights = _routes(tokens, experts, top_k, str(case["routing"]), generator)
    upstream = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.float32, generator=generator)

    actual = _evaluate(
        lambda x, route: module(x, top_k_index, route),
        hidden,
        top_k_weights,
        upstream,
    )
    reference = _evaluate(
        lambda x, route: _reference(module, x, top_k_index, route),
        hidden,
        top_k_weights,
        upstream,
    )
    metrics = {
        "forward": comparison(actual[0], reference[0]),
        "hidden_gradient": comparison(actual[1], reference[1]),
        "routing_gradient": comparison(actual[2], reference[2]),
    }
    tolerances = request["tolerances"]
    forward_ok = torch.allclose(
        actual[0].float(),
        reference[0].float(),
        atol=float(tolerances["forward_atol"]),
        rtol=float(tolerances["forward_rtol"]),
    )
    gradient_ok = all(
        metrics[name]["relative_l2"] <= float(tolerances["gradient_relative_l2"])
        for name in ("hidden_gradient", "routing_gradient")
    )
    finite = all(torch.isfinite(tensor.float()).all().item() for tensor in (*actual, *reference))
    precheck_ok = bool(forward_ok and gradient_ok and finite)

    fingerprint = tensor_fingerprint(
        (
            ("gate_up_proj", module.gate_up_proj),
            ("gate_up_absmax", module.gate_up_absmax),
            ("down_proj", module.down_proj),
            ("down_absmax", module.down_absmax),
            ("nf4_codebook", module.code),
        ),
        {
            "format": "bitsandbytes-nf4",
            "blocksize": 64,
            "compress_statistics": False,
            "gate_up_shape": list(module._gate_up_shape),
            "down_shape": list(module._down_shape),
        },
    )
    signature = operation_signature(
        {
            "operation": "routed-swiglu-expert-forward-backward",
            "forward": True,
            "gradients": ["hidden_states", "routing_weights"],
            "geometry": case,
            "accumulation": "e4b-reference-loop",
        }
    )
    result: dict[str, Any] = {
        "schema": "packed_moe.worker_result.v1",
        "status": "pass" if precheck_ok else "fail",
        "implementation": "experts4bit-qlora-0.6.3",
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
            ["experts4bit-qlora", "bitsandbytes", "torch"],
            {
                "experts4bit_qlora": str(Path(importlib.import_module("experts4bit_qlora").__file__).resolve()),
            },
        ),
    }

    if request.get("action") == "benchmark" and precheck_ok:
        benchmark_hidden = hidden.detach().clone().requires_grad_(True)
        benchmark_route = top_k_weights.detach().clone().requires_grad_(True)

        def iteration() -> None:
            output = module(benchmark_hidden, top_k_index, benchmark_route)
            torch.autograd.grad(
                (output.float() * upstream).sum(),
                (benchmark_hidden, benchmark_route),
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
