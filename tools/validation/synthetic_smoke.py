#!/usr/bin/env python3
# Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0

"""Run a weight-free CUDA parity check against the exact stored W4 values."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from packed_moe import (
    dequantize_marlin_weight,
    frozen_int4_moe,
    pack_frozen_int4_moe,
)


SCHEMA = "packed_moe.synthetic_smoke.v1"
GROUP_SIZE = 64


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    difference = torch.linalg.vector_norm((actual.float() - expected.float()).reshape(-1))
    denominator = torch.linalg.vector_norm(expected.float().reshape(-1))
    if denominator.item() == 0.0:
        return 0.0 if difference.item() == 0.0 else math.inf
    return float((difference / denominator).item())


def _activation(value: torch.Tensor, intermediate: int, name: str) -> torch.Tensor:
    gate = value[..., :intermediate]
    up = value[..., intermediate:]
    if name == "swiglu":
        return F.silu(gate) * up
    if name == "geglu_tanh":
        return F.gelu(gate, approximate="tanh") * up
    raise ValueError(f"unsupported activation: {name}")


def _reference(
    hidden: torch.Tensor,
    routing: torch.Tensor,
    expert_ids: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    activation: str,
) -> torch.Tensor:
    w13_packed, w2_packed, w13_scales, w2_scales = packed
    experts = int(w13_packed.shape[0])
    size_k = int(hidden.shape[-1])
    intermediate = int(w2_scales.shape[1] * GROUP_SIZE)
    gate_up = [
        dequantize_marlin_weight(
            w13_packed[index], w13_scales[index], size_k, 2 * intermediate, GROUP_SIZE
        )
        for index in range(experts)
    ]
    down = [
        dequantize_marlin_weight(
            w2_packed[index], w2_scales[index], intermediate, size_k, GROUP_SIZE
        )
        for index in range(experts)
    ]
    rows: list[torch.Tensor] = []
    for token in range(hidden.shape[0]):
        result = torch.zeros(size_k, dtype=hidden.dtype, device=hidden.device)
        for route in range(expert_ids.shape[1]):
            expert = int(expert_ids[token, route])
            preactivation = hidden[token].matmul(gate_up[expert])
            expert_output = _activation(preactivation, intermediate, activation).matmul(down[expert])
            result = result + expert_output * routing[token, route].to(expert_output.dtype)
        rows.append(result)
    return torch.stack(rows)


def _routes(tokens: int, experts: int, top_k: int, routing: str) -> torch.Tensor:
    starts = torch.arange(tokens, device="cuda", dtype=torch.int32)
    offsets = torch.arange(top_k, device="cuda", dtype=torch.int32)
    if routing == "balanced":
        return (starts[:, None] + offsets[None, :]).remainder(experts).contiguous()
    if routing == "skewed":
        return (starts[:, None] + offsets[None, :]).remainder(top_k).contiguous()
    raise ValueError(f"unsupported routing distribution: {routing}")


def _case(activation: str, routing_kind: str, seed: int) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    tokens, experts, hidden_size, intermediate, top_k = 32, 8, 128, 128, 2
    gate_up = (
        torch.randn(
            experts,
            hidden_size,
            2 * intermediate,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.04
    )
    down = (
        torch.randn(
            experts,
            intermediate,
            hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.04
    )
    packed = tuple(pack_frozen_int4_moe(gate_up, down))
    base_hidden = torch.randn(
        tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    logits = torch.randn(tokens, top_k, device="cuda", dtype=torch.float32, generator=generator)
    base_routing = torch.softmax(logits, dim=-1)
    expert_ids = _routes(tokens, experts, top_k, routing_kind)
    upstream = torch.randn(
        base_hidden.shape,
        device=base_hidden.device,
        dtype=base_hidden.dtype,
        generator=generator,
    )

    actual_hidden = base_hidden.clone().requires_grad_(True)
    actual_routing = base_routing.clone().requires_grad_(True)
    actual_output = frozen_int4_moe(
        actual_hidden,
        *packed,
        actual_routing,
        expert_ids,
        group_size=GROUP_SIZE,
        activation=activation,
    )
    actual_gradients = torch.autograd.grad(
        (actual_output * upstream).sum(), (actual_hidden, actual_routing)
    )

    reference_hidden = base_hidden.clone().requires_grad_(True)
    reference_routing = base_routing.clone().requires_grad_(True)
    reference_output = _reference(
        reference_hidden, reference_routing, expert_ids, packed, activation
    )
    reference_gradients = torch.autograd.grad(
        (reference_output * upstream).sum(), (reference_hidden, reference_routing)
    )

    metrics = {
        "forward_max_abs": float((actual_output.float() - reference_output.float()).abs().max().item()),
        "hidden_gradient_relative_l2": _relative_l2(actual_gradients[0], reference_gradients[0]),
        "routing_gradient_relative_l2": _relative_l2(actual_gradients[1], reference_gradients[1]),
        "hidden_gradient_max_abs": float(
            (actual_gradients[0].float() - reference_gradients[0].float()).abs().max().item()
        ),
        "routing_gradient_max_abs": float(
            (actual_gradients[1].float() - reference_gradients[1].float()).abs().max().item()
        ),
    }
    finite = all(
        bool(torch.isfinite(value.float()).all().item())
        for value in (actual_output, reference_output, *actual_gradients, *reference_gradients)
    )
    passed = (
        finite
        and metrics["forward_max_abs"] <= 0.04
        and metrics["hidden_gradient_relative_l2"] <= 0.01
        and metrics["routing_gradient_relative_l2"] <= 0.01
        and torch.allclose(actual_gradients[0].float(), reference_gradients[0].float(), atol=0.05, rtol=0.02)
        and torch.allclose(actual_gradients[1].float(), reference_gradients[1].float(), atol=0.05, rtol=0.02)
    )
    return {
        "activation": activation,
        "routing": routing_kind,
        "geometry": {
            "tokens": tokens,
            "experts": experts,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate,
            "top_k": top_k,
            "group_size": GROUP_SIZE,
        },
        "finite": finite,
        "metrics": metrics,
        "status": "pass" if passed else "fail",
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run(seed: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("PackedMoE smoke validation requires a CUDA GPU")
    if (
        torch.cuda.get_device_capability(0) != (8, 6)
        and os.environ.get("PACKED_MOE_ALLOW_UNVALIDATED_GPU") != "1"
    ):
        raise RuntimeError(
            "v0.1.0 is validated on SM86. Set PACKED_MOE_ALLOW_UNVALIDATED_GPU=1 "
            "to exercise another CUDA architecture without treating it as release evidence."
        )
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = [
        _case(activation, routing, seed + index)
        for index, (activation, routing) in enumerate(
            (
                ("swiglu", "balanced"),
                ("swiglu", "skewed"),
                ("geglu_tanh", "balanced"),
                ("geglu_tanh", "skewed"),
            )
        )
    ]
    source = Path(__file__).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    passed = all(case["status"] == "pass" for case in cases)
    properties = torch.cuda.get_device_properties(0)
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "pass" if passed else "fail",
        "seed": seed,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": properties.name,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        },
        "source_sha256": source_hash,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("smoke-result.json"))
    args = parser.parse_args()
    receipt = run(args.seed)
    _atomic_json(args.output.resolve(), receipt)
    print(json.dumps({"status": receipt["status"], "output": str(args.output.resolve())}))
    if receipt["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
