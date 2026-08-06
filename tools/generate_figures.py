#!/usr/bin/env python3
"""Validate PackedMoE evidence and generate deterministic public artifacts.

The script intentionally depends only on the Python standard library. JSON is
the source of truth; the CSV, SVG figures, and SHA-256 inventory are generated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from html import escape
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = REPO_ROOT / "evidence"
OBSERVATIONS_ROOT = EVIDENCE_ROOT / "observations"
FIGURES_ROOT = EVIDENCE_ROOT / "figures"

MODEL_FOOTPRINTS = OBSERVATIONS_ROOT / "model_footprints.json"
DIFFUSIONGEMMA_KERNEL_AB = OBSERVATIONS_ROOT / "diffusiongemma_kernel_ab.json"
QWEN3_MICROBENCH = OBSERVATIONS_ROOT / "qwen3_microbench.json"
QWEN3_ORACLE = OBSERVATIONS_ROOT / "qwen3_oracle.json"
ENDURANCE = OBSERVATIONS_ROOT / "endurance.json"
PUBLIC_MANIFEST = EVIDENCE_ROOT / "manifest.json"

GENERATED_PATHS = (
    OBSERVATIONS_ROOT / "qwen3_microbench.csv",
    FIGURES_ROOT / "memory-footprint.svg",
    FIGURES_ROOT / "qwen3-speedup.svg",
    FIGURES_ROOT / "oracle-accuracy.svg",
)

INVENTORY_PATHS = (
    EVIDENCE_ROOT / "README.md",
    PUBLIC_MANIFEST,
    MODEL_FOOTPRINTS,
    DIFFUSIONGEMMA_KERNEL_AB,
    QWEN3_MICROBENCH,
    OBSERVATIONS_ROOT / "qwen3_microbench.csv",
    QWEN3_ORACLE,
    ENDURANCE,
    FIGURES_ROOT / "memory-footprint.svg",
    FIGURES_ROOT / "qwen3-speedup.svg",
    FIGURES_ROOT / "oracle-accuracy.svg",
)

HEX_40 = re.compile(r"^[0-9a-f]{40}$")
HEX_64 = re.compile(r"^[0-9a-f]{64}$")
FORBIDDEN_PUBLIC_TEXT = (
    "/" + "home" + "/",
    "think" + "-" + "tank",
    "tail" + "scale",
    "private" + "_" + "eval",
    "private" + "-" + "eval",
)


class EvidenceError(ValueError):
    """Raised when public evidence is internally inconsistent."""


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise EvidenceError(f"{path.name} must contain a JSON object")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _close(actual: float, expected: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance)


def _round2(value: float) -> float:
    return round(value + 1e-12, 2)


def load_evidence() -> dict[str, dict[str, Any]]:
    """Load public source observations without mutating them."""

    return {
        "footprints": _load_json(MODEL_FOOTPRINTS),
        "diffusiongemma_kernel_ab": _load_json(DIFFUSIONGEMMA_KERNEL_AB),
        "microbench": _load_json(QWEN3_MICROBENCH),
        "oracle": _load_json(QWEN3_ORACLE),
        "endurance": _load_json(ENDURANCE),
        "manifest": _load_json(PUBLIC_MANIFEST),
    }
def validate_evidence(data: dict[str, dict[str, Any]] | None = None) -> dict[str, float]:
    """Validate schemas, source hashes, and every published derived number."""

    data = load_evidence() if data is None else data
    footprints = data["footprints"]
    diffusiongemma_kernel_ab = data["diffusiongemma_kernel_ab"]
    microbench = data["microbench"]
    oracle = data["oracle"]
    endurance = data["endurance"]
    manifest = data["manifest"]

    _require(footprints.get("schema") == "packed_moe.model_footprints.v1", "bad footprint schema")
    measurements = footprints.get("measurements")
    _require(isinstance(measurements, list) and len(measurements) == 3, "expected three footprint rows")
    expected_models = {
        "diffusiongemma-26b-a4b-it",
        "qwen3-30b-a3b",
        "qwen3.6-35b-a3b",
    }
    _require({row["model_id"] for row in measurements} == expected_models, "unexpected footprint model set")
    for row in measurements:
        dense = float(row["dense_equivalent_tensors_gib"])
        packed = float(row["packed_tensors_gib"])
        _require(dense > packed > 0.0, f"invalid footprint for {row['model_id']}")
        expected_saved = _round2((dense - packed) / dense * 100.0)
        _require(
            _close(float(row["storage_saved_percent"]), expected_saved),
            f"storage saving does not recalculate for {row['model_id']}",
        )
        _require(float(row["verified_training"]["largest_peak_allocated_gib"]) < 24.0, "training gate exceeds 24 GiB")
    qwen36 = next(row for row in measurements if row["model_id"] == "qwen3.6-35b-a3b")
    diffusiongemma = next(row for row in measurements if row["model_id"] == "diffusiongemma-26b-a4b-it")
    _require(
        _close(float(diffusiongemma["expert_bank_bf16_gib"]), 42.539),
        "unexpected DiffusionGemma BF16 expert-bank footprint",
    )
    _require(
        _close(float(diffusiongemma["expert_bank_packed_w4_gib"]), 11.299),
        "unexpected DiffusionGemma packed expert-bank footprint",
    )
    _require(
        float(diffusiongemma["expert_bank_bf16_gib"]) > float(diffusiongemma["expert_bank_packed_w4_gib"]),
        "DiffusionGemma expert-bank footprints are inconsistent",
    )
    _require(qwen36["verified_training"]["sequence_length"] == 512, "Qwen3.6 published fit must be seq-512")
    _require(
        qwen36["verified_training"]["sequence_length_1024_outcome"] == "out_of_memory_at_optimizer_step",
        "Qwen3.6 seq-1024 limitation must be explicit",
    )

    _require(
        diffusiongemma_kernel_ab.get("schema") == "packed_moe.diffusiongemma_kernel_ab.v1",
        "bad DiffusionGemma A/B schema",
    )
    dg_ab_records = diffusiongemma_kernel_ab.get("records")
    _require(
        isinstance(dg_ab_records, list) and len(dg_ab_records) == 2,
        "expected two DiffusionGemma A/B rows",
    )
    _require(
        [row["routed_tokens"] for row in dg_ab_records] == [256, 1024],
        "unexpected DiffusionGemma A/B grid",
    )
    dg_ab_tolerances = diffusiongemma_kernel_ab["gate_tolerances"]
    for row in dg_ab_records:
        expected_speedup = row["reference_median_ms"] / row["packed_median_ms"]
        _require(
            _close(row["speedup"], expected_speedup, 1e-12),
            "DiffusionGemma speedup does not recalculate",
        )
        _require(
            row["reference_peak_allocated_bytes"] > row["packed_peak_allocated_bytes"],
            "invalid DiffusionGemma A/B memory",
        )
        _require(row["finite"] and row["parity_pass"], "DiffusionGemma A/B parity gate did not pass")
        _require(
            row["forward_max_abs"] <= dg_ab_tolerances["forward_max_abs"],
            "DiffusionGemma forward tolerance exceeded",
        )
        _require(
            row["hidden_gradient_relative_l2"] <= dg_ab_tolerances["gradient_relative_l2"],
            "DiffusionGemma hidden-gradient tolerance exceeded",
        )
        _require(
            row["routing_gradient_relative_l2"] <= dg_ab_tolerances["gradient_relative_l2"],
            "DiffusionGemma routing-gradient tolerance exceeded",
        )

    _require(microbench.get("schema") == "packed_moe.qwen3_microbench.v1", "bad microbenchmark schema")
    records = microbench.get("records")
    _require(isinstance(records, list) and len(records) == 5, "expected five Qwen3 microbenchmark rows")
    tokens = [int(row["routed_tokens"]) for row in records]
    _require(tokens == [256, 1024, 4096, 8192, 16384], "unexpected routed-token grid")
    for row in records:
        packed_ms = float(row["packed_ms"])
        reference_ms = float(row["reference_ms"])
        _require(reference_ms > packed_ms > 0.0, "invalid microbenchmark latency")
        # The receipts retain more timing precision than the three decimals in
        # this public observation. A 0.01x envelope is the maximum quantization
        # error introduced when the displayed operands are divided.
        displayed_ratio = reference_ms / packed_ms
        _require(
            abs(float(row["speedup"]) - displayed_ratio) <= 0.011,
            f"speedup is inconsistent with published latencies at {row['routed_tokens']} tokens",
        )
    scratch = microbench["scratch_memory"]
    scratch_rows = [row for row in records if "incremental_scratch_mib_saved" in row]
    _require(len(scratch_rows) == 1, "scratch reduction is published for one measured endpoint")
    _require(
        scratch_rows[0]["routed_tokens"] == scratch["at_routed_tokens"]
        and scratch_rows[0]["incremental_scratch_mib_saved"] == scratch["maximum_observed_reduction_mib"],
        "scratch summary does not match its observed endpoint",
    )
    parity = microbench["parity"]
    _require(parity["cells_passed"] == parity["cells_total"] == 8, "all eight parity cells must pass")
    _require(
        _close(float(parity["maximum_hidden_gradient_relative_l2"]), 0.004443149082362652),
        "unexpected hidden-gradient parity maximum",
    )
    _require(
        _close(
            float(parity["maximum_routing_gradient_relative_l2"]),
            1.0387034876657708e-7,
            1e-18,
        ),
        "unexpected routing-gradient parity maximum",
    )

    _require(oracle.get("schema") == "packed_moe.qwen3_oracle.v1", "bad oracle schema")
    capture = oracle["captured_real_layer_inputs"]
    _require(capture["cells"] == capture["batches"] * capture["layers_per_batch"] == 960, "oracle cell count mismatch")
    comparison = oracle["cell_comparison"]
    _require(
        comparison["packed_closer_to_oracle"] + comparison["reference_closer_or_tied"] == 960,
        "oracle outcomes do not sum",
    )
    errors = oracle["aggregate_relative_l2"]
    packed_error = float(errors["packed"])
    reference_error = float(errors["bf16_materializing_reference"])
    _require(reference_error > packed_error > 0.0, "invalid oracle errors")
    expected_lower = _round2((reference_error - packed_error) / reference_error * 100.0)
    _require(_close(float(errors["packed_lower_percent"]), expected_lower), "oracle reduction does not recalculate")

    _require(endurance.get("schema") == "packed_moe.endurance.v1", "bad endurance schema")
    runs = {run["id"]: run for run in endurance.get("runs", [])}
    dg = runs["diffusiongemma-eight-arm-campaign"]
    _require(
        dg["total_updates"] == dg["completed_arms"] * dg["updates_per_arm"] == 31248,
        "campaign update total mismatch",
    )
    _require(
        dg["total_denoiser_tokens"] == dg["completed_arms"] * dg["denoiser_tokens_per_arm"] == 7999488,
        "campaign token total mismatch",
    )
    failure_keys = ("nan_or_inf_failures", "out_of_memory_failures", "corrupted_checkpoints")
    _require(sum(dg[key] for key in failure_keys) == 0, "campaign failures are nonzero")
    qwen_run = runs["qwen3-1000-step-attention-lora"]
    _require(qwen_run["completed_steps"] == 1000, "Qwen3 endurance step count mismatch")
    _require(float(qwen_run["peak_allocated_gib"]) < 24.0, "Qwen3 endurance peak exceeds 24 GiB")

    _require(manifest.get("schema") == "packed_moe.evidence_manifest.v1", "bad evidence manifest schema")
    revisions = [model["revision"] for model in manifest.get("models", [])]
    _require(len(revisions) == 3 and all(HEX_40.fullmatch(value) for value in revisions), "invalid model revision")
    receipts = manifest.get("source_receipts", [])
    _require(len(receipts) == len({receipt["id"] for receipt in receipts}), "duplicate source receipt ID")
    _require(all(HEX_64.fullmatch(receipt["sha256"]) for receipt in receipts), "invalid source receipt SHA-256")
    public_observations = set(manifest.get("public_observations", []))
    _require(
        public_observations
        == {
            "observations/model_footprints.json",
            "observations/diffusiongemma_kernel_ab.json",
            "observations/qwen3_microbench.json",
            "observations/qwen3_oracle.json",
            "observations/endurance.json",
        },
        "manifest observation list mismatch",
    )
    supported = {path for receipt in receipts for path in receipt.get("supports", [])}
    _require(public_observations <= supported, "an observation lacks a sealed supporting receipt")

    public_source_paths = (
        EVIDENCE_ROOT / "README.md",
        PUBLIC_MANIFEST,
        MODEL_FOOTPRINTS,
        DIFFUSIONGEMMA_KERNEL_AB,
        QWEN3_MICROBENCH,
        QWEN3_ORACLE,
        ENDURANCE,
    )
    for path in public_source_paths:
        text = path.read_text(encoding="utf-8").lower()
        for needle in FORBIDDEN_PUBLIC_TEXT:
            _require(needle not in text, f"forbidden public string {needle!r} in {path.name}")

    return {
        "qwen3_max_speedup": max(float(row["speedup"]) for row in records),
        "diffusiongemma_max_ab_speedup": max(float(row["speedup"]) for row in dg_ab_records),
        "qwen3_max_scratch_mib_saved": float(scratch["maximum_observed_reduction_mib"]),
        "qwen3_oracle_packed_lower_percent": expected_lower,
        "diffusiongemma_campaign_tokens": float(dg["total_denoiser_tokens"]),
    }


def _svg_document(title: str, description: str, body: str, *, width: int = 960, height: int = 540) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
  viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(title)}</title>
  <desc id="desc">{escape(description)}</desc>
  <style>
    text {{
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      fill: #172033;
    }}
    .title {{ font-size: 24px; font-weight: 600; }}
    .subtitle {{ font-size: 14px; fill: #526078; }}
    .axis {{ font-size: 12px; fill: #64748b; }}
    .label {{ font-size: 14px; font-weight: 600; }}
    .value {{ font-size: 13px; font-weight: 600; }}
    .note {{ font-size: 12px; fill: #526078; }}
    .grid {{ stroke: #dbe2ea; stroke-width: 1; }}
    .panel {{ fill: #f8fafc; stroke: #dbe2ea; stroke-width: 1; }}
  </style>
  <rect width="{width}" height="{height}" fill="#ffffff"/>
{body}</svg>
'''


def render_memory_footprint(data: dict[str, Any]) -> str:
    rows = data["measurements"]
    left = 224.0
    plot_width = 660.0
    max_value = 70.0
    def x(value: float) -> float:
        return left + float(value) / max_value * plot_width

    body: list[str] = [
        '  <text x="48" y="48" class="title">Frozen model tensors: dense-equivalent vs packed</text>',
        '  <text x="48" y="74" class="subtitle">GiB of live base tensors; optimizer-state memory is not '
        'included in these bars</text>',
    ]
    for tick in range(0, 71, 10):
        tx = x(tick)
        body.append(f'  <line x1="{tx:.1f}" y1="104" x2="{tx:.1f}" y2="454" class="grid"/>')
        body.append(f'  <text x="{tx:.1f}" y="478" text-anchor="middle" class="axis">{tick}</text>')
    body.append('  <text x="554" y="512" text-anchor="middle" class="axis">Tensor footprint (GiB)</text>')
    for index, row in enumerate(rows):
        group_y = 136 + index * 108
        dense = float(row["dense_equivalent_tensors_gib"])
        packed = float(row["packed_tensors_gib"])
        body.append(
            f'  <text x="48" y="{group_y + 16}" class="label">{escape(row["display_name"])}</text>'
        )
        body.append(
            f'  <rect x="{left:.1f}" y="{group_y}" width="{x(dense) - left:.1f}" height="24" '
            'rx="3" fill="#64748b"/>'
        )
        body.append(f'  <text x="{x(dense) + 8:.1f}" y="{group_y + 17}" class="value">{dense:.2f}</text>')
        body.append(
            f'  <rect x="{left:.1f}" y="{group_y + 34}" width="{x(packed) - left:.1f}" height="24" '
            'rx="3" fill="#2563eb"/>'
        )
        body.append(f'  <text x="{x(packed) + 8:.1f}" y="{group_y + 51}" class="value">{packed:.2f}</text>')
        body.append(
            f'  <text x="48" y="{group_y + 75}" class="note">'
            f'{row["storage_saved_percent"]:.2f}% less storage</text>'
        )
    body.extend(
        [
            '  <rect x="675" y="38" width="14" height="14" rx="2" fill="#64748b"/>',
            '  <text x="697" y="50" class="axis">Dense-equivalent</text>',
            '  <rect x="810" y="38" width="14" height="14" rx="2" fill="#2563eb"/>',
            '  <text x="832" y="50" class="axis">Packed W4</text>',
        ]
    )
    return _svg_document(
        "PackedMoE model tensor footprints",
        "Grouped horizontal bars compare dense-equivalent and packed tensor footprints for DiffusionGemma 26B, "
        "Qwen3 30B, and Qwen3.6 35B.",
        "\n".join(body) + "\n",
        height=540,
    )


def render_qwen3_speedup(data: dict[str, Any]) -> str:
    records = data["records"]
    xs = [142.0, 320.0, 498.0, 676.0, 854.0]
    top, bottom, max_speed = 118.0, 382.0, 40.0
    def y(value: float) -> float:
        return bottom - float(value) / max_speed * (bottom - top)

    body: list[str] = [
        '  <text x="48" y="48" class="title">Qwen3 routed-expert forward/backward</text>',
        '  <text x="48" y="74" class="subtitle">Same signed-W4 weights; packed backward vs BF16 '
        'materialization during backward</text>',
    ]
    for tick in (0, 10, 20, 30, 40):
        ty = y(tick)
        body.append(f'  <line x1="98" y1="{ty:.1f}" x2="884" y2="{ty:.1f}" class="grid"/>')
        body.append(f'  <text x="84" y="{ty + 4:.1f}" text-anchor="end" class="axis">{tick}×</text>')
    points = [(xs[index], y(row["speedup"])) for index, row in enumerate(records)]
    path = " ".join(
        ("M" if index == 0 else "L") + f" {px:.1f} {py:.1f}"
        for index, (px, py) in enumerate(points)
    )
    body.append(f'  <path d="{path}" fill="none" stroke="#2563eb" stroke-width="3"/>')
    for row, (px, py) in zip(records, points):
        body.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#2563eb" stroke="#ffffff" '
            'stroke-width="2"/>'
        )
        body.append(
            f'  <text x="{px:.1f}" y="{py - 13:.1f}" text-anchor="middle" class="value">'
            f'{row["speedup"]:.2f}×</text>'
        )
        body.append(
            f'  <text x="{px:.1f}" y="407" text-anchor="middle" class="axis">'
            f'{row["routed_tokens"]:,}</text>'
        )
    body.append('  <text x="491" y="438" text-anchor="middle" class="axis">Routed tokens</text>')
    body.extend(
        [
            '  <rect x="98" y="462" width="786" height="62" rx="6" class="panel"/>',
            '  <text x="122" y="488" class="label">3,842 MiB less incremental scratch VRAM</text>',
            '  <text x="122" y="510" class="note">Maximum measured reduction, at 16,384 routed tokens</text>',
            '  <text x="860" y="510" text-anchor="end" class="note">Expert-layer microbenchmark; '
            'not end-to-end model speed</text>',
        ]
    )
    return _svg_document(
        "Qwen3 same-W4 packed backward speedup",
        "Line chart shows 38.00, 19.98, 5.83, 4.08, and 2.93 times speedup across 256 to 16,384 routed "
        "tokens, plus a 3,842 MiB maximum scratch-memory reduction.",
        "\n".join(body) + "\n",
        height=560,
    )


def render_oracle_accuracy(oracle: dict[str, Any], microbench: dict[str, Any]) -> str:
    errors = oracle["aggregate_relative_l2"]
    packed_pct = float(errors["packed"]) * 100.0
    reference_pct = float(errors["bf16_materializing_reference"]) * 100.0
    left, plot_width, maximum = 226.0, 520.0, 0.4
    def x(value: float) -> float:
        return left + float(value) / maximum * plot_width

    body: list[str] = [
        '  <text x="48" y="48" class="title">Backward accuracy against a strict FP32 oracle</text>',
        '  <text x="48" y="74" class="subtitle">Aggregate relative L2 error on 20 captured batches '
        'across 48 real Qwen3 layers; lower is better</text>',
    ]
    for tick in (0.0, 0.1, 0.2, 0.3, 0.4):
        tx = x(tick)
        body.append(f'  <line x1="{tx:.1f}" y1="112" x2="{tx:.1f}" y2="292" class="grid"/>')
        body.append(f'  <text x="{tx:.1f}" y="316" text-anchor="middle" class="axis">{tick:.1f}%</text>')
    rows = (
        ("Packed W4 backward", packed_pct, "#2563eb", 146),
        ("BF16-materializing reference", reference_pct, "#64748b", 226),
    )
    for label, value, color, row_y in rows:
        body.append(f'  <text x="48" y="{row_y + 20}" class="label">{escape(label)}</text>')
        body.append(
            f'  <rect x="{left:.1f}" y="{row_y}" width="{x(value) - left:.1f}" height="30" '
            f'rx="4" fill="{color}"/>'
        )
        body.append(f'  <text x="{x(value) + 9:.1f}" y="{row_y + 21}" class="value">{value:.4f}%</text>')
    body.extend(
        [
            f'  <text x="48" y="356" class="label">Packed distance was '
            f'{errors["packed_lower_percent"]:.2f}% lower</text>',
            '  <text x="48" y="379" class="note">This is below the preregistered 10% threshold for a '
            'material accuracy advantage.</text>',
            '  <rect x="48" y="414" width="392" height="82" rx="6" class="panel"/>',
            f'  <text x="70" y="446" class="label">'
            f'{oracle["cell_comparison"]["packed_closer_to_oracle"]} / '
            f'{oracle["captured_real_layer_inputs"]["cells"]} cells</text>',
            '  <text x="70" y="472" class="note">Packed path closer to the FP32 oracle</text>',
            '  <rect x="468" y="414" width="416" height="82" rx="6" class="panel"/>',
            f'  <text x="490" y="446" class="label">{microbench["parity"]["cells_passed"]} / '
            f'{microbench["parity"]["cells_total"]} parity cells passed</text>',
            f'  <text x="490" y="472" class="note">Maximum hidden-gradient relative L2: '
            f'{microbench["parity"]["maximum_hidden_gradient_relative_l2"]:.5f}</text>',
        ]
    )
    return _svg_document(
        "PackedMoE strict FP32 oracle comparison",
        "Horizontal bars show 0.3509 percent relative L2 error for the packed backward and 0.3692 percent for "
        "the BF16-materializing reference. Packed is closer in 955 of 960 cells; all eight parity cells pass.",
        "\n".join(body) + "\n",
        height=530,
    )


def render_microbench_csv(data: dict[str, Any]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        ("routed_tokens", "packed_ms", "reference_ms", "speedup", "incremental_scratch_mib_saved")
    )
    for row in data["records"]:
        writer.writerow(
            (
                row["routed_tokens"],
                f'{float(row["packed_ms"]):.3f}',
                f'{float(row["reference_ms"]):.3f}',
                f'{float(row["speedup"]):.2f}',
                row.get("incremental_scratch_mib_saved", ""),
            )
        )
    return output.getvalue()


def generated_content(data: dict[str, dict[str, Any]]) -> dict[Path, bytes]:
    return {
        OBSERVATIONS_ROOT / "qwen3_microbench.csv": render_microbench_csv(data["microbench"]).encode("utf-8"),
        FIGURES_ROOT / "memory-footprint.svg": render_memory_footprint(data["footprints"]).encode("utf-8"),
        FIGURES_ROOT / "qwen3-speedup.svg": render_qwen3_speedup(data["microbench"]).encode("utf-8"),
        FIGURES_ROOT / "oracle-accuracy.svg": render_oracle_accuracy(
            data["oracle"], data["microbench"]
        ).encode("utf-8"),
    }


def render_inventory() -> str:
    lines: list[str] = []
    for path in INVENTORY_PATHS:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(EVIDENCE_ROOT).as_posix()
        lines.append(f"{digest}  {relative}")
    return "\n".join(lines) + "\n"


def write_generated(data: dict[str, dict[str, Any]]) -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    for path, content in generated_content(data).items():
        path.write_bytes(content)
    (EVIDENCE_ROOT / "MANIFEST.sha256").write_text(render_inventory(), encoding="utf-8")


def check_generated(data: dict[str, dict[str, Any]]) -> None:
    for path, expected in generated_content(data).items():
        _require(path.is_file(), f"missing generated file {path.relative_to(REPO_ROOT)}")
        _require(path.read_bytes() == expected, f"stale generated file {path.relative_to(REPO_ROOT)}")
    inventory = EVIDENCE_ROOT / "MANIFEST.sha256"
    _require(inventory.is_file(), "missing evidence/MANIFEST.sha256")
    _require(inventory.read_text(encoding="utf-8") == render_inventory(), "stale evidence/MANIFEST.sha256")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate and require byte-identical generated files")
    mode.add_argument("--validate-only", action="store_true", help="validate source observations without writing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        data = load_evidence()
        metrics = validate_evidence(data)
        if args.check:
            check_generated(data)
        elif not args.validate_only:
            write_generated(data)
        print(
            "evidence valid: "
            f"max speedup={metrics['qwen3_max_speedup']:.2f}x, "
            f"max scratch saved={metrics['qwen3_max_scratch_mib_saved']:.0f} MiB, "
            f"oracle reduction={metrics['qwen3_oracle_packed_lower_percent']:.2f}%"
        )
        return 0
    except (EvidenceError, KeyError, OSError, json.JSONDecodeError) as error:
        print(f"evidence validation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
