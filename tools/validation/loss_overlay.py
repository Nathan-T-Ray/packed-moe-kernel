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

"""Loss-curve contract validation, paired analysis, and SVG rendering."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from tools.validation.metrics import paired_loss_metrics
from tools.validation.receipts import atomic_write_json, sha256_file


CONTRACT_FIELDS = (
    "model_hash",
    "data_hash",
    "schedule_hash",
    "lora_config_hash",
    "seed",
)


def load_loss_series(path: str | Path) -> tuple[list[int], list[float], dict[str, Any]]:
    """Load a JSONL loss series and enforce one stable experiment contract."""

    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: malformed JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"loss series is empty: {path}")
    steps: list[int] = []
    losses: list[float] = []
    contract = {field: rows[0].get(field) for field in CONTRACT_FIELDS}
    missing = [field for field, value in contract.items() if value is None]
    if missing:
        raise ValueError(f"loss series is missing contract fields: {missing}")
    for index, row in enumerate(rows, start=1):
        step = row.get("step")
        loss = row.get("loss")
        if not isinstance(step, int) or step < 0:
            raise ValueError(f"{path}:{index}: invalid step")
        if not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
            raise ValueError(f"{path}:{index}: invalid loss")
        if any(row.get(field) != value for field, value in contract.items()):
            raise ValueError(f"{path}:{index}: experiment contract changed within the loss series")
        steps.append(step)
        losses.append(float(loss))
    if steps != sorted(set(steps)):
        raise ValueError(f"loss steps must be unique and increasing: {path}")
    return steps, losses, contract


def analyze_loss_overlay(left_path: str | Path, right_path: str | Path) -> dict[str, Any]:
    """Analyze two same-seed loss curves without treating visual overlap as proof."""

    left_steps, left_losses, left_contract = load_loss_series(left_path)
    right_steps, right_losses, right_contract = load_loss_series(right_path)
    if left_steps != right_steps:
        raise ValueError("loss series have different checkpoint steps")
    if left_contract != right_contract:
        differing = [
            field for field in CONTRACT_FIELDS if left_contract.get(field) != right_contract.get(field)
        ]
        raise ValueError(f"loss series are not paired; contract differs at {differing}")
    return {
        "schema": "packed_moe.loss_overlay_analysis.v1",
        "contract": left_contract,
        "steps": left_steps,
        "left_losses": left_losses,
        "right_losses": right_losses,
        "metrics": paired_loss_metrics(left_losses, right_losses),
        "inputs": {
            "left": {"path": str(Path(left_path).resolve()), "sha256": sha256_file(left_path)},
            "right": {"path": str(Path(right_path).resolve()), "sha256": sha256_file(right_path)},
        },
        "claim_boundary": (
            "Matching curves support optimization-path agreement for this seed and data order; "
            "they do not prove task-quality equivalence."
        ),
    }


def render_loss_overlay_svg(
    analysis: dict[str, Any],
    destination: str | Path,
    *,
    left_label: str = "packed backward",
    right_label: str = "dequant reference",
) -> None:
    """Render a standalone publication SVG without a plotting dependency."""

    steps = analysis["steps"]
    left = analysis["left_losses"]
    right = analysis["right_losses"]
    width, height = 960, 560
    margin_left, margin_right, margin_top, margin_bottom = 82, 34, 54, 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    x_min, x_max = min(steps), max(steps)
    all_losses = [*left, *right]
    y_min, y_max = min(all_losses), max(all_losses)
    if x_min == x_max:
        x_max = x_min + 1
    if y_min == y_max:
        y_max = y_min + 1e-6
    padding = 0.05 * (y_max - y_min)
    y_min -= padding
    y_max += padding

    def point(step: int, loss: float) -> tuple[float, float]:
        x = margin_left + (step - x_min) / (x_max - x_min) * plot_width
        y = margin_top + (y_max - loss) / (y_max - y_min) * plot_height
        return x, y

    def polyline(values: list[float]) -> str:
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in (point(step, loss) for step, loss in zip(steps, values)))

    grid: list[str] = []
    for tick in range(6):
        fraction = tick / 5
        y = margin_top + fraction * plot_height
        value = y_max - fraction * (y_max - y_min)
        grid.append(
            f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" '
            'stroke="#d9dee7" stroke-width="1"/>'
        )
        grid.append(
            f'<text x="{margin_left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            f'font-size="13" fill="#4b5563">{value:.4f}</text>'
        )
    metrics = analysis["metrics"]
    svg = f"""\
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{margin_left}" y="30" font-family="sans-serif" font-size="22" \
font-weight="700" fill="#111827">Same-seed training loss overlay</text>
<g font-family="sans-serif">
{''.join(grid)}
<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" \
stroke="#111827" stroke-width="1.5"/>
<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" \
y2="{height - margin_bottom}" stroke="#111827" stroke-width="1.5"/>
<polyline points="{polyline(left)}" fill="none" stroke="#2563eb" stroke-width="3"/>
<polyline points="{polyline(right)}" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="8 5"/>
<text x="{width / 2:.0f}" y="{height - 22}" text-anchor="middle" font-size="15" fill="#111827">optimizer step</text>
<text x="22" y="{height / 2:.0f}" text-anchor="middle" font-size="15" fill="#111827" \
transform="rotate(-90 22 {height / 2:.0f})">training loss</text>
<line x1="{width - 350}" y1="28" x2="{width - 314}" y2="28" stroke="#2563eb" stroke-width="3"/>
<text x="{width - 306}" y="33" font-size="13" fill="#111827">{html.escape(left_label)}</text>
<line x1="{width - 180}" y1="28" x2="{width - 144}" y2="28" stroke="#dc2626" \
stroke-width="2.5" stroke-dasharray="8 5"/>
<text x="{width - 136}" y="33" font-size="13" fill="#111827">{html.escape(right_label)}</text>
<text x="{margin_left + 12}" y="{margin_top + 24}" font-size="13" fill="#374151">\
max |Δ|={metrics['max_abs_delta']:.3e} · RMSE={metrics['rmse']:.3e} · \
r={metrics['pearson_r']:.6f}</text>
</g>
</svg>
"""
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(svg, encoding="utf-8")


def publish_loss_overlay(
    left_path: str | Path,
    right_path: str | Path,
    output_directory: str | Path,
    *,
    left_label: str,
    right_label: str,
) -> dict[str, Any]:
    """Analyze and publish the loss overlay JSON and SVG."""

    output = Path(output_directory)
    analysis = analyze_loss_overlay(left_path, right_path)
    atomic_write_json(output / "loss-overlay.json", analysis)
    render_loss_overlay_svg(
        analysis,
        output / "loss-overlay.svg",
        left_label=left_label,
        right_label=right_label,
    )
    return analysis
