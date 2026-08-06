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

"""Dependency-free statistics used in benchmark receipts."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def percentile(values: Sequence[float], probability: float) -> float:
    """Compute a linearly interpolated percentile.

    Args:
        values: Finite observations.
        probability: Quantile in the inclusive range ``[0, 1]``.

    Returns:
        Interpolated percentile.

    Raises:
        ValueError: If the input is empty, non-finite, or the probability is invalid.
    """

    if not values:
        raise ValueError("percentile requires at least one observation")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    clean = [float(value) for value in values]
    if not all(math.isfinite(value) for value in clean):
        raise ValueError("percentile observations must be finite")
    ordered = sorted(clean)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_timings(
    timings_ms: Sequence[float],
    warmup_iterations: int,
    timed_iterations: int,
) -> dict[str, float | int]:
    """Summarize the publication microbenchmark protocol.

    The protocol is deliberately fixed to 10 untimed warmups and 50 timed
    iterations. A caller must opt into a different experimental protocol in a
    different schema rather than silently changing these counts.

    Args:
        timings_ms: One synchronized latency per timed iteration.
        warmup_iterations: Number of untimed warmups.
        timed_iterations: Declared number of timed iterations.

    Returns:
        Median, quartiles, IQR, and range in milliseconds.

    Raises:
        ValueError: If counts or observations violate the protocol.
    """

    if warmup_iterations != 10 or timed_iterations != 50:
        raise ValueError("publication microbench requires exactly 10 warmups and 50 timed iterations")
    if len(timings_ms) != timed_iterations:
        raise ValueError(f"expected {timed_iterations} timings, received {len(timings_ms)}")
    values = [float(value) for value in timings_ms]
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("all timings must be finite and positive")
    q1 = percentile(values, 0.25)
    q3 = percentile(values, 0.75)
    return {
        "warmup_iterations": warmup_iterations,
        "timed_iterations": timed_iterations,
        "median_ms": statistics.median(values),
        "q1_ms": q1,
        "q3_ms": q3,
        "iqr_ms": q3 - q1,
        "min_ms": min(values),
        "max_ms": max(values),
    }


def paired_loss_metrics(left: Sequence[float], right: Sequence[float]) -> dict[str, float | int]:
    """Compute paired loss-curve agreement metrics."""

    if len(left) != len(right) or not left:
        raise ValueError("loss series must be non-empty and have identical lengths")
    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    if not all(math.isfinite(value) for value in left_values + right_values):
        raise ValueError("loss values must be finite")
    deltas = [a - b for a, b in zip(left_values, right_values, strict=True)]
    mean_abs = statistics.fmean(abs(delta) for delta in deltas)
    rmse = math.sqrt(statistics.fmean(delta * delta for delta in deltas))
    left_mean = statistics.fmean(left_values)
    right_mean = statistics.fmean(right_values)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_values, right_values, strict=True))
    denominator_left = math.sqrt(sum((a - left_mean) ** 2 for a in left_values))
    denominator_right = math.sqrt(sum((b - right_mean) ** 2 for b in right_values))
    correlation = numerator / (denominator_left * denominator_right) if denominator_left and denominator_right else 1.0
    return {
        "points": len(left_values),
        "max_abs_delta": max(abs(delta) for delta in deltas),
        "mean_abs_delta": mean_abs,
        "rmse": rmse,
        "pearson_r": correlation,
        "final_delta": deltas[-1],
    }
