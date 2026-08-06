#!/usr/bin/env python3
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

"""Stream a DiffusionGemma checkpoint into native frozen-INT4 experts.

The converter reads one source safetensors shard at a time for nonexpert
weights and one expert slice at a time for quantization. Output expert buffers
use the native model keys consumed by FrozenInt4Experts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from packed_moe import pack_marlin_weight
from nemo_automodel.components.models.diffusion_gemma.packed_experts import FrozenInt4ExpertsConfig

_SIDECAR_FILENAMES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
_EXPERT_RE = re.compile(r"model\.decoder\.layers\.(\d+)\.experts\.(gate_up_proj|down_proj)$")
_SCALE_RE = re.compile(r"model\.decoder\.layers\.(\d+)\.router\.per_expert_scale$")
_PACKED_OUTPUT_RE = re.compile(r"model\.layers\.(\d+)\.moe\.experts\.(w13_packed|w2_packed|w13_scales|w2_scales)$")
_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="HF DiffusionGemma checkpoint directory")
    parser.add_argument("output_dir", type=Path, help="New native packed checkpoint directory")
    parser.add_argument("--device", default="cpu", help="Packing device, for example cpu or cuda")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument(
        "--scale-dtype",
        choices=("bfloat16",),
        default="bfloat16",
        help="Scale storage dtype recorded in packed_experts_config.json.",
    )
    return parser.parse_args()


def _source_weight_map(input_dir: Path) -> dict[str, str]:
    index_path = input_dir / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open(encoding="utf-8") as stream:
            return dict(json.load(stream)["weight_map"])

    files = sorted(input_dir.glob("*.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or one safetensors file in {input_dir}; found {len(files)}."
        )
    with safe_open(files[0], framework="pt", device="cpu") as source:
        return {key: files[0].name for key in source.keys()}


def _expert_layers(weight_map: dict[str, str]) -> dict[int, dict[str, str]]:
    layers: dict[int, dict[str, str]] = defaultdict(dict)
    for key in weight_map:
        expert_match = _EXPERT_RE.fullmatch(key)
        if expert_match:
            layer, projection = expert_match.groups()
            layers[int(layer)][projection] = key
            continue
        scale_match = _SCALE_RE.fullmatch(key)
        if scale_match:
            layers[int(scale_match.group(1))]["per_expert_scale"] = key

    if not layers:
        raise RuntimeError("No DiffusionGemma dense expert tensors were found.")
    required = {"gate_up_proj", "down_proj", "per_expert_scale"}
    for layer, keys in layers.items():
        missing = required - keys.keys()
        if missing:
            raise RuntimeError(f"Layer {layer} has incomplete dense experts; missing {sorted(missing)}.")
    return dict(layers)


def _copy_nonexpert_shards(
    input_dir: Path,
    output_dir: Path,
    weight_map: dict[str, str],
    excluded_keys: set[str],
) -> tuple[dict[str, str], int]:
    by_file: dict[str, list[str]] = defaultdict(list)
    for key, filename in weight_map.items():
        if key not in excluded_keys and not key.startswith("model.encoder."):
            by_file[filename].append(key)

    output_map: dict[str, str] = {}
    total_size = 0
    for shard_index, (filename, keys) in enumerate(sorted(by_file.items()), start=1):
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(input_dir / filename, framework="pt", device="cpu") as source:
            for key in keys:
                tensor = source.get_tensor(key)
                tensors[key] = tensor
                total_size += tensor.numel() * tensor.element_size()
        output_name = f"model-nonexpert-{shard_index:05d}.safetensors"
        save_file(tensors, output_dir / output_name)
        output_map.update({key: output_name for key in tensors})
        del tensors
    return output_map, total_size


def _open_slices(
    stack: ExitStack,
    input_dir: Path,
    weight_map: dict[str, str],
    keys: dict[str, str],
) -> dict[str, Any]:
    handles = {}
    readers = {}
    for name, key in keys.items():
        filename = weight_map[key]
        if filename not in handles:
            handles[filename] = stack.enter_context(safe_open(input_dir / filename, framework="pt", device="cpu"))
        readers[name] = handles[filename].get_slice(key)
    return readers


def _pack_layer(
    input_dir: Path,
    weight_map: dict[str, str],
    keys: dict[str, str],
    *,
    device: torch.device,
    group_size: int,
    scale_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    with ExitStack() as stack:
        readers = _open_slices(stack, input_dir, weight_map, keys)
        gate_shape = readers["gate_up_proj"].get_shape()
        down_shape = readers["down_proj"].get_shape()
        if len(gate_shape) != 3 or len(down_shape) != 3:
            raise ValueError(f"Expected rank-three expert banks, got gate_up={gate_shape}, down={down_shape}.")
        experts, twice_intermediate, hidden = gate_shape
        if down_shape != [experts, hidden, twice_intermediate // 2]:
            raise ValueError(f"Incompatible gate_up={gate_shape} and down={down_shape} shapes.")

        per_expert_scale = readers["per_expert_scale"][:].to(device=device, dtype=torch.float32)
        w13_packed: list[torch.Tensor] = []
        w2_packed: list[torch.Tensor] = []
        w13_scales: list[torch.Tensor] = []
        w2_scales: list[torch.Tensor] = []
        for expert in range(experts):
            gate_up = readers["gate_up_proj"][expert].to(device=device).transpose(0, 1).contiguous()
            down = readers["down_proj"][expert].to(device=device).transpose(0, 1).contiguous()
            down = down * per_expert_scale[expert]
            packed, scales = pack_marlin_weight(gate_up, group_size)
            w13_packed.append(packed.cpu())
            w13_scales.append(scales.to(device="cpu", dtype=scale_dtype))
            packed, scales = pack_marlin_weight(down, group_size)
            w2_packed.append(packed.cpu())
            w2_scales.append(scales.to(device="cpu", dtype=scale_dtype))
            del gate_up, down, packed, scales

    return {
        "w13_packed": torch.stack(w13_packed),
        "w2_packed": torch.stack(w2_packed),
        "w13_scales": torch.stack(w13_scales),
        "w2_scales": torch.stack(w2_scales),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_geometry(
    input_dir: Path,
    weight_map: dict[str, str],
    layers: dict[int, dict[str, str]],
) -> tuple[int, int, int]:
    first_layer = min(layers)
    with ExitStack() as stack:
        readers = _open_slices(stack, input_dir, weight_map, layers[first_layer])
        gate_shape = readers["gate_up_proj"].get_shape()
        down_shape = readers["down_proj"].get_shape()
    if len(gate_shape) != 3 or len(down_shape) != 3:
        raise ValueError(f"Expected rank-three expert banks, got gate_up={gate_shape}, down={down_shape}.")
    experts, twice_intermediate, hidden = gate_shape
    intermediate = twice_intermediate // 2
    if twice_intermediate % 2 or down_shape != [experts, hidden, intermediate]:
        raise ValueError(f"Incompatible gate_up={gate_shape} and down={down_shape} shapes.")
    return experts, hidden, intermediate


def _write_validation_manifest(
    input_dir: Path,
    output_dir: Path,
    *,
    config: FrozenInt4ExpertsConfig,
) -> None:
    """Validate a completed staging tree and atomically write its provenance manifest."""
    weight_map = _source_weight_map(input_dir)
    layers = _expert_layers(weight_map)
    experts, hidden, intermediate = _source_geometry(input_dir, weight_map, layers)
    expected_shapes = config.expected_buffer_shapes(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
    )

    source_config_path = input_dir / "config.json"
    if source_config_path.exists():
        with source_config_path.open(encoding="utf-8") as stream:
            source_config = json.load(stream)
        text_config = source_config.get("text_config", source_config)
        configured_layers = text_config.get("num_hidden_layers")
        if configured_layers is not None and configured_layers != len(layers):
            raise RuntimeError(
                f"Source config declares {configured_layers} layers, but expert tensors cover {len(layers)}."
            )
    expected_layer_ids = list(range(len(layers)))
    if sorted(layers) != expected_layer_ids:
        raise RuntimeError(f"Source expert layer IDs must be contiguous {expected_layer_ids}, got {sorted(layers)}.")

    index_path = output_dir / "model.safetensors.index.json"
    with index_path.open(encoding="utf-8") as stream:
        index = json.load(stream)
    output_map = dict(index["weight_map"])
    expected_packed_keys = {
        f"model.layers.{layer}.moe.experts.{buffer_name}"
        for layer in expected_layer_ids
        for buffer_name in expected_shapes
    }
    observed_packed_keys = {key for key in output_map if _PACKED_OUTPUT_RE.fullmatch(key)}
    if observed_packed_keys != expected_packed_keys:
        missing = sorted(expected_packed_keys - observed_packed_keys)
        unexpected = sorted(observed_packed_keys - expected_packed_keys)
        raise RuntimeError(f"Packed output key coverage mismatch: missing={missing}, unexpected={unexpected}.")

    forbidden_key_counts = {
        "dense_experts": sum(
            key.endswith(".experts.gate_up_proj") or key.endswith(".experts.down_proj") for key in output_map
        ),
        "per_expert_scale": sum(key.endswith(".router.per_expert_scale") for key in output_map),
        "encoder": sum(key.startswith("model.encoder.") for key in output_map),
    }
    if any(forbidden_key_counts.values()):
        raise RuntimeError(f"Forbidden tensors survived conversion: {forbidden_key_counts}.")

    keys_by_file: dict[str, set[str]] = defaultdict(set)
    for key, filename in output_map.items():
        if Path(filename).name != filename:
            raise RuntimeError(f"Index filename must be a basename, got {filename!r}.")
        keys_by_file[filename].add(key)

    dtype_counts: dict[str, int] = defaultdict(int)
    packed_buffers = {
        name: {
            "count": 0,
            "dtype": "I32" if name.endswith("_packed") else "BF16",
            "shape": list(shape),
        }
        for name, shape in expected_shapes.items()
    }
    indexed_tensor_bytes = 0
    for filename, expected_keys in sorted(keys_by_file.items()):
        shard_path = output_dir / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Index references missing shard {shard_path}.")
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            actual_keys = set(shard.keys())
            if actual_keys != expected_keys:
                raise RuntimeError(
                    f"Index/shard key mismatch for {filename}: "
                    f"missing={sorted(expected_keys - actual_keys)}, unexpected={sorted(actual_keys - expected_keys)}."
                )
            for key in sorted(actual_keys):
                tensor_slice = shard.get_slice(key)
                shape = tensor_slice.get_shape()
                dtype = str(tensor_slice.get_dtype())
                if dtype not in _DTYPE_BYTES:
                    raise TypeError(f"Unsupported safetensors dtype {dtype!r} for {key}.")
                dtype_counts[dtype] += 1
                indexed_tensor_bytes += math.prod(shape) * _DTYPE_BYTES[dtype]
                packed_match = _PACKED_OUTPUT_RE.fullmatch(key)
                if packed_match is None:
                    continue
                _, buffer_name = packed_match.groups()
                expected_dtype = packed_buffers[buffer_name]["dtype"]
                expected_shape = packed_buffers[buffer_name]["shape"]
                if dtype != expected_dtype or shape != expected_shape:
                    raise RuntimeError(
                        f"Invalid packed tensor {key}: dtype={dtype}, shape={shape}; "
                        f"expected dtype={expected_dtype}, shape={expected_shape}."
                    )
                packed_buffers[buffer_name]["count"] += 1

    expected_count_per_buffer = len(layers)
    for buffer_name, validation in packed_buffers.items():
        if validation["count"] != expected_count_per_buffer:
            raise RuntimeError(
                f"Expected {expected_count_per_buffer} {buffer_name} tensors, got {validation['count']}."
            )
    metadata_total_size = int(index.get("metadata", {}).get("total_size", -1))
    if indexed_tensor_bytes != metadata_total_size:
        raise RuntimeError(
            f"Index total_size={metadata_total_size} does not match tensor metadata bytes={indexed_tensor_bytes}."
        )

    copied_sidecars = []
    for filename in _SIDECAR_FILENAMES:
        source = input_dir / filename
        if not source.exists():
            continue
        destination = output_dir / filename
        if not destination.is_file():
            raise FileNotFoundError(f"Required checkpoint sidecar was not copied: {destination}.")
        source_sha256 = _sha256_file(source)
        destination_sha256 = _sha256_file(destination)
        if source_sha256 != destination_sha256:
            raise RuntimeError(f"Checkpoint sidecar hash mismatch for {filename}.")
        copied_sidecars.append(filename)

    manifest_name = "validation_manifest.json"
    artifact_paths = sorted(path for path in output_dir.iterdir() if path.is_file() and path.name != manifest_name)
    file_entries = {path.name: {"bytes": path.stat().st_size, "sha256": _sha256_file(path)} for path in artifact_paths}
    source_index_path = input_dir / "model.safetensors.index.json"
    manifest = {
        "manifest_version": 1,
        "source": {
            "path": str(input_dir.resolve()),
            "snapshot": input_dir.name,
            "weight_index_sha256": _sha256_file(source_index_path) if source_index_path.exists() else None,
            "indexed_tensor_count": len(weight_map),
        },
        "converter": {
            "tool": "tools/quantize_diffusion_gemma_experts.py",
            "atomic_publish": True,
            "packed_experts": config.to_dict(),
            "copied_sidecars": copied_sidecars,
        },
        "key_counts": {
            "total": len(output_map),
            "packed": len(observed_packed_keys),
            "nonexpert": len(output_map) - len(observed_packed_keys),
            "packed_layers": len(layers),
            "packed_buffers_per_layer": len(expected_shapes),
        },
        "tensor_validation": {
            "status": "passed",
            "dtype_counts": dict(sorted(dtype_counts.items())),
            "packed_buffers": packed_buffers,
            "forbidden_key_counts": forbidden_key_counts,
        },
        "bytes": {
            "indexed_tensors": indexed_tensor_bytes,
            "index_metadata_total_size": metadata_total_size,
            "artifact_files_excluding_manifest": sum(entry["bytes"] for entry in file_entries.values()),
        },
        "files": {
            "hash_scope": "all regular artifact files except validation_manifest.json",
            "count": len(file_entries),
            "entries": file_entries,
        },
    }
    manifest_path = output_dir / manifest_name
    temporary_path = output_dir / f".{manifest_name}.tmp"
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, manifest_path)
        directory_fd = os.open(output_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _convert_checkpoint_contents(
    input_dir: Path,
    output_dir: Path,
    *,
    config: FrozenInt4ExpertsConfig,
    device: str,
) -> None:
    """Write a complete packed checkpoint into an empty staging directory."""
    weight_map = _source_weight_map(input_dir)
    layers = _expert_layers(weight_map)
    excluded_keys = {key for layer_keys in layers.values() for key in layer_keys.values()}
    output_map, total_size = _copy_nonexpert_shards(input_dir, output_dir, weight_map, excluded_keys)

    pack_device = torch.device(device)
    for layer, keys in sorted(layers.items()):
        packed = _pack_layer(
            input_dir,
            weight_map,
            keys,
            device=pack_device,
            group_size=config.group_size,
            scale_dtype=config.torch_scale_dtype,
        )
        prefix = f"model.layers.{layer}.moe.experts"
        tensors = {f"{prefix}.{name}": tensor for name, tensor in packed.items()}
        output_name = f"model-packed-experts-layer-{layer:05d}.safetensors"
        save_file(tensors, output_dir / output_name)
        for key, tensor in tensors.items():
            output_map[key] = output_name
            total_size += tensor.numel() * tensor.element_size()

    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as stream:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": output_map}, stream, indent=2, sort_keys=True)
        stream.write("\n")
    with (output_dir / "packed_experts_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config.to_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")

    for filename in _SIDECAR_FILENAMES:
        source = input_dir / filename
        if source.exists():
            shutil.copy2(source, output_dir / filename)

    _write_validation_manifest(input_dir, output_dir, config=config)


def convert_checkpoint(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    group_size: int = 64,
    scale_dtype: str = "bfloat16",
) -> None:
    """Atomically convert dense HF experts to native packed expert buffers."""
    config = FrozenInt4ExpertsConfig(group_size=group_size, scale_dtype=scale_dtype)
    input_dir = input_dir.resolve()
    destination = output_dir.resolve()
    if input_dir == destination:
        raise ValueError("input_dir and output_dir must be different.")
    if destination.exists():
        raise FileExistsError(f"output_dir already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        _convert_checkpoint_contents(input_dir, staging, config=config, device=device)
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    """Run the command-line converter."""
    args = _parse_args()
    convert_checkpoint(
        args.input_dir,
        args.output_dir,
        device=args.device,
        group_size=args.group_size,
        scale_dtype=args.scale_dtype,
    )


if __name__ == "__main__":
    main()
