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

"""Stream an official Qwen3-MoE checkpoint into native Marlin INT4 experts.

The converter never assembles a dense expert bank. It holds only the source
shards needed by the current layer and quantizes one expert at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from packed_moe import pack_marlin_weight
from nemo_automodel.components.models.qwen3_moe.packed_experts import (
    Qwen3FrozenInt4ExpertsConfig,
)

DEFAULT_REPO_ID = "Qwen/Qwen3-30B-A3B"
DEFAULT_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
_FULL_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_EXPERT_RE = re.compile(
    r"model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>gate_proj|up_proj|down_proj)\.weight"
)
_PACKED_RE = re.compile(
    r"model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<buffer>w13_packed|w2_packed|w13_scales|w2_scales)"
)
_OPTIONAL_SIDECARS = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
)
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
FetchShard = Callable[[str], Path]
ReleaseShard = Callable[[str, Path], None]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Destination packed checkpoint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input-dir",
        type=Path,
        help="Existing complete local HF snapshot; no hub downloads or source deletion",
    )
    source.add_argument(
        "--repo-id",
        help=f"Hub repository to stream (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument("--revision", help=f"Hub commit SHA (default: {DEFAULT_REVISION})")
    parser.add_argument("--device", default="cpu", help="Packing device, for example cpu or cuda")
    parser.add_argument("--download-dir", type=Path, default=None, help="Temporary sequential-download directory")
    return parser


def _parse_args() -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args()
    if args.input_dir is not None and args.download_dir is not None:
        parser.error("--download-dir cannot be used with --input-dir")
    if args.input_dir is not None and args.revision is not None:
        parser.error("--revision cannot be used with --input-dir; local provenance is recorded from the snapshot")
    return args


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _moe_layer_ids(config: dict[str, Any]) -> list[int]:
    num_layers = int(config["num_hidden_layers"])
    num_experts = int(config["num_experts"])
    sparse_step = int(config.get("decoder_sparse_step", 1))
    mlp_only = set(config.get("mlp_only_layers", []))
    return [
        layer
        for layer in range(num_layers)
        if layer not in mlp_only and num_experts > 0 and (layer + 1) % sparse_step == 0
    ]


def _validate_source(
    config: dict[str, Any],
    weight_map: dict[str, str],
) -> tuple[dict[int, dict[int, dict[str, str]]], dict[str, Any]]:
    if config.get("model_type") != "qwen3_moe":
        raise ValueError(f"Expected model_type='qwen3_moe', got {config.get('model_type')!r}.")
    hidden = int(config["hidden_size"])
    intermediate = int(config["moe_intermediate_size"])
    experts = int(config["num_experts"])
    top_k = int(config["num_experts_per_tok"])
    packed_config = Qwen3FrozenInt4ExpertsConfig()
    packed_config.validate_geometry(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
    )

    observed: dict[int, dict[int, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for key in weight_map:
        match = _EXPERT_RE.fullmatch(key)
        if match is None:
            continue
        layer = int(match.group("layer"))
        expert = int(match.group("expert"))
        projection = match.group("projection")
        if projection in observed[layer][expert]:
            raise RuntimeError(f"Duplicate source projection for layer={layer}, expert={expert}, {projection}.")
        observed[layer][expert][projection] = key

    expected_layers = _moe_layer_ids(config)
    if set(observed) != set(expected_layers):
        raise RuntimeError(
            "Source MoE layer coverage mismatch: "
            f"missing={sorted(set(expected_layers) - set(observed))}, "
            f"unexpected={sorted(set(observed) - set(expected_layers))}."
        )
    required_projections = {"gate_proj", "up_proj", "down_proj"}
    for layer in expected_layers:
        if set(observed[layer]) != set(range(experts)):
            raise RuntimeError(
                f"Layer {layer} expert coverage mismatch; expected 0..{experts - 1}, "
                f"got {sorted(observed[layer])}."
            )
        for expert in range(experts):
            missing = required_projections - observed[layer][expert].keys()
            if missing:
                raise RuntimeError(f"Layer {layer} expert {expert} is missing {sorted(missing)}.")

    geometry = {
        "hidden_size": hidden,
        "moe_intermediate_size": intermediate,
        "num_experts": experts,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "moe_layer_ids": expected_layers,
    }
    return {layer: dict(experts_) for layer, experts_ in observed.items()}, geometry


def _validate_projection_shapes(
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    layer: int,
    expert: int,
) -> None:
    expected_gate = (intermediate, hidden)
    expected_down = (hidden, intermediate)
    if tuple(gate.shape) != expected_gate or tuple(up.shape) != expected_gate:
        raise ValueError(
            f"Layer {layer} expert {expert} gate/up shapes must both be {expected_gate}; "
            f"got {tuple(gate.shape)} and {tuple(up.shape)}."
        )
    if tuple(down.shape) != expected_down:
        raise ValueError(
            f"Layer {layer} expert {expert} down shape must be {expected_down}; got {tuple(down.shape)}."
        )


def _pack_layer(
    layer: int,
    expert_keys: dict[int, dict[str, str]],
    weight_map: dict[str, str],
    shard_paths: dict[str, Path],
    *,
    hidden: int,
    intermediate: int,
    device: torch.device,
    packed_config: Qwen3FrozenInt4ExpertsConfig,
) -> dict[str, torch.Tensor]:
    handles: dict[str, Any] = {}
    w13_packed: list[torch.Tensor] = []
    w2_packed: list[torch.Tensor] = []
    w13_scales: list[torch.Tensor] = []
    w2_scales: list[torch.Tensor] = []
    with ExitStack() as stack:
        required_filenames = {
            weight_map[key] for projections in expert_keys.values() for key in projections.values()
        }
        for filename in sorted(required_filenames):
            handles[filename] = stack.enter_context(safe_open(shard_paths[filename], framework="pt", device="cpu"))

        for expert in sorted(expert_keys):
            projections = expert_keys[expert]

            def load(projection: str) -> torch.Tensor:
                key = projections[projection]
                return handles[weight_map[key]].get_tensor(key)

            gate = load("gate_proj")
            up = load("up_proj")
            down = load("down_proj")
            _validate_projection_shapes(
                gate,
                up,
                down,
                hidden=hidden,
                intermediate=intermediate,
                layer=layer,
                expert=expert,
            )

            # HF stores [out, in]. The kernel consumes logical matrices
            # [H, 2I] and [I, H], with the fused order exactly [gate, up].
            gate_up_logical = torch.cat((gate, up), dim=0).transpose(0, 1).contiguous().to(device)
            down_logical = down.transpose(0, 1).contiguous().to(device)
            packed, scales = pack_marlin_weight(gate_up_logical, packed_config.group_size)
            w13_packed.append(packed.cpu())
            w13_scales.append(scales.to(device="cpu", dtype=packed_config.torch_scale_dtype))
            packed, scales = pack_marlin_weight(down_logical, packed_config.group_size)
            w2_packed.append(packed.cpu())
            w2_scales.append(scales.to(device="cpu", dtype=packed_config.torch_scale_dtype))
            del gate, up, down, gate_up_logical, down_logical, packed, scales

    return {
        "w13_packed": torch.stack(w13_packed),
        "w2_packed": torch.stack(w2_packed),
        "w13_scales": torch.stack(w13_scales),
        "w2_scales": torch.stack(w2_scales),
    }


def _copy_nonexpert_shard(
    source_path: Path,
    keys: list[str],
    output_dir: Path,
    output_map: dict[str, str],
) -> int:
    if not keys:
        return 0
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(source_path, framework="pt", device="cpu") as source:
        for key in keys:
            tensors[key] = source.get_tensor(key)
    output_number = len({name for name in output_map.values() if "nonexpert" in name}) + 1
    output_name = f"model-nonexpert-{output_number:05d}.safetensors"
    save_file(tensors, output_dir / output_name)
    output_map.update({key: output_name for key in tensors})
    copied_bytes = sum(_tensor_nbytes(tensor) for tensor in tensors.values())
    del tensors
    return copied_bytes


def _convert_streaming(
    *,
    source_config: dict[str, Any],
    weight_map: dict[str, str],
    fetch_shard: FetchShard,
    release_shard: ReleaseShard,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    expert_layers, geometry = _validate_source(source_config, weight_map)
    packed_config = Qwen3FrozenInt4ExpertsConfig()
    expert_key_set = {
        key for experts in expert_layers.values() for projections in experts.values() for key in projections.values()
    }
    nonexpert_by_shard: dict[str, list[str]] = defaultdict(list)
    for key, filename in weight_map.items():
        if key not in expert_key_set:
            nonexpert_by_shard[filename].append(key)

    layer_shards = {
        layer: {
            weight_map[key]
            for projections in expert_layers[layer].values()
            for key in projections.values()
        }
        for layer in expert_layers
    }
    last_layer_for_shard = {
        filename: max(layer for layer, filenames in layer_shards.items() if filename in filenames)
        for filename in {name for names in layer_shards.values() for name in names}
    }
    output_map: dict[str, str] = {}
    resident: dict[str, Path] = {}
    copied_shards: set[str] = set()
    nonexpert_bytes = 0
    packed_bytes = 0
    total_layers = len(expert_layers)
    print(
        "Packing "
        f"{total_layers} MoE layers, {geometry['num_experts']} experts/layer, "
        f"H={geometry['hidden_size']}, I={geometry['moe_intermediate_size']}.",
        file=sys.stderr,
        flush=True,
    )

    def ensure_shard(filename: str) -> Path:
        nonlocal nonexpert_bytes
        if filename not in resident:
            resident[filename] = fetch_shard(filename)
        if filename not in copied_shards:
            nonexpert_bytes += _copy_nonexpert_shard(
                resident[filename],
                sorted(nonexpert_by_shard.get(filename, [])),
                output_dir,
                output_map,
            )
            copied_shards.add(filename)
        return resident[filename]

    for layer_number, layer in enumerate(sorted(expert_layers), start=1):
        for filename in sorted(layer_shards[layer]):
            ensure_shard(filename)
        packed = _pack_layer(
            layer,
            expert_layers[layer],
            weight_map,
            resident,
            hidden=geometry["hidden_size"],
            intermediate=geometry["moe_intermediate_size"],
            device=device,
            packed_config=packed_config,
        )
        output_name = f"model-packed-experts-{layer:05d}.safetensors"
        native = {f"model.layers.{layer}.mlp.experts.{name}": tensor for name, tensor in packed.items()}
        save_file(native, output_dir / output_name)
        output_map.update({key: output_name for key in native})
        packed_bytes += sum(_tensor_nbytes(tensor) for tensor in native.values())
        del packed, native
        print(f"Packed layer {layer} ({layer_number}/{total_layers}).", file=sys.stderr, flush=True)

        for filename in sorted(layer_shards[layer]):
            if last_layer_for_shard[filename] == layer:
                path = resident.pop(filename)
                release_shard(filename, path)

    # A checkpoint may have a shard containing only embeddings/trunk tensors.
    for filename in sorted(set(weight_map.values()) - copied_shards):
        path = ensure_shard(filename)
        resident.pop(filename, None)
        release_shard(filename, path)

    total_size = nonexpert_bytes + packed_bytes
    _write_json(
        output_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(output_map.items()))},
    )
    return {
        "packed_config": packed_config,
        "geometry": geometry,
        "output_map": output_map,
        "nonexpert_bytes": nonexpert_bytes,
        "packed_bytes": packed_bytes,
    }


def _copy_and_patch_config(
    source_config: dict[str, Any],
    output_dir: Path,
    packed_config: Qwen3FrozenInt4ExpertsConfig,
) -> None:
    output_config = dict(source_config)
    output_config["packed_experts"] = packed_config.to_dict()
    _write_json(output_dir / "config.json", output_config)
    _write_json(output_dir / "packed_experts_config.json", packed_config.to_dict())


def validate_packed_checkpoint(
    output_dir: Path,
    *,
    source_identity: dict[str, Any],
    source_index_sha256: str,
) -> dict[str, Any]:
    """Validate output coverage, ABI geometry, bytes, and provenance."""
    config = _load_json(output_dir / "config.json")
    packed_config = Qwen3FrozenInt4ExpertsConfig.from_dict(config["packed_experts"])
    index_path = output_dir / "model.safetensors.index.json"
    index = _load_json(index_path)
    weight_map = dict(index["weight_map"])
    expected_layers = _moe_layer_ids(config)
    expected_shapes = packed_config.expected_buffer_shapes(
        hidden_size=int(config["hidden_size"]),
        intermediate_size=int(config["moe_intermediate_size"]),
        num_experts=int(config["num_experts"]),
    )
    expected_packed = {
        f"model.layers.{layer}.mlp.experts.{name}"
        for layer in expected_layers
        for name in expected_shapes
    }
    observed_packed = {key for key in weight_map if _PACKED_RE.fullmatch(key)}
    if observed_packed != expected_packed:
        raise RuntimeError(
            "Packed output key coverage mismatch: "
            f"missing={sorted(expected_packed - observed_packed)}, "
            f"unexpected={sorted(observed_packed - expected_packed)}."
        )
    forbidden_dense = [key for key in weight_map if _EXPERT_RE.fullmatch(key)]
    if forbidden_dense:
        raise RuntimeError(f"Dense expert tensors survived conversion: {forbidden_dense[:3]}.")

    by_file: dict[str, set[str]] = defaultdict(set)
    for key, filename in weight_map.items():
        if Path(filename).name != filename:
            raise RuntimeError(f"Index filename must be a basename, got {filename!r}.")
        by_file[filename].add(key)

    tensor_bytes = 0
    dtype_counts: dict[str, int] = defaultdict(int)
    for filename, expected_keys in sorted(by_file.items()):
        shard_path = output_dir / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Index references missing shard {filename}.")
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            actual_keys = set(shard.keys())
            if actual_keys != expected_keys:
                raise RuntimeError(
                    f"Index/shard mismatch for {filename}: "
                    f"missing={sorted(expected_keys - actual_keys)}, "
                    f"unexpected={sorted(actual_keys - expected_keys)}."
                )
            for key in sorted(actual_keys):
                tensor_slice = shard.get_slice(key)
                shape = tensor_slice.get_shape()
                dtype = str(tensor_slice.get_dtype())
                if dtype not in _DTYPE_BYTES:
                    raise TypeError(f"Unsupported safetensors dtype {dtype!r} for {key}.")
                tensor_bytes += math.prod(shape) * _DTYPE_BYTES[dtype]
                dtype_counts[dtype] += 1
                match = _PACKED_RE.fullmatch(key)
                if match is None:
                    continue
                name = match.group("buffer")
                expected_dtype = "I32" if name.endswith("_packed") else "BF16"
                if shape != list(expected_shapes[name]) or dtype != expected_dtype:
                    raise RuntimeError(
                        f"Invalid packed tensor {key}: dtype={dtype}, shape={shape}; "
                        f"expected dtype={expected_dtype}, shape={list(expected_shapes[name])}."
                    )

    indexed_size = int(index.get("metadata", {}).get("total_size", -1))
    if indexed_size != tensor_bytes:
        raise RuntimeError(f"Index total_size={indexed_size} does not match tensor bytes={tensor_bytes}.")

    artifact_paths = sorted(
        path for path in output_dir.iterdir() if path.is_file() and path.name != "validation_manifest.json"
    )
    files = {path.name: {"bytes": path.stat().st_size, "sha256": _sha256_file(path)} for path in artifact_paths}
    manifest = {
        "schema": "nemo_automodel.qwen3_moe_packed_experts.v1",
        "manifest_version": 1,
        "source": {
            **source_identity,
            "weight_index_sha256": source_index_sha256,
        },
        "converter": {
            "tool": "tools/pack_qwen3_moe_experts.py",
            "atomic_publish": True,
            "streaming": True,
            "expert_order": {"w13": ["gate_proj", "up_proj"], "w2": "down_proj"},
            "packed_experts": packed_config.to_dict(),
        },
        "geometry": {
            "hidden_size": int(config["hidden_size"]),
            "moe_intermediate_size": int(config["moe_intermediate_size"]),
            "num_experts": int(config["num_experts"]),
            "num_experts_per_tok": int(config["num_experts_per_tok"]),
            "moe_layer_ids": expected_layers,
        },
        "key_counts": {
            "total": len(weight_map),
            "packed": len(observed_packed),
            "nonexpert": len(weight_map) - len(observed_packed),
            "forbidden_dense_experts": len(forbidden_dense),
        },
        "tensor_validation": {
            "status": "passed",
            "dtype_counts": dict(sorted(dtype_counts.items())),
            "indexed_tensor_bytes": tensor_bytes,
        },
        "files": {
            "hash_scope": "all regular artifact files except validation_manifest.json",
            "count": len(files),
            "entries": files,
        },
    }
    _write_json(output_dir / "validation_manifest.json", manifest)
    return manifest


def _atomic_convert(
    output_dir: Path,
    conversion: Callable[[Path], tuple[dict[str, Any], str]],
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        source_identity, index_sha256 = conversion(staging)
        manifest = validate_packed_checkpoint(
            staging,
            source_identity=source_identity,
            source_index_sha256=index_sha256,
        )
        os.replace(staging, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def pack_local_snapshot(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str | torch.device = "cpu",
    source_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack an already-local indexed HF snapshot, primarily for offline use/tests."""
    input_dir = input_dir.resolve()
    index_path = input_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing source index: {index_path}")
    source_config = _load_json(input_dir / "config.json")
    weight_map = dict(_load_json(index_path)["weight_map"])
    identity = {
        "repo_id": None,
        "requested_revision": None,
        "resolved_commit": None,
        "local_path": str(input_dir),
    }
    if source_identity is not None:
        identity.update(source_identity)
    identity["source_config_sha256"] = _sha256_file(input_dir / "config.json")

    def conversion(staging: Path) -> tuple[dict[str, Any], str]:
        _convert_streaming(
            source_config=source_config,
            weight_map=weight_map,
            fetch_shard=lambda filename: input_dir / filename,
            release_shard=lambda filename, path: None,
            output_dir=staging,
            device=torch.device(device),
        )
        packed_config = Qwen3FrozenInt4ExpertsConfig()
        _copy_and_patch_config(source_config, staging, packed_config)
        for filename in _OPTIONAL_SIDECARS:
            source = input_dir / filename
            if source.is_file():
                shutil.copy2(source, staging / filename)
        return identity, _sha256_file(index_path)

    return _atomic_convert(output_dir, conversion)


def pack_hub_checkpoint(
    repo_id: str,
    revision: str,
    output_dir: Path,
    *,
    device: str | torch.device = "cpu",
    download_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve an immutable HF commit and stream-pack its expert shards."""
    if _FULL_COMMIT_RE.fullmatch(revision) is None:
        raise ValueError("revision must be a full lowercase 40-character commit SHA.")
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    resolved = HfApi().model_info(repo_id, revision=revision, files_metadata=False).sha
    if resolved != revision:
        raise RuntimeError(f"Requested revision {revision} resolved to unexpected commit {resolved}.")
    identity = {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit": resolved,
    }

    download_parent = download_dir.resolve() if download_dir is not None else None
    if download_parent is not None:
        download_parent.mkdir(parents=True, exist_ok=True)
    download_root = Path(tempfile.mkdtemp(prefix="qwen3-pack-download-", dir=download_parent))

    def download(filename: str) -> Path:
        return Path(hf_hub_download(repo_id, filename, revision=resolved, local_dir=download_root))

    try:
        config_path = download("config.json")
        index_path = download("model.safetensors.index.json")
        source_config = _load_json(config_path)
        weight_map = dict(_load_json(index_path)["weight_map"])
        source_index_sha256 = _sha256_file(index_path)
        identity["source_config_sha256"] = _sha256_file(config_path)

        def conversion(staging: Path) -> tuple[dict[str, Any], str]:
            def release(filename: str, path: Path) -> None:
                path.unlink(missing_ok=True)

            _convert_streaming(
                source_config=source_config,
                weight_map=weight_map,
                fetch_shard=download,
                release_shard=release,
                output_dir=staging,
                device=torch.device(device),
            )
            packed_config = Qwen3FrozenInt4ExpertsConfig()
            _copy_and_patch_config(source_config, staging, packed_config)
            for filename in _OPTIONAL_SIDECARS:
                try:
                    source = download(filename)
                except EntryNotFoundError:
                    continue
                shutil.copy2(source, staging / filename)
                source.unlink(missing_ok=True)
            return identity, source_index_sha256

        return _atomic_convert(output_dir, conversion)
    finally:
        shutil.rmtree(download_root, ignore_errors=True)


def main() -> None:
    """CLI entry point."""
    args = _parse_args()
    if args.input_dir is not None:
        manifest = pack_local_snapshot(args.input_dir, args.output_dir, device=args.device)
    else:
        manifest = pack_hub_checkpoint(
            args.repo_id or DEFAULT_REPO_ID,
            args.revision or DEFAULT_REVISION,
            args.output_dir,
            device=args.device,
            download_dir=args.download_dir,
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
