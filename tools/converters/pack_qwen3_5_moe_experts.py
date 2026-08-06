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

"""Stream Qwen3.5/3.6 grouped routed experts into signed group-64 W4.

The converter is intentionally specific to the official grouped Qwen3.6
layout.  It preserves the vision tower, dense shared experts, routers, hybrid
attention trunk, embeddings, LM head, and non-expert MTP tensors.  Only these
aggregated routed banks are replaced:

* ``model.language_model.layers.L.mlp.experts.{gate_up_proj,down_proj}``
* ``mtp.layers.L.mlp.experts.{gate_up_proj,down_proj}``

It slices and packs one expert at a time, so a dense routed bank is never
assembled in process.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from packed_moe import pack_marlin_weight
from nemo_automodel.components.models.qwen3_5_moe.packed_experts import (
    Qwen3_5FrozenInt4ExpertsConfig,
)

DEFAULT_REPO_ID = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"
MANIFEST_SCHEMA = "nemo_automodel.qwen3_5_moe_packed_experts.v1"
_FULL_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_DECODER_EXPERT_RE = re.compile(
    r"model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<projection>gate_up_proj|down_proj)"
)
_MTP_EXPERT_RE = re.compile(
    r"mtp\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<projection>gate_up_proj|down_proj)"
)
_SPLIT_EXPERT_RE = re.compile(
    r"(?:model\.language_model\.layers\.\d+|mtp\.layers\.\d+)\.mlp\.experts\."
    r"\d+\.(?:gate_proj|up_proj|down_proj)\.weight"
)
_PACKED_RE = re.compile(
    r"(?P<prefix>(?:model\.language_model\.layers|mtp\.layers)\.(?P<layer>\d+)"
    r"\.mlp\.experts)\."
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
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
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


@dataclass(frozen=True, order=True)
class ExpertSite:
    """One grouped routed-expert bank in decoder or MTP state."""

    component_order: int
    layer: int

    @classmethod
    def decoder(cls, layer: int) -> "ExpertSite":
        return cls(0, layer)

    @classmethod
    def mtp(cls, layer: int) -> "ExpertSite":
        return cls(1, layer)

    @property
    def component(self) -> str:
        return "decoder" if self.component_order == 0 else "mtp"

    @property
    def prefix(self) -> str:
        if self.component == "decoder":
            return f"model.language_model.layers.{self.layer}.mlp.experts"
        return f"mtp.layers.{self.layer}.mlp.experts"

    @property
    def output_label(self) -> str:
        return f"{self.component}-{self.layer:05d}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Destination packed checkpoint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input-dir", type=Path, help="Complete local indexed HF snapshot"
    )
    source.add_argument(
        "--repo-id", help=f"Hub repository to stream (default: {DEFAULT_REPO_ID})"
    )
    parser.add_argument(
        "--revision", help=f"Full Hub commit (default: {DEFAULT_REVISION})"
    )
    parser.add_argument(
        "--device", default="cpu", help="Packing device, for example cpu or cuda"
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Temporary sequential-download directory",
    )
    return parser


def _parse_args() -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args()
    if args.input_dir is not None and args.download_dir is not None:
        parser.error("--download-dir cannot be used with --input-dir")
    if args.input_dir is not None and args.revision is not None:
        parser.error("--revision cannot be used with --input-dir")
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
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object.")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("model_type") != "qwen3_5_moe":
        raise ValueError(
            f"Expected model_type='qwen3_5_moe', got {config.get('model_type')!r}."
        )
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Qwen3.5/3.6 MoE config must contain a text_config object.")
    if text.get("model_type") not in {"qwen3_5_moe_text", "qwen3_5_moe"}:
        raise ValueError(
            f"Unexpected text_config.model_type={text.get('model_type')!r}."
        )
    return text


def _expected_sites(config: dict[str, Any]) -> list[ExpertSite]:
    text = _text_config(config)
    decoder_layers = int(text["num_hidden_layers"])
    mtp_layers = int(
        text.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers", 0)) or 0
    )
    if decoder_layers <= 0 or mtp_layers < 0:
        raise ValueError(
            "Decoder layer count must be positive and MTP layer count non-negative."
        )
    return [
        *(ExpertSite.decoder(layer) for layer in range(decoder_layers)),
        *(ExpertSite.mtp(layer) for layer in range(mtp_layers)),
    ]


def _match_grouped_expert(key: str) -> tuple[ExpertSite, str] | None:
    match = _DECODER_EXPERT_RE.fullmatch(key)
    if match is not None:
        return ExpertSite.decoder(int(match.group("layer"))), match.group("projection")
    match = _MTP_EXPERT_RE.fullmatch(key)
    if match is not None:
        return ExpertSite.mtp(int(match.group("layer"))), match.group("projection")
    return None


def _geometry(config: dict[str, Any]) -> dict[str, Any]:
    text = _text_config(config)
    hidden = int(text["hidden_size"])
    intermediate = int(text["moe_intermediate_size"])
    experts = int(text["num_experts"])
    top_k = int(text["num_experts_per_tok"])
    packed = Qwen3_5FrozenInt4ExpertsConfig()
    packed.validate_geometry(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
    )
    sites = _expected_sites(config)
    return {
        "hidden_size": hidden,
        "moe_intermediate_size": intermediate,
        "shared_expert_intermediate_size": int(text["shared_expert_intermediate_size"]),
        "num_experts": experts,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": int(text["num_hidden_layers"]),
        "decoder_layer_ids": [
            site.layer for site in sites if site.component == "decoder"
        ],
        "mtp_layer_ids": [site.layer for site in sites if site.component == "mtp"],
    }


def _validate_source(
    config: dict[str, Any],
    weight_map: dict[str, str],
) -> tuple[dict[ExpertSite, dict[str, str]], dict[str, Any]]:
    geometry = _geometry(config)
    split_keys = [key for key in weight_map if _SPLIT_EXPERT_RE.fullmatch(key)]
    if split_keys:
        raise RuntimeError(
            "This converter supports the official grouped Qwen3.6 expert layout, "
            f"not split per-expert tensors. First split key: {split_keys[0]}"
        )

    observed: dict[ExpertSite, dict[str, str]] = defaultdict(dict)
    for key in weight_map:
        matched = _match_grouped_expert(key)
        if matched is None:
            continue
        site, projection = matched
        if projection in observed[site]:
            raise RuntimeError(
                f"Duplicate {site.component} layer {site.layer} {projection}."
            )
        observed[site][projection] = key

    expected = set(_expected_sites(config))
    if set(observed) != expected:
        raise RuntimeError(
            "Grouped routed-expert coverage mismatch: "
            f"missing={[(site.component, site.layer) for site in sorted(expected - set(observed))]}, "
            f"unexpected={[(site.component, site.layer) for site in sorted(set(observed) - expected)]}."
        )
    for site in sorted(expected):
        if set(observed[site]) != {"gate_up_proj", "down_proj"}:
            raise RuntimeError(
                f"{site.component} layer {site.layer} must contain gate_up_proj and down_proj; "
                f"got {sorted(observed[site])}."
            )
    return dict(observed), geometry


def _validate_grouped_shapes(
    gate_up_shape: tuple[int, ...],
    down_shape: tuple[int, ...],
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    site: ExpertSite,
) -> None:
    expected_gate_up = (experts, 2 * intermediate, hidden)
    expected_down = (experts, hidden, intermediate)
    if gate_up_shape != expected_gate_up:
        raise ValueError(
            f"{site.component} layer {site.layer} gate_up_proj has shape {gate_up_shape}; "
            f"expected {expected_gate_up}."
        )
    if down_shape != expected_down:
        raise ValueError(
            f"{site.component} layer {site.layer} down_proj has shape {down_shape}; "
            f"expected {expected_down}."
        )


def _pack_site(
    site: ExpertSite,
    keys: dict[str, str],
    weight_map: dict[str, str],
    shard_paths: dict[str, Path],
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    device: torch.device,
    packed_config: Qwen3_5FrozenInt4ExpertsConfig,
) -> dict[str, torch.Tensor]:
    handles: dict[str, Any] = {}
    w13_packed: list[torch.Tensor] = []
    w2_packed: list[torch.Tensor] = []
    w13_scales: list[torch.Tensor] = []
    w2_scales: list[torch.Tensor] = []
    with ExitStack() as stack:
        for filename in sorted({weight_map[key] for key in keys.values()}):
            handles[filename] = stack.enter_context(
                safe_open(shard_paths[filename], framework="pt", device="cpu")
            )

        gate_key = keys["gate_up_proj"]
        down_key = keys["down_proj"]
        gate_slice = handles[weight_map[gate_key]].get_slice(gate_key)
        down_slice = handles[weight_map[down_key]].get_slice(down_key)
        _validate_grouped_shapes(
            tuple(gate_slice.get_shape()),
            tuple(down_slice.get_shape()),
            experts=experts,
            hidden=hidden,
            intermediate=intermediate,
            site=site,
        )

        for expert in range(experts):
            # HF grouped storage is [E, 2I, H] / [E, H, I].  The fused half
            # order is already [gate, up], exactly matching the kernel ABI.
            gate_up_hf = gate_slice[expert]
            down_hf = down_slice[expert]
            gate_up_logical = gate_up_hf.transpose(0, 1).contiguous().to(device)
            down_logical = down_hf.transpose(0, 1).contiguous().to(device)
            packed, scales = pack_marlin_weight(
                gate_up_logical, packed_config.group_size
            )
            w13_packed.append(packed.cpu())
            w13_scales.append(
                scales.to(device="cpu", dtype=packed_config.torch_scale_dtype)
            )
            packed, scales = pack_marlin_weight(down_logical, packed_config.group_size)
            w2_packed.append(packed.cpu())
            w2_scales.append(
                scales.to(device="cpu", dtype=packed_config.torch_scale_dtype)
            )
            del gate_up_hf, down_hf, gate_up_logical, down_logical, packed, scales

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
    output_number: int,
) -> int:
    if not keys:
        return 0
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(source_path, framework="pt", device="cpu") as source:
        for key in keys:
            tensors[key] = source.get_tensor(key)
    output_name = f"model-nonexpert-{output_number:05d}.safetensors"
    save_file(tensors, output_dir / output_name)
    output_map.update({key: output_name for key in tensors})
    copied_bytes = sum(_tensor_nbytes(tensor) for tensor in tensors.values())
    del tensors
    return copied_bytes


def _convert_streaming(
    *,
    source_config: dict[str, Any],
    source_index: dict[str, Any],
    fetch_shard: FetchShard,
    release_shard: ReleaseShard,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    weight_map = dict(source_index["weight_map"])
    expert_sites, geometry = _validate_source(source_config, weight_map)
    packed_config = Qwen3_5FrozenInt4ExpertsConfig()
    expert_keys = {
        key for projections in expert_sites.values() for key in projections.values()
    }
    nonexpert_by_shard: dict[str, list[str]] = defaultdict(list)
    for key, filename in weight_map.items():
        if key not in expert_keys:
            nonexpert_by_shard[filename].append(key)

    site_shards = {
        site: {weight_map[key] for key in expert_sites[site].values()}
        for site in expert_sites
    }
    last_site_for_shard = {
        filename: max(
            site for site, filenames in site_shards.items() if filename in filenames
        )
        for filename in {name for names in site_shards.values() for name in names}
    }
    output_map: dict[str, str] = {}
    resident: dict[str, Path] = {}
    copied_shards: set[str] = set()
    nonexpert_bytes = 0
    packed_bytes = 0
    nonexpert_output_number = 0
    sites = sorted(expert_sites)
    print(
        f"Packing {len(geometry['decoder_layer_ids'])} decoder and "
        f"{len(geometry['mtp_layer_ids'])} MTP banks, {geometry['num_experts']} experts/bank, "
        f"H={geometry['hidden_size']}, I={geometry['moe_intermediate_size']}.",
        file=sys.stderr,
        flush=True,
    )

    def ensure_shard(filename: str) -> Path:
        nonlocal nonexpert_bytes, nonexpert_output_number
        if filename not in resident:
            resident[filename] = fetch_shard(filename)
        if filename not in copied_shards:
            keys = sorted(nonexpert_by_shard.get(filename, []))
            if keys:
                nonexpert_output_number += 1
                nonexpert_bytes += _copy_nonexpert_shard(
                    resident[filename],
                    keys,
                    output_dir,
                    output_map,
                    nonexpert_output_number,
                )
            copied_shards.add(filename)
        return resident[filename]

    for site_number, site in enumerate(sites, start=1):
        for filename in sorted(site_shards[site]):
            ensure_shard(filename)
        packed = _pack_site(
            site,
            expert_sites[site],
            weight_map,
            resident,
            experts=geometry["num_experts"],
            hidden=geometry["hidden_size"],
            intermediate=geometry["moe_intermediate_size"],
            device=device,
            packed_config=packed_config,
        )
        output_name = f"model-packed-experts-{site.output_label}.safetensors"
        native = {f"{site.prefix}.{name}": tensor for name, tensor in packed.items()}
        save_file(native, output_dir / output_name)
        output_map.update({key: output_name for key in native})
        packed_bytes += sum(_tensor_nbytes(tensor) for tensor in native.values())
        del packed, native
        print(
            f"Packed {site.component} layer {site.layer} ({site_number}/{len(sites)}).",
            file=sys.stderr,
            flush=True,
        )

        for filename in sorted(site_shards[site]):
            if last_site_for_shard[filename] == site:
                path = resident.pop(filename)
                release_shard(filename, path)

    for filename in sorted(set(weight_map.values()) - copied_shards):
        path = ensure_shard(filename)
        resident.pop(filename, None)
        release_shard(filename, path)

    expected_output_keys = (set(weight_map) - expert_keys) | {
        f"{site.prefix}.{name}"
        for site in sites
        for name in ("w13_packed", "w2_packed", "w13_scales", "w2_scales")
    }
    if set(output_map) != expected_output_keys:
        raise RuntimeError(
            "Converted key coverage mismatch: "
            f"missing={sorted(expected_output_keys - set(output_map))[:4]}, "
            f"unexpected={sorted(set(output_map) - expected_output_keys)[:4]}."
        )

    total_size = nonexpert_bytes + packed_bytes
    _write_json(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(output_map.items())),
        },
    )
    source_total = int(source_index.get("metadata", {}).get("total_size", 0))
    return {
        "packed_config": packed_config,
        "geometry": geometry,
        "output_map": output_map,
        "nonexpert_bytes": nonexpert_bytes,
        "packed_bytes": packed_bytes,
        "source_total_bytes": source_total,
        "source_routed_expert_bytes": max(0, source_total - nonexpert_bytes),
    }


def _copy_and_patch_config(
    source_config: dict[str, Any],
    output_dir: Path,
    packed_config: Qwen3_5FrozenInt4ExpertsConfig,
) -> None:
    output_config = json.loads(json.dumps(source_config))
    text = _text_config(output_config)
    text["packed_experts"] = packed_config.to_dict()
    _write_json(output_dir / "config.json", output_config)
    _write_json(
        output_dir / "packed_experts_config.json",
        {
            "scope": "text_config.routed_experts",
            "decoder_and_mtp": True,
            "shared_experts": "preserved_dense",
            "vision_tower": "preserved_dense",
            "abi": packed_config.to_dict(),
        },
    )


def validate_packed_checkpoint(
    output_dir: Path,
    *,
    source_identity: dict[str, Any],
    source_index_sha256: str,
    conversion: dict[str, Any],
) -> dict[str, Any]:
    """Validate key coverage, tensor geometry, preserved components, and bytes."""

    config = _load_json(output_dir / "config.json")
    text = _text_config(config)
    packed_config = Qwen3_5FrozenInt4ExpertsConfig.from_dict(text["packed_experts"])
    index_path = output_dir / "model.safetensors.index.json"
    index = _load_json(index_path)
    weight_map = dict(index["weight_map"])
    geometry = _geometry(config)
    sites = _expected_sites(config)
    expected_shapes = packed_config.expected_buffer_shapes(
        hidden_size=geometry["hidden_size"],
        intermediate_size=geometry["moe_intermediate_size"],
        num_experts=geometry["num_experts"],
    )
    expected_packed = {
        f"{site.prefix}.{name}" for site in sites for name in expected_shapes
    }
    observed_packed = {key for key in weight_map if _PACKED_RE.fullmatch(key)}
    if observed_packed != expected_packed:
        raise RuntimeError(
            "Packed key coverage mismatch: "
            f"missing={sorted(expected_packed - observed_packed)}, "
            f"unexpected={sorted(observed_packed - expected_packed)}."
        )
    forbidden_dense = [
        key
        for key in weight_map
        if _match_grouped_expert(key) is not None or _SPLIT_EXPERT_RE.fullmatch(key)
    ]
    if forbidden_dense:
        raise RuntimeError(
            f"Dense routed experts survived conversion: {forbidden_dense[:3]}."
        )
    vision_keys = [key for key in weight_map if key.startswith("model.visual.")]
    if "vision_config" in config and not vision_keys:
        raise RuntimeError("The full Qwen3.6 artifact lost its vision tower tensors.")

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
                    raise TypeError(
                        f"Unsupported safetensors dtype {dtype!r} for {key}."
                    )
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
        raise RuntimeError(
            f"Index total_size={indexed_size} does not match tensor bytes={tensor_bytes}."
        )
    if indexed_size != conversion["nonexpert_bytes"] + conversion["packed_bytes"]:
        raise RuntimeError(
            "Converter byte accounting does not match the validated tensor index."
        )

    artifact_paths = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "validation_manifest.json"
    )
    files = {
        path.name: {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
        for path in artifact_paths
    }
    headroom = 24 * 1024**3 - tensor_bytes
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "manifest_version": 1,
        "source": {**source_identity, "weight_index_sha256": source_index_sha256},
        "converter": {
            "tool": "tools/pack_qwen3_5_moe_experts.py",
            "atomic_publish": True,
            "streaming": True,
            "source_layout": {
                "gate_up": "[experts, 2*intermediate, hidden]",
                "down": "[experts, hidden, intermediate]",
            },
            "expert_order": {"w13": ["gate", "up"], "w2": "down"},
            "packed_experts": packed_config.to_dict(),
            "scope": "routed decoder and grouped MTP experts only",
        },
        "geometry": geometry,
        "components": {
            "decoder_routed_experts": "packed",
            "mtp_routed_experts": "packed" if geometry["mtp_layer_ids"] else "absent",
            "shared_experts": "preserved_dense",
            "vision_tower": "preserved_dense",
            "vision_tensor_count": len(vision_keys),
        },
        "key_counts": {
            "total": len(weight_map),
            "packed": len(observed_packed),
            "nonexpert": len(weight_map) - len(observed_packed),
            "forbidden_dense_experts": len(forbidden_dense),
        },
        "storage": {
            "source_total_tensor_bytes": conversion["source_total_bytes"],
            "source_routed_expert_tensor_bytes": conversion[
                "source_routed_expert_bytes"
            ],
            "nonexpert_tensor_bytes": conversion["nonexpert_bytes"],
            "packed_routed_expert_tensor_bytes": conversion["packed_bytes"],
            "output_total_tensor_bytes": tensor_bytes,
            "output_total_gib": tensor_bytes / 1024**3,
            "nominal_24gib_headroom_bytes": headroom,
            "nominal_24gib_headroom_gib": headroom / 1024**3,
            "fit_warning": (
                "Artifact bytes are not resident-training peak; a real 24-GiB fit gate is mandatory."
            ),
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
    conversion_fn: Callable[[Path], tuple[dict[str, Any], str, dict[str, Any]]],
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        source_identity, index_sha256, conversion = conversion_fn(staging)
        manifest = validate_packed_checkpoint(
            staging,
            source_identity=source_identity,
            source_index_sha256=index_sha256,
            conversion=conversion,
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
    """Pack a complete local indexed Qwen3.6 snapshot without mutating it."""

    input_dir = input_dir.resolve()
    index_path = input_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing source index: {index_path}")
    source_config = _load_json(input_dir / "config.json")
    source_index = _load_json(index_path)
    identity = {
        "repo_id": None,
        "requested_revision": None,
        "resolved_commit": None,
        "local_path": str(input_dir),
    }
    if source_identity is not None:
        identity.update(source_identity)
    identity["source_config_sha256"] = _sha256_file(input_dir / "config.json")

    def run(staging: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
        conversion = _convert_streaming(
            source_config=source_config,
            source_index=source_index,
            fetch_shard=lambda filename: input_dir / filename,
            release_shard=lambda filename, path: None,
            output_dir=staging,
            device=torch.device(device),
        )
        _copy_and_patch_config(source_config, staging, conversion["packed_config"])
        for filename in _OPTIONAL_SIDECARS:
            source = input_dir / filename
            if source.is_file():
                shutil.copy2(source, staging / filename)
        return identity, _sha256_file(index_path), conversion

    return _atomic_convert(output_dir, run)


def pack_hub_checkpoint(
    repo_id: str,
    revision: str,
    output_dir: Path,
    *,
    device: str | torch.device = "cpu",
    download_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve an immutable Hub commit and stream-pack its grouped experts."""

    if _FULL_COMMIT_RE.fullmatch(revision) is None:
        raise ValueError("revision must be a full lowercase 40-character commit SHA.")
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    resolved = HfApi().model_info(repo_id, revision=revision, files_metadata=False).sha
    if resolved != revision:
        raise RuntimeError(
            f"Requested revision {revision} resolved to unexpected commit {resolved}."
        )
    identity = {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit": resolved,
    }
    download_parent = download_dir.resolve() if download_dir is not None else None
    if download_parent is not None:
        download_parent.mkdir(parents=True, exist_ok=True)
    download_root = Path(
        tempfile.mkdtemp(prefix="qwen3-5-pack-download-", dir=download_parent)
    )

    def download(filename: str) -> Path:
        return Path(
            hf_hub_download(
                repo_id, filename, revision=resolved, local_dir=download_root
            )
        )

    try:
        config_path = download("config.json")
        index_path = download("model.safetensors.index.json")
        source_config = _load_json(config_path)
        source_index = _load_json(index_path)
        source_index_sha256 = _sha256_file(index_path)
        identity["source_config_sha256"] = _sha256_file(config_path)

        def run(staging: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
            conversion = _convert_streaming(
                source_config=source_config,
                source_index=source_index,
                fetch_shard=download,
                release_shard=lambda filename, path: path.unlink(missing_ok=True),
                output_dir=staging,
                device=torch.device(device),
            )
            _copy_and_patch_config(source_config, staging, conversion["packed_config"])
            for filename in _OPTIONAL_SIDECARS:
                try:
                    source = download(filename)
                except EntryNotFoundError:
                    continue
                shutil.copy2(source, staging / filename)
                source.unlink(missing_ok=True)
            return identity, source_index_sha256, conversion

        return _atomic_convert(output_dir, run)
    finally:
        shutil.rmtree(download_root, ignore_errors=True)


def main() -> None:
    args = _parse_args()
    if args.input_dir is not None:
        manifest = pack_local_snapshot(
            args.input_dir, args.output_dir, device=args.device
        )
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
