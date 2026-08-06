# Packed-MoE publication validation

This directory is the neutral measurement layer for the packed low-bit MoE
backward. It does not patch model code or choose a winner. It runs each
implementation in a separate process, requires that implementation to pass
parity against its own dequantized reference, records the raw observations,
and prevents a cross-format result from being described as an
"equivalent-kernel speedup."

## One command

From the repository root:

```bash
python -m tools.validation campaign \
  --manifest tools/validation/campaign.example.json \
  --output /absolute/path/to/new-results-directory \
  --environment-root /absolute/path/to/competitor-environments \
  --repository-root "$PWD" \
  --prepare-competitors
```

Use a new output directory for every campaign. A completed directory is never
overwritten, and a failed numerical precheck stops that lane without an
automatic retry.

Jobs assigned to different `gpu_index` values run concurrently. Jobs assigned
to one GPU run serially, so the harness uses both cards without contaminating
one timing with another process on the same card.

## What is pinned

| ID | Upstream | Exact pin | License | Isolated constraint |
|---|---|---|---|---|
| `e4b` | `pjordanandrsn/experts4bit-qlora` | PyPI 0.6.3; Git `4d0b0dbb8a8296f8d51e7f9bc3fe52514fab22da`; wheel SHA-256 `b35b492676692e863453cfc6bc3ac539600f6af287e76995b3a6adaccffc7720` | MIT | none |
| `woct` | `woct0rdho/transformers-qwen3-moe-fused` | Git `a087104e2f8912b7e5f4821fbe81495a3ef6c266` | Apache-2.0 | `transformers==4.54.1`, `tokenizers==0.21.4`, `huggingface-hub==0.34.4` |

The woct project has no released package, tag, or installable project
metadata. The harness checks out the exact commit and creates a dedicated
`uv` environment over the pinned CUDA image's Torch/bitsandbytes/Triton
runtime. It installs only the three recorded import-compatibility constraints,
not woct's broad Unsloth/TRL training stack, then freezes every visible
distribution. This is an environment pin, not a source patch. Transformers
5.x removed an API imported by the older source tree, while 4.53.0 predates
that API; the tested 4.54.1 set imports without modifying competitor code.

The e4b worker verifies the installed distribution is exactly 0.6.3 and logs
its resolved import path. The woct worker verifies the source checkout's Git
SHA at runtime. Competitor modules are never imported by the parent harness.

## The required precheck

Every worker must emit `packed_moe.worker_result.v1` and compare its production
path with a faithful reference that decodes the *same stored low-bit values*
before applying the same expert computation. The receipt includes:

- forward error;
- hidden-state, routing-weight, and applicable adapter-gradient error;
- a hash of the entire packed representation and decoding metadata;
- a hash of the operation and geometry;
- finite-value checks and explicit tolerances.

Only a passing `internal_dequant_reference` precheck may publish timing.
Timing is fixed at 10 warmups followed by 50 synchronized CUDA-event
observations. The receipt retains all 50 values and verifies the reported
median and IQR against them.

The built-in e4b worker exercises the package's training path, whose frozen
NF4 expert weights are dequantized for the forward matmul and re-dequantized in
backward. The built-in woct worker exercises its actual `FastLora` training
autograd function, including routing expansion/sort/aggregation; that upstream
function explicitly dequantizes its NF4 stacks in both forward and backward.

## Comparison language

There are two possible receipt labels:

1. **Equivalent-kernel comparison** requires identical quantization format,
   identical complete effective-weight fingerprint, and identical operation
   signature. A requested equivalent comparison fails closed if any item
   differs.
2. **Cross-format system comparison** is used for our signed group-64 W4,
   e4b/woct NF4, MXFP4, or otherwise different effective computations. It may
   report latency, memory, power, and throughput ratios, but it is not evidence
   that one kernel accelerated the same arithmetic.

Each competitor's internal reference is the numerical proof. The
competitor-versus-our-path table is a system comparison unless the strict
three-part equivalence check passes.

## Receipts and telemetry

Each implementation/case directory contains the immutable request, worker
result, stdout, stderr, their SHA-256 hashes, and a top-level receipt. A
persistent `nvidia-smi`/NVML query samples power, VRAM, utilization, and
temperature every 50 ms. Torch allocator peaks are recorded separately because
NVML resident memory and allocator scratch answer different questions.

Pairwise comparison receipts link to both source receipts by SHA-256.
`completion.json` records the source manifest hash and repository revision.
Always publish the receipt beside a headline number.

## Qwen one-GPU fit gate

After converting Qwen3-30B-A3B with `tools/converters/pack_qwen3_moe_experts.py`, run the
publication fit gate with exactly one GPU visible:

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.validation.qwen_fit_gate \
  --checkpoint /absolute/path/to/Qwen3-30B-A3B-packed \
  --output /absolute/path/to/new-fit-gate-directory \
  --seed 42 \
  --sequence-length 1024
```

The loader arms a dense-MoE constructor tripwire, verifies every packed
artifact hash and runtime expert buffer, attaches rank-16 LoRA only to q/k/v/o
attention projections, applies non-reentrant per-block activation
checkpointing, and performs one complete AdamW step. The immutable
`packed_moe.qwen3_fit_gate_receipt.v1` records trainable parameters, finite
loss/grad/update checks, source hashes, resident VRAM, and allocator peaks. An
OOM or a peak above 24 GiB produces a failed receipt and exit status 2.

## Loss-curve overlay

The overlay command accepts two JSONL files with one record per optimizer step:

```json
{"step": 1, "loss": 2.31, "model_hash": "...", "data_hash": "...", "schedule_hash": "...",
 "lora_config_hash": "...", "seed": 42}
```

```bash
python -m tools.validation loss-overlay \
  --packed packed-loss.jsonl \
  --reference dequant-loss.jsonl \
  --output /absolute/path/to/overlay
```

The command refuses unequal steps or contracts, computes paired error and
correlation, and writes a dependency-free SVG plus an analysis receipt. A
visually overlapping 200-step curve supports same-seed optimization-path
agreement; it does not prove downstream task-quality equivalence.

## External worker contract

The campaign example deliberately leaves the project kernel as an external
worker command. This keeps the validation layer independent of model/kernel
ports. The command receives:

```text
--request /absolute/path/request.json --output /absolute/path/worker-result.json
```

It must atomically write `packed_moe.worker_result.v1` with the same fields as
the built-in competitor workers. `validate-receipt` can be used before
publication:

```bash
python -m tools.validation validate-receipt path/to/receipt.json
```

The included `packed_worker.py` accepts `packed_checkpoint`, `layer`, and an
optional `component` (`decoder` or `mtp`) either
beside the request's fixed fields or inside `case` (request-level values win).
Artifact mode verifies the Qwen packed validation manifest, safetensors index,
selected shard hashes, exact layer tensor shapes/dtypes, and absence of dense
expert tensors before moving the four buffers to CUDA. Synthetic mode remains
available when both fields are absent for unit-sized smoke tests.

For benchmark requests, the compatible top-level `benchmark` fields describe
the production packed forward/backward. `benchmark.reference` contains a
second independent 10-warmup/50-timing run that uses the same packed forward
but materializes group-64 BF16 expert weights during backward.
