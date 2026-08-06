# PackedMoE

**Train frozen 4-bit MoE backbones without unpacking the expert bank.**

PackedMoE is a training kernel for sparse mixture-of-experts models whose expert weights stay frozen in signed, group-64 W4 Marlin storage. Marlin handles the forward pass. A custom Triton backward reads the same packed weights, reconstructs small tiles in registers, and returns the hidden-state and selected routing-weight gradients needed by the trainable parts of the model.

The important part is what does *not* happen: backward never expands the complete expert bank into BF16. On models where the experts dominate parameter memory, that turns a training configuration that cannot reside on a 24 GiB card into one that can.

## Results

All three models below completed a real optimizer step on one RTX 3090 Ti. “Dense-equivalent tensors” is the footprint of the same live model tensors with the expert bank represented in BF16; it is not peak training memory. Peak allocator measurements are reported separately.

| Model | Dense-equivalent tensors | Packed tensors | Verified one-GPU training |
|---|---:|---:|---|
| DiffusionGemma 26B | 47.03 GiB | 15.79 GiB | Seven geometries below 16.86 GiB |
| Qwen3-30B-A3B | 56.87 GiB | 17.21 GiB | Seq-1024 step at 18.62 GiB |
| Qwen3.6-35B-A3B | 66.97 GiB | 21.80 GiB | Seq-512 step at 22.88 GiB |

![Dense-equivalent and packed tensor footprints for the three verified models](evidence/figures/memory-footprint.svg)

For the Qwen3 routed-expert operation, the packed path and reference consumed the same W4 weights and used the same packed forward. The reference materialized BF16 expert weights during backward; PackedMoE decoded tiles directly. These are layer-operation measurements, not end-to-end training speedups.

| Routed tokens | Packed forward + backward | BF16-materializing backward | Speedup |
|---:|---:|---:|---:|
| 256 | 2.199 ms | 83.550 ms | 38.00× |
| 1,024 | 4.236 ms | 84.640 ms | 19.98× |
| 4,096 | 15.989 ms | 93.286 ms | 5.83× |
| 8,192 | 26.748 ms | 109.210 ms | 4.08× |
| 16,384 | 47.800 ms | 139.957 ms | 2.93× |

![Qwen3 routed-expert forward and backward speedup over a BF16-materializing reference](evidence/figures/qwen3-speedup.svg)

At 16,384 routed tokens, the direct-packed path used 3,842 MiB less incremental scratch memory. Eight numerical-parity cells passed; the largest hidden-gradient relative L2 error was 0.00444.

A separate strict-FP32 oracle replay covered 20 batches across 48 real Qwen3 MoE layers: 960 layer/batch cells in total. PackedMoE was closer to the oracle in 955 cells. Its aggregate relative L2 distance was 0.3509%, versus 0.3692% for the BF16-materializing path—a 4.96% reduction. This is a small numerical advantage, below the preregistered threshold for calling it materially more accurate.

![Packed and BF16-materializing backward error against a strict FP32 oracle](evidence/figures/oracle-accuracy.svg)

The implementation also survived longer training workloads: eight complete 999,936-token DiffusionGemma arms (31,248 optimizer updates in total) and a stable 1,000-step Qwen3 run. Those runs establish feasibility and endurance, not downstream quality improvement.

The compact observations behind every number, their source receipt hashes, and the figure generator are in [`evidence/`](evidence/). [`evidence/SHA256SUMS`](evidence/SHA256SUMS) inventories the complete public release. The measurement boundaries and failed gates are recorded in [`docs/evidence.md`](docs/evidence.md).

## How the backward works

For a routed expert, backward needs matrix-vector products with the frozen gate, up, and down projections. It does not need gradients for those expert matrices. PackedMoE exploits that asymmetry:

1. The forward path calls vLLM’s Marlin operator on signed symmetric W4, group-64 expert weights.
2. Autograd saves the routed inputs and the compact state needed to recompute expert intermediates.
3. Triton groups routed tokens by expert and visits each projection in bounded tiles.
4. Each tile is read from the Marlin-packed words, decoded with its group scale, and consumed without writing a dense BF16 expert tensor to global memory.
5. The kernel accumulates gradients for hidden states and selected routing weights. Expert weights and router parameters remain frozen in the verified configurations.

This is not ordinary weight-only inference attached to a training graph. The custom backward is the piece that preserves the memory saving once gradients are requested.

The equations, saved-tensor contract, and memory model are described in [`docs/architecture.md`](docs/architecture.md).

## Quickstart

The smoke test uses synthetic weights; it does not download a model.

```bash
git clone https://github.com/Nathan-T-Ray/packed-moe.git
cd packed-moe
./scripts/smoke.sh
```

It checks both SwiGLU and tanh-GEGLU paths with balanced and skewed routing, comparing the packed backward against a dequantized reference. Full-model conversion and fit-gate commands are in [`docs/reproduce.md`](docs/reproduce.md).

## Public API

The five-file core lives in [`src/packed_moe/`](src/packed_moe/) and exports four public callables:

- `frozen_int4_moe` — routed frozen-expert forward/backward;
- `pack_marlin_weight` — pack one projection into the Marlin W4 layout;
- `pack_frozen_int4_moe` — pack a complete frozen MoE expert bank;
- `dequantize_marlin_weight` — explicit reference/debug decode.

`frozen_int4_moe(..., activation="swiglu")` and `activation="geglu_tanh"` select the two verified gated-activation paths.

Thin NeMo AutoModel integrations are included for DiffusionGemma 26B, Qwen3-30B-A3B, and Qwen3.6-35B-A3B. They are intentionally separate from the core kernel. See [`docs/integrations.md`](docs/integrations.md).

## Tested runtime

The release is pinned to the environment in which the receipts were produced:

| Component | Tested value |
|---|---|
| Operating system | Linux x86-64, glibc 2.35 |
| GPU | NVIDIA RTX 3090 Ti, SM86 |
| Python | 3.12.13 |
| CUDA runtime | 13.0 |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| vLLM | 0.20.0 |
| Weight format | signed symmetric W4, group size 64, Marlin layout |
| Activation dtype | BF16 or FP16 CUDA tensors |

The vLLM Marlin interface is an explicit compatibility boundary. Other vLLM versions and GPU architectures are unvalidated, not implicitly supported.

Verified model revisions are listed in [`docs/reproduce.md`](docs/reproduce.md). Checkpoint weights are never distributed in this repository.

## Limitations

- Expert weights are frozen. PackedMoE computes the gradients required by surrounding trainable modules; it does not train the expert matrices.
- The verified training configurations also freeze router parameters.
- Only signed symmetric W4 with group size 64 is implemented. NF4, FP4, MXFP4, and other layouts need distinct decode paths or an explicit conversion.
- The latency table measures the complete routed-expert forward/backward operation. It does not claim an equal end-to-end training speedup.
- Qwen3.6 fit at sequence length 512 on 24 GiB. The registered sequence-length-1,024 attempt ran out of memory during the optimizer step.
- A deterministic 100-step Qwen3 packed/reference comparison did not meet its preregistered trajectory-equality tolerance. Per-operation parity and strict-FP32 oracle results remain valid, but identical training trajectories are not claimed.
- The endurance runs establish stability and feasibility. They do not establish a downstream task-quality gain.
- Multi-GPU sharding, training expert adapters inside the packed bank, additional group sizes, and broader GPU qualification remain future work.

## Related work

PackedMoE does not claim to be the first MoE training kernel. [Unsloth’s Qwen3 MoE work](https://github.com/unslothai/unsloth/discussions/4020) and [TorchAO’s differentiable MXFP8 MoE training](https://github.com/pytorch/ao/releases) address adjacent parts of the problem with different formats and execution paths. This release’s narrower distinction is a direct backward from frozen signed-W4, group-64 Marlin storage, with no dense BF16 expert materialization.

## Reproduction and provenance

- [`docs/reproduce.md`](docs/reproduce.md) gives the synthetic, conversion, fit, parity, and evidence-regeneration commands.
- [`docs/evidence.md`](docs/evidence.md) defines each workload and traces every public number to sealed source receipts.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) records the NeMo, Marlin, model-integration, and benchmark-reference lineage.
- [`NOTICE`](NOTICE) and file-level headers distinguish original implementation from modified upstream integration code.

PackedMoE is licensed under Apache-2.0. If you use it in published work, citation metadata is available in [`CITATION.cff`](CITATION.cff).
