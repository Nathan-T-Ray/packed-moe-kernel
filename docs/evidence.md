# Evidence and claim boundaries

PackedMoE’s public numbers are generated from compact observations whose source hashes point back to immutable, private receipts. The repository does not contain model weights, datasets, prompts, checkpoints, gradients, or multi-gigabyte run directories.

The public chain is:

```text
sealed source receipt -> sanitized observation -> evidence manifest -> table or SVG
```

[`../evidence/manifest.json`](../evidence/manifest.json) records each source receipt SHA-256 and the public observations it supports. [`../evidence/MANIFEST.sha256`](../evidence/MANIFEST.sha256) inventories the published files. Figures are deterministic renderings of [`model_footprints.json`](../evidence/observations/model_footprints.json), [`qwen3_microbench.json`](../evidence/observations/qwen3_microbench.json), and [`qwen3_oracle.json`](../evidence/observations/qwen3_oracle.json). The real-shape DiffusionGemma operation is in [`diffusiongemma_kernel_ab.json`](../evidence/observations/diffusiongemma_kernel_ab.json), and training-run totals are in [`endurance.json`](../evidence/observations/endurance.json).

## Model footprint and full-step fit

| Model | Dense-equivalent tensors | Packed tensors | Reduction | Full-step result | Source receipt SHA-256 |
|---|---:|---:|---:|---|---|
| DiffusionGemma 26B | 47.0336 GiB | 15.7940 GiB | 66.42% | Seven C256/S1024 block geometries; peak allocated 16.855 GiB | `0c33b75dfd3722cbc1c1eb004e62a507c5ff130406c76c4d4098edf65f85b322` |
| Qwen3-30B-A3B | 56.8705 GiB | 17.2143 GiB | 69.73% | Seq-1024, batch 1, rank-16 attention LoRA; peak allocated 18.6217 GiB | `dcd6b53ed33c216a1682ed3667cb86483098c8ce3fa1e57b2b1d0756a50e87d3` |
| Qwen3.6-35B-A3B | 66.9655 GiB | 21.8014 GiB | 67.44% | Seq-512, batch 1; peak allocated 22.8778 GiB | `96ec2b019c880c58371570ab849e3fd718c75c2a3d5589a3c09d1b4b0c59e822` |

“Dense-equivalent tensors” reconstructs the resident tensor footprint with the expert bank represented in BF16. It is not the observed peak of a dense training run. “Packed tensors” includes the packed experts and the remaining live base tensors in their recorded dtypes. “Full-step” means forward, backward, finite-gradient checks, AdamW update, and a finite parameter change.

The Qwen3.6 seq-1,024 attempt reached the optimizer step and ran out of memory. The successful, canonical 24 GiB fit claim is seq-512 only. Two earlier Qwen3.6 fit receipts produced by an incorrect adapter target/exclusion argument are excluded from the evidence manifest.

## Same-W4 Qwen3 operation benchmark

The packed path and reference used identical W4 codes, scales, routing, inputs, and packed forward. They differed only in backward: the reference expanded group-64 weights to BF16 before its matrix products.

| Routed tokens | Packed median | Reference median | Ratio |
|---:|---:|---:|---:|
| 256 | 2.199 ms | 83.550 ms | 38.00× |
| 1,024 | 4.236 ms | 84.640 ms | 19.98× |
| 4,096 | 15.989 ms | 93.286 ms | 5.83× |
| 8,192 | 26.748 ms | 109.210 ms | 4.08× |
| 16,384 | 47.800 ms | 139.957 ms | 2.93× |

Each cell followed the harness’s warmup and synchronized CUDA-event timing contract. The maximum observed reduction in incremental scratch allocation was 3,842 MiB at 16,384 routed tokens.

The mandatory numerical precheck passed all eight published Qwen3 parity cells. Maximum hidden-gradient relative L2 error was 0.00444. These are routed-expert operation results, not whole-model throughput.

Source bundle manifest SHA-256: `abebfb3589f868ff5cb9e68425d0884c732286367e328a7dc69500365a682479`.

## Real-shape DiffusionGemma benchmark

The DiffusionGemma measurement used 128 experts, hidden size 2,816, intermediate size 704, and top-k 8. At 256 routed tokens, packed forward/backward measured 2.693 ms against 116.884 ms for the materializing reference (43.4×). At 1,024 tokens, it measured 6.115 ms against 121.695 ms (19.9×).

Packed allocator peaks were approximately 0.923 GB and 1.019 GB; reference peaks were approximately 2.923 GB and 2.954 GB. Hidden-gradient relative L2 errors were approximately 0.00675 and 0.00668.

Source receipt SHA-256: `f7531ba2d9eaa1a5b213471d7bc776174c4dfbe6d2d516d4daf098c9bcf32034`.

The very large tiny-token ratio is not used as the project headline. It mainly exposes the fixed cost of materializing a complete BF16 reference tensor.

## Strict-FP32 oracle

The oracle campaign captured 20 distinct real batches and replayed every one through all 48 Qwen3 MoE layers: 960 cells. TF32 was disabled. The oracle decoded W4 to FP32 and avoided BF16 materialization.

| Path | Aggregate relative L2 distance to oracle | Cells closer to oracle |
|---|---:|---:|
| Packed direct-tile backward | 0.3508864% | 955 / 960 |
| BF16-materializing backward | 0.3691834% | 5 / 960, including ties |

The packed aggregate distance was 4.96% lower. The campaign’s preregistered material-advantage threshold was 10%, so the correct conclusion is “slightly closer to strict FP32,” not “materially more accurate.”

Source receipt SHA-256: `e3e52f06d947aa4a1d906679e83495c141a97ddb0b75dd19ff7a9d283208be31`.

## Endurance evidence

The DiffusionGemma campaign completed eight independent arms. Each arm ran 3,906 optimizer updates and scored exactly 999,936 denoiser tokens, for 31,248 updates and 7,999,488 denoiser tokens in total. All eight training-completion receipts were sealed; their aggregate completion-line hash is `b9e5e2154de9ccdee5363bc0c030f6a9264181e7d8715d666aa0dc22847c96ce`.

The Qwen3 endurance run completed 1,000 stable attention-LoRA steps at a measured peak of 20.77 GiB. Held-out GSM8K cross-entropy moved from 0.5166 to 0.5163. That near-flat value is reported to avoid implying a downstream result that the run did not establish.

Qwen3 endurance summary SHA-256: `48e6b24e9e9fc6aea4d64811414570f718ba31e92ba74f5dfeccfa6e916edf7f`.

## The failed trajectory gate

A registered deterministic 100-step same-seed Qwen3 comparison between packed and materializing backward did not satisfy the trajectory-equality gate:

- Pearson correlation: 0.99811
- loss RMSE: 0.07753
- maximum step delta: 0.49187
- final loss delta: 0.00181

Both paths trained successfully, but deterministic repeatability of each path showed that the cross-path difference was not run-to-run GPU noise. The release therefore makes no claim of bitwise gradients, identical optimization trajectories, or “zero added loss.”

This failure does not erase the per-operation parity or oracle measurements; it defines what those measurements can support. PackedMoE is numerically faithful within the reported operation tolerances, and its path is slightly closer to the strict-FP32 replay in aggregate. Training-trajectory identity is a different and unproven statement.

## Cross-format comparisons

The validation harness also measured Experts4bit and woct0rdho implementations. Those systems use NF4 and, in some cases, a different operation graph. They do not consume the same effective weights as PackedMoE.

The normalized woct comparison requested the same hidden-state and routing-weight gradients. PackedMoE was faster in all balanced cells: approximately 1.46–2.22× for Qwen3 and 1.64–2.67× for Qwen3.6, depending on routed-token count. These are cross-format system ratios, not equivalent-kernel speedups, and they are kept in the evidence appendix rather than the headline.

Competitor source and environment pins are recorded in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). No competitor code is vendored.

## Claims this release does not make

- No claim of being the first or only low-bit MoE training kernel.
- No end-to-end training speedup inferred from routed-expert microbenchmarks.
- No identical-gradient or identical-training-trajectory claim.
- No downstream benchmark improvement.
- No seq-1,024 single-24-GiB fit for Qwen3.6.
- No expert-weight training or verified router-parameter training.
- No NF4, bitsandbytes, MXFP4, or arbitrary Marlin ABI compatibility.
- No validated portability beyond the runtime listed in the README.
