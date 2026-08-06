# Architecture

PackedMoE is built around one observation: a frozen expert bank participates in backpropagation, but its weights do not need gradients. The backward therefore needs products *through* the expert matrices, not dense trainable copies of those matrices.

## Routed expert computation

For token `t` and selected expert `e`, the verified SwiGLU path is

```text
a[t,e] = x[t] W_gate[e]^T
b[t,e] = x[t] W_up[e]^T
h[t,e] = silu(a[t,e]) * b[t,e]
o[t,e] = h[t,e] W_down[e]^T
y[t]   = sum_e r[t,e] * o[t,e]
```

The tanh-GEGLU path substitutes the tanh approximation to GELU for `silu`. `r[t,e]` is the selected routing weight; non-selected experts are absent from the routed operation.

Given upstream gradient `dy[t]`, the gradients needed by the surrounding graph are

```text
dr[t,e] = dot(dy[t], o[t,e])
do[t,e] = r[t,e] * dy[t]
dh[t,e] = do[t,e] W_down[e]
dx[t]  += da[t,e] W_gate[e] + db[t,e] W_up[e]
```

where `da` and `db` follow from the selected gated activation. There are deliberately no `dW_gate`, `dW_up`, or `dW_down` terms: those tensors are frozen.

“Routing-weight gradient” means the gradient with respect to each selected routing coefficient supplied to the expert operation. Whether that gradient ultimately updates a router is controlled by the surrounding model. The configurations measured for this release kept router parameters frozen.

## Storage contract

Each expert projection uses signed symmetric 4-bit codes and one BF16 scale per group of 64 values. Codes are arranged in the Marlin-compatible packed layout consumed by vLLM 0.20.0.

The persistent expert footprint is therefore the packed codes plus group scales and layout metadata. Non-expert model tensors—attention, embeddings, norms, routers, dense layers, and adapters—retain their configured runtime dtype.

This distinction matters when reading the footprint table. PackedMoE does not turn the whole model into 4-bit storage. It targets the part that dominates these sparse models: the frozen expert bank.

## Forward

The production forward delegates the projection matmuls to the tested vLLM Marlin operator. Routed tokens are grouped by expert, processed against the corresponding packed projections, and returned to the original token order for weighted accumulation.

Using the established Marlin forward keeps the new surface small. PackedMoE’s central addition is the autograd path required for training.

## Backward

The custom Triton backward operates projection by projection and tile by tile:

1. Resolve the token range and selected expert for the current program instance.
2. Load the packed 32-bit words and group scales needed for one matrix tile.
3. Unpack signed 4-bit lanes and apply scales in registers.
4. Recompute the local gated-MLP intermediates needed for derivatives.
5. Accumulate hidden-state and selected routing-weight gradients.
6. Release the tile; no full dequantized projection is written to global memory.

The BF16-materializing reference follows the same mathematical graph and consumes the same W4 values, but explicitly expands each required expert projection before its backward matmul. It exists as a readable numerical reference and as the baseline for the same-W4 operation benchmarks.

## Why the memory curve changes

Let `P_expert` be the number of scalar expert parameters. A BF16 resident expert bank costs approximately `2 * P_expert` bytes. Signed W4 codes cost about `0.5 * P_expert` bytes, plus group scales and packing metadata.

A conventional dequantize-for-backward implementation can add a transient term proportional to the dense expert tensors it materializes. PackedMoE replaces that global tensor with bounded kernel tiles. The exact allocator peak still includes activations, adapters, optimizer state, non-expert weights, CUDA workspaces, and framework overhead; this is why the public release reports measured full-step peaks rather than extrapolating from bit width alone.

On DiffusionGemma, the measured expert bank moved from 42.539 GiB in BF16-equivalent storage to 11.299 GiB packed. The complete live base tensors moved from 47.034 GiB dense-equivalent to 15.794 GiB packed. The custom backward is what keeps that packed representation useful after autograd begins.

## Numerical model

The packed kernel and BF16-materializing reference decode the same W4 codes, but they do not round at the same points. The packed path applies scales during tile computation; the reference materializes a BF16 tensor before its matmul. Bitwise equality is neither expected nor claimed.

Validation therefore has three layers:

- per-operation forward and gradient tolerances across balanced and skewed routing;
- real-shape same-W4 benchmarks with a mandatory numerical precheck;
- replay against a strict FP32 oracle with TF32 disabled.

Across the public Qwen3 oracle sweep, the packed path was slightly closer to FP32 in aggregate. That result supports numerical faithfulness; its 4.96% relative advantage did not meet the preregistered 10% threshold for a claim of materially better accuracy.

## Integration boundary

The core operator knows nothing about a model’s checkpoint naming, module replacement, LoRA policy, or training loop. Those concerns live in `integrations/nemo/` and the streaming converters in `tools/`.

This separation keeps the kernel testable with synthetic tensors and makes model ports auditable as small integration patches. It also prevents a model-specific loader from becoming an undocumented requirement of the core API.
