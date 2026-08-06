# Model integrations

The integration layer replaces frozen dense expert tensors with four runtime buffers: packed gate/up/down projections and their group scales. Model-specific state-dict adapters map checkpoint names into that representation and reject incomplete or mixed dense/packed expert states.

The integrations are intentionally thin. They do not contain training datasets, experiment schedules, evaluators, launch services, or workstation policy.

## DiffusionGemma 26B

The DiffusionGemma integration covers its gated expert activation and the self-conditioning-aware model path used by the verified optimizer gates. The packed artifact is based on model revision:

```text
google/diffusiongemma-26B-A4B-it
0f28bc42f588fbd8f71e08102b1c3960298a1358
```

The release evidence includes all seven diffusion block geometries `4, 8, 16, 32, 64, 128, 256` at canvas 256 and sequence length 1,024. Diffusion curriculum and evaluation code are outside this repository’s scope.

## Qwen3-30B-A3B

The Qwen3 integration uses the SwiGLU activation path and was verified against:

```text
Qwen/Qwen3-30B-A3B
ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
```

The full-step fit gate attaches rank-16 LoRA to the attention `q`, `k`, `v`, and `o` projections, uses non-reentrant per-block activation checkpointing, and keeps the packed expert bank frozen.

## Qwen3.6-35B-A3B

The Qwen3.6 integration extends the Qwen3-family adapter to the model’s Qwen3-Next-style module structure and was verified against:

```text
Qwen/Qwen3.6-35B-A3B
995ad96eacd98c81ed38be0c5b274b04031597b0
```

It completed the registered sequence-length-512 full step on a 24 GiB card. Sequence length 1,024 did not fit during the optimizer step and is not a supported fit claim.

## State-dict safety

The converters and adapters are expected to enforce the following conditions before training:

- every packed shard matches the hash recorded by the conversion manifest;
- packed codes, scales, shapes, dtypes, group size, and layout version agree;
- no dense expert tensor remains in the runtime model;
- all non-expert tensors resolve from the pinned source checkpoint;
- constructor tripwires fail if a dense expert module is instantiated accidentally;
- adapter targets match the intended attention modules and exclude the frozen expert bank.

These checks are part of the fit gate, not optional production logging. A compact checkpoint is not useful if loading silently reconstructs the dense experts.

## Porting another model

A model port needs four pieces:

1. a deterministic mapping from source expert projections to gate/up/down matrices;
2. a streaming converter that writes packed shards without holding the whole source checkpoint in memory;
3. a module replacement that calls `frozen_int4_moe` with the correct activation and routing contract;
4. a state adapter and fit gate proving that dense expert construction is impossible on the packed path.

Before publishing a port, run synthetic parity, real-layer parity over balanced and skewed routing, an exact packed-artifact audit, and at least one complete optimizer step. Do not infer fit from checkpoint size alone.
