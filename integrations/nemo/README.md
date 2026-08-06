# NeMo AutoModel integrations

The core `packed_moe` package has no model framework dependency. These files are the thin model-side adapters used for the verified full-model runs. They replace only the routed expert bank. Attention, routers, norms, embeddings, dense MLPs, shared experts, and vision components remain under NeMo AutoModel's ordinary implementation.

## Integration layout

| Family | Module to copy into NeMo AutoModel | Model changes |
|---|---|---|
| Qwen3-MoE | `qwen3_moe/packed_experts.py` | `patches/qwen3-model.patch`, `patches/qwen3-state-dict-adapter.patch` |
| Qwen3.5/3.6-MoE | `qwen3_5_moe/packed_experts.py` | `patches/qwen3-5-model.patch`, `patches/qwen3-5-state-dict-adapter.patch`, `patches/qwen3-next-moe-factory.patch` |
| DiffusionGemma | `diffusion_gemma/packed_experts.py` | the packed-expert hooks documented beside that module |

Install this repository into the same Python environment as NeMo AutoModel before enabling a packed model. The adapter imports `packed_moe.frozen_int4_moe` at execution time, so dense checkpoints and models that do not enable `packed_experts` remain unaffected.

All six patch files apply sequentially to public NeMo AutoModel commit `37298f4a62e3c97274d6e6b0c6af18082937f02a`. They are reviewable descriptions of the tested model hooks, not a promise that they will apply blindly to every later NeMo revision. Review the small changes when rebasing: model construction must bypass dense routed-expert allocation, state loading must accept exactly four immutable buffers per routed bank, and model-wide dtype casts must not widen the BF16 scales.

## Required checkpoint ABI

Every routed bank contains:

- `w13_packed`: Marlin-layout signed W4 gate/up weights in `torch.int32` storage;
- `w2_packed`: Marlin-layout signed W4 down weights in `torch.int32` storage;
- `w13_scales`: BF16 group-64 scales;
- `w2_scales`: BF16 group-64 scales.

The adapters validate coverage, shape, dtype, activation, group size, and artifact metadata before execution. Dense expert tensors and expert-targeted LoRA tensors are rejected when packed mode is enabled. v0.1.0 is a single-device implementation; packed expert parallelism and tensor parallelism are not implemented.

## Checkpoint conversion

Qwen3:

```bash
python -m tools.converters.pack_qwen3_moe_experts \
  /data/Qwen3-30B-A3B-packed \
  --repo-id Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --device cuda
```

Qwen3.6:

```bash
python -m tools.converters.pack_qwen3_5_moe_experts \
  /data/Qwen3.6-35B-A3B-packed \
  --repo-id Qwen/Qwen3.6-35B-A3B \
  --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --device cuda
```

Both converters stream shards and pack one expert at a time. They do not assemble a full dense expert bank in host or device memory. The destination must not exist; successful conversion writes a manifest and SHA-256 inventory that the loaders and fit gates verify.

## Full-step fit gates

After installing the matching adapters into NeMo AutoModel:

```bash
./scripts/reproduce_full_model_step.sh qwen3 \
  --checkpoint /data/Qwen3-30B-A3B-packed \
  --output /data/qwen3-fit-receipt \
  --gpu 0

./scripts/reproduce_full_model_step.sh qwen36 \
  --checkpoint /data/Qwen3.6-35B-A3B-packed \
  --output /data/qwen36-fit-receipt \
  --gpu 0
```

The Qwen3 gate defaults to sequence length 1,024. The Qwen3.6 gate defaults to 512, the verified one-GPU geometry. Each gate loads the complete artifact, attaches rank-16 attention LoRA, performs a complete AdamW step, checks finite loss/gradients/updates, and records allocator peaks. It is a fit-and-correctness receipt, not a downstream quality claim.
