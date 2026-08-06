# DiffusionGemma integration

This directory contains the packed expert module and the minimal NeMo AutoModel hooks used for the DiffusionGemma 26B measurements in this release. The integration replaces only the frozen routed-expert tensors. Attention, routers, embeddings, norms, dense modules, and the block-diffusion objective remain under NeMo's normal implementation.

The reference patch targets NVIDIA NeMo AutoModel commit `37298f4a62e3c97274d6e6b0c6af18082937f02a`; `git apply --check` passes against that public revision. Later revisions may move the same construction and state-dict hooks, so review the patch rather than applying it blindly.

## Convert a checkpoint

The converter reads a local Hugging Face DiffusionGemma checkpoint and writes a new native packed artifact. It streams expert tensors and never builds a second complete expert bank.

```bash
python tools/pack_diffusion_gemma_experts.py \
  /data/diffusiongemma-26b-a4b-it \
  /data/diffusiongemma-26b-a4b-it-w4-g64 \
  --device cuda \
  --group-size 64 \
  --scale-dtype bfloat16
```

The destination must not already exist. A successful conversion includes `packed_experts_config.json`, a checkpoint index, and a validation manifest. Model weights are not distributed with PackedMoE.

## Apply the integration

Copy `packed_experts.py` into NeMo's `nemo_automodel/components/models/diffusion_gemma/` package, then apply `nemo.patch` from the NeMo checkout root:

```bash
git apply --check /path/to/packed-moe/integrations/nemo/diffusion_gemma/nemo.patch
git apply /path/to/packed-moe/integrations/nemo/diffusion_gemma/nemo.patch
```

Enable the packed path by passing a `FrozenInt4ExpertsConfig` (or its equivalent dictionary) to the DiffusionGemma model constructor. The state-dict adapter then accepts the four immutable buffers `w13_packed`, `w2_packed`, `w13_scales`, and `w2_scales`, while rejecting dense expert tensors.

The verified artifact uses signed symmetric W4, group size 64, BF16 scales, and tanh-GEGLU. Packed expert buffers remain replicated on one device and are excluded from FSDP wrapping and model-wide dtype casts.
