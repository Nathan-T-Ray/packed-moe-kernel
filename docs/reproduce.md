# Reproduction guide

There are three different reproduction levels. Start with the weight-free smoke test. Full-model conversion and fit gates require separately licensed checkpoints and the pinned CUDA runtime; they are not prerequisites for inspecting or testing the core code.

## 1. Weight-free parity

The shortest release check is:

```bash
git clone https://github.com/Nathan-T-Ray/packed-moe.git
cd packed-moe
./scripts/smoke.sh
```

The script creates or reuses `.venv-smoke`, installs the checkpoint and test extras when needed, creates a small synthetic signed-W4 expert bank, and compares packed forward/backward with an explicit dequantized reference. It covers SwiGLU and tanh-GEGLU under balanced and skewed routing and writes `smoke-result.json`.

For an existing compatible Linux/CUDA environment:

```bash
python -m pip install -e '.[checkpoint,test]'
python -m pytest -q
python -m compileall -q src integrations tools tests
```

The tested stack is Python 3.12.13, CUDA 13.0, PyTorch 2.11.0+cu130, Triton 3.6.0, and vLLM 0.20.0 on SM86. An import check rejects an incompatible vLLM Marlin ABI rather than silently repacking weights.

## 2. Rebuild the public evidence

The public plots use only checked-in numeric observations and the Python standard library:

```bash
python tools/generate_figures.py --check
```

`--check` validates the arithmetic, regenerates the CSV and SVG bytes in memory, and verifies [`../evidence/MANIFEST.sha256`](../evidence/MANIFEST.sha256). To rewrite generated outputs after an intentional observation change:

```bash
python tools/generate_figures.py
python tools/generate_figures.py --check
```

Do not edit an SVG or generated CSV by hand. Change the source observation, record its sealed receipt hash in `evidence/manifest.json`, and regenerate.

## 3. Full-model fit gates

### Prepare NeMo AutoModel

The model integrations are kept as a small, reviewable overlay rather than a fork of the full framework. Use a clean checkout of NeMo AutoModel that matches the release integration, install it in the pinned container, and copy the packed-expert modules into its Python package before applying the model/state-adapter patches.

```bash
export PACKED_MOE_ROOT="$PWD"
export NEMO_AUTOMODEL_ROOT=/absolute/path/to/Automodel
export NEMO_PACKAGE_ROOT="$NEMO_AUTOMODEL_ROOT/nemo_automodel"

git -C "$NEMO_AUTOMODEL_ROOT" checkout 37298f4a62e3c97274d6e6b0c6af18082937f02a

install -m 0644 \
  "$PACKED_MOE_ROOT/integrations/nemo/qwen3_moe/packed_experts.py" \
  "$NEMO_PACKAGE_ROOT/components/models/qwen3_moe/packed_experts.py"
install -m 0644 \
  "$PACKED_MOE_ROOT/integrations/nemo/qwen3_5_moe/packed_experts.py" \
  "$NEMO_PACKAGE_ROOT/components/models/qwen3_5_moe/packed_experts.py"

for patch in "$PACKED_MOE_ROOT"/integrations/nemo/patches/*.patch; do
  git -C "$NEMO_AUTOMODEL_ROOT" apply --check "$patch"
  git -C "$NEMO_AUTOMODEL_ROOT" apply "$patch"
done

python -m pip install -e "$NEMO_AUTOMODEL_ROOT"
```

The exact NeMo baseline and patch inventory are recorded in `integrations/nemo/README.md`. Run every `git apply --check` before changing the checkout; do not force a patch across a different model implementation.

### Qwen3-30B-A3B

The registered source identity is:

```text
Qwen/Qwen3-30B-A3B
ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
```

Set explicit source, destination, and receipt directories. The converter may read a complete local snapshot or stream the pinned revision sequentially.

```bash
export SOURCE_CHECKPOINT=/absolute/path/to/Qwen3-30B-A3B-snapshot
export PACKED_CHECKPOINT=/absolute/path/to/Qwen3-30B-A3B-packed-w4-g64
export RECEIPT_DIR=/absolute/path/to/new-qwen3-fit-receipt

python -m tools.converters.pack_qwen3_moe_experts \
  "$PACKED_CHECKPOINT" \
  --input-dir "$SOURCE_CHECKPOINT" \
  --device cpu

./scripts/reproduce_full_model_step.sh qwen3 \
  --checkpoint "$PACKED_CHECKPOINT" \
  --output "$RECEIPT_DIR" \
  --sequence-length 1024 \
  --gpu 0
```

The converter quantizes one expert at a time and writes a new checkpoint; it does not alter the source snapshot. The gate rehashes the artifact, rejects dense expert construction, attaches rank-16 attention LoRA, and performs one complete AdamW step.

### Qwen3.6-35B-A3B

The registered source identity is:

```text
Qwen/Qwen3.6-35B-A3B
995ad96eacd98c81ed38be0c5b274b04031597b0
```

```bash
export SOURCE_CHECKPOINT=/absolute/path/to/Qwen3.6-35B-A3B-snapshot
export PACKED_CHECKPOINT=/absolute/path/to/Qwen3.6-35B-A3B-packed-w4-g64
export RECEIPT_DIR=/absolute/path/to/new-qwen36-fit-receipt

python -m tools.converters.pack_qwen3_5_moe_experts \
  "$PACKED_CHECKPOINT" \
  --input-dir "$SOURCE_CHECKPOINT" \
  --device cpu

./scripts/reproduce_full_model_step.sh qwen36 \
  --checkpoint "$PACKED_CHECKPOINT" \
  --output "$RECEIPT_DIR" \
  --sequence-length 512 \
  --gpu 0
```

Sequence length 512 is the successful 24 GiB fit contract. Sequence length 1,024 ran out of memory during the optimizer step and must not be substituted into a claimed passing command.

### DiffusionGemma 26B

The registered source identity is:

```text
google/diffusiongemma-26B-A4B-it
0f28bc42f588fbd8f71e08102b1c3960298a1358
```

Install the DiffusionGemma overlay described by `integrations/nemo/README.md`, then stream the source expert bank into a new packed checkpoint:

```bash
export SOURCE_CHECKPOINT=/absolute/path/to/diffusiongemma-snapshot
export PACKED_CHECKPOINT=/absolute/path/to/diffusiongemma-packed-w4-g64

python tools/pack_diffusion_gemma_experts.py \
  "$SOURCE_CHECKPOINT" \
  "$PACKED_CHECKPOINT" \
  --device cpu
```

The published full-step gate uses canvas 256, sequence length 1,024, exactly 256 denoiser tokens, and block sizes `4, 8, 16, 32, 64, 128, 256`. The pinned NeMo command template and required model-facing batch schema are documented in `integrations/nemo/diffusion_gemma/README.md`; there is no standalone public wrapper for that model-specific trainer. This release does not include the private curriculum datasets or evaluation prompts used by the endurance campaign.

## Routed-expert benchmark campaign

[`../tools/validation/campaign.example.json`](../tools/validation/campaign.example.json) shows the worker contract. Always use a new output directory; completed evidence is immutable.

```bash
export OUTPUT_ROOT=/absolute/path/to/new-benchmark-output
export COMPETITOR_ENVS=/absolute/path/to/isolated-competitor-environments

python -m tools.validation campaign \
  --manifest tools/validation/campaign.example.json \
  --output "$OUTPUT_ROOT" \
  --environment-root "$COMPETITOR_ENVS" \
  --repository-root "$PWD" \
  --prepare-competitors
```

Each worker must pass its internal same-storage dequantized-reference check before timing is published. The harness runs implementations in separate processes, records synchronized timing arrays and telemetry, and labels different quantization formats as cross-format system comparisons.

Validate any resulting receipt before using it in a report:

```bash
python -m tools.validation validate-receipt \
  "$OUTPUT_ROOT/path/to/receipt.json"
```

## Reading fit-gate output

A passing full-step receipt should establish all of the following:

- the packed checkpoint and every referenced shard match their manifest hashes;
- no dense expert module or tensor was constructed;
- packed runtime buffers have the expected shape, dtype, layout, and group size;
- only the registered adapter parameters are trainable;
- loss, gradients, optimizer state, and parameter updates are finite;
- the requested token/geometry contract was actually executed;
- allocator peaks and runtime identity were recorded.

An out-of-memory result is evidence about that exact geometry, not a reason to edit the receipt or silently lower the sequence length. Start a new run directory for a different contract.
