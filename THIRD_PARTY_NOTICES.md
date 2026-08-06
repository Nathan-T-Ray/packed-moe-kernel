# Third-party notices

PackedMoE is distributed under Apache-2.0. Some files are original work; some are modifications of Apache-2.0 sources. File-level headers are authoritative. This document records the upstream lineage relevant to the release.

## Code included or adapted

### NVIDIA NeMo AutoModel

- Project: [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel)
- License: Apache-2.0
- Use here: model definitions, checkpoint/state-dict integration patterns, fit-gate infrastructure, and thin packed-expert integrations.
- Notice: derived files retain NVIDIA’s copyright and license header and identify that they were modified for PackedMoE.

The standalone release contains only the files needed for the packed integrations and validation. It does not redistribute the full NeMo AutoModel source tree.

### vLLM Marlin

- Project: [vllm-project/vllm](https://github.com/vllm-project/vllm)
- Tested release: `0.20.0`
- License: Apache-2.0
- Use here: Marlin packed-weight ABI and forward operator; packing layout and permutation logic adapted for signed group-64 W4 expert tensors.

The custom Triton backward in PackedMoE is distinct from the vLLM Marlin inference kernel. Compatibility is pinned to the tested vLLM version rather than promised across Marlin ABI changes.

### Qwen model integrations

- Projects: [QwenLM/Qwen3](https://github.com/QwenLM/Qwen3) and the published Qwen3.6 model implementation
- License for the pinned model releases: Apache-2.0
- Use here: module structure and checkpoint naming needed by the NeMo integration and streaming converters.
- Pinned model revisions:
  - `Qwen/Qwen3-30B-A3B` — `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`
  - `Qwen/Qwen3.6-35B-A3B` — `995ad96eacd98c81ed38be0c5b274b04031597b0`

No model weights are included.

### DiffusionGemma integration

- Project: [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it)
- License: Apache-2.0
- Use here: module structure and checkpoint naming needed by the NeMo integration and converter.
- Pinned model revision: `0f28bc42f588fbd8f71e08102b1c3960298a1358`

No model weights are included.

## Benchmark-only references

The projects in this section are not vendored. The validation harness can prepare isolated environments at exact revisions so cross-format observations remain reproducible.

### experts4bit-qlora

- Project: [pjordanandrsn/experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora)
- Git revision: `4d0b0dbb8a8296f8d51e7f9bc3fe52514fab22da`
- PyPI release: `0.6.3`
- Wheel SHA-256: `b35b492676692e863453cfc6bc3ac539600f6af287e76995b3a6adaccffc7720`
- License: MIT
- Measurement boundary: NF4 storage and its own dequantized reference; not equivalent weights to PackedMoE signed W4.

### transformers-qwen3-moe-fused

- Project: [woct0rdho/transformers-qwen3-moe-fused](https://github.com/woct0rdho/transformers-qwen3-moe-fused)
- Git revision: `a087104e2f8912b7e5f4821fbe81495a3ef6c266`
- License: Apache-2.0
- Isolated compatibility set: `transformers==4.54.1`, `tokenizers==0.21.4`, `huggingface-hub==0.34.4`
- Measurement boundary: NF4 storage; cross-format system comparison, not an identical-arithmetic kernel comparison.

### bitsandbytes

- Project: [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- License: MIT
- Use here: transitive dependency of benchmark-only NF4 paths. PackedMoE’s production W4 path does not expose a bitsandbytes-compatible storage ABI.

## Datasets and generated artifacts

No training or evaluation dataset is distributed. Public evidence files contain numeric observations, configuration identifiers, and cryptographic hashes only. They exclude prompts, responses, checkpoints, adapters, gradients, and tokenizer data.
