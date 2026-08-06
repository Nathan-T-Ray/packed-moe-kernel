# Changelog

All notable changes to PackedMoE are recorded here.

## [0.1.0] — 2026-08-06

Initial public release.

### Kernel

- Added direct backward from signed symmetric group-64 W4 weights in Marlin layout.
- Added hidden-state and selected routing-weight gradients for frozen expert banks.
- Added SwiGLU and tanh-GEGLU activation paths.
- Added packing and explicit dequantization reference utilities.

### Integrations

- Added thin NeMo AutoModel integrations and streaming converters for DiffusionGemma 26B, Qwen3-30B-A3B, and Qwen3.6-35B-A3B.
- Added dense-expert constructor tripwires, artifact hash checks, and packed state-dict validation.

### Validation

- Added synthetic balanced/skewed routing parity.
- Added real-shape same-W4 routed-expert benchmarking with mandatory numerical prechecks.
- Added Qwen3 and Qwen3.6 one-GPU optimizer-step fit gates.
- Added neutral receipt, telemetry, competitor-isolation, and loss-overlay tooling.
- Published sanitized footprint, latency, scratch-memory, strict-FP32 oracle, and endurance observations with a SHA-256 inventory.

### Verified release boundary

- Tested on RTX 3090 Ti / SM86 with Python 3.12.13, CUDA 13.0, PyTorch 2.11.0, Triton 3.6.0, and vLLM 0.20.0.
- Qwen3 completed seq-1,024 at 18.62 GiB allocated.
- Qwen3.6 completed seq-512 at 22.88 GiB allocated; seq-1,024 did not fit.
- DiffusionGemma completed all seven registered block geometries below 16.86 GiB allocated.
