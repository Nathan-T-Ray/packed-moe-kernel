# Contributing

PackedMoE has a deliberately narrow contract: frozen signed-W4 expert weights, direct packed backward, and receipt-backed claims. Contributions that preserve or extend that contract are welcome.

## Before opening a change

Open an issue for changes to the packed ABI, quantization format, autograd semantics, model support, or published benchmark contract. Small correctness fixes and documentation corrections can go directly to a pull request.

Do not include model weights, checkpoints, adapters, datasets, prompts, responses, gradients, benchmark caches, machine logs, or private filesystem paths.

## Development checks

Run the CPU checks first:

```bash
python -m compileall -q src integrations tools tests
python -m pytest -q
```

On a supported CUDA host, run the weight-free smoke gate:

```bash
./scripts/smoke.sh
```

A kernel change must cover both activation paths and balanced and skewed routing. A new model integration must include:

- a pinned source revision and license;
- a streaming converter with a sealed output manifest;
- state-dict and dense-constructor rejection tests;
- synthetic and real-layer numerical parity;
- one complete optimizer-step fit receipt;
- an updated evidence observation if any public number changes.

## Benchmark changes

Never compare timing before numerical equivalence has passed for the computation being timed. Keep same-W4 comparisons separate from cross-format system comparisons. Preserve raw timing observations, report medians and dispersion, and state whether a number is a layer operation or an end-to-end workload.

Public claims must be recomputable from files under `evidence/`. If a result depends on a private sealed receipt, add its SHA-256 and publish only the smallest non-sensitive observation needed to support the claim.

## Code and documentation

- Keep the core independent of model loaders and training orchestration.
- Prefer explicit failures at ABI, shape, dtype, and artifact boundaries.
- Preserve upstream copyright headers in modified files and identify substantive modifications.
- Add Nathan Ray’s copyright header only to original files.
- Keep technical prose concrete: name the workload, reference path, geometry, units, and limitation.
- Do not use benchmark superlatives that the receipts cannot establish.

By submitting a contribution, you agree that it is licensed under Apache-2.0 and that you have the right to submit it.
