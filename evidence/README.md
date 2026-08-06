# Evidence

This directory contains the compact, public evidence behind the performance and
memory figures in the main README. The source measurements were sealed before
this release. Only normalized observations and their source receipt hashes are
published here; checkpoints, training data, machine paths, and raw logs are not.

The figures are generated from the JSON observations with only the Python
standard library:

```bash
python tools/generate_figures.py
python tools/generate_figures.py --check
```

`--check` validates the arithmetic, rebuilds every generated file in memory,
and fails if the committed CSV, SVG, or SHA-256 inventory differs by one byte.

## What each observation establishes

- `model_footprints.json` records model tensor footprints and the largest
  successful one-GPU optimizer-step measurements used in the release table.
- `qwen3_microbench.json` compares the packed backward with a same-W4 reference
  that materializes BF16 expert weights during backward. It is a routed-expert
  forward/backward microbenchmark, not an end-to-end model speed claim.
- `diffusiongemma_kernel_ab.json` records the two real-shape parity-gated rows
  from the original DiffusionGemma feasibility experiment. Its reference
  reconstructs the full expert bank and is therefore not a competitor benchmark.
- `qwen3_oracle.json` compares both backward paths with a strict FP32 oracle on
  captured real-layer inputs. Lower relative L2 distance is better.
- `endurance.json` records completed training runs. These runs establish
  stability and feasibility; they do not establish a downstream quality gain.

The Qwen3.6 seq-1024 optimizer step did not fit in 24 GiB. The published Qwen3.6
fit result is the successful seq-512 run only. Cross-format competitor results
are intentionally kept out of the headline figures because their quantization
formats and workloads are not numerically identical.

`manifest.json` ties every observation family to a sealed source SHA-256 and a
pinned model revision. `MANIFEST.sha256` inventories every public evidence file
except itself. `SHA256SUMS` inventories every tracked release file except itself.
