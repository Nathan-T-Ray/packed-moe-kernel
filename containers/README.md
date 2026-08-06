# Pinned CUDA environment

The release container fixes the CUDA, Python, PyTorch, Triton, and vLLM versions used by the public validation commands:

- Ubuntu 24.04, x86-64
- Python 3.12
- CUDA 13.0 development runtime
- PyTorch 2.11.0
- Triton 3.6.0
- vLLM 0.20.0

The sealed headline receipts were collected on Ubuntu 22.04 with glibc 2.35. NVIDIA's public CUDA 13 image used here is Ubuntu 24.04 with glibc 2.39. The container is the clean-build and fresh-clone reproduction environment; it is not presented as the source of the checked-in timing observations.

Build and run the weight-free parity smoke test:

```bash
docker build -f containers/Dockerfile -t packed-moe:0.1.0 .
docker run --rm --gpus all packed-moe:0.1.0
```

The validated GPU is an RTX 3090 Ti (SM86). Other CUDA architectures are not release evidence for v0.1.0. To exercise one deliberately, pass `-e PACKED_MOE_ALLOW_UNVALIDATED_GPU=1`; retain that qualification with any resulting measurement.
