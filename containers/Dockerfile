FROM nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_CUDA_ARCH_LIST=8.6 \
    VLLM_TARGET_DEVICE=cuda

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
       build-essential \
       ca-certificates \
       git \
       python3.12 \
       python3.12-dev \
       python3.12-venv \
       python3-pip \
    && apt-get clean \
    && find /var/lib/apt/lists -mindepth 1 -delete

WORKDIR /workspace/packed-moe
COPY . .

RUN python3.12 -m pip install --upgrade pip \
    && python3.12 -m pip install \
       --extra-index-url https://download.pytorch.org/whl/cu130 \
       '.[checkpoint,test]'

ENV PACKED_MOE_USE_CURRENT_ENV=1 \
    PYTHON=python3.12

CMD ["./scripts/smoke.sh"]
