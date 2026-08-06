#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

fail() {
  printf 'PackedMoE smoke setup failed: %s\n' "$1" >&2
  exit 2
}

[[ "$(uname -s)" == "Linux" ]] || fail "Linux is required; v0.1.0 was validated on Linux x86-64."
[[ "$(uname -m)" == "x86_64" ]] || fail "x86-64 is required by the tested vLLM/Marlin runtime."
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi was not found; a CUDA-capable NVIDIA runtime is required."
nvidia-smi >/dev/null 2>&1 || fail "the NVIDIA driver is installed but no GPU is accessible."

if [[ "${PACKED_MOE_USE_CURRENT_ENV:-0}" == "1" ]]; then
  PYTHON_BIN="${PYTHON:-python3}"
else
  PYTHON_BOOTSTRAP="${PYTHON:-python3.12}"
  command -v "$PYTHON_BOOTSTRAP" >/dev/null 2>&1 || fail "Python 3.12 was not found. Install it or run the pinned container in containers/Dockerfile."
  ENV_DIR="${PACKED_MOE_SMOKE_ENV:-$ROOT_DIR/.venv-smoke}"
  if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    "$PYTHON_BOOTSTRAP" -m venv "$ENV_DIR"
  fi
  PYTHON_BIN="$ENV_DIR/bin/python"
  if ! "$PYTHON_BIN" -c 'import packed_moe, torch, triton, vllm; assert torch.__version__.split("+")[0] == "2.11.0"; assert triton.__version__ == "3.6.0"; assert vllm.__version__ == "0.20.0"' >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install --upgrade pip
    "$PYTHON_BIN" -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e '.[checkpoint,test]'
  fi
fi

"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$PYTHON_BIN" -m tools.validation.synthetic_smoke --output "$ROOT_DIR/smoke-result.json"
printf 'PackedMoE synthetic parity passed. Receipt: %s\n' "$ROOT_DIR/smoke-result.json"
