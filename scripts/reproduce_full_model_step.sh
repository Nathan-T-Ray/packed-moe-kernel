#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/reproduce_full_model_step.sh qwen3  --checkpoint PATH --output PATH [--sequence-length 1024] [--gpu 0]
  ./scripts/reproduce_full_model_step.sh qwen36 --checkpoint PATH --output PATH [--sequence-length 512]  [--gpu 0]

The checkpoint must already be converted and carry a passing validation_manifest.json.
The active environment must contain this package and the matching NeMo AutoModel integration.
EOF
}

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
MODEL_FAMILY="$1"
shift

CHECKPOINT=""
OUTPUT=""
SEQUENCE_LENGTH=""
GPU_INDEX="0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      CHECKPOINT="${2:-}"
      shift 2
      ;;
    --output)
      OUTPUT="${2:-}"
      shift 2
      ;;
    --sequence-length)
      SEQUENCE_LENGTH="${2:-}"
      shift 2
      ;;
    --gpu)
      GPU_INDEX="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -n "$CHECKPOINT" ]] || { printf '%s\n' '--checkpoint is required' >&2; exit 2; }
[[ -n "$OUTPUT" ]] || { printf '%s\n' '--output is required' >&2; exit 2; }
[[ -d "$CHECKPOINT" ]] || { printf 'Checkpoint directory not found: %s\n' "$CHECKPOINT" >&2; exit 2; }
[[ -f "$CHECKPOINT/validation_manifest.json" ]] || { printf 'Missing validation manifest: %s\n' "$CHECKPOINT/validation_manifest.json" >&2; exit 2; }

case "$MODEL_FAMILY" in
  qwen3)
    MODULE="tools.validation.qwen_fit_gate"
    SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1024}"
    ;;
  qwen36)
    MODULE="tools.validation.qwen36_fit_gate"
    SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-512}"
    ;;
  *)
    printf 'Unsupported model family: %s\n' "$MODEL_FAMILY" >&2
    usage >&2
    exit 2
    ;;
esac

CUDA_VISIBLE_DEVICES="$GPU_INDEX" python3.12 -m "$MODULE" \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT" \
  --seed 42 \
  --sequence-length "$SEQUENCE_LENGTH"
