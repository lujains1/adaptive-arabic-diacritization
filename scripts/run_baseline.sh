#!/usr/bin/env bash

set -euo pipefail

ROOT=/workspace/adaptive-diacritization
REPO=/root/do_diacritics_matter
REVISION=$(cat "$ROOT/metadata/qwen3_8b_revision.txt")
MODEL="$ROOT/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/$REVISION"

if [ ! -f "$MODEL/config.json" ]; then
    echo "ERROR: Local Qwen3-8B snapshot not found: $MODEL"
    exit 1
fi

source /root/adaptive-diacritization-env/bin/activate
source "$ROOT/env.sh"

# Use local POSIX storage for Hugging Face dataset/cache metadata.
# Qwen3-8B itself is loaded directly from the persistent snapshot in /workspace.
export HF_HOME=/root/hf_runtime_cache
export HF_HUB_CACHE=/root/hf_runtime_cache/hub
export HF_DATASETS_CACHE=/root/hf_runtime_cache/datasets
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

TASK_UNDIAC="$REPO/tasks/arabicmmlu_undiac"
TASK_WILD="$REPO/tasks/arabicmmlu_wild"
TASK_FULL="$REPO/tasks/arabicmmlu_full"

run_eval () {
    NAME="$1"
    TASK_PATH="$2"

    OUTPUT="$ROOT/outputs/baseline/$NAME"
    mkdir -p "$OUTPUT"

    echo "=========================================="
    echo "Condition : $NAME"
    echo "Model     : $MODEL"
    echo "Task path : $TASK_PATH"
    echo "Output    : $OUTPUT"
    echo "Start     : $(date)"
    echo "=========================================="

    START=$(date +%s)

    lm_eval \
        --model hf \
        --model_args pretrained=$MODEL,trust_remote_code=True \
        --tasks "$TASK_PATH" \
        --include_path "$TASK_PATH" \
        --device cuda:0 \
        --output_path "$OUTPUT" \
        --log_samples \
        --batch_size 1 \
        --gen_kwargs temperature=0.0,do_sample=False \
        2>&1 | tee "$OUTPUT/run.log"

    END=$(date +%s)
    RUNTIME=$((END - START))

    echo "$RUNTIME" > "$OUTPUT/runtime_seconds.txt"
    echo "Runtime: $RUNTIME seconds" | tee "$OUTPUT/runtime.txt"
    echo "Finished: $(date)"
}

MODE="${1:-}"

case "$MODE" in
    undiac)
        run_eval "undiac" "$TASK_UNDIAC"
        ;;
    wild)
        run_eval "wild" "$TASK_WILD"
        ;;
    full)
        run_eval "full" "$TASK_FULL"
        ;;
    *)
        echo "Usage:"
        echo "  bash run_baseline.sh undiac"
        echo "  bash run_baseline.sh wild"
        echo "  bash run_baseline.sh full"
        exit 1
        ;;
esac
