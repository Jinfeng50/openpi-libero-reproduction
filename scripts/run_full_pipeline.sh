#!/usr/bin/env bash
# Train with pinned openpi, then evaluate with the isolated simulator environment.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
CONFIG=${CONFIG:-pi05_libero}
NUM_GPUS=${2:-1}
GPU_IDS=${GPU_IDS:-0}
EXP_NAME=${EXP_NAME:-"${CONFIG}_${1:-run}_$(date +%Y%m%d_%H%M%S)"}
NUM_TRAIN_STEPS=${NUM_TRAIN_STEPS:-30000}
BATCH_SIZE=${BATCH_SIZE:-32}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
SERVER_PORT=${SERVER_PORT:-8000}
N_EPISODES_PER_TASK=${N_EPISODES_PER_TASK:-50}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
EXP_DIR="$REPO_ROOT/experiments/$EXP_NAME"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}
export WANDB_MODE=${WANDB_MODE:-disabled}
[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ && "$NUM_TRAIN_STEPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "GPU count and training steps must be positive integers" >&2; exit 1;
}
IFS=, read -r -a devices <<< "$GPU_IDS"
[[ ${#devices[@]} -eq "$NUM_GPUS" ]] || { echo "GPU_IDS must contain NUM_GPUS comma-separated IDs" >&2; exit 1; }
[[ -d "$OPENPI_DIR/src/openpi" ]] || { echo "Initialize openpi submodules first" >&2; exit 1; }
mkdir -p "$EXP_DIR/logs"
cd "$OPENPI_DIR"
if [[ ${SKIP_TRAIN:-0} != 1 ]]; then
    if [[ ${SKIP_NORM:-0} != 1 ]]; then
        uv run scripts/compute_norm_stats.py --config-name "$CONFIG" 2>&1 | tee "$EXP_DIR/logs/norm.log"
    fi
    train_args=("$CONFIG" --exp-name "$EXP_NAME" --num-train-steps "$NUM_TRAIN_STEPS"
                --batch-size "$BATCH_SIZE" --save-interval "$SAVE_INTERVAL" --fsdp-devices "$NUM_GPUS")
    # Never overwrite an existing training run implicitly.
    [[ ${RESUME:-0} == 1 ]] && train_args+=(--resume)
    uv run scripts/train.py "${train_args[@]}" 2>&1 | tee "$EXP_DIR/logs/train.log"
fi
[[ ${SKIP_EVAL:-0} == 1 ]] && exit 0
CKPT=${CHECKPOINT:-"$OPENPI_DIR/checkpoints/$CONFIG/$EXP_NAME/${EVAL_CKPT_STEP:-$((NUM_TRAIN_STEPS - 1))}"}
[[ -d "$CKPT" ]] || { echo "Missing checkpoint: $CKPT" >&2; exit 1; }
[[ -x "$EVAL_PYTHON" ]] || { echo "Create the evaluation environment in docs/setup.md" >&2; exit 1; }
SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Use the synced interpreter directly so cleanup targets the actual server.
CUDA_VISIBLE_DEVICES="${devices[0]}" "$OPENPI_DIR/.venv/bin/python" scripts/serve_policy.py \
    --port "$SERVER_PORT" policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" \
    > "$EXP_DIR/logs/server.log" 2>&1 &
SERVER_PID=$!
ready=0
for ((attempt=0; attempt<240; attempt++)); do
    kill -0 "$SERVER_PID" 2>/dev/null || break
    if grep -q "server listening on 0.0.0.0:$SERVER_PORT" "$EXP_DIR/logs/server.log"; then ready=1; break; fi
    sleep 1
done
[[ "$ready" == 1 ]] || { echo "Server failed; see $EXP_DIR/logs/server.log" >&2; exit 1; }
for suite in $SUITES; do
    "$EVAL_PYTHON" "$REPO_ROOT/scripts/eval_libero.py" \
        --task-suite-name "$suite" --num-trials-per-task "$N_EPISODES_PER_TASK" \
        --port "$SERVER_PORT" --checkpoint-id "$CKPT" \
        --output-dir "$EXP_DIR/eval/$suite" 2>&1 | tee "$EXP_DIR/logs/eval_$suite.log"
done
