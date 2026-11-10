# LIBERO and robustness variants

| Benchmark | Entry point | Protocol | Status in this repository |
|---|---|---|---|
| LIBERO Spatial / Object / Goal / 10 | `--benchmark libero` | 10 tasks/suite, 50 trials/task for archived results | Completed historical evaluation |
| LIBERO-90 | `--benchmark libero --task-suite-name libero_90` | Actual suite task count; choose trials explicitly | Evaluation entry point; no reported results |
| LIBERO-Plus | `--benchmark libero_plus` with the Plus checkout | 1 trial/task; actual task count from upstream | Protocol adapter and tests; no completed simulator benchmark |

LIBERO-Plus is a robustness benchmark, not a renamed original suite. Its
[official repository](https://github.com/sylvestf/LIBERO-plus) describes 10,030
tasks across seven perturbation dimensions: objects layout, camera viewpoints,
robot initial states, language instructions, lighting, background textures and
sensor noise. Original LIBERO success rates must not be copied into Plus rows.

## Install LIBERO-Plus separately

Keep your policy server running in the original openpi environment. Set up a
separate simulator client from the repository root:

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
git -C third_party/LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
export REPO_ROOT="$PWD"
export LIBERO_DIR="$REPO_ROOT/third_party/LIBERO-plus"
export LIBERO_CONFIG_PATH="$REPO_ROOT/.cache/libero-plus-config"
export EVAL_PYTHON="$REPO_ROOT/.venv-plus/bin/python"
source scripts/env.sh
uv venv --python 3.11 "$REPO_ROOT/.venv-plus"
uv pip install --python "$EVAL_PYTHON" -r requirements-eval.txt
uv pip install --python "$EVAL_PYTHON" -r "$LIBERO_DIR/extra_requirements.txt"
uv pip install --python "$EVAL_PYTHON" -e "$OPENPI_DIR/packages/openpi-client" -e "$LIBERO_DIR"
python3 scripts/configure_libero.py --libero-dir "$LIBERO_DIR" --config-dir "$LIBERO_CONFIG_PATH"
```

Follow upstream instructions for system packages, including ImageMagick/Wand,
libexpat and fontconfig. Download `assets.zip` from
[Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)
and extract it into `$LIBERO_DIR/libero/libero/`, so the result is
`libero/libero/assets/`. The repository's BDDL/init files and these assets are
all required. This is an installation recipe; it has not yet been validated
end-to-end with a GPU rollout here.

Record `git -C "$LIBERO_DIR" rev-parse HEAD` with your experiment. The evaluator
also records the imported benchmark's commit and source path. In a new shell,
export the same three variables **before** sourcing `scripts/env.sh`. Remove
stale LIBERO entries from a manually configured `PYTHONPATH` when switching.

## Smoke test and complete evaluation

```bash
./scripts/eval.sh --benchmark libero_plus --task-suite-name libero_spatial \
  --task-ids 0 --output-dir experiments/plus_smoke \
  --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
```

Plus defaults to one trial per task and rejects larger trial counts. The
adapter checks for the upstream `task_classification.json` to catch accidentally
loading original LIBERO. Task names, not classification IDs, join category and
difficulty labels: upstream classification IDs are not the evaluator's zero-based
indices. Task order is fixed at index 0.

Evaluate a category first, using its exact upstream spelling:

```bash
./scripts/eval.sh --benchmark libero_plus --task-suite-name libero_spatial \
  --category "Camera Viewpoints" --save-videos failures \
  --output-dir experiments/plus_camera \
  --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
```

For the complete benchmark, omit task/category filters:

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  ./scripts/eval.sh --benchmark libero_plus --task-suite-name "$suite" \
    --save-videos none --output-dir "experiments/plus/$suite" \
    --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
done
```

`episodes.csv` includes benchmark, suite, task name/ID, episode, seed, controller,
category, difficulty, success and step count. `summary.json` reports overall
and per-category counts/rates; `metadata.json` captures the selected task IDs.
For a cross-suite aggregate, sum successes and episodes before dividing, since
Plus suites have unequal sizes. Do not average suite percentages unweighted.

## Training data and other variants

Plus also publishes [LeRobot training data](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot)
and [RLDS training data](https://huggingface.co/datasets/Sylvest/libero_plus_rlds).
Evaluation assets and demonstration datasets are different downloads. Before
training with these datasets, verify feature names, state/action conventions,
LeRobot format compatibility and train/test separation, then validate the experimental
config below and compute its normalization statistics. The existing
`pi05_libero` training config is **not** automatically a Plus training recipe.

[LIBERO-Pro2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) is another
upstream robustness project to consider. No adapter or verified results for
it are claimed here; its protocol must be checked separately.

## Experimental Plus fine-tuning config

The published LeRobot `meta/info.json` currently reports v2.1, 14,347 episodes,
2,238,036 frames and 40 training tasks. This is the demonstration dataset,
**not** the 10,030-task evaluation set. Its field names differ from the original
openpi LIBERO dataset:

| Plus field | Policy input |
|---|---|
| `observation.images.front` | `observation/image` |
| `observation.images.wrist` | `observation/wrist_image` |
| `observation.state` (8) | `observation/state` |
| `action` (7) | `actions` |
| Task metadata | `prompt` |

`scripts/openpi_plus.py` registers `pi05_libero_plus` in memory using the pinned
upstream config. It reuses the existing LIBERO transforms, reads action chunks
from `action`, and uses a separate normalization asset ID. No upstream files are
patched. The mapping is checked on synthetic inputs; loading all videos,
training convergence and dataset action/image conventions still require a real
data smoke test. The published videos use AV1, so decoding support is required.

Run these in the openpi environment after downloading/inspecting the dataset:

```bash
source scripts/env.sh
cd "$OPENPI_DIR"
# Normalization: downloads missing data through the pinned LeRobot loader.
uv run python "$REPO_ROOT/scripts/openpi_plus.py" norm --config-name pi05_libero_plus
# Example single-GPU recipe; choose a batch that fits your allocated hardware.
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled \
  uv run python "$REPO_ROOT/scripts/openpi_plus.py" train pi05_libero_plus \
  --exp-name plus_run --batch-size 16 --num-train-steps 30000
# Serve your resulting checkpoint with its own normalization assets.
CUDA_VISIBLE_DEVICES=0 uv run python "$REPO_ROOT/scripts/openpi_plus.py" serve \
  --port 8000 policy:checkpoint --policy.config=pi05_libero_plus \
  --policy.dir="$OPENPI_DIR/checkpoints/pi05_libero_plus/plus_run/29999"
```

These commands are an experimental config entry, not a completed fine-tuning
claim. Evaluate with the separate Plus client described above. Record the actual
Hugging Face revision and verify training/evaluation separation before using
results as a generalization claim.
