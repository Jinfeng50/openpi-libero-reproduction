# Installation and first evaluation

Use Linux with an NVIDIA GPU for the policy server. CPU-only tooling/tests do
not require a GPU. The historical training run used Ubuntu 22.04, Python
3.11.14, JAX 0.5.3, torch 2.7.1 and transformers 4.53.2. This is a tested
configuration, not a claim that other machines are unsupported.

## 1. Clone and choose storage

```bash
git clone --recurse-submodules https://github.com/Jinfeng50/openpi-libero-reproduction.git
cd openpi-libero-reproduction
source scripts/env.sh
```

`REPO_ROOT` is detected from the script, even when called from another directory.
`OPENPI_DIR` defaults to `third_party/openpi`, `LIBERO_DIR` to
`third_party/LIBERO`, and `EVAL_PYTHON` to `.venv-eval/bin/python`.
Caches use `$XDG_CACHE_HOME` or `$HOME/.cache`. To use another disk, set
`OPENPI_DATA_HOME`, `HF_HOME`, `HF_LEROBOT_HOME`, `TORCH_HOME` and optionally
`TMPDIR` **before** sourcing `scripts/env.sh`. Create your chosen directories.
Paths with spaces are supported by the launchers.

Do not install multiple LIBERO variants into the same simulator environment.
`LIBERO_DIR`, `LIBERO_CONFIG_PATH` and the installed package must refer to the
same checkout. The variant guide uses a separate environment and config.

## 2. Policy server / training environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
The submodule pins openpi and its lockfile; do not upgrade it silently while
comparing against archived results.

```bash
cd "$OPENPI_DIR"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
cd "$REPO_ROOT"
```

The pinned openpi instructions also cover [Docker](../third_party/openpi/docs/docker.md)
and [remote inference](../third_party/openpi/docs/remote_inference.md).
Do not confuse the maximum CUDA version shown by `nvidia-smi` with the CUDA
runtime bundled with a Python package.

## 3. Isolated simulator environment

Keep the simulator separate from the policy server: old robosuite/NumPy and
modern JAX dependencies need not share a resolver. The following Python 3.11
recipe follows the recorded environment's simulator versions; platform support
still depends on a working OpenGL/EGL driver.

```bash
uv venv --python 3.11 "$REPO_ROOT/.venv-eval"
uv pip install --python "$EVAL_PYTHON" -r "$REPO_ROOT/requirements-eval.txt"
uv pip install --python "$EVAL_PYTHON" -e "$OPENPI_DIR/packages/openpi-client" -e "$LIBERO_DIR"
python3 "$REPO_ROOT/scripts/configure_libero.py" \
  --libero-dir "$LIBERO_DIR" --config-dir "$LIBERO_CONFIG_PATH"
```

The config initializer refuses to overwrite an existing `config.yaml`. Reuse
an existing correct config, or select a new `LIBERO_CONFIG_PATH`. It avoids
LIBERO's first-import interactive prompt. Install system OpenGL libraries as
needed (Ubuntu: `libgl1`, `libegl1`, `libglu1-mesa`).

## 4. Evaluate public weights without training

Terminal 1, from a shell that sourced `scripts/env.sh`:

```bash
cd "$OPENPI_DIR"
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

The first run downloads weights and compiles the model. Choose a GPU assigned
to you; no launcher scans or takes over free GPUs automatically.

Terminal 2, from the repository root:

```bash
source scripts/env.sh
./scripts/eval.sh --task-suite-name libero_spatial --task-ids 0 \
  --num-trials-per-task 1 --output-dir experiments/smoke \
  --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
```

Expected outputs: `episodes.csv`, `metadata.json`, `summary.json`, and one MP4
under `videos/`. A single rollout checks integration, not benchmark quality.
Use a new output directory for every run; partial runs retain their episode CSV
but have no completed summary. To evaluate all original suites:

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  ./scripts/eval.sh --task-suite-name "$suite" --num-trials-per-task 50 \
    --output-dir "experiments/official/$suite" --save-videos failures \
    --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
done
```

This evaluates 10 tasks × 50 trials = 500 episodes per suite, 2,000 overall.
The client seed controls NumPy/environment randomness, not the server's JAX
sampling sequence. Record the server configuration and restart protocol when
comparing independent runs. Historical results used the upstream client;
new results from this client must be identified separately.

## 5. Full fine-tuning

Download the training data as described in [data.md](data.md). Run from the
repository root after installing both environments:

```bash
GPU_IDS=0,1 BATCH_SIZE=64 EXP_NAME=pi05_libero_run \
  ./scripts/run_full_pipeline.sh run 2
```

Defaults: `pi05_libero`, 30,000 steps, save interval 5,000, batch 32, one GPU
(ID 0), WandB disabled. Set `WANDB_MODE=online` after logging into your own
account if desired. `RESUME=1` resumes an existing run; existing checkpoints
are never implicitly overwritten. `SKIP_NORM=1`, `SKIP_TRAIN=1`, and
`SKIP_EVAL=1` skip stages. With `SKIP_TRAIN=1`, normalization is also skipped.
`CHECKPOINT` overrides the evaluation path; otherwise the final step is
`NUM_TRAIN_STEPS - 1` (`29999` for 30k). Outputs go to `experiments/$EXP_NAME`.

The measured 2×A800-80GB run took about 28.4 hours. This is not an estimate for
other GPU types, batch sizes, or numbers of GPUs. Inference and training have
different memory requirements; low-memory GPU recipes are not yet validated.
