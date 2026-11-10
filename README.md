<div align="center">

# π0.5 · LIBERO Reproduction

**A practical path from public weights to training, evaluation and real robot-simulation rollouts.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-LIBERO-0d9488)](docs/results.md)
[![Variant](https://img.shields.io/badge/LIBERO--Plus-evaluation_entry-6366f1)](docs/benchmarks.md)

[Quick start](#quick-start) · [Results](#measured-results) · [Demos](#see-the-policy-in-action) · [Variants](docs/benchmarks.md) · [Full guide](docs/setup.md)

![Project overview](docs/figures/overview.svg)

</div>

Reproduce Physical Intelligence's **pi0.5** on **LIBERO**, inspect the recorded
full fine-tune, and evaluate robustness with a **LIBERO-Plus** entry point.
The public workflow uses configurable paths and your own accounts and storage.

- **Reproduction evidence:** official-checkpoint and full fine-tuning results, CSVs and training figures.
- **Reusable evaluation:** task selection, per-episode outcomes, run metadata and optional rollout videos.
- **Robustness extension:** separate LIBERO-Plus environment, category summaries and an experimental training-data config.

> **Status:** original LIBERO results are archived measurements. LIBERO-Plus
> integration is implemented and protocol-tested; a full simulator benchmark
> has **not** been run here. Fine-tuned weights and full raw logs are not bundled.

## See the policy in action

Real archived rollouts from the **official pi05_libero checkpoint**, on the
same Spatial task: “pick up the black bowl on the wooden cabinet and place it
on the plate.” These selected clips illustrate behavior, not aggregate success.

| Successful rollout | Failed rollout |
|:---:|:---:|
| ![Successful bowl placement](docs/demos/libero_spatial_success.gif) | ![Failed bowl placement](docs/demos/libero_spatial_failure.gif) |
| [Full MP4](docs/demos/libero_spatial_success.mp4) | [Full MP4](docs/demos/libero_spatial_failure.mp4) |

[Clip provenance and regeneration](docs/demos/README.md) · [Machine-readable provenance](docs/demos/provenance.json)

## Measured results

| Original LIBERO evaluation | Spatial | Object | Goal | LIBERO-10 | Mean |
|---|---:|---:|---:|---:|---:|
| Official pi0.5 checkpoint, reproduced | 98.2% | 98.8% | 96.8% | 92.6% | **96.60%** |
| pi05_base → LIBERO, full fine-tune | 98.4% | 98.4% | 96.8% | 91.8% | **96.35%** |

Each row: **10 tasks/suite × 50 trials/task × 4 suites = 2,000 episodes**, client
seed 7. Fine-tuning: **2×A800-80GB, global batch 64, 30,000 steps, ~28.4 hours**
including the final save. These are independent evaluations using the upstream
client, not a paired superiority claim or hardware minimum.

![Success rate comparison with confidence intervals](docs/figures/libero_sr_comparison.png)

[Results and limitations](docs/results.md) · [Protocol](docs/method.md) · [Recorded environment](docs/env_snapshot.md)

## Quick start

**Prerequisites:** Linux, [uv](https://docs.astral.sh/uv/), GPU/driver for the
policy server and working EGL for headless simulation. First follow
[setup.md](docs/setup.md) to install the pinned openpi environment and the
separate simulator environment. Clone with submodules:

```bash
git clone --recurse-submodules https://github.com/Jinfeng50/openpi-libero-reproduction.git
cd openpi-libero-reproduction
source scripts/env.sh
```

After installation, start the policy server in terminal 1:

```bash
cd "$OPENPI_DIR"
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

In terminal 2, from the repository root, evaluate **one task / one episode**:

```bash
source scripts/env.sh
./scripts/eval.sh --task-suite-name libero_spatial --task-ids 0 \
  --num-trials-per-task 1 --output-dir experiments/smoke \
  --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
```

Inspect `experiments/smoke/{episodes.csv,metadata.json,summary.json,videos/}`.
The first server launch may download weights and compile JAX. A smoke test is
an integration check; it does not reproduce the full result table.

| Your goal | Start here |
|---|---|
| Evaluate public weights without training | [Installation + full evaluation](docs/setup.md) |
| Fine-tune pi05_base on original LIBERO | [Training recipe](docs/setup.md#5-full-fine-tuning) |
| Test robustness on LIBERO-Plus | [Variant installation + evaluation](docs/benchmarks.md) |
| Understand data and normalization | [Data guide](docs/data.md) |
| Explore the independent latent critic | [Research record, including negative results](docs/world_model_direction.md) |

## Benchmark coverage

| Benchmark | Available | Results |
|---|---|---|
| LIBERO Spatial / Object / Goal / 10 | Training recipe + evaluation | Archived above |
| LIBERO-90 | Evaluation entry point | Not evaluated |
| LIBERO-Plus | Evaluation + experimental training-data config | Not evaluated |

LIBERO-Plus uses expanded tasks and **one trial per task**, not original
LIBERO's 50-trial protocol. The variant guide links evaluation assets and
training datasets separately. An experimental Plus training config maps its published LeRobot fields; its
full training run is unverified. Changing an evaluation flag does not change training data.

## Repository map

```text
scripts/env.sh             portable paths and environment overrides
scripts/eval_libero.py     original / Plus evaluation and episode records
scripts/run_full_pipeline.sh  normalization → training → serving → evaluation
scripts/plot_results.py    CSV → result figure (PNG + SVG)
scripts/make_demo.py       real rollout MP4 → lightweight GIF
src/openpi_libero_reproduction/  protocol, transition and optional critic tools
tests/                     CPU checks
experiments/               compact archived CSV results
docs/                      setup, protocols, visuals and demos
third_party/               pinned openpi and LIBERO submodules
```

## Checks and contributions

With the evaluation environment installed:

```bash
source scripts/env.sh
"$EVAL_PYTHON" -m unittest discover -s tests -v
"$EVAL_PYTHON" scripts/eval_libero.py --help
```

For plotting, install `matplotlib` into the interpreter you use, then run
`python scripts/plot_results.py`. Useful contributions include verified hardware
recipes, variant results with metadata, and reproducible bug reports. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [troubleshooting](docs/troubleshooting.md).

## Attribution and license

Built on [openpi](https://github.com/Physical-Intelligence/openpi),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus). This is an independent
reproduction project, not an official release from those teams. Cite the
upstream model and benchmarks when using them.

Repository tooling is [Apache-2.0](LICENSE). Upstream code, weights and benchmark
assets retain their respective terms. Original screenshots, CSVs and selected
simulation clips document the experiments; they do not redistribute weights.
