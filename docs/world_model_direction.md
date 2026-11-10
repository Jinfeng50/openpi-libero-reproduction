# Optional latent-critic research

This independent extension freezes pi0.5 and uses a frozen two-view ResNet18
encoder plus a small latent-change, termination and episode-success critic.
It scores overlapping policy chunks without updating the policy. It is not a
video-generating foundation model or a demonstrated improvement to control.

## Recorded results

| Paired pilot | Baseline | Selector | Difference | Exact McNemar p |
|---|---:|---:|---:|---:|
| Original 10-action critic input | 95.75% | 94.25% | −1.50pp | 0.4050 |
| Corrected 5-action input | 96.50% | 95.25% | −1.25pp | 0.4421 |

Each controller used **10 episodes/task × 10 tasks/suite × 4 suites = 400
episodes**, not 100 episodes/task. Both are negative pilot results. The
aligned critic's offline success AUROC was 0.8957 (original: 0.8732), but this
did not establish a closed-loop gain. The offline collection contained 400
episodes / 13,140 transitions, split into 264 train, 89 validation and 47 test
episodes. Splits are deterministic filename hashes at episode granularity;
they are **not held-out task splits**. Metrics over transitions share repeated
episode labels and must not be interpreted as independent episode trials.

Sources:
- [original paired pilot](../experiments/world_model_ablation_pilot_20260819_0920_summary.csv)
- [aligned paired pilot](../experiments/world_model_aligned_pilot_20260819_1100_summary.csv)
- [offline evaluation](../experiments/world_model_pilot_20260819_0740_evaluation_summary.csv)
- [aligned offline evaluation](../experiments/world_model_pilot_20260819_0740_aligned_evaluation_summary.csv)

Critic latency measurements exclude image encoding and were taken on shared
hardware. Latent MSE cannot rank different representations with different
scales. Checkpoints/raw transition archives are not publicly distributed here;
the following commands collect and train your own.

## Collect → encode → train → evaluate

Start a policy server using [setup.md](setup.md), then:

```bash
source scripts/env.sh
./scripts/eval.sh --task-suite-name libero_spatial --num-trials-per-task 10 \
  --output-dir experiments/critic_collection \
  --record-transitions "$REPO_ROOT/experiments/critic_collection/transitions"
"$EVAL_PYTHON" scripts/precompute_world_latents.py \
  --data-dir experiments/critic_collection/transitions \
  --output-dir experiments/critic_latents --device cpu
"$EVAL_PYTHON" scripts/train_world_model.py \
  --data-dir experiments/critic_latents --output-dir experiments/critic \
  --action-source selected_actions --device cpu
"$EVAL_PYTHON" scripts/evaluate_world_model.py \
  --data-dir experiments/critic_latents --checkpoint experiments/critic/critic.pt \
  --device cpu --output-json experiments/critic/evaluation.json
```

The first encoding downloads ImageNet ResNet18 weights through torch's cache.
Use `--device cuda:0` when allocated a suitable GPU. Executed action horizons
must match future-frame horizons; partial terminal transitions need separate
interpretation because fewer than five actions may actually execute.

```bash
./scripts/eval.sh --controller world_model \
  --world-model-checkpoint experiments/critic/critic.pt \
  --task-suite-name libero_spatial --num-trials-per-task 1 \
  --output-dir experiments/critic_control_smoke
```

The selector keeps only chunks that cover the full next execution horizon.
The baseline always executes the newest chunk directly. For paired multi-GPU
experiments, `scripts/run_world_model_ablation_parallel.sh` accepts explicit
`GPU_IDS`, `SUITES`, `EXP_NAME` and `WORLD_MODEL_CHECKPOINT`; each controller /
suite pair requires its own GPU. `scripts/collect_world_model_data_parallel.sh`
is an optional four-GPU data collector. These launchers target original LIBERO;
use the general evaluation client for variant runs.

## Useful next checks

Measure full encoder + critic latency, test candidate ranking from identical
simulator states, freeze thresholds/hyperparameters before held-out evaluation,
and report uncertainty across tasks/seeds. Better offline discrimination alone
is not evidence of better action selection.
