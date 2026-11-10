# Official checkpoint reproduction

Checkpoint: `gs://openpi-assets/checkpoints/pi05_libero`.
The archived upstream-client evaluation used seed 7, five executed actions per
replan, 50 trials/task and 10 tasks/suite.

| Suite | Successes / episodes | Success rate |
|---|---:|---:|
| Spatial | 491 / 500 | 98.2% |
| Object | 494 / 500 | 98.8% |
| Goal | 484 / 500 | 96.8% |
| LIBERO-10 | 463 / 500 | 92.6% |
| Total | 1,932 / 2,000 | 96.60% |

The machine-readable record is [baseline_official.csv](../experiments/baseline_official.csv).
It transcribes the historical documented aggregate results; full raw logs and
model weights are not distributed in this Git repository. Selected real
rollouts and their provenance are available in [demos](demos/README.md).

Follow [setup.md](setup.md) for a fresh installation and public-checkpoint
smoke test. New runtime/library versions and policy RNG sequences can change
results. These numbers are an independent reproduction, not the paper's table.
