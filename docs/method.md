# Method and evaluation protocol

The archived run fully fine-tuned `pi05_base` using upstream `pi05_libero`:
30,000 steps, global batch 64, two A800-80GB GPUs with FSDP, AdamW and gradient
clipping 1.0. The pinned configuration uses a 10,000-step warmup and 5e-5 peak
learning rate. The final checkpoint is step `29999`, not `30000`.
Training wall time was about 28.4 hours, including checkpoint saving.

The model predicts a 10-action chunk; the LIBERO evaluator executes five
actions before replanning. Inputs are the agent-view and wrist-view RGB images,
8-dimensional robot state and task instruction; output actions have seven
dimensions. Images are flipped in both axes and resized with padding, matching
the upstream client. The latest chunk is executed directly by default.

Original four-suite results use 10 tasks per suite, 50 trials per task, client
seed 7, and 500 episodes per suite. Step limits are Spatial 220, Object 280,
Goal 300 and LIBERO-10 520, after ten settling steps. LIBERO-90 uses a 400-step
limit. The two archived main results used the upstream client; the new local
client adds metadata, task selection and episode CSVs and has not been used
to re-establish those aggregate numbers.

The seed passed to the client does not reset the policy server's JAX RNG.
Record server restarts/sampling settings separately. Match task/initial-state
keys for paired tests, report absolute success rates and uncertainty, and do
not infer an improvement from a small observed difference alone.

LIBERO-Plus uses one trial per task and its own expanded task list. Its category
aggregates and complete protocol are described in [benchmarks.md](benchmarks.md).
The optional [latent critic](world_model_direction.md) is a separate research
extension, not part of the reproduced policy result.
