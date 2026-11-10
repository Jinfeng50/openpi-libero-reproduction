# Results

## Completed original LIBERO evaluations

| Checkpoint | Spatial | Object | Goal | LIBERO-10 | Mean |
|---|---:|---:|---:|---:|---:|
| Official pi0.5, independently reproduced | 98.2% | 98.8% | 96.8% | 92.6% | 96.60% |
| pi05_base → LIBERO, full fine-tune | 98.4% | 98.4% | 96.8% | 91.8% | 96.35% |

Each row has 500 episodes per suite and 2,000 overall, seed 7. Equal suite
sizes make the macro mean equal to pooled success rate. The fine-tuning run
used 2×A800-80GB, batch 64, 30,000 steps and about 28.4 hours. These rows are
independent evaluations, not a paired superiority test.

Sources: [official](../experiments/baseline_official.csv),
[fine-tune](../experiments/pi05_libero_2gpu_20260610_1529_eval_sr_summary.csv),
[training ledger](../experiments/results.csv). Checkpoint values in the ledger
are logical relative identifiers, not downloadable files. Fine-tuned weights
and complete raw logs are not publicly bundled here.

![Original LIBERO results](figures/libero_sr_comparison.png)

Regenerate with `python scripts/plot_results.py`; all values are read from CSV.
Bars use a 0–100% axis. Intervals are 95% Wilson intervals treating episodes as
Bernoulli trials; task/seed dependence is not modeled and the intervals are not
a paired significance test.

## Research extension

The independent latent-critic pilots were negative: original selector
95.75% → 94.25%, aligned selector 96.50% → 95.25%, each with 400 episodes per
controller. See [the research record](world_model_direction.md) for paired
statistics and limitations.

## Variants

LIBERO-Plus and LIBERO-90 have evaluation entry points but no completed results
in this repository. Missing results are not zero scores. Keep variant tables
separate and aggregate Plus with episode counts rather than averaging unequal
suite percentages.
