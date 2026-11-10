# Datasets and normalization

## Original LIBERO training

The archived fine-tune used `physical-intelligence/libero` in LeRobot format:
1,693 episodes, 273,465 frames, 7 action dimensions and 8 state dimensions.
See the [upstream training recipe](../third_party/openpi/examples/libero/README.md)
and [dataset](https://huggingface.co/datasets/physical-intelligence/libero).

```bash
source scripts/env.sh
uv run --project "$OPENPI_DIR" python -c \
  'from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; d = LeRobotDataset("physical-intelligence/libero"); print(d.num_episodes, len(d))'
```

The pinned loader uses `HF_LEROBOT_HOME`; keep this cache on storage with enough
space. Loading downloads missing dataset files. Dataset revisions can change:
record the Hugging Face revision and metadata in new experiments. The original
archive does not provide an immutable dataset revision, so exact replay of the
training data cannot be guaranteed from the dataset name alone.

## Normalization

For fine-tuning from `pi05_base`, compute statistics using the selected training
data and config. For evaluation, use the statistics bundled with the evaluated
checkpoint. Do not mix statistics from a different checkpoint or dataset.

```bash
cd "$OPENPI_DIR"
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

Statistics are generated under `assets/pi05_libero/physical-intelligence/libero/`.
The policy server loads checkpoint assets when serving that checkpoint.

## Robustness benchmarks

[benchmarks.md](benchmarks.md) documents LIBERO-Plus evaluation assets, its
separate training datasets, protocol and original/variant isolation.
No Plus training run or success-rate result is included yet.
