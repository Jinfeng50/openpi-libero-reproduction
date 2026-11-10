# Optional experiment tracking

Training works with `WANDB_MODE=disabled` by default. To log to your own account:

```bash
source scripts/env.sh
cd "$OPENPI_DIR"
uv run wandb login
cd "$REPO_ROOT"
WANDB_MODE=online WANDB_PROJECT=openpi-libero GPU_IDS=0,1 BATCH_SIZE=64 \
  ./scripts/run_full_pipeline.sh tracked 2
```

Set `WANDB_ENTITY` only when your account/team needs it. Do not copy another
user's entity or run ID. For disconnected machines, use `WANDB_MODE=offline`
and sync the resulting local run later with your own credentials.
