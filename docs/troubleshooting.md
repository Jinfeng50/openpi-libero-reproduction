# Troubleshooting

| Symptom | Check | Next action |
|---|---|---|
| `Weights only load failed` on initial states | Check torch version and evaluator | Use `scripts/eval.sh`; it allows the NumPy state types needed by LIBERO under the restricted loader |
| Wrong or missing files | Print `OPENPI_DIR`, `LIBERO_DIR`, `LIBERO_CONFIG_PATH` | Source `scripts/env.sh`; initialize submodules |
| LIBERO import prompts for paths | Check config directory | Run `scripts/configure_libero.py` before first import |
| Original tasks appear in a Plus run | Inspect `libero.libero.benchmark.__file__` | Use the Plus environment, checkout and config together |
| EGL / OpenGL initialization failure | Check NVIDIA driver and system EGL/GL libraries | Set `MUJOCO_GL=egl`; follow upstream renderer instructions |
| Very low success rate | Check checkpoint/config/norm_stats and image/action conventions | Use the assets bundled with that checkpoint; do not replace normalization blindly |
| Out of GPU memory | Check visible GPUs, batch size and competing processes | Select allocated devices explicitly and reduce batch size |
| Cache disk full | Inspect cache variables and free disk space | Set caches and `TMPDIR` to a large writable disk before launching |
| Server startup is slow | Read its log for downloads and JAX compilation | Wait for the listening message before starting a client |
| `episodes.csv` already exists | Check whether this is a partial or completed run | Select a new output directory; do not silently overwrite evidence |
| Plus motion-blur/Wand import fails | Check ImageMagick shared libraries | Install the system dependencies listed upstream |

A low success rate alone does not identify the cause. Keep the complete error
and run metadata when filing an issue; do not upload credentials or model files.
