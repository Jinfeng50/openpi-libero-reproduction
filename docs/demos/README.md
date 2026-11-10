# Real rollout gallery

These are selected **official pi05_libero** evaluation clips from original
LIBERO Spatial, not generated illustrations and not LIBERO-Plus results.
Both show “pick up the black bowl on the wooden cabinet and place it on the
plate,” once successfully and once unsuccessfully.

The archived run used client seed 7 and 50 trials/task. The upstream video
filenames do not include episode indices and may overwrite earlier videos of
the same task/outcome. Therefore the exact trial index is unknown; the clips
are illustrative examples, not a complete or randomly selected sample.
[provenance.json](provenance.json) records the source run, original filenames,
checkpoint and SHA-256 checksums of the copied MP4s. No private paths are needed.

GIFs are downsampled to 320 pixels wide at 8 FPS without intentionally changing
playback speed. MP4s are unchanged copies. Rebuild from the repository root:

```bash
python scripts/make_demo.py docs/demos/libero_spatial_success.mp4 docs/demos/libero_spatial_success.gif
python scripts/make_demo.py docs/demos/libero_spatial_failure.mp4 docs/demos/libero_spatial_failure.gif
```

The script requires `imageio[ffmpeg]` and Pillow (available in the evaluation
environment). Full benchmark rollouts stay outside Git; only these small
curated assets are versioned.
