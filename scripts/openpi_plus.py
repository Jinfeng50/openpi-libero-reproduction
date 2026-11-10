#!/usr/bin/env python3
"""Run pinned openpi with the published LIBERO-Plus LeRobot feature mapping.

Usage: python scripts/openpi_plus.py {norm,train,serve} <upstream arguments>
This adds one config in memory; upstream source files are never edited.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import runpy
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "Sylvest/libero_plus_lerobot"
FEATURE_MAPPING = {
    "observation/image": "observation.images.front",
    "observation/wrist_image": "observation.images.wrist",
    "observation/state": "observation.state",
    "actions": "action",
    "prompt": "prompt",
}


def register_config():
    from openpi.training import config
    from openpi import transforms

    @dataclasses.dataclass(frozen=True)
    class PlusData(config.LeRobotLiberoDataConfig):
        def create(self, assets_dirs, model_config):
            base = super().create(assets_dirs, model_config)
            return dataclasses.replace(
                base,
                repack_transforms=transforms.Group(
                    inputs=[transforms.RepackTransform(FEATURE_MAPPING)]
                ),
                action_sequence_keys=("action",),
            )

    base = config.get_config("pi05_libero")
    plus = dataclasses.replace(
        base,
        name="pi05_libero_plus",
        data=PlusData(
            repo_id=DATASET_ID,
            base_config=config.DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
    )
    # The registry is specific to the pinned openpi revision; test before upgrading.
    config._CONFIGS_DICT[plus.name] = plus
    return plus


def main():
    stages = {
        "norm": "compute_norm_stats.py",
        "train": "train.py",
        "serve": "serve_policy.py",
    }
    if len(sys.argv) < 2 or sys.argv[1] not in stages:
        raise SystemExit(__doc__)
    upstream = Path(
        os.environ.get("OPENPI_DIR", REPO_ROOT / "third_party/openpi")
    ).resolve()
    stage = sys.argv[1]
    script = upstream / "scripts" / stages[stage]
    if not script.is_file():
        raise FileNotFoundError(f"Initialize the openpi submodule: {script}")
    register_config()
    sys.argv = [str(script), *sys.argv[2:]]
    os.chdir(upstream)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
