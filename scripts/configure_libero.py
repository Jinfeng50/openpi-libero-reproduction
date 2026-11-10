#!/usr/bin/env python3
"""Write a checkout-specific LIBERO config before its first interactive import."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.libero_dir.resolve() / "libero" / "libero"
    if not (root / "benchmark").is_dir():
        parser.error("--libero-dir must be a LIBERO or LIBERO-Plus checkout")
    config = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": root / "assets",
        "datasets": root.parent / "datasets",
    }
    args.config_dir.mkdir(parents=True, exist_ok=True)
    target = args.config_dir / "config.yaml"
    # JSON is valid YAML, avoiding a dependency just to initialize a config.
    with target.open("x") as handle:
        json.dump({key: str(value) for key, value in config.items()}, handle, indent=2)
        handle.write("\n")
    print(target.resolve())


if __name__ == "__main__":
    main()
