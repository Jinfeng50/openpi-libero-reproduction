#!/usr/bin/env bash
# Source from any directory. Every public path can be overridden before sourcing.
export REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/third_party/openpi}"
export LIBERO_DIR="${LIBERO_DIR:-$REPO_ROOT/third_party/LIBERO}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/openpi}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HF_HOME/lerobot}"
export TORCH_HOME="${TORCH_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/torch}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$REPO_ROOT/.cache/libero-config}"
export EVAL_PYTHON="${EVAL_PYTHON:-$REPO_ROOT/.venv-eval/bin/python}"
export PYTHONPATH="$LIBERO_DIR:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
