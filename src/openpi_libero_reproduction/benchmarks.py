"""Small protocol helpers shared by LIBERO and its drop-in variants."""

from __future__ import annotations

import json
from pathlib import Path

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def trial_count(benchmark: str, requested: int | None) -> int:
    count = (
        requested
        if requested is not None
        else (1 if benchmark == "libero_plus" else 50)
    )
    if count <= 0 or (benchmark == "libero_plus" and count != 1):
        raise ValueError(
            "LIBERO-Plus requires one trial per task; LIBERO requires a positive count"
        )
    return count


def task_metadata(path: Path, suite: str) -> dict[str, dict]:
    """Join by task name, never by the upstream classification's 1-based IDs."""
    data = json.loads(path.read_text())
    result = {}
    for row in data[suite]:
        name = row["name"]
        if name in result:
            raise ValueError(f"duplicate task classification: {name}")
        result[name] = {
            "category": row["category"],
            "difficulty": row["difficulty_level"],
        }
    return result


def select_tasks(
    tasks: list, ids: list[int] | None, metadata: dict, category: str | None
) -> list[int]:
    selected = list(range(len(tasks))) if ids is None else ids
    if len(set(selected)) != len(selected) or any(
        i < 0 or i >= len(tasks) for i in selected
    ):
        raise ValueError("task IDs must be unique and within the selected suite")
    if category is not None:
        selected = [
            i
            for i in selected
            if metadata.get(tasks[i].name, {}).get("category") == category
        ]
    if not selected:
        raise ValueError("no tasks match the requested task IDs/category")
    return selected


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot summarize an empty evaluation")
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)

    def rates(items):
        successes = sum(int(item["success"]) for item in items)
        return {
            "episodes": len(items),
            "successes": successes,
            "success_rate": successes / len(items),
        }

    return {
        **rates(rows),
        "categories": {name: rates(items) for name, items in sorted(groups.items())},
    }


def load_initial_states(suite, task_id):
    """Allow LIBERO's NumPy state arrays under PyTorch's restricted loader."""
    import numpy as np
    import torch

    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.float32)),
        ]
    ):
        return suite.get_task_init_states(task_id)
