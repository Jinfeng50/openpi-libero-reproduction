#!/usr/bin/env python3
"""Render the archived original-LIBERO comparison from CSV, with Wilson intervals."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_results(path):
    with path.open(newline="") as handle:
        return {
            row["suite"]: (float(row["total_success_rate"]), int(row["total_episodes"]))
            for row in csv.DictReader(handle)
        }


def wilson(p, n):
    if n <= 0 or not 0 <= p <= 1:
        raise ValueError("invalid success rate or episode count")
    z = 1.959963984540054
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return center - half, center + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/figures/libero_sr_comparison.png"
    )
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    sources = [
        ("Official checkpoint", "baseline_official.csv", "#2563eb"),
        (
            "Full fine-tune",
            "pi05_libero_2gpu_20260610_1529_eval_sr_summary.csv",
            "#0d9488",
        ),
    ]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="#f8fafc")
    ax.set_facecolor("#f8fafc")
    for index, (label, file, color) in enumerate(sources):
        data = read_results(ROOT / "experiments" / file)
        values = np.array([data[s][0] * 100 for s in suites])
        bounds = [wilson(*data[s]) for s in suites]
        errors = np.array(
            [[v - low * 100, high * 100 - v] for v, (low, high) in zip(values, bounds)]
        ).T
        x = np.arange(4) + (index - 0.5) * 0.34
        ax.bar(x, values, width=0.30, color=color, label=label, zorder=3)
        ax.errorbar(
            x,
            values,
            yerr=errors,
            fmt="none",
            ecolor="#334155",
            capsize=3,
            lw=1,
            zorder=4,
        )
        for at, value in zip(x, values):
            ax.text(
                at,
                value - 7,
                f"{value:.1f}",
                ha="center",
                color="white",
                fontsize=10,
                weight="bold",
            )
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(range(4), ["Spatial", "Object", "Goal", "LIBERO-10"])
    ax.grid(axis="y", color="#e2e8f0", zorder=0)
    ax.tick_params(length=0, pad=9)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    fig.text(
        0.08,
        0.94,
        "Original LIBERO · reproduced",
        fontsize=20,
        weight="bold",
        color="#0f172a",
    )
    fig.text(
        0.08,
        0.885,
        "500 episodes / suite  •  seed 7  •  independent evaluations",
        color="#64748b",
    )
    fig.text(
        0.08,
        0.03,
        "95% Wilson intervals; episode independence assumed. No variant results shown.",
        fontsize=9,
        color="#64748b",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(args.output.with_suffix(".svg"), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
