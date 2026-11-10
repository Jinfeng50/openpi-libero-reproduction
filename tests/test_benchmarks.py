"""Protocol and output checks without simulator assets, weights or a GPU."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from openpi_libero_reproduction.benchmarks import (
    select_tasks,
    summarize,
    task_metadata,
    trial_count,
)
from scripts import eval_libero
from scripts.plot_results import wilson

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkProtocolTest(unittest.TestCase):
    def test_numpy_initial_states_with_restricted_torch_loader(self):
        import torch
        from openpi_libero_reproduction.benchmarks import load_initial_states

        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "task.pruned_init"
            states = np.zeros((2, 12), dtype=np.float64)
            torch.save(states, file)
            suite = SimpleNamespace(get_task_init_states=lambda task: torch.load(file))
            np.testing.assert_array_equal(load_initial_states(suite, 0), states)

    def test_variant_protocol_and_weighted_summary(self):
        self.assertEqual(trial_count("libero", None), 50)
        self.assertEqual(trial_count("libero_plus", None), 1)
        for benchmark, requested in (("libero", 0), ("libero_plus", 50)):
            with self.assertRaises(ValueError):
                trial_count(benchmark, requested)
        result = summarize(
            [{"category": "Camera", "success": 1}]
            + [{"category": "Noise", "success": 0}] * 3
        )
        self.assertEqual(result["success_rate"], 0.25)
        self.assertEqual(result["categories"]["Camera"]["success_rate"], 1)
        low, high = wilson(0.982, 500)
        self.assertLess(low, 0.982)
        self.assertGreater(high, 0.982)

    def test_plus_name_join_filter_and_episode_outputs(self):
        # A two-task fake simulator proves we do not assume ten tasks per suite.
        tasks = [
            SimpleNamespace(name="task_a", language="pick a"),
            SimpleNamespace(name="task_b", language="pick b"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module_path = root / "checkout/libero/libero/benchmark"
            module_path.mkdir(parents=True)
            classification = module_path / "task_classification.json"
            classification.write_text(
                json.dumps(
                    {
                        "libero_spatial": [
                            {
                                "id": 99,
                                "name": "task_a",
                                "category": "Camera Viewpoints",
                                "difficulty_level": 2,
                            },
                            {
                                "id": 1,
                                "name": "task_b",
                                "category": "Sensor Noise",
                                "difficulty_level": 1,
                            },
                        ]
                    }
                )
            )
            metadata = task_metadata(classification, "libero_spatial")
            self.assertEqual(
                select_tasks(tasks, None, metadata, "Camera Viewpoints"), [0]
            )
            for ids in ([2], [0, 0]):
                with self.assertRaises(ValueError):
                    select_tasks(tasks, ids, metadata, None)
            suite = SimpleNamespace(
                n_tasks=2,
                get_task=lambda i: tasks[i],
                get_task_init_states=lambda i: [np.zeros(1)],
            )
            benchmark = SimpleNamespace(
                __file__=str(module_path / "__init__.py"),
                get_benchmark_dict=lambda: {"libero_spatial": lambda: suite},
            )
            package = ModuleType("libero.libero")
            package.benchmark = benchmark
            package.get_libero_path = lambda key: str(root)
            env = SimpleNamespace(
                reset=lambda: None,
                set_init_state=lambda state: {},
                step=lambda action: ({}, 0, True, {}),
                close=lambda: None,
            )
            client = SimpleNamespace(infer=lambda obs: {"actions": np.zeros((10, 7))})
            argv = [
                "eval",
                "--benchmark",
                "libero_plus",
                "--output-dir",
                str(root / "results"),
                "--save-videos",
                "none",
                "--num-steps-wait",
                "0",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(sys.modules, {"libero.libero": package}),
                patch.object(
                    eval_libero, "_get_libero_env", return_value=(env, "pick")
                ),
                patch.object(
                    eval_libero,
                    "_prepare_observation",
                    return_value=(
                        np.zeros((8, 8, 3), dtype=np.uint8),
                        np.zeros((8, 8, 3), dtype=np.uint8),
                        np.zeros(8),
                    ),
                ),
                patch.object(
                    eval_libero.websocket_client_policy,
                    "WebsocketClientPolicy",
                    return_value=client,
                ),
            ):
                args = eval_libero.parse_args()
                self.assertEqual(eval_libero.eval_libero(args), (1.0, 2))
                with (args.output_dir / "episodes.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(
                    [row["category"] for row in rows],
                    ["Camera Viewpoints", "Sensor Noise"],
                )
                self.assertEqual(
                    json.loads((args.output_dir / "summary.json").read_text())[
                        "episodes"
                    ],
                    2,
                )
                with self.assertRaises(FileExistsError):
                    eval_libero.eval_libero(args)
                args.benchmark = "libero"
                with self.assertRaises(ValueError):
                    eval_libero.eval_libero(args)

    def test_pipeline_preserves_paths_and_existing_training_runs(self):
        with tempfile.TemporaryDirectory(prefix="pipeline space ") as directory:
            root = Path(directory)
            upstream = root / "openpi checkout"
            (upstream / "src/openpi").mkdir(parents=True)
            binaries = root / "bin"
            binaries.mkdir()
            uv = binaries / "uv"
            uv.write_text('#!/usr/bin/env bash\nprintf "%s\n" "$@" >> "$CALL_LOG"\n')
            uv.chmod(0o755)
            env = {
                **os.environ,
                "REPO_ROOT": str(root),
                "OPENPI_DIR": str(upstream),
                "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                "CALL_LOG": str(root / "calls"),
                "GPU_IDS": "0",
                "SKIP_NORM": "1",
                "SKIP_EVAL": "1",
                "RESUME": "1",
                "EXP_NAME": "test run",
            }
            subprocess.run(
                ["bash", str(ROOT / "scripts/run_full_pipeline.sh")],
                env=env,
                cwd=root,
                check=True,
                capture_output=True,
            )
            calls = (root / "calls").read_text().splitlines()
            self.assertIn("test run", calls)
            self.assertIn("--resume", calls)
            self.assertNotIn("--overwrite", calls)

    def test_config_initializer_and_paths_outside_repo(self):
        with tempfile.TemporaryDirectory(prefix="libero space ") as directory:
            root = Path(directory)
            checkout = root / "checkout"
            (checkout / "libero/libero/benchmark").mkdir(parents=True)
            config = root / "config"
            command = [
                sys.executable,
                str(ROOT / "scripts/configure_libero.py"),
                "--libero-dir",
                str(checkout),
                "--config-dir",
                str(config),
            ]
            subprocess.run(command, check=True, capture_output=True)
            data = json.loads((config / "config.yaml").read_text())
            self.assertEqual(data["assets"], str(checkout / "libero/libero/assets"))
            self.assertNotEqual(
                subprocess.run(command, capture_output=True).returncode, 0
            )
            env = {
                **os.environ,
                "OPENPI_DIR": str(root / "custom openpi"),
                "LIBERO_DIR": str(checkout),
            }
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1"; printf "%s\\n" "$OPENPI_DIR" "$LIBERO_DIR"',
                    "bash",
                    str(ROOT / "scripts/env.sh"),
                ],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.stdout.splitlines(), [env["OPENPI_DIR"], str(checkout)]
            )


if __name__ == "__main__":
    unittest.main()
