import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts.analyze_world_model_ablation import exact_mcnemar_p, merge_outcomes, paired_rows


class WorldModelAblationAnalysisTest(unittest.TestCase):
    def test_exact_mcnemar_known_values(self):
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(1, 1), 1.0)
        self.assertAlmostEqual(exact_mcnemar_p(0, 5), 0.0625)

    def test_paired_rows_count_each_outcome(self):
        keys = [("suite", 0, episode, 7) for episode in range(4)]
        baseline = dict(zip(keys, [True, True, False, False]))
        world_model = dict(zip(keys, [True, False, True, False]))
        suite, aggregate = paired_rows(baseline, world_model)
        self.assertEqual(suite["both_success"], 1)
        self.assertEqual(suite["baseline_only"], 1)
        self.assertEqual(suite["world_model_only"], 1)
        self.assertEqual(suite["both_failure"], 1)
        self.assertEqual(suite["delta_pp"], 0.0)
        self.assertEqual(suite, {**aggregate, "suite": "suite"})

    def test_requires_exactly_paired_keys(self):
        with self.assertRaises(ValueError):
            paired_rows({("suite", 0, 0, 7): True}, {("suite", 0, 1, 7): True})

    def _run_parallel(self, controllers, gpu_ids="0 1"):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "scripts").symlink_to(scripts, target_is_directory=True)
        (root / "checkpoints/pi05_libero/test/29999").mkdir(parents=True)
        (root / "critic.pt").touch()

        # Replace only the server and GPU jobs. Run the real paired analysis.
        binaries = root / ".venv/bin"
        binaries.mkdir(parents=True)
        server = binaries / "python"
        server.write_text('#!/bin/sh\necho "server listening on 0.0.0.0:$3"\nexec sleep 30\n')
        server.chmod(0o755)
        job = binaries / "timeout"
        job.write_text(
            '#!/bin/sh\ncase "$*" in *"--controller baseline"*) sr=0.8 ;; *) sr=0.3 ;; esac\n'
            'echo "Total episodes: 10"\necho "Total success rate: $sr"\n'
        )
        job.chmod(0o755)

        run = root / "experiments/test"
        for controller, successes in (("baseline", 8), ("world_model", 3)):
            target = run / "transitions" / controller
            target.mkdir(parents=True)
            for task in range(10):
                np.savez(
                    target / f"{task}.npz", suite="libero_spatial",
                    task_id=task, episode_idx=0, seed=7, episode_success=task < successes,
                )

        env = dict(
            os.environ, REPO_ROOT=str(root), OPENPI_DIR=str(root), EVAL_PYTHON=sys.executable,
            PATH=str(binaries) + os.pathsep + os.environ["PATH"], CONFIG="pi05_libero",
            EXP_NAME="test", RUN_ID="test", CHECKPOINT_STEP="29999",
            WORLD_MODEL_CHECKPOINT=str(root / "critic.pt"), WORLD_MODEL_ENCODER_WEIGHTS="none",
            GPU_IDS=gpu_ids, SUITES="libero_spatial", N_EPISODES_PER_TASK="1",
            CONTROLLERS=controllers, SERVER_PORT_BASE="8700", JOB_TIMEOUT_SECONDS="60",
        )
        result = subprocess.run(
            ["bash", str(scripts / "run_world_model_ablation_parallel.sh")],
            env=env, capture_output=True, text=True, timeout=15,
        )
        return result, run

    def test_parallel_runner_preserves_roles_when_world_model_launches_first(self):
        result, run = self._run_parallel("world_model baseline")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (run / "paired_counts.csv").open(newline="") as handle:
            aggregate = list(csv.DictReader(handle))[-1]
        self.assertEqual(aggregate["baseline_success"], "8")
        self.assertEqual(aggregate["world_model_success"], "3")
        self.assertEqual(float(aggregate["delta_pp"]), -50.0)

    def test_parallel_runner_rejects_duplicate_controllers(self):
        result, run = self._run_parallel("baseline baseline", gpu_ids="0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate controller", result.stderr)
        self.assertFalse((run / "paired_counts.csv").exists())

    def test_single_controller_skips_paired_analysis(self):
        result, run = self._run_parallel("baseline", gpu_ids="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((run / "paired_counts.csv").exists())

    def test_multiple_transition_roots_merge_without_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, success in enumerate((True, False)):
                for controller in ("baseline", "world_model"):
                    target = root / f"run_{index}" / controller
                    target.mkdir(parents=True)
                    np.savez_compressed(
                        target / f"episode_{index}.npz",
                        suite=np.asarray("suite"),
                        task_id=np.asarray(0),
                        episode_idx=np.asarray(index),
                        seed=np.asarray(7),
                        episode_success=np.asarray(success),
                    )
            baseline = merge_outcomes([root / "run_0", root / "run_1"], "baseline")
            self.assertEqual(len(baseline), 2)


if __name__ == "__main__":
    unittest.main()
