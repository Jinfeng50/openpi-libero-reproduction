import unittest
import tempfile
from pathlib import Path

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
