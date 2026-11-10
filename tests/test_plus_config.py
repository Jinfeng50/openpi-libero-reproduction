"""Optional check of the pinned openpi adapter without weights/data downloads."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("openpi"),
    "run in the openpi environment for the training-config check",
)
class PlusConfigTest(unittest.TestCase):
    def test_mapping_and_normalization_identity(self):
        from scripts.openpi_plus import DATASET_ID, register_config

        cfg = register_config()
        with tempfile.TemporaryDirectory() as directory:
            data = cfg.data.create(Path(directory), cfg.model)
        self.assertEqual(data.repo_id, DATASET_ID)
        self.assertEqual(data.asset_id, DATASET_ID)
        self.assertEqual(data.action_sequence_keys, ("action",))
        sample = {
            "observation.images.front": np.zeros((3, 224, 224), dtype=np.float32),
            "observation.images.wrist": np.ones((3, 224, 224), dtype=np.float32),
            "observation.state": np.zeros(8),
            "action": np.zeros((10, 7)),
            "prompt": "pick bowl",
        }
        packed = data.repack_transforms.inputs[0](sample)
        model_input = data.data_transforms.inputs[0](packed)
        self.assertEqual(model_input["image"]["base_0_rgb"].shape, (224, 224, 3))
        self.assertEqual(model_input["actions"].shape, (10, 7))
        self.assertEqual(model_input["prompt"], "pick bowl")
        self.assertTrue((model_input["image"]["left_wrist_0_rgb"] == 255).all())


if __name__ == "__main__":
    unittest.main()
