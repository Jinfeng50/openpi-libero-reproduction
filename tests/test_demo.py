import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from scripts.make_demo import main


class DemoTest(unittest.TestCase):
    def test_gif_keeps_multiple_frames_and_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = (
                Path(directory) / "input.mp4",
                Path(directory) / "output.gif",
            )
            imageio.mimwrite(
                source,
                [np.full((32, 32, 3), i * 25, dtype=np.uint8) for i in range(10)],
                fps=10,
            )
            with patch.object(
                sys,
                "argv",
                ["demo", str(source), str(output), "--width", "48", "--fps", "5"],
            ):
                main()
            with Image.open(output) as preview:
                self.assertEqual(preview.size, (48, 48))
                self.assertEqual(preview.n_frames, 5)
                self.assertEqual(preview.info["duration"], 200)


if __name__ == "__main__":
    unittest.main()
