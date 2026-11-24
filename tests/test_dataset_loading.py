import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from smtornado.nn.dataset import make_datasets


class DatasetLoadingTests(unittest.TestCase):
    def test_batches_keep_numeric_frame_order_and_independent_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in (0, 1):
                movie = root / f"video{label}_{label}"
                movie.mkdir()
                for frame in (10, 2, 1):
                    png = np.full((8, 8), frame + label, dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(movie / f"{frame}_tile.png"), png))

            train, _ = make_datasets(str(root), None, seq_len=3, frame_size=8)
            batch = next(iter(torch.utils.data.DataLoader(train, batch_size=2)))
            self.assertEqual(batch["images"].shape, (2, 3, 1, 8, 8))
            for i, label in enumerate(batch["target"].tolist()):
                expected = (torch.tensor([1, 2, 10]) + label) / 255
                expected = (expected - 0.1) / 0.15
                torch.testing.assert_close(batch["images"][i, :, 0, 0, 0], expected)
                self.assertTrue(batch["folder"][i].endswith(f"video{label}_{label}"))

            sample = train[0]
            before = sample["images"].clone()
            train[0]["images"].fill_(0)
            torch.testing.assert_close(sample["images"], before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
