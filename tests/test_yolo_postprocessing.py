import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from smtornado.nn.model import SMTNet
from smtornado.tools.coordinates import Result


class YoloPostprocessingTests(unittest.TestCase):
    def test_one_transfer_per_box_array_and_stable_detection_order(self):
        # Avoid constructing or downloading a YOLO backbone: exercise the
        # public predict boundary with representative normalized box tensors.
        model = SMTNet(model_type="not-initialized")
        model.model_type = "yolo"
        confs = torch.tensor([0.9, 0.2, 0.7])
        xywhn = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9], [0.5, 0.6, 0.7, 0.8]]
        )
        data = {
            key: dict(
                timestamp=key,
                initial_image=key,
                image_index=i + 1,
                boundary_image_size=12638,
            )
            for i, key in enumerate(("empty.png", "image.png"))
        }
        confidences = Mock()
        confidences.detach.return_value = confidences
        confidences.cpu.return_value = confs
        coordinates = Mock()
        coordinates.detach.return_value = coordinates
        coordinates.cpu.return_value = xywhn

        class Boxes:
            conf = confidences
            xywhn = coordinates

            def __len__(self):
                return 3

        database = Mock()
        outputs = iter([[SimpleNamespace(boxes=[])], [SimpleNamespace(boxes=Boxes())]])
        with patch.object(model, "predict_yolo", return_value=outputs):
            actual = model.predict(data, list(data), database=database)

        self.assertEqual(len(actual), 3)
        for i, result in enumerate(actual):
            expected = Result(data["image.png"], [confs[i], *xywhn[i]], variant="yolo")
            self.assertEqual(result.timestamp, expected.timestamp)
            self.assertEqual(result.yolo_confidence, expected.yolo_confidence)
            self.assertEqual(result.coordinates, expected.coordinates)
        self.assertEqual(database.add.call_count, 3)
        confidences.cpu.assert_called_once()
        coordinates.cpu.assert_called_once()


if __name__ == "__main__":
    unittest.main()
