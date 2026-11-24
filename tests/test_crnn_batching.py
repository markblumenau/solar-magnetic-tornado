import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from smtornado.nn.model import SMTNet
from smtornado.nn.utils import form_batches, get_contiguous_sequences

START = dt.datetime(2025, 1, 1)


def paths(offsets, segment=0):
    return [
        f"{START + dt.timedelta(seconds=t):%Y-%m-%dT%H%M%SZ}_{segment}.png"
        for t in offsets
    ]


class BatchingTests(unittest.TestCase):
    def test_empty_and_singleton_segments(self):
        start = (START, paths([0])[0])
        gap = dt.timedelta(minutes=6)
        tol = dt.timedelta(seconds=2)
        self.assertEqual(get_contiguous_sequences([], gap, tol), [])
        self.assertEqual(get_contiguous_sequences([start], gap, tol), [[start]])
        self.assertEqual(form_batches([start[1]], 1, 6, 0), [[start[1]]])

    def test_cadence_overlap_and_leftover_per_segment(self):
        first = paths([0, 358, 720, 1080, 1440, 1800, 2160, 2520], 3)
        second = paths([0, 360, 720], 4)
        too_short = paths([3020, 3380], 3)
        # A 3-second offset must split this segment, despite matching timestamps
        # in another segment. The valid epsilon boundary above is inclusive.
        bad_gap = paths([0, 357, 717], 5)
        with self.assertWarnsRegex(
            UserWarning, r"Segment 3: 1 frame\(s\) left unused"
        ) as raised:
            result = form_batches(
                first[::-1] + second[::-1] + too_short + bad_gap + ["bad.txt"],
                4,
                6,
                1,
                epsilon=2,
                verbose=True,
            )
        self.assertEqual(result, [first[:4], first[3:7]])
        self.assertEqual(len(raised.warnings), 1)

    def test_glob_and_no_valid_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            first = [Path(directory) / name for name in paths([0, 360])]
            for file in first:
                file.touch()
            self.assertEqual(
                form_batches(str(Path(directory) / "*.png"), 2, 6, 0),
                [[str(p) for p in first]],
            )
            with self.assertWarnsRegex(UserWarning, "No valid batches"):
                self.assertIsNone(form_batches(first, 3, 6, 0))

    def test_predict_reuses_overlapping_frames_in_order_and_not_between_calls(self):
        model = SMTNet(pretained_init=False, hidden_size=4, rnn_out=4, rnn_layers=1)
        # Use small sentinel tensors to keep this independent of disk and CNN
        # runtime. Tests run through actual predict and production batching.
        files = paths(range(0, 35 * 360, 360))
        by_path = {name: i for i, name in enumerate(files)}

        def fake_read(path, mode):
            self.assertEqual(mode, 0)
            return by_path[path]

        def observe(tensor):
            actual_windows.append(tensor[0, :, 0, 0, 0].tolist())
            return torch.tensor([[1.0, 0.0]])

        class SentinelTransform(torch.nn.Module):
            def forward(self, i):
                return torch.full((1, 2, 2), float(i))

        model.transforms = SentinelTransform()
        with (
            patch("smtornado.nn.model.IMGSZ_CRNN", 2),
            patch("smtornado.nn.model.cv2.imread", side_effect=fake_read) as read,
            patch.object(model, "forward", side_effect=observe),
        ):
            for calls in (35, 70):
                actual_windows = []
                self.assertEqual(model.predict({}, files, device="cpu"), [])
                self.assertEqual(actual_windows, [list(range(20)), list(range(15, 35))])
                self.assertEqual(read.call_count, calls)

        with (
            patch("smtornado.nn.model.cv2.imread") as read,
            self.assertWarnsRegex(UserWarning, "No valid batches"),
        ):
            self.assertEqual(model.predict({}, files[:19], device="cpu"), [])
            read.assert_not_called()

    def test_feature_cache_keeps_encoder_layout_scores_and_cutoff(self):
        model = SMTNet(pretained_init=False, hidden_size=4, rnn_out=4, rnn_layers=1)
        layouts = []
        logits = []

        class Encoder(torch.nn.Module):
            def forward(self, frame):
                layouts.append((frame.shape, frame.stride(), self.training))
                return frame.mean().expand(1, 4)

        class CutoffHead(torch.nn.Module):
            def forward(self, x):
                # Exact cutoff and adjacent-but-different probabilities on
                # float32, so a changed comparison or order cannot pass.
                return x.new_tensor([[0.0, self.bias]])

        class Normalize(torch.nn.Module):
            def forward(self, i):
                return torch.full((1, 2, 2), float(i))

        model.feature_extractor = Encoder()
        model.fc = CutoffHead()
        model.transforms = Normalize()
        zeros = paths(range(0, 35 * 360, 360))
        ones = paths(range(0, 20 * 360, 360), segment=1)
        files = zeros + ones
        values = {p: i for i, p in enumerate(files)}
        desc = {
            p: dict(
                timestamp=p,
                initial_image=p,
                image_index=int(p.split("_")[-1].split(".")[0]),
                boundary_image_size=12638,
            )
            for p in files
        }
        with (
            patch("smtornado.nn.model.IMGSZ_CRNN", 2),
            patch("smtornado.nn.model.cv2.imread", side_effect=lambda p, _: values[p]),
            model.fc.register_forward_hook(lambda _, __, x: logits.append(x.clone())),
        ):
            for shift, detection_count in ((-1e-6, 0), (0.0, 60), (1e-6, 60)):
                with self.subTest(shift=shift):
                    model.fc.bias = shift
                    layouts.clear()
                    logits.clear()
                    old = model.predict(
                        desc, files, device="cpu", cache_video_features=False
                    )
                    old_logits = logits[:]
                    self.assertEqual(len(layouts), 60)
                    layouts.clear()
                    logits.clear()
                    new = model.predict(desc, files, device="cpu")
                    self.assertEqual(len(layouts), 55)
                    self.assertTrue(
                        all(x == ((1, 1, 2, 2), (80, 4, 2, 1), False) for x in layouts)
                    )
                    torch.testing.assert_close(
                        torch.cat(logits), torch.cat(old_logits), rtol=0, atol=0
                    )
                    self.assertEqual(len(new), detection_count)
                    self.assertEqual(
                        [(r.timestamp, r.crnn_confidence) for r in new],
                        [(r.timestamp, r.crnn_confidence) for r in old],
                    )
                    if detection_count:
                        self.assertEqual(
                            [r.timestamp for r in new], zeros[:20] + zeros[15:] + ones
                        )


if __name__ == "__main__":
    unittest.main()
