import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch
from uuid import UUID

import numpy as np

from smtornado.tools.basic import Bbox, Tornado
from smtornado.tools.coordinates import Coordinates
from smtornado.tools.sorter import TornadoSorter


class LegacySorter(TornadoSorter):
    def cleanup(self):
        super().cleanup()
        gc.collect()


class SorterTest(unittest.TestCase):
    def test_same_tracks_and_export_order_without_forced_collection(self):
        def run(cls):
            start = np.datetime64("2025-01-01T00:00:00")
            bboxes = [
                Bbox(
                    start + np.timedelta64(t * 360, "s"),
                    Coordinates(
                        x=x,
                        y=0.5,
                        w=0.05,
                        h=0.1,
                        variant="yolo+absolute",
                        boundary_image_size=12638,
                        custom_segment_overlap=False,
                    ),
                )
                for t in range(8)
                for x in (0.1, 0.25, 0.40 + 0.005 * (t % 2))
            ][::-1]
            order = []
            dump = Tornado.dump

            def track(tornado, folder):
                order.append(tornado.unique_id)
                return dump(tornado, folder)

            with (
                TemporaryDirectory() as d,
                patch(
                    "smtornado.tools.basic.uuid4",
                    side_effect=(UUID(int=i) for i in range(1, 30)),
                ),
                patch.object(Tornado, "dump", track),
            ):
                sorter = cls(d, maxlen=2, max_dist=0.1)
                before = perf_counter()
                sorter.sort(bboxes)
                active = [t.unique_id for t in sorter.active_tornadoes]
                sorter.finalize()
                elapsed = perf_counter() - before
                exports = [(n, (Path(d) / f"{n}.json").read_bytes()) for n in order]
                return active, exports, elapsed

        old_active, old_exports, old_time = run(LegacySorter)
        active, exports, elapsed = run(TornadoSorter)
        self.assertEqual(active, old_active)
        self.assertEqual(exports, old_exports)
        self.assertGreater(len(exports), len(active))
        print(
            f"24 boxes with real ordered JSON exports: {old_time:.3f} -> {elapsed:.3f} s"
        )
