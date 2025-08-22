import gc
from pathlib import Path
from typing import Union

import numpy as np
from tqdm import tqdm

from .basic import Bbox, Tornado
from .constants import Y_IMGSZ

# Works only with YOLO as of now


def collapse_bboxes(bboxes: list[Bbox], epsilon: float = 0.01):
    bboxes_out = []
    collapsed = []
    for index in range(len(bboxes)):
        bbox = bboxes[index]
        if not bbox.overlap:
            bboxes_out.append(bbox)
            continue
        if index in collapsed:
            continue
        candidates = []
        for jndex in range(len(bboxes) - index - 1):
            if bboxes[jndex].time != bbox.time:
                break
            if not bboxes[jndex].overlap or (
                bboxes[jndex].overlap_interval != bbox.overlap_interval
            ):
                continue
            candidates.append(jndex)
        for candidate in candidates:
            distance = (
                bbox.coordinates.boundary_image_size
                / Y_IMGSZ
                * (bbox.coordinates.x - bboxes[candidate].coordinates.x)
            ) ** 2 + (bbox.coordinates.y - bboxes[candidate].coordinates.y) ** 2
            distance = np.sqrt(distance)
            if distance < epsilon:
                collapsed.append(candidate)
        bboxes_out.append(bbox)
    return bboxes_out


class TornadoSorter:
    def __init__(
        self,
        folder: Union[str, Path],
        maxlen: int = 10000,
        max_dist: float = 1,
        max_timestep: int = 10800,
        timeunit="s",
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.maxlen = maxlen
        self.max_dist = max_dist
        self.active_tornadoes = []
        self.max_timestep = max_timestep
        self.timeunit = timeunit
        # SDO launched in 2010
        self.current_time = np.datetime64("1970-01-01")

    def sort(self, bboxes):
        bboxes.sort(key=lambda item: (item.time, item.coordinates.x))
        bboxes = collapse_bboxes(bboxes)
        for bbox in tqdm(bboxes):
            self.current_time = bbox.time
            candidate = self.get_best_candidate(bbox)
            if candidate is None:
                self.active_tornadoes.append(Tornado(bbox=bbox))
            else:
                self.active_tornadoes[candidate].add_bbox(bbox)

            self.cleanup()

    def get_best_candidate(self, bbox: Bbox):
        candidates = []
        for index in range(len(self.active_tornadoes)):
            if (
                abs(bbox.time - self.active_tornadoes[index].time)
                < np.timedelta64(self.max_timestep, self.timeunit)
            ) and (
                abs(bbox.time - self.active_tornadoes[index].time)
                != np.timedelta64(0, "s")
            ):
                candidates.append(
                    [
                        index,
                        (
                            bbox.coordinates.boundary_image_size
                            / Y_IMGSZ
                            * (
                                bbox.coordinates.x
                                - self.active_tornadoes[index].coordinates.x
                            )
                        )
                        ** 2
                        + (
                            bbox.coordinates.y
                            - self.active_tornadoes[index].coordinates.y
                        )
                        ** 2,
                    ]
                )
        if len(candidates) == 0:
            return None
        best_candidate = np.argmin(np.array(candidates)[:, 1])
        if np.sqrt(candidates[best_candidate][1]) > self.max_dist:
            return None
        else:
            return candidates[best_candidate][0]

    def cleanup(self):
        for index in range(len(self.active_tornadoes) - self.maxlen):
            self.active_tornadoes[index].dump(self.folder)
        self.active_tornadoes = self.active_tornadoes[-self.maxlen :]
        to_pop = []
        for index in range(len(self.active_tornadoes)):
            if (
                self.active_tornadoes[index].time - self.current_time
            ) >= np.timedelta64(self.max_timestep, self.timeunit):
                to_pop.append(index)
        to_pop.sort()
        for index in to_pop[::-1]:
            self.active_tornadoes[index].dump(self.folder)
            self.active_tornadoes.pop(index)
        gc.collect()

    def finalize(self):
        for index in range(len(self.active_tornadoes) - 1, -1, -1):
            self.active_tornadoes[index].dump(self.folder)
            self.active_tornadoes.pop(index)
