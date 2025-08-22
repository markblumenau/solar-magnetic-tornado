import json
from pathlib import Path
from typing import Union
from uuid import uuid4

import numpy as np

from .constants import DIGITIZATION_SIZE, IMGSZ, SEGMENT_COUNT
from .coordinates import Coordinates


# See: https://stackoverflow.com/questions/26646362/numpy-array-is-not-json-serializable
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class Bbox:
    def __init__(self, time: np.datetime64, coordinates: Coordinates):
        self.time = time
        self.coordinates = coordinates.yolo_to_absolute()
        if coordinates.custom_segment_overlap is None:
            SEGMENTS_START = np.arange(SEGMENT_COUNT) * (
                DIGITIZATION_SIZE // (SEGMENT_COUNT)
            )
            SEGMENTS_END = (SEGMENTS_START + IMGSZ) / coordinates.boundary_image_size
            SEGMENTS_START /= coordinates.boundary_image_size
            # One end overlaps to the beginning, so remove 1 and sort it
            SEGMENTS_END = np.sort(SEGMENTS_END % 1)

            index = (self.coordinates.x > SEGMENTS_START) & (
                self.coordinates.x <= SEGMENTS_END
            )

            if np.any(index):
                self.overlap = True
                self.overlap_interval = np.argmax(index)
            else:
                self.overlap = False
        else:
            self.overlap = coordinates.custom_segment_overlap


class Tornado:
    def __init__(
        self,
        bbox: Bbox = None,
        time: np.datetime64 = None,
        coordinates: Coordinates = None,
    ):
        if bbox is not None:
            time = bbox.time
            coordinates = bbox.coordinates

        self.time = time
        self.observed_times = [self.time]
        self.coordinates = coordinates.yolo_to_dimensional()
        self.observed_coordinates = [self.coordinates]
        self.unique_id = str(uuid4()).replace("-", "_")

    def get_position(self):
        return self.coordinates.x_dimensional, self.coordinates.y_dimensional

    def get_position_abs(self):
        return self.coordinates.x, self.coordinates.y

    def get_size(self):
        return self.coordinates.w_dimensional, self.coordinates.h_dimensional

    def get_size_abs(self):
        return self.coordinates.w, self.coordinates.h

    def add_bbox(self, bbox: Bbox):
        self.time = bbox.time
        self.observed_times.append(self.time)
        self.coordinates = bbox.coordinates.absolute_to_dimensional()
        self.observed_coordinates.append(self.coordinates)

    def dump(self, folder: Union[str, Path]):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        to_dump = {
            "id": self.unique_id,
            "observed_times": [],
            "observed_coordinates": [],
            "observed_sizes": [],
            "observed_coordinates_abs": [],
            "observed_sizes_abs": [],
        }
        for time in self.observed_times:
            to_dump["observed_times"].append(str(time.astype("datetime64[s]")))

        for coordinates in self.observed_coordinates:
            to_dump["observed_coordinates"].append(
                {
                    "x_dimensional": coordinates.x_dimensional,
                    "y_dimensional": coordinates.y_dimensional,
                }
            )
            to_dump["observed_coordinates_abs"].append(
                {"x": coordinates.x, "y": coordinates.y}
            )
            to_dump["observed_sizes"].append(
                {
                    "w_dimensional": coordinates.w_dimensional,
                    "h_dimensional": coordinates.h_dimensional,
                }
            )
            to_dump["observed_sizes_abs"].append(
                {"w": coordinates.w, "h": coordinates.h}
            )

        with open(folder / (self.unique_id + ".json"), "w") as file:
            json.dump(to_dump, file, ensure_ascii=False, indent=4)
