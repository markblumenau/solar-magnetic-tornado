import datetime
import json
import uuid
from dataclasses import dataclass
from typing import Union

import numpy as np

from .constants import (
    DIGITIZATION_SIZE,
    IMGSZ,
    IMGSZ_CRNN,
    MEAN_RSUN,
    SEGMENT_COUNT,
    SEGMENT_COUNT_CRNN,
    SOLAR_RADIUS,
    Y_IMGSZ,
)


@dataclass
class Coordinates:
    x: float
    y: float
    w: float
    h: float
    image_index: int = 0
    boundary_image_size: int = 1
    variant: str = "unknown"
    custom_segment_start: int = None
    custom_segment_overlap: Union[bool, None] = None

    def yolo_to_absolute(self):
        if "yolo" not in self.variant:
            raise ValueError(
                "YOLO to absolute coordinates can be called only with YOLO variant coordinates set."
            )
        if "absolute" in self.variant:
            return self
        else:
            self.x_yolo = self.x
            self.y_yolo = self.y
            self.w_yolo = self.w
            self.h_yolo = self.h
            if not self.custom_segment_start:
                SEGMENTS_START = np.arange(SEGMENT_COUNT) * (
                    DIGITIZATION_SIZE // (SEGMENT_COUNT)
                )
                segment_start = SEGMENTS_START[self.image_index]
            else:
                segment_start = self.custom_segment_start
            # in pixels
            self.x = int(segment_start + self.x_yolo * IMGSZ) % self.boundary_image_size
            # in 0...1
            self.x = self.x / self.boundary_image_size
            # y already in 0...1
            self.w = (self.w_yolo * IMGSZ) / self.boundary_image_size
            # h already in 0...1
            self.variant += "+absolute"
            return self

    def video_to_absolute(self):
        if "video" not in self.variant:
            raise ValueError(
                "Video to absolute coordinates can be called only with video variant coordinates set."
            )
        if "absolute" in self.variant:
            return self
        else:
            self.x_video = self.x
            self.y_video = self.y
            self.w_video = self.w
            self.h_video = self.h
            if not self.custom_segment_start:
                SEGMENTS_START = np.arange(SEGMENT_COUNT_CRNN) * (
                    DIGITIZATION_SIZE // SEGMENT_COUNT_CRNN
                )
                segment_start = SEGMENTS_START[self.image_index]
            else:
                segment_start = self.custom_segment_start
            # in pixels
            self.x = (
                int(segment_start + self.x_video * IMGSZ_CRNN)
                % self.boundary_image_size
            )
            # in 0...1
            self.x = self.x / self.boundary_image_size
            # y already in 0...1
            self.w = (self.w_video * IMGSZ_CRNN) / self.boundary_image_size
            # h already in 0...1
            self.variant += "+absolute"
            return self

    def absolute_to_dimensional(self):
        if "absolute" not in self.variant:
            raise ValueError(
                "Absolute to dimensional coordinates can be called with absolute variant coordinates precalculated."
            )

        PIXEL_TO_M = SOLAR_RADIUS / MEAN_RSUN
        self.x_dimensional = self.x * 2 * np.pi
        self.y_dimensional = SOLAR_RADIUS + self.y * PIXEL_TO_M * Y_IMGSZ
        self.w_dimensional = self.w * PIXEL_TO_M * self.boundary_image_size
        self.h_dimensional = self.h * PIXEL_TO_M * Y_IMGSZ
        self.variant += "+dimensional"
        return self

    def video_to_dimensional(self):
        self.video_to_absolute()
        return self.absolute_to_dimensional()

    def yolo_to_dimensional(self):
        self.yolo_to_absolute()
        return self.absolute_to_dimensional()

    def convert(self):
        if "yolo" in self.variant:
            self.yolo_to_dimensional()
        elif "video" in self.variant:
            self.video_to_dimensional()


class Result:
    # For video it stores results for a full video
    # For yolo it stores results on a per-box basis
    def __init__(self, item, result, variant="video", version="undefined"):
        if variant == "video":
            self.crnn_version = version
            self.crnn_image_index = item["image_index"]
            self.yolo_image_index = None
            self.yolo_version = None
            self.crnn_confidence = float(result[0])
            self.yolo_confidence = 0.0
        else:
            self.crnn_version = None
            self.crnn_image_index = None
            self.yolo_version = version
            self.crnn_confidence = 0.0
            self.yolo_confidence = float(result[0])
            self.yolo_image_index = item["image_index"]

        self.coordinates = Coordinates(
            x=float(result[1]),
            y=float(result[2]),
            w=float(result[3]),
            h=float(result[4]),
            image_index=item["image_index"],
            variant=variant,
            boundary_image_size=item["boundary_image_size"],
        )
        self.timestamp = item["timestamp"]
        self.initial_image = item["initial_image"]
        self.coordinates.convert()

    def to_database(self):
        return {
            "detection_id": uuid.uuid4(),
            "timestamp": self.timestamp,
            "artifact_s3": None,
            "angle": self.coordinates.x_dimensional,
            "y_center": self.coordinates.y_dimensional,
            "width": self.coordinates.w_dimensional,
            "height": self.coordinates.h_dimensional,
            "x_absolute": self.coordinates.x,
            "y_absolute": self.coordinates.y,
            "width_absolute": self.coordinates.w,
            "height_absolute": self.coordinates.h,
            "yolo_confidence": self.yolo_confidence,
            "crnn_confidence": self.crnn_confidence,
            "verified_detection": False,
            "tornado_id": None,
            "verified_tornado": False,
            "yolo_version": self.yolo_version,
            "crnn_version": self.crnn_version,
            "yolo_image_index": self.yolo_image_index,
            "crnn_image_index": self.crnn_image_index,
            "algoritm_version": None,
            "created": datetime.datetime.now(datetime.timezone.utc),
            "updated": datetime.datetime.now(datetime.timezone.utc),
            "metadata": self.get_meta(),
        }

    def get_meta(self):
        return json.dumps(
            {
                "DIGITIZATION_SIZE": DIGITIZATION_SIZE,
                "IMGSZ": IMGSZ,
                "MEAN_RSUN": MEAN_RSUN,
                "SEGMENT_COUNT": SEGMENT_COUNT,
                "SOLAR_RADIUS": SOLAR_RADIUS,
                "Y_IMGSZ": Y_IMGSZ,
                "boundary_image_size": self.coordinates.boundary_image_size,
            }
        )
